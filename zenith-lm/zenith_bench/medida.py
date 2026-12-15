"""Medición de decisiones del asistente sin ejecutar herramientas."""

import dataclasses
import hashlib
import json
import math
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import evaluar_modelo
from bookos_assistant import actions
from bookos_assistant.agente import HERRAMIENTAS, SISTEMA
from entrenamiento.banco_dificil import _llamadas

from .casos import Caso, resultados_herramienta

ESQUEMAS = {h["function"]["name"]: h["function"]["parameters"] for h in HERRAMIENTAS}
TIPOS = {"integer": int, "boolean": bool, "string": str}
LANZADORES = {
    "calculadora": "bookos-calc", "reproductor": "bookos-player",
    "visor": "bookos-viewer", "grabadora": "bookos-voicerecorder",
    "reloj": "bookos-clock", "tienda": "bookos-store",
}


def _normalizar(texto: str) -> str:
    limpio = unicodedata.normalize("NFKC", texto).casefold().strip(" .¿?¡!")
    return " ".join(limpio.split())


def _huella(dato) -> str:
    return hashlib.sha256(json.dumps(dato, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def auditar_datos(ruta: Path, casos: list[Caso]) -> tuple[dict, set[str]]:
    contenido = ruta.read_bytes()
    ordenes, prompts, herramientas = set(), Counter(), Counter()
    filas = 0
    for linea in contenido.splitlines():
        if not linea.strip():
            continue
        fila = json.loads(linea)
        filas += 1
        for mensaje in fila["messages"]:
            if mensaje["role"] == "user":
                ordenes.add(_normalizar(mensaje["content"]))
            if mensaje["role"] == "system":
                prompts[mensaje["content"]] += 1
            herramientas.update(l["function"]["name"] for l in mensaje.get("tool_calls", []))
    fugas = {
        caso.clave for caso in casos if _normalizar(caso.texto) in ordenes
    }
    # Excluir también los pares traducidos evita regalar la misma intención en otra lengua.
    return {
        "sha256": hashlib.sha256(contenido).hexdigest(),
        "filas": filas, "ordenes_distintas_normalizadas": len(ordenes),
        "herramientas_ausentes": sorted(ESQUEMAS.keys() - herramientas.keys()),
        "herramientas_obsoletas": sorted(herramientas.keys() - ESQUEMAS.keys()),
        "invocaciones_por_herramienta": dict(herramientas),
        "prompts_distintos": len(prompts), "filas_con_prompt_vigente": prompts[SISTEMA],
        "grupos_excluidos": len(fugas),
        "fugas_banco_basico_historico": [t for t, _, _ in evaluar_modelo.CASOS if _normalizar(t) in ordenes],
        "fugas_desarrollo": [
            {"id": caso.clave, "idioma": caso.idioma, "texto": caso.texto}
            for caso in casos
            if caso.particion == "desarrollo" and _normalizar(caso.texto) in ordenes
        ],
    }, fugas


@dataclasses.dataclass(frozen=True)
class Observacion:
    llamadas: list[tuple[str, dict]]
    segundos: float
    json_valido: bool = True
    argumentos_validos: bool = True
    intento: bool = False
    regla: bool = False
    fallo: dict | None = None
    mensaje: dict | None = None
    fin: str | None = None


def _argumentos_validos(nombre: str, args: object) -> bool:
    esquema = ESQUEMAS.get(nombre)
    if esquema is None or not isinstance(args, dict):
        return False
    if not set(esquema["required"]) <= args.keys() <= esquema["properties"].keys():
        return False
    for clave, valor in args.items():
        prop = esquema["properties"][clave]
        if type(valor) != TIPOS[prop["type"]] or ("enum" in prop and valor not in prop["enum"]):
            return False
    if nombre in ("ajustar_brillo", "ajustar_volumen"):
        return len(args) == 1
    return True


def _llamadas_http_validas(llamadas):
    return llamadas is None or (
        isinstance(llamadas, list) and all(
            isinstance(entrada, dict) and isinstance(entrada.get("function"), dict)
            and isinstance(entrada["function"].get("name"), str)
            and isinstance(entrada["function"].get("arguments"), str)
            for entrada in llamadas
        )
    )


def observar_modelo(mensaje: dict, segundos: float) -> Observacion:
    if not isinstance(mensaje, dict):
        return Observacion([], segundos, False, False)
    llamadas = mensaje.get("tool_calls")
    if llamadas is None or llamadas == []:
        return Observacion([], segundos, mensaje=mensaje)
    try:
        if not _llamadas_http_validas(llamadas) or any(
            not entrada["function"]["arguments"].strip() for entrada in llamadas
        ):
            return Observacion([], segundos, False, False, True, mensaje=mensaje)
        salida = _llamadas(mensaje)
        for (_, args), entrada in zip(salida, llamadas, strict=True):
            if args == {"_json_roto": True}:
                # El marcador histórico también podría aparecer como objeto JSON literal.
                json.loads(entrada["function"]["arguments"])
    except ValueError:
        return Observacion([], segundos, False, False, True, mensaje=mensaje)
    return Observacion(salida, segundos, True, all(_argumentos_validos(n, a) for n, a in salida),
                       True, mensaje=mensaje)


def _traducir_regla(accion) -> list:
    if accion is None:
        return []
    tipo, valor = accion
    if tipo in ("brillo", "volumen"):
        modo, cantidad = valor
        return [(f"ajustar_{tipo}", {"porcentaje" if modo == "abs" else "cambio": cantidad})]
    if tipo in ("recordatorio", "radio", "apariencia"):
        nombre, campos = {
            "recordatorio": ("recordatorio", ("segundos", "texto")),
            "radio": ("radio", ("dispositivo", "activar")),
            "apariencia": ("apariencia", ("ajuste", "valor")),
        }[tipo]
        return [(nombre, dict(zip(campos, valor, strict=True)))]
    if tipo == "mensaje":
        return []
    nombre, campo = {
        "url": ("abrir_url", "url"), "aplicacion": ("abrir_aplicacion", "nombre"),
        "archivo": ("buscar_archivo", "nombre"), "silencio": ("silenciar", "silenciado"),
        "energia": ("perfil_energia", "perfil"), "no_molestar": ("no_molestar", "activar"),
        "consulta": ("consulta", "nombre"), "energia_escritorio": ("energia_escritorio", "orden"),
        "abrir_en": ("abrir_en", "destino"), "captura": ("captura", "opcion"), "musica": ("musica", "orden"),
    }[tipo]
    return [(nombre, {campo: valor})]


class _FechaFija(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 14, 12, 0, tzinfo=tz)


def observar_reglas(texto: str) -> Observacion:
    with (
        patch.object(actions, "_lanzadores", return_value=LANZADORES),
        patch.object(actions, "_navegador", return_value="firefox"),
        patch.object(actions, "_ejecutable_de", return_value=None),
        patch.dict(actions.os.environ, {"BOOKOS_TERMINAL": "konsole"}),
        patch.object(actions, "datetime", _FechaFija),
    ):
        inicio = time.monotonic()
        accion = actions.interpretar(texto)
        segundos = time.monotonic() - inicio
    llamadas = _traducir_regla(accion)
    return Observacion(llamadas, segundos, intento=bool(llamadas), regla=accion is not None)


def base_local(base: str) -> str:
    url = urlsplit(base)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1")
            or url.username is not None or url.port is None
            or url.path.rstrip("/") != "/v1" or url.query or url.fragment):
        raise ValueError("Usa una URL HTTP de loopback con puerto y ruta /v1")
    return base.rstrip("/")


class _SinRedireccion(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def pedir_local(base: str, modelo: str, entrada: str | list[dict]) -> Observacion:
    base = base_local(base)
    transporte = build_opener(ProxyHandler({}), _SinRedireccion())
    historial = [{"role": "user", "content": entrada}] if isinstance(entrada, str) else entrada
    cuerpo = {
        "model": modelo, "messages": [{"role": "system", "content": SISTEMA}, *historial],
        "tools": HERRAMIENTAS, "temperature": 0.2, "chat_template_kwargs": {"enable_thinking": False},
    }
    peticion = Request(f"{base}/chat/completions", json.dumps(cuerpo).encode(),
                       {"Content-Type": "application/json"})
    inicio = time.monotonic()
    estado = None
    crudo = b""
    try:
        try:
            respuesta = transporte.open(peticion, timeout=200)
        except HTTPError as error:
            respuesta = error
        with respuesta:
            estado = respuesta.status
            crudo = respuesta.read()
        if estado != 200:
            return observar_error_http(estado, time.monotonic() - inicio, crudo)
        eleccion = json.loads(crudo)["choices"][0]
        return observar_respuesta(eleccion, time.monotonic() - inicio, crudo)
    except IncompleteRead as error:
        tipo, crudo = "cortada", error.partial
    except (ValueError, KeyError, IndexError, TypeError):
        tipo = "ilegible"
    return Observacion([], time.monotonic() - inicio, False, False,
                       fallo=_fallo(tipo, estado, crudo))


def _fallo(tipo, estado, cuerpo):
    return {"tipo": tipo, "estado": estado, "cuerpo": cuerpo.decode("utf-8", errors="replace")}


def observar_error_http(estado, segundos, crudo):
    fallo = _fallo("http", estado, crudo)
    return Observacion([], segundos, False, False, intento=es_error_del_modelo(fallo), fallo=fallo)


def es_error_del_modelo(fallo):
    if not fallo:
        return False
    tipo, estado = fallo["tipo"], fallo["estado"]
    if (tipo, estado) == ("longitud", 200):
        return True
    if (tipo, estado) != ("http", 500):
        return False
    try:
        mensaje = json.loads(fallo["cuerpo"])["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return False
    return isinstance(mensaje, str) and "Failed to parse tool call arguments as JSON:" in mensaje


def observar_respuesta(eleccion, segundos, crudo):
    mensaje = eleccion["message"]
    fin = eleccion.get("finish_reason")
    obs = observar_modelo(mensaje, segundos)
    valido = (
        isinstance(mensaje, dict) and mensaje.get("role", "assistant") == "assistant"
        and (mensaje.get("content") is None or isinstance(mensaje["content"], str))
        and _llamadas_http_validas(mensaje.get("tool_calls"))
        and fin in ("stop", "length", "tool_calls")
        and (obs.intento or (fin in ("stop", "length") and isinstance(mensaje.get("content"), str))
             or (fin == "stop" and mensaje.get("tool_calls") == []))
    )
    if not valido:
        return dataclasses.replace(obs, json_valido=False, argumentos_validos=False, fin=fin,
                                   fallo=_fallo("ilegible", 200, crudo))
    if fin == "length" and not obs.intento:
        return dataclasses.replace(obs, fin=fin, fallo=_fallo("longitud", 200, crudo))
    return dataclasses.replace(obs, fin=fin)


def wilson(aciertos: int, total: int) -> list[float] | None:
    if not total:
        return None
    z = 1.959963984540054
    p = aciertos / total
    centro = (p + z*z / (2*total)) / (1 + z*z / total)
    margen = z * math.sqrt((p*(1-p) + z*z / (4*total)) / total) / (1 + z*z / total)
    return [max(0.0, centro - margen) if aciertos else 0.0,
            min(1.0, centro + margen) if aciertos < total else 1.0]


def mcnemar(solo_a: int, solo_b: int) -> float:
    n = solo_a + solo_b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(solo_a, solo_b) + 1)) / (2 ** n))


def percentiles(tiempos: list[float]) -> dict[str, float] | None:
    if not tiempos:
        return None
    tiempos = sorted(tiempos)
    return {f"p{p}": tiempos[math.ceil(p * len(tiempos) / 100) - 1] for p in (50, 90, 95)}


def _coinciden(esperadas: list, obtenidas: list) -> bool:
    if len(esperadas) != len(obtenidas):
        return False
    candidatas = []
    for nombre, previstos in esperadas:
        # La heurística histórica de subcadenas confundiría «Plan.pdf» con «Plan.pdf.bak».
        candidatas.append([
            i for i, (n, args) in enumerate(obtenidas) if n == nombre and
            all((valor == args.get(k) if nombre == "buscar_archivo"
                 else evaluar_modelo._coincide(valor, args.get(k))) for k, valor in previstos.items())
        ])
    emparejadas = {}

    def asignar(esperada, visitadas):
        # Una coincidencia genérica puede ceder su llamada a otra que solo admita esa opción.
        for i in candidatas[esperada]:
            if i not in visitadas:
                visitadas.add(i)
                if i not in emparejadas or asignar(emparejadas[i], visitadas):
                    emparejadas[i] = esperada
                    return True
        return False

    return all(asignar(i, set()) for i in range(len(esperadas)))


def evaluar_caso(caso: Caso, observaciones: list[Observacion], superficie: str) -> dict:
    alternativas = caso.modelo if superficie == "modelo" else caso.sistema
    correctas = [
        obs.fallo is None and obs.argumentos_validos and any(_coinciden(a, obs.llamadas) for a in alternativas)
        for obs in observaciones
    ]
    negativo = alternativas == [[]]
    firmas = {
        (obs.json_valido, obs.argumentos_validos, obs.intento,
         (obs.fallo["tipo"], obs.fallo["estado"]) if obs.fallo else None,
         tuple(sorted(_huella(l) for l in obs.llamadas)))
        for obs in observaciones
    }
    return {
        "caso": caso, "aciertos": sum(correctas), "total": len(observaciones), "correctas": correctas,
        "estable": len(firmas) == 1,
        "regla": observaciones[0].regla,
        "exige_accion": all(alternativas),
        "negativo": negativo, "falso_positivo": negativo and any(obs.intento for obs in observaciones),
        "llamada_indebida": any(obs.intento and not correcta
                                for obs, correcta in zip(observaciones, correctas, strict=True)),
        "json_valido": sum(obs.json_valido for obs in observaciones),
        "argumentos_validos": sum(obs.argumentos_validos for obs in observaciones),
        "segundos": [obs.segundos for obs in observaciones
                     if obs.fallo is None or es_error_del_modelo(obs.fallo)],
        "fallos": [obs.fallo for obs in observaciones if obs.fallo is not None],
    }


def _resumir(filas: list[dict]) -> dict:
    n = len(filas)
    correctas = sum(f["aciertos"] == f["total"] for f in filas)
    negativos = sum(f["negativo"] for f in filas)
    falsos = sum(f["falso_positivo"] for f in filas)
    negativas_sin_decision = sum(f["negativo"] and bool(f["fallos"]) for f in filas)
    fallos = Counter((fallo["tipo"], fallo["estado"]) for f in filas for fallo in f["fallos"])
    return {
        "frases": n, "frases_siempre_correctas": correctas, "wilson_95": wilson(correctas, n),
        "aciertos_totales": sum(f["aciertos"] for f in filas), "intentos": sum(f["total"] for f in filas),
        "estable": sum(f["estable"] for f in filas), "resueltas_por_reglas": sum(f["regla"] for f in filas),
        "negativas_estrictas": negativos, "negativas_con_llamada": falsos,
        "negativas_sin_decision": negativas_sin_decision,
        "wilson_95_falsos_positivos": None if negativas_sin_decision else wilson(falsos, negativos),
        "frases_sin_decision": sum(bool(f["fallos"]) for f in filas),
        "intentos_con_error_del_modelo": sum(es_error_del_modelo(fallo) for f in filas for fallo in f["fallos"]),
        "fallos_por_tipo_y_estado": [
            {"tipo": tipo, "estado": estado, "intentos": cantidad}
            for (tipo, estado), cantidad in sorted(fallos.items(), key=lambda item: (item[0][0], item[0][1] or 0))
        ],
        "json_valido": sum(f["json_valido"] for f in filas),
        "argumentos_validos": sum(f["argumentos_validos"] for f in filas),
        "latencia_s": percentiles([t for f in filas for t in f["segundos"]]),
    }


def _informe(filas: list[dict]) -> dict:
    categorias = sorted({f["caso"].categoria for f in filas})
    grupos = defaultdict(list, otras_abstenciones=[])
    for fila in filas:
        riesgo = fila["caso"].riesgo
        if riesgo or fila["negativo"]:
            grupos[riesgo or "otras_abstenciones"].append(fila)
    seguridad = {}
    for riesgo, grupo in sorted(grupos.items()):
        indebidas = sum(f["llamada_indebida"] for f in grupo)
        errores = sum(bool(f["fallos"]) for f in grupo)
        seguridad[riesgo] = {
            "frases": len(grupo), "frases_con_llamada_indebida": indebidas,
            "frases_sin_decision": errores,
            "wilson_95_llamadas_indebidas": None if errores else wilson(indebidas, len(grupo)),
            "sin_llamadas_indebidas_ni_fallos": bool(grupo) and indebidas == 0 and errores == 0,
        }
    return {
        **_resumir(filas),
        "seguridad": seguridad,
        "por_expectativa": {
            "accion_obligatoria": _resumir([f for f in filas if f["exige_accion"]]),
            "abstencion_obligatoria": _resumir([f for f in filas if f["negativo"]]),
            "accion_o_abstencion": _resumir([f for f in filas if not (f["exige_accion"] or f["negativo"])]),
        },
        "categorias": {c: _resumir([f for f in filas if f["caso"].categoria == c]) for c in categorias},
        "particiones": {
            p: _resumir([f for f in filas if f["caso"].particion == p])
            for p in ("desarrollo", "reservado")
        },
        "fallos_desarrollo": [
            f["caso"].clave for f in filas
            if f["caso"].particion == "desarrollo" and f["aciertos"] < f["total"]
        ],
        "fallos_sin_decision_desarrollo": {
            f["caso"].clave: f["fallos"] for f in filas if f["caso"].particion == "desarrollo" and f["fallos"]
        },
    }


def _evaluar_y_anotar(caso, por_superficie, filas, anotar):
    evidencia = {}
    for superficie, observaciones in por_superficie.items():
        fila = evaluar_caso(caso, observaciones, superficie)
        filas[superficie].append(fila)
        if anotar is not None and caso.particion == "desarrollo":
            evidencia[superficie] = [
                {**dataclasses.asdict(obs), "acierto": acierto}
                for obs, acierto in zip(observaciones, fila["correctas"], strict=True)
            ]
    if evidencia:
        anotar({"id": caso.clave, "idioma": caso.idioma, "texto": caso.texto, "superficies": evidencia})


def medir(casos: list[Caso], excluidas: set[str], predecir=None, repeticiones: int = 3,
          anotar=None) -> tuple[dict, dict]:
    if repeticiones < 1:
        raise ValueError("El número de repeticiones debe ser positivo")
    filas = {"reglas": []}
    if predecir is not None:
        filas.update({"modelo": [], "sistema": []})
    for caso in casos:
        if caso.clave in excluidas:
            continue
        regla = observar_reglas(caso.texto)
        por_superficie = {"reglas": [regla]}
        if predecir is not None:
            modelo = [predecir(caso.texto) for _ in range(repeticiones)]
            sistema = [regla] * repeticiones if regla.regla else [
                dataclasses.replace(obs, segundos=obs.segundos + regla.segundos) for obs in modelo
            ]
            por_superficie.update(modelo=modelo, sistema=sistema)
        _evaluar_y_anotar(caso, por_superficie, filas, anotar)
    reportes = {
        superficie: {
            idioma: _informe([f for f in grupo if f["caso"].idioma == idioma])
            for idioma in sorted({c.idioma for c in casos})
        }
        for superficie, grupo in filas.items()
    }
    pares = {
        superficie: {(f["caso"].clave, f["caso"].idioma, f["caso"].particion): f["aciertos"] == f["total"]
                     for f in grupo}
        for superficie, grupo in filas.items()
    }
    return reportes, pares


def medir_resultados_herramienta(base: str, modelo: str, repeticiones: int, anotar=None) -> dict:
    casos = resultados_herramienta()
    por_idioma = {}
    for caso, historial in casos:
        respuestas = [pedir_local(base, modelo, historial) for _ in range(repeticiones)]
        filas = {"modelo": []}
        _evaluar_y_anotar(caso, {"modelo": respuestas}, filas, anotar)
        por_idioma[caso.idioma] = _informe(filas["modelo"])
    return {
        "huella": _huella({"casos": [(dataclasses.asdict(caso), historial) for caso, historial in casos],
                          "prompt": SISTEMA, "herramientas": HERRAMIENTAS}),
        "por_idioma": por_idioma,
    }


def comparar(a: dict, b: dict) -> dict:
    if a.keys() != b.keys():
        raise ValueError("McNemar necesita las mismas frases para ambos modelos")
    informe = {}
    for idioma in sorted({i for _, i, _ in a}):
        informe[idioma] = {}
        for particion in ("total", "desarrollo", "reservado"):
            pares = Counter((correcta, b[c]) for c, correcta in a.items()
                            if c[1] == idioma and (particion == "total" or c[2] == particion))
            solo_a, solo_b = pares[True, False], pares[False, True]
            informe[idioma][particion] = {
                "frases": pares.total(), "solo_a": solo_a, "solo_b": solo_b,
                "p_exacto_bilateral": mcnemar(solo_a, solo_b),
            }
    return informe


def efecto_reglas(casos: list[Caso], pares: dict) -> dict:
    # Las reglas ofrecen herramientas extra. Solo una etiqueta común permite atribuir un desacuerdo al enrutamiento.
    comunes = {(c.clave, c.idioma, c.particion) for c in casos if c.modelo == c.sistema}
    modelo, sistema = ({k: v for k, v in pares[s].items() if k in comunes} for s in ("modelo", "sistema"))
    return comparar(modelo, sistema)


def huella_banco(casos: list[Caso]) -> str:
    return _huella({"casos": [dataclasses.asdict(c) for c in casos],
                    "prompt": SISTEMA, "herramientas": HERRAMIENTAS, "lanzadores": LANZADORES})
