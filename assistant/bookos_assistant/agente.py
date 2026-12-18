"""Bucle de agente de Zenith contra un servidor local compatible con OpenAI.

Solo entra cuando las reglas de `actions.interpretar` no reconocen la orden.
Sin servidor, `ejecutar` devuelve None y todo sigue como antes: el modelo es
opcional. Pensado para Zenith Inference (antes Aster) o cualquier servidor
compatible con OpenAI:

    BOOKOS_LLM_URL     por defecto http://127.0.0.1:1235/v1
    BOOKOS_LLM_MODEL   por defecto, el primero que liste /models

El modelo propone; el software decide. Cada llamada pasa por el validador de
tipos y por el registro de acciones antes de despacharse. Se permite una
corrección de esquema únicamente si aún no se despachó ninguna llamada.
El resultado de un ejecutor pertenece al usuario y nunca vuelve al modelo.
"""

from __future__ import annotations

import enum
import json
import os
import time
from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import Request, urlopen

from . import actions, sistema
from .sistema import Resultado

SISTEMA = (
    "Eres Zenith, el asistente de BookOS. Respondes en castellano y muy breve. "
    "Para actuar, emite solo llamadas estructuradas, sin texto en ese mismo turno. "
    "Si falta información, responde con una pregunta y sin llamadas. "
    "No tienes acceso a internet: no puedes buscar ni leer páginas. Solo abres "
    "en el navegador la web oficial que el usuario nombra, si conoces su dirección. "
    "Los archivos y carpetas del equipo sí los buscas, con buscar_archivo."
)


def _herramienta(funcion: str, descripcion: str, /, **propiedades: dict) -> dict:
    # Solo posicionales: una herramienta puede tener un parámetro llamado «nombre».
    return {
        "type": "function",
        "function": {
            "name": funcion,
            "description": descripcion,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {campo: valor for campo, valor in v.items() if campo != "opcional"}
                    for k, v in propiedades.items()
                },
                "required": [k for k, v in propiedades.items() if not v.get("opcional")],
            },
        },
    }


TEXTO = {"type": "string"}
HERRAMIENTAS = [
    _herramienta("ajustar_brillo", "Cambia el brillo de la pantalla: un porcentaje exacto o un cambio en puntos (negativo para bajar).",
                 porcentaje={"type": "integer", "opcional": True}, cambio={"type": "integer", "opcional": True}),
    _herramienta("ajustar_volumen", "Cambia el volumen: un porcentaje exacto o un cambio en puntos (negativo para bajar).",
                 porcentaje={"type": "integer", "opcional": True}, cambio={"type": "integer", "opcional": True}),
    _herramienta("silenciar", "Quita el sonido (silenciado=true) o lo devuelve (silenciado=false).",
                 silenciado={"type": "boolean"}),
    _herramienta("no_molestar", "Activa o desactiva No molestar.", activar={"type": "boolean"}),
    _herramienta("perfil_energia", "Cambia el perfil de energía.",
                 perfil={"type": "string", "enum": list(sistema.PERFILES)}),
    _herramienta("radio", "Enciende o apaga el wifi, el bluetooth o el modo avión.",
                 dispositivo={"type": "string", "enum": ["wifi", "bluetooth", "avion"]}, activar={"type": "boolean"}),
    _herramienta("recordatorio", "Crea un recordatorio que avisa pasados unos segundos.",
                 segundos={"type": "integer"}, texto=TEXTO),
    _herramienta("abrir_aplicacion", "Abre una aplicación instalada por su nombre.", nombre=TEXTO),
    _herramienta("buscar_archivo", "Busca un archivo o carpeta del equipo por su nombre y lo abre en el Explorador.",
                 nombre=TEXTO),
    _herramienta("abrir_url", "Abre una dirección web completa (https://…) en el navegador del usuario.", url=TEXTO),
]


ESQUEMAS = {h["function"]["name"]: h["function"]["parameters"] for h in HERRAMIENTAS}
TIPOS = {"integer": int, "boolean": bool, "string": str}


def motivo_invalido(nombre: str, args: object) -> str | None:
    """Por qué no se puede despachar la llamada, o None si cumple el esquema.

    Los tipos son exactos: `"false"` no es un booleano, `0` tampoco, y `True`
    no es un entero (en Python bool hereda de int). ZenithBench usa esta misma
    función para contar argumentos válidos.
    """
    esquema = ESQUEMAS.get(nombre)
    if esquema is None:
        return f"No existe la herramienta {nombre}."
    if not isinstance(args, dict):
        return "Los argumentos deben ser un objeto JSON."
    if faltan := sorted(set(esquema["required"]) - args.keys()):
        return f"Faltan argumentos: {', '.join(faltan)}."
    if sobran := sorted(args.keys() - esquema["properties"].keys()):
        return f"Argumentos desconocidos: {', '.join(sobran)}."
    for clave, valor in args.items():
        propiedad = esquema["properties"][clave]
        if type(valor) is not TIPOS[propiedad["type"]]:
            return f"«{clave}» debe ser {propiedad['type']}, no {type(valor).__name__}."
        if "enum" in propiedad and valor not in propiedad["enum"]:
            return f"«{clave}» debe ser uno de: {', '.join(propiedad['enum'])}."
    if nombre in ("ajustar_brillo", "ajustar_volumen") and len(args) != 1:
        return "Indica porcentaje o cambio, solo uno de los dos."
    return None


def _ejecutar_herramienta(nombre: str, args: dict) -> tuple[str, bool]:
    """El texto para el modelo y si fue una acción que cambió algo.

    Recibe argumentos que ya pasaron `motivo_invalido`: aquí no se convierte
    ningún tipo, porque convertir era justo el fallo («"false"» → True).
    """
    if nombre == "ajustar_brillo":
        if "porcentaje" in args:
            r = sistema.ajustar_brillo("abs", args["porcentaje"])
        else:
            r = sistema.ajustar_brillo("rel", args["cambio"])
    elif nombre == "ajustar_volumen":
        if "porcentaje" in args:
            r = sistema.ajustar_volumen("abs", args["porcentaje"])
        else:
            r = sistema.ajustar_volumen("rel", args["cambio"])
    elif nombre == "silenciar":
        r = sistema.silenciar(args["silenciado"])
    elif nombre == "perfil_energia":
        r = sistema.perfil_energia(args["perfil"])
    elif nombre == "radio":
        r = sistema.radio(args["dispositivo"], args["activar"])
    elif nombre == "no_molestar":
        r = sistema.no_molestar(args["activar"])
    elif nombre == "recordatorio":
        r = sistema.recordatorio(max(1, args["segundos"]), args["texto"])
    elif nombre == "abrir_aplicacion":
        r = actions._abrir_aplicacion(actions._normalizar(args["nombre"]))
    elif nombre == "buscar_archivo":
        r = actions.buscar_archivo(args["nombre"])
    else:
        r = actions._abrir_url(args["url"])
    return r.mensaje, r.ejecutado


class Estado(enum.Enum):
    PENDIENTE = "pendiente"  # aceptada y aún sin despachar
    EJECUTADA = "ejecutada"
    FALLIDA = "fallida"  # despachada; el ejecutor dice que no se hizo
    RECHAZADA = "rechazada"  # nunca se despachó: el usuario verá el motivo
    DESCARTADA = "descartada"  # nunca se despachó: duplicada o no pedida


@dataclass
class Accion:
    id: str
    nombre: str
    argumentos: str  # tal como llegaron, para devolvérselos al modelo
    args: object = None
    estado: Estado = Estado.RECHAZADA
    mensaje: str = ""
    # Solo se corrigen argumentos inválidos antes del primer despacho.
    # No se vuelve a intentar por cuenta propia un fallo del ejecutor.
    corregible: bool = False
    sustituida: bool = False  # hay un intento posterior que la corrige
    no_pedida: bool = False

    def clave(self) -> str:
        return self.nombre + json.dumps(self.args, sort_keys=True, ensure_ascii=False)


def _objeto_sin_claves_repetidas(pares: list[tuple[str, object]]) -> dict[str, object]:
    objeto: dict[str, object] = {}
    for clave, valor in pares:
        if clave in objeto:
            raise ValueError("JSON con claves repetidas")
        objeto[clave] = valor
    return objeto


class Registro:
    """Estado de cada acción de una orden, para no perder ni repetir ninguna."""

    def __init__(self) -> None:
        self.acciones: list[Accion] = []

    def anotar(self, llamada: dict, correccion: bool) -> Accion:
        funcion = llamada.get("function") or {}
        nombre = str(funcion.get("name") or "")
        argumentos = funcion.get("arguments") or "{}"
        # IDs propios: el modelo puede repetirlos u omitirlos, y el motor rechaza
        # un historial con IDs duplicados. Así cada resultado va a su llamada.
        accion = Accion(f"zenith-{len(self.acciones) + 1}", nombre, argumentos)
        self.acciones.append(accion)
        try:
            accion.args = json.loads(argumentos, object_pairs_hook=_objeto_sin_claves_repetidas)
        except (ValueError, TypeError):
            return self._rechazar(accion, "Los argumentos deben ser JSON válido sin claves repetidas.",
                                  not correccion)
        if motivo := motivo_invalido(nombre, accion.args):
            if nombre not in ESQUEMAS:
                return self._rechazar(accion, motivo, False)
            return self._rechazar(accion, f"Argumentos no válidos para {nombre}: {motivo}", not correccion)
        if any(a.clave() == accion.clave() and a.estado in (Estado.PENDIENTE, Estado.EJECUTADA, Estado.FALLIDA)
               for a in self.acciones if a is not accion):
            return self._descartar(accion, f"{nombre} ya se intentó con esos argumentos; no se repite.")
        if correccion:
            original = next((a for a in self.acciones if a.corregible and a.nombre == nombre), None)
            if original is None:
                accion.no_pedida = True
                return self._descartar(accion, f"No hago {nombre}: no forma parte de lo que pidió el usuario.")
            original.corregible, original.sustituida = False, True
        accion.estado = Estado.PENDIENTE
        return accion

    def _rechazar(self, accion: Accion, mensaje: str, corregible: bool) -> Accion:
        accion.mensaje, accion.corregible = mensaje, corregible
        print(f"zenith: {accion.nombre or '¿?'} rechazada: {mensaje}", flush=True)
        return accion

    def _descartar(self, accion: Accion, mensaje: str) -> Accion:
        accion.estado, accion.mensaje = Estado.DESCARTADA, mensaje
        print(f"zenith: {accion.nombre} descartada: {mensaje}", flush=True)
        return accion

    def despachar(self, accion: Accion) -> None:
        if accion.estado is not Estado.PENDIENTE or not any(a is accion for a in self.acciones):
            return
        accion.mensaje, hecho = _ejecutar_herramienta(accion.nombre, accion.args)
        if not accion.mensaje.strip():
            # Sin esto un fallo mudo terminaba en el «Hecho.» de cerrar().
            accion.mensaje = f"{accion.nombre}: hecho." if hecho else f"No se pudo completar {accion.nombre}."
        accion.estado = Estado.EJECUTADA if hecho else Estado.FALLIDA
        accion.corregible = False

    def corregibles(self) -> bool:
        return any(a.corregible for a in self.acciones)

    def cerrar(self, explicacion: str | None) -> Resultado:
        """La respuesta sale del registro y no del modelo: una acción hecha no se
        calla y una fallida no se da por hecha porque el modelo diga «Listo»."""
        vigentes = [a for a in self.acciones if not a.sustituida]
        hechas = [a.mensaje for a in vigentes if a.estado is Estado.EJECUTADA]
        fallos = [a.mensaje for a in vigentes if a.estado in (Estado.FALLIDA, Estado.RECHAZADA)]
        # El texto del modelo no cuenta lo ocurrido: tras un fallo, Zenith 1.7B
        # contestó «Hecho: no_molestar.» sin haber llamado a no_molestar, y su
        # frase sustituía al fallo real (15 de 15 en la sonda del ciclo 0.1).
        # Solo se usa cuando no hubo ninguna acción.
        if self.acciones:
            explicacion = None
        partes = hechas + fallos
        if any(a.no_pedida for a in self.acciones):
            partes.append("No he hecho otras acciones que no pediste.")
        return Resultado(" ".join(partes) or (explicacion or "").strip() or "No ejecuté ninguna acción.", bool(hechas))


def _pedir(url: str, cuerpo: dict | None = None) -> dict:
    peticion = Request(
        url,
        data=None if cuerpo is None else json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(peticion, timeout=180) as respuesta:
        return json.load(respuesta)


def _mensaje_modelo(respuesta: object) -> tuple[str | None, list[dict]]:
    """Admite una sola respuesta: texto o llamadas, sin mezclar ambos."""
    if not isinstance(respuesta, dict):
        raise ValueError("El modelo no devolvió un objeto.")
    opciones = respuesta.get("choices")
    if not isinstance(opciones, list) or len(opciones) != 1 or not isinstance(opciones[0], dict):
        raise ValueError("El modelo no devolvió exactamente una alternativa.")
    alternativa = opciones[0]
    mensaje = alternativa.get("message")
    if not isinstance(mensaje, dict) or mensaje.get("role", "assistant") != "assistant":
        raise ValueError("El modelo no devolvió un mensaje de asistente.")
    contenido = mensaje.get("content")
    if contenido is not None and not isinstance(contenido, str):
        raise ValueError("El contenido de la respuesta no es texto.")
    llamadas = mensaje.get("tool_calls")
    if llamadas is None or llamadas == []:
        return contenido, []
    if not isinstance(llamadas, list):
        raise ValueError("La lista de acciones del modelo no es válida.")
    if (contenido and contenido.strip()) or alternativa.get("finish_reason") not in (None, "stop", "tool_calls"):
        raise ValueError("La respuesta mezcla texto y acciones o no terminó de proponerlas.")
    # Validar todo el envoltorio antes de despachar el lote: un mensaje
    # estructuralmente incoherente no equivale a una orden parcial.
    for llamada in llamadas:
        if not isinstance(llamada, dict) or llamada.get("type", "function") != "function":
            raise ValueError("El tipo de llamada del modelo no es válido.")
        funcion = llamada.get("function")
        if not isinstance(funcion, dict) or not isinstance(funcion.get("name"), str):
            raise ValueError("Falta el nombre de una función.")
        if not isinstance(funcion.get("arguments", "{}"), str):
            raise ValueError("Los argumentos de una función deben ser texto JSON.")
    return contenido, llamadas


def _modelo(base: str) -> str | None:
    if os.environ.get("BOOKOS_LLM_MODEL"):
        return os.environ["BOOKOS_LLM_MODEL"]
    try:
        modelos = _pedir(f"{base}/models")["data"]
    except (OSError, URLError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(modelos, list) or not modelos or not isinstance(modelos[0], dict):
        return None
    id_modelo = modelos[0].get("id")
    return id_modelo if isinstance(id_modelo, str) and id_modelo.strip() else None


def preparar() -> None:
    if os.environ.get("BOOKOS_LLM_PRELOAD", "1") == "0":
        return
    base = os.environ.get("BOOKOS_LLM_URL", "http://127.0.0.1:1235/v1").rstrip("/")
    if base not in {"http://127.0.0.1:1235/v1", "http://localhost:1235/v1"}:
        return
    inicio = time.monotonic()
    try:
        _pedir(f"{base.removesuffix('/v1')}/api/load", {})
    except (OSError, URLError, ValueError) as error:
        print(f"zenith: no se pudo preparar Zenith Inference: {error}", flush=True)
        return
    print(f"zenith: Zenith Inference preparado en {time.monotonic() - inicio:.3f} s", flush=True)


def ejecutar(texto: str) -> Resultado | None:
    base = os.environ.get("BOOKOS_LLM_URL", "http://127.0.0.1:1235/v1").rstrip("/")
    modelo = _modelo(base)
    if modelo is None:
        return None

    mensajes: list[dict] = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": texto}]
    registro = Registro()
    # Si hay una segunda consulta solo lleva mensajes de validación.
    # Una vez despachada una llamada se fija el resultado y ningún texto del
    # ejecutor puede ampliar el plan ni ocasionar un reintento automático.
    for correccion in (False, True):
        try:
            inicio = time.monotonic()
            respuesta = _pedir(
                f"{base}/chat/completions",
                {"model": modelo, "messages": mensajes, "tools": HERRAMIENTAS, "temperature": 0.2},
            )
            contenido, llamadas = _mensaje_modelo(respuesta)
            print(f"zenith: agente, paso {int(correccion) + 1}={time.monotonic() - inicio:.3f} s", flush=True)
        except (OSError, URLError, ValueError, KeyError, IndexError) as error:
            if not registro.acciones:
                return Resultado(f"El modelo local ha fallado: {error}", False)
            print(f"zenith: el modelo falló al corregir: {error}", flush=True)
            break
        if not llamadas:
            return registro.cerrar(contenido)
        lote = [registro.anotar(llamada, correccion) for llamada in llamadas]
        pendientes = [accion for accion in lote if accion.estado is Estado.PENDIENTE]
        if pendientes:
            for accion in pendientes:
                registro.despachar(accion)
            break
        if not registro.corregibles():
            break
        mensajes.append({
            "role": "assistant", "content": None,
            "tool_calls": [{"id": a.id, "type": "function",
                            "function": {"name": a.nombre, "arguments": a.argumentos}} for a in lote],
        })
        mensajes.extend({"role": "tool", "tool_call_id": accion.id, "content": accion.mensaje}
                        for accion in lote)
    return registro.cerrar(None)
