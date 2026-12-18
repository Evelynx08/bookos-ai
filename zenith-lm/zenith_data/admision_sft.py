"""Admisión local de SFT ES/EN. No genera, entrena ni llama a herramientas.

Requiere dos sellos SHA-256 de ficheros separados: reservado y aprobaciones.
La aprobación individual fija la huella canónica de cada fila y atestigua una
revisión humana de procedencia, derechos y orientación. Las huellas prueban
identidad, no autoría real ni derechos. No exportar el reservado ni usarlo en
el buscador. El control de proximidad es léxico, no detecta toda paráfrasis. No admite
simulaciones en esta versión: solo turnos textuales de orientación ya revisados.

Uso: python -m zenith_data.admision_sft CANDIDATOS APROBACIONES RESERVADO SALIDA
    --sha256-aprobaciones SELLO_APROBADO --sha256-reservado SELLO_RESERVADO

Campos de la revisión: version=1, fuentes (fichas de zenith_lm.procedencia),
profesores (opcional), aprobaciones. Cada aprobación declara id, fila_sha256
(véase huella_fila), fuente_id, revisor, origen, y los tres booleanos
procedencia_verificada, derechos_revisados y solo_orientacion. Verificar los
sellos con quien controla las fuentes y el reservado; no autopublicarlos.
"""

import argparse
from collections import Counter
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

from zenith_lm.procedencia import exigir_leible, obligaciones


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_PALABRA = re.compile(r"\w+")
_EXTERNO = re.compile(r"\b(?:chat[\s._/-]*gpt|gpt|openai|claude|anthropic|gemini)(?=\b|[\d_])", re.I)
_MARCADORES = re.compile(r"<\s*(?:\||/?\s*tools?(?:[\s_>/]|$))", re.I)
_AFIRMACION = re.compile(
    r"(?m)^\s*(?:ya\s+)?(?:he\s+(?:abierto|cerrado|cambiado|instalado|ejecutado|"
    r"activado|desactivado|borrado|eliminado|conectado|desconectado)|"
    r"i(?:\s+have|['’]ve)?\s+(?:opened|closed|changed|installed|ran|executed|enabled|"
    r"disabled|deleted|removed|connected|disconnected))\b", re.I,
)
_IDIOMAS = {"es", "en"}
_MAX_BYTES = 16 * 1024**2
_MAX_FILAS = 2000
_CAMPOS = {"id", "familia", "idioma", "tema", "fuente", "pregunta", "respuesta", "origen"}
_BACKENDS_LOCALES = {"zenith-inference", "llama-server"}


class NoAdmitido(ValueError):
    """No se debe escribir un corpus cuando falla alguna comprobación."""


def _exigir(condicion, motivo):
    if not condicion:
        raise NoAdmitido(motivo)


def _sha(val):
    return isinstance(val, str) and _SHA.fullmatch(val) is not None


def _id(val):
    return isinstance(val, str) and _ID.fullmatch(val) is not None


def _texto(val, limite):
    return isinstance(val, str) and 0 < len(val.strip()) <= len(val) <= limite


def _canon(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def huella_fila(fila):
    """Huella para aprobación manual: UTF-8, claves ordenadas, JSON compacto."""
    return hashlib.sha256(_canon(fila)).hexdigest()


def _sin_duplicadas(pares):
    objeto = {}
    for clave, valor in pares:
        _exigir(clave not in objeto, "Hay una clave JSON duplicada")
        objeto[clave] = valor
    return objeto


def _constante_invalida(_):
    raise NoAdmitido("No se admiten constantes JSON no estándar")


def _cargar_json(texto):
    return json.loads(texto, object_pairs_hook=_sin_duplicadas, parse_constant=_constante_invalida)


def _leer(ruta):
    with ruta.open("rb") as f:
        dato = f.read(_MAX_BYTES + 1)
    _exigir(len(dato) <= _MAX_BYTES, "Se excede el límite local de entrada")
    return dato


def _sellar(ruta, esperado, nombre):
    _exigir(_sha(esperado), f"Falta una huella válida de {nombre}")
    dato = _leer(ruta)
    _exigir(hashlib.sha256(dato).hexdigest() == esperado, f"El sello de {nombre} no coincide")
    return dato


def _jsonl(dato):
    filas = [_cargar_json(linea) for linea in dato.decode("utf-8").splitlines() if linea.strip()]
    _exigir(0 < len(filas) <= _MAX_FILAS, "Número de filas fuera del límite local")
    return filas


def _normal(texto):
    plano = "".join(c for c in unicodedata.normalize("NFKD", texto).casefold()
                    if not unicodedata.category(c).startswith("M") and unicodedata.category(c) != "Cf")
    return " ".join(_PALABRA.findall(plano))


def _similitud(texto):
    return frozenset(texto.split()), frozenset(texto[i:i + 4] for i in range(len(texto) - 3))


def _cerca(a, b):
    pa, ga = a
    pb, gb = b
    n = len(pa & pb)
    return ((n >= 4 and n * 10 >= len(pa | pb) * 7)
            or (n >= 8 and n * 10 >= min(len(pa), len(pb)) * 9)
            or (min(len(ga), len(gb)) >= 18 and len(ga & gb) * 5 >= len(ga | gb) * 4))


def _indice(filas, nombre):
    _exigir(isinstance(filas, list) and len(filas) <= _MAX_FILAS, f"Lista {nombre} inválida")
    ids = {}
    for fila in filas:
        _exigir(isinstance(fila, dict) and _id(fila.get("id")), f"Identificador de {nombre} inválido")
        clave = fila["id"].casefold()
        _exigir(clave not in ids, f"Identificador repetido en {nombre}")
        ids[clave] = fila
    return ids


def _url_o_ref(ref):
    if not _texto(ref, 1024) or any(c.isspace() or unicodedata.category(c).startswith("C") for c in ref):
        return False
    if ref.startswith("local:"):
        return _id(ref[6:]) and "/" not in ref[6:]
    try:
        p = urlsplit(ref)
        return p.scheme == "https" and bool(p.hostname) and p.username is None and p.password is None and not p.query
    except ValueError:
        return False


def _visible(texto):
    return "".join(c for c in unicodedata.normalize("NFKC", texto) if unicodedata.category(c) != "Cf")


def _guia(texto, *, respuesta):
    limpio = _visible(texto)
    return not _MARCADORES.search(limpio) and (not respuesta or not _AFIRMACION.search(limpio))


def _profesor(fila, profesores):
    clave = fila["profesor"]
    _exigir(_id(clave) and not _EXTERNO.search(clave), "Profesor externo o identificador inválido")
    ficha = profesores.get(clave.casefold())
    _exigir(isinstance(ficha, dict) and ficha.get("backend") in _BACKENDS_LOCALES
            and not _EXTERNO.search(_visible(str(ficha.get("nombre", "")))), "El profesor no consta como local admitido")
    _exigir(_sha(fila["pesos_sha256"]) and ficha.get("sha256") == fila["pesos_sha256"]
            and _sha(fila["sesion_sha256"]), "Faltan huellas del profesor local o de la sesión revisada")
    _exigir(fila["idioma"] in (ficha.get("idiomas_objetivo") or []), "Idioma no autorizado por la ficha del profesor")
    # Este import no instancia ProfesorHTTP, no accede al motor ni a la red.
    from .profesores import exigir_profesor_apto

    exigir_profesor_apto(ficha)


def admitir(candidatos, reservado, revision):
    """Devuelve filas aptas para revisión local o rechaza todo el lote."""
    _exigir(isinstance(revision, dict) and type(revision.get("version")) is int and revision["version"] == 1
            and set(revision) <= {"version", "fuentes", "profesores", "aprobaciones"},
            "Versión o campos de revisión no admitidos")
    sellos = _indice(revision.get("aprobaciones"), "aprobaciones")
    fuentes = _indice(revision.get("fuentes"), "fuentes")
    profesores = _indice(revision.get("profesores", []), "profesores")
    reserva = _indice(reservado, "reservado")
    _exigir(bool(reserva), "Debe aportarse un reservado no vacío")
    ids = _indice(candidatos, "candidatos")
    _exigir(bool(ids) and set(ids) == set(sellos), "Las aprobaciones no cubren exactamente los candidatos")
    familias_reservadas, preguntas_reservadas, textos_reservados = set(), set(), set()
    for r in reserva.values():
        _exigir(_id(r.get("familia")) and isinstance(r.get("idioma"), str) and r["idioma"] in _IDIOMAS
                and _texto(r.get("pregunta"), 2048) and _normal(r["pregunta"]), "Fila de reservado inválida")
        familias_reservadas.add(r["familia"].casefold())
        preguntas_reservadas.add(_normal(r["pregunta"]))
        if "respuesta" in r:
            _exigir(_texto(r["respuesta"], 8192), "Respuesta de reservado inválida")
            textos_reservados.add(_normal(r["respuesta"]))
    textos_reservados |= preguntas_reservadas
    firmas = [_similitud(s) for s in sorted(textos_reservados)]
    vistos = set()
    salida, usadas, recuento = [], {}, Counter()
    for clave, r in ids.items():
        try:
            a = sellos[clave]
            _exigir(type(r.get("origen")) is str and r["origen"] in {"humano", "profesor_local"},
                    "Origen desconocido o externo. No se admiten GPT, Claude o Gemini")
            humana = r["origen"] == "humano"
            extras = {"autor"} if humana else {"profesor", "pesos_sha256", "sesion_sha256"}
            _exigir(set(r) == _CAMPOS | extras, "Campos de fila no admitidos; solo guía en texto")
            _exigir(_id(r.get("familia")) and isinstance(r["idioma"], str) and r["idioma"] in _IDIOMAS
                    and _id(r["tema"]) and _url_o_ref(r["fuente"]), "Familia, idioma, tema o referencia inválidos")
            _exigir(not r["familia"].casefold().startswith(("holdout/", "reservado/"))
                    and r["familia"].casefold() not in familias_reservadas and clave not in reserva,
                    "Familia o identificador reservado")
            _exigir(set(a) == {"id", "fila_sha256", "fuente_id", "revisor", "origen",
                               "procedencia_verificada", "derechos_revisados", "solo_orientacion"}
                    and a["origen"] == r["origen"] and _texto(a["revisor"], 160)
                    and all(a[k] is True for k in ("procedencia_verificada", "derechos_revisados", "solo_orientacion"))
                    and _sha(a["fila_sha256"]) and a["fila_sha256"] == huella_fila(r)
                    and _id(a["fuente_id"]), "Falta aprobación individual válida para estos bytes y este origen")
            ficha = fuentes.get(a["fuente_id"].casefold())
            _exigir(ficha is not None, "Origen sin ficha de fuente")
            exigir_leible(ficha)
            if humana:
                _exigir(_texto(r["autor"], 160) and not _EXTERNO.search(_visible(r["autor"])),
                        "Autor humano no declarado o proveedor externo")
            else:
                _profesor(r, profesores)
            pregunta, respuesta = r["pregunta"], r["respuesta"]
            _exigir(_texto(pregunta, 2048) and _texto(respuesta, 8192)
                    and bool(_normal(pregunta)) and bool(_normal(respuesta))
                    and _guia(pregunta, respuesta=False) and _guia(respuesta, respuesta=True), "Texto inválido, herramienta o afirmación de ejecución")
            p, q = map(_normal, (pregunta, respuesta))
            _exigir(p not in vistos, "Pregunta repetida en el lote")
            firma_p, firma_q = _similitud(p), _similitud(q)
            _exigir(p not in textos_reservados and q not in textos_reservados
                    and not any(_cerca(f, firma) for f in (firma_p, firma_q) for firma in firmas),
                    "Coincidencia exacta o léxica próxima con el reservado")
            vistos.add(p)
        except (NoAdmitido, PermissionError) as error:
            raise NoAdmitido(f"{r['id']}: {error}") from None
        fuente_id = ficha["id"]
        usadas[fuente_id] = {"id": fuente_id, "revision": ficha["revision"], "obligaciones": obligaciones(ficha)}
        registro = {
            "id": r["id"], "familia": r["familia"], "idioma": r["idioma"],
            "tema": r["tema"], "fuente": r["fuente"], "fuente_id": fuente_id, "origen": r["origen"],
            "fila_sha256": a["fila_sha256"], "particion": "entrenamiento",
            "mensajes": [{"role": "user", "content": pregunta}, {"role": "assistant", "content": respuesta}],
        }
        if not humana:
            registro.update({k: r[k] for k in ("profesor", "pesos_sha256", "sesion_sha256")})
        salida.append(registro)
        recuento[r["idioma"]] += 1
    return salida, {"particion": "entrenamiento", "filas": len(salida), "por_idioma": dict(sorted(recuento.items())),
                    "familias": len({r["familia"].casefold() for r in salida}), "fuentes": list(usadas.values())}


def _escribir_privado(ruta, datos):
    import os

    fd = os.open(ruta, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(datos)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidatos", type=Path)
    parser.add_argument("aprobaciones", type=Path)
    parser.add_argument("reservado", type=Path)
    parser.add_argument("salida", type=Path, help="Directorio privado nuevo")
    parser.add_argument("--sha256-aprobaciones", required=True)
    parser.add_argument("--sha256-reservado", required=True)
    args = parser.parse_args(argv)
    try:
        datos = _leer(args.candidatos)
        revision = _sellar(args.aprobaciones, args.sha256_aprobaciones, "aprobaciones")
        reservado = _sellar(args.reservado, args.sha256_reservado, "reservado")
        filas, informe = admitir(_jsonl(datos), _jsonl(reservado), _cargar_json(revision.decode("utf-8")))
        cuerpo = b"".join(_canon(fila) + b"\n" for fila in filas)
        informe.update({"candidatos_sha256": hashlib.sha256(datos).hexdigest(),
                        "aprobaciones_sha256": args.sha256_aprobaciones,
                        "reservado_sha256": args.sha256_reservado, "salida_sha256": hashlib.sha256(cuerpo).hexdigest()})
        args.salida.mkdir(mode=0o700, exist_ok=False)
        _escribir_privado(args.salida / "entrenamiento.jsonl", cuerpo)
        # Sin este informe al final, la salida no está completa y no debe usarse.
        _escribir_privado(args.salida / "informe.json", _canon(informe) + b"\n")
    except (NoAdmitido, OSError, UnicodeError, json.JSONDecodeError) as error:
        parser.exit(1, f"No admitido: {error}\n")
    print(f"{informe['filas']} filas de orientación preparadas para revisión local")


if __name__ == "__main__":
    main()
