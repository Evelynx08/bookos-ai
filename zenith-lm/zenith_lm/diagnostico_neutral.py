"""Prepara casos privados ES/EN de prosa y continuación a partir de un manifiesto local aprobado."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata


LIMITE_DOCS = 32
LIMITE_BYTES_DOC = 16 * 1024
LIMITE_BYTES_MANIFIESTO = 128 * 1024
LIMITE_LINEA_EXCLUSION = 8192
IDIOMAS = ("es", "en")
ORIGENES = ("humano_original", "humano_licenciado")
USO = "solo_evaluacion_general"


def _objeto(pares):
    resultado = {}
    for clave, valor in pares:
        if clave in resultado:
            raise ValueError(f"Clave JSON duplicada: {clave}")
        resultado[clave] = valor
    return resultado


def _sha(datos):
    return hashlib.sha256(datos).hexdigest()


def _validar_sha(valor):
    if not isinstance(valor, str) or not re.fullmatch(r"[a-f0-9]{64}", valor):
        raise ValueError("Se necesita una huella SHA-256 hexadecimal de 64 caracteres")
    return valor


def _normalizado(s):
    return " ".join(unicodedata.normalize("NFC", s).casefold().split())


def _campo(objeto, nombre):
    valor = objeto.get(nombre)
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"Falta {nombre}")
    return valor


def _leer(ruta, maximo):
    if not ruta.is_file():
        raise ValueError(f"No es un archivo local: {ruta.name}")
    with ruta.open("rb") as f:
        datos = f.read(maximo + 1)
    if len(datos) > maximo:
        raise ValueError(f"{ruta.name} supera el límite de {maximo} bytes del diagnóstico")
    return datos


def _cargar_doc(base, fila):
    if not isinstance(fila, dict):
        raise ValueError("Cada documento debe ser un objeto")
    id_ = _campo(fila, "id")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", id_):
        raise ValueError("id debe tener 1..64 caracteres ASCII: letras, números, punto, guion o _")
    idioma, origen = fila.get("idioma"), fila.get("origen")
    if idioma not in IDIOMAS or origen not in ORIGENES:
        raise ValueError(f"{id_}: exige idioma ES/EN y origen humano declarado")
    familia, genero = (_normalizado(_campo(fila, k)) for k in ("familia", "genero"))
    _campo(fila, "permiso")
    ruta = Path(_campo(fila, "ruta"))
    if ruta.is_absolute() or ".." in ruta.parts:
        raise ValueError(f"{id_}: la ruta debe estar dentro de la carpeta del manifiesto")
    ruta = (base / ruta).resolve()
    if not ruta.is_relative_to(base):
        raise ValueError(f"{id_}: un enlace apunta fuera de la carpeta del manifiesto")
    datos = _leer(ruta, LIMITE_BYTES_DOC)
    sha = _validar_sha(fila.get("sha256"))
    if _sha(datos) != sha:
        raise ValueError(f"{id_}: el documento no reproduce su SHA-256")
    texto = datos.decode("utf-8")
    if not texto.strip() or "\0" in texto:
        raise ValueError(f"{id_}: se necesita prosa válida y no vacía, en UTF-8")
    corte = fila.get("corte_bytes")
    prefijo = referencia = None
    if corte is not None:
        if type(corte) is not int or not 1 <= corte < len(datos):
            raise ValueError(f"{id_}: corte_bytes debe partir el documento en dos")
        try:
            prefijo, referencia = datos[:corte].decode("utf-8"), datos[corte:].decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"{id_}: corte_bytes divide un carácter UTF-8") from error
        if not prefijo.strip() or not referencia.strip():
            raise ValueError(f"{id_}: prefijo y referencia deben contener texto")
    return {"id": id_, "idioma": idioma, "familia": familia, "genero": genero,
            "sha": sha, "sha_normalizado": _sha(_normalizado(texto).encode("utf-8")),
            "bytes": len(datos), "texto": texto, "prefijo": prefijo, "referencia": referencia}


def _verificar_exclusiones(ruta, sha, docs):
    """Compara con el inventario conocido sin retenerlo ni imprimir nombres de entrenamiento."""
    sha = _validar_sha(sha)
    if not ruta.is_file():
        raise ValueError("El inventario de exclusiones no es un archivo local")
    familias = {d["familia"] for d in docs}
    huellas = {d["sha"] for d in docs}
    huellas_norm = {d["sha_normalizado"] for d in docs}
    contador = Counter()
    h = hashlib.sha256()
    coincide = False
    with ruta.open("rb") as f:
        while linea := f.readline(LIMITE_LINEA_EXCLUSION + 1):
            if len(linea) > LIMITE_LINEA_EXCLUSION:
                raise ValueError("Una línea de exclusiones supera el límite")
            h.update(linea)
            if not linea.strip():
                continue
            fila = json.loads(linea.decode("utf-8"), object_pairs_hook=_objeto)
            if not isinstance(fila, dict) or fila.get("fase") not in ("base", "sft"):
                raise ValueError("El inventario debe declarar fase base o sft por registro")
            familia = _normalizado(_campo(fila, "familia"))
            registrada = _validar_sha(fila.get("sha256"))
            canonica = fila.get("sha256_normalizado")
            if canonica is not None:
                canonica = _validar_sha(canonica)
            coincide |= familia in familias or registrada in huellas or canonica in huellas_norm
            contador[fila["fase"]] += 1
    if h.hexdigest() != sha:
        raise ValueError("El inventario de exclusiones no reproduce su SHA-256")
    if not contador:
        raise ValueError("El inventario de exclusiones está vacío")
    if coincide:
        raise ValueError("El diagnóstico coincide con entrenamiento declarado por familia o huella")
    return {"estado": "cotejo_exacto_sin_coincidencias", "sha256": sha,
            "entradas_por_fase": dict(sorted(contador.items()))}


def _jsonl(filas):
    return "".join(json.dumps(f, ensure_ascii=False, sort_keys=True) + "\n" for f in filas).encode("utf-8")


def preparar(manifiesto: Path, sha: str, exclusiones: Path | None = None, sha_exclusiones: str | None = None):
    sha = _validar_sha(sha)
    datos = _leer(manifiesto, LIMITE_BYTES_MANIFIESTO)
    if _sha(datos) != sha:
        raise ValueError("El manifiesto no reproduce la huella aprobada")
    m = json.loads(datos.decode("utf-8"), object_pairs_hook=_objeto)
    if (not isinstance(m, dict) or type(m.get("version")) is not int or m["version"] != 1
            or m.get("uso") != USO or m.get("fuera_de_entrenamiento") is not True):
        raise ValueError("El manifiesto debe autorizar sólo evaluación general fuera de entrenamiento")
    _campo(m, "aprobacion_local")
    if not isinstance(m.get("documentos"), list) or not 1 <= len(m["documentos"]) <= LIMITE_DOCS:
        raise ValueError(f"El diagnóstico admite entre 1 y {LIMITE_DOCS} documentos")
    docs = sorted((_cargar_doc(manifiesto.resolve().parent, fila) for fila in m["documentos"]),
                  key=lambda d: (d["idioma"], d["id"]))
    for clave in ("id", "familia", "sha", "sha_normalizado"):
        if len({d[clave] for d in docs}) != len(docs):
            raise ValueError(f"Documento duplicado por {clave}; usa familias independientes")
    por_idioma = {}
    for idioma in IDIOMAS:
        lote = [d for d in docs if d["idioma"] == idioma]
        generos = {d["genero"] for d in lote}
        continuaciones = sum(d["prefijo"] is not None for d in lote)
        if len(lote) < 2 or len(generos) < 2 or continuaciones < 1:
            raise ValueError(f"{idioma}: se necesitan ≥2 familias, ≥2 géneros y ≥1 continuación")
        por_idioma[idioma] = {"documentos": len(lote), "generos": len(generos),
                              "bytes_prosa": sum(d["bytes"] for d in lote),
                              "continuaciones_manuales": continuaciones}
    if (exclusiones is None) != (sha_exclusiones is None):
        raise ValueError("Proporciona juntos inventario de exclusiones y su SHA-256")
    cotejo = _verificar_exclusiones(exclusiones, sha_exclusiones, docs) if exclusiones is not None else {
        "estado": "solo_reserva_declarada_sin_inventario"}
    casos, referencias = [], []
    for doc in docs:
        caso = {"id": f"neutral:{doc['id']}", "idioma": doc["idioma"]}
        casos.append({**caso, "id": caso["id"] + ":prosa", "tipo": "prosa", "texto": doc["texto"]})
        if doc["prefijo"] is not None:
            id_continuacion = caso["id"] + ":continuacion"
            casos.append({**caso, "id": id_continuacion, "tipo": "manual",
                          "formato": "completar", "texto": doc["prefijo"]})
            referencias.append({"id": id_continuacion, "referencia_real_no_unica": doc["referencia"]})
    archivos = {"casos-neutrales.jsonl": _jsonl(casos), "referencias-continuacion.jsonl": _jsonl(referencias)}
    informe = {"version": 1, "uso": USO, "nivel": "diagnostico_no_publicacion",
               "manifiesto_sha256": sha, "documentos_origen_humano_declarado": len(docs),
               "por_idioma": por_idioma, "exclusion": cotejo,
               "sha256_archivos": {n: _sha(d) for n, d in archivos.items()}}
    return archivos, informe


def _publicar(salida, archivos, informe):
    # Primero se completa y verifica todo en memoria; el informe es el marcador final.
    salida.mkdir(mode=0o700, parents=True, exist_ok=False)
    for nombre, datos in archivos.items():
        with (salida / nombre).open("xb") as f:
            f.write(datos)
    with (salida / "informe-neutral.json").open("x", encoding="utf-8") as f:
        f.write(json.dumps(informe, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifiesto", type=Path, required=True)
    p.add_argument("--sha256-manifiesto", required=True, help="Huella local aprobada antes de preparar")
    p.add_argument("--exclusiones", type=Path, help="Inventario JSONL local conocido de entrenamiento")
    p.add_argument("--sha256-exclusiones", help="Huella del inventario de exclusiones")
    p.add_argument("--salida", type=Path, help="Una carpeta privada nueva para el diagnóstico")
    p.add_argument("--check", action="store_true", help="Verifica y resume, sin escribir archivos")
    args = p.parse_args(argv)
    if not args.check and args.salida is None:
        p.error("Para escribir resultados indica --salida; si sólo quieres verificar usa --check")
    try:
        archivos, informe = preparar(args.manifiesto, args.sha256_manifiesto, args.exclusiones,
                                     args.sha256_exclusiones)
        if not args.check:
            _publicar(args.salida, archivos, informe)
    except (OSError, ValueError, RecursionError) as error:
        print(f"No se preparó el diagnóstico neutral: {error}", file=sys.stderr)
        return 2
    print(json.dumps(informe, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
