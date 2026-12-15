"""Política de admisión por fuente para los corpus de Zenith."""

import argparse
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

PERMITIDAS = frozenset({
    "Apache-2.0", "MIT", "ODC-By-1.0", "CC0-1.0", "CC-BY-4.0", "LicenseRef-BookOS",
})


def evaluar(fuente: dict) -> tuple[str, str]:
    coleccion = fuente.get("licencia_coleccion")
    contenido = fuente.get("licencia_contenido")
    enlace = fuente.get("evidencia")
    revision = fuente.get("revision")
    propia = (fuente.get("tipo") == "propia"
              and coleccion == contenido == "LicenseRef-BookOS" and enlace == "LICENSE"
              and isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision))
    if "LicenseRef-BookOS" in (coleccion, contenido) and not propia:
        return "rechazada", "La licencia propia requiere la revisión de BookOS y su LICENSE"
    if not isinstance(enlace, str):
        return "rechazada", "Falta evidencia fechada y comprobable"
    try:
        fecha = date.fromisoformat(fuente.get("fecha_evidencia", ""))
        url = urlsplit(enlace)
    except (TypeError, ValueError):
        return "rechazada", "Falta evidencia fechada y comprobable"
    if fecha > date.today() or not (propia or (url.scheme == "https" and url.hostname)):
        return "rechazada", "Falta evidencia fechada y comprobable"
    if not isinstance(coleccion, str) or coleccion not in PERMITIDAS:
        return "rechazada", "Licencia de colección fuera de la política"
    if contenido is not None and (not isinstance(contenido, str) or contenido not in PERMITIDAS):
        return "rechazada", "Licencia del contenido fuera de la política"
    if fuente.get("tipo") == "web_rastreada":
        return "requiere_decision", "La ficha de colección no acredita los derechos de cada página"
    if fuente.get("verificacion_pendiente", False) is not False:
        return "rechazada", "Falta verificar el alcance o los derechos del lote"
    if contenido is None or contenido == "ODC-By-1.0":
        return "rechazada", "Licencia del contenido fuera de la política o sin acreditar"
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}|sha256:[0-9a-f]{64}", revision):
        return "rechazada", "Falta fijar el lote con un commit o su huella SHA-256"
    if "CC-BY-4.0" in (coleccion, contenido):
        atribucion = fuente.get("atribucion")
        if not isinstance(atribucion, str) or not atribucion.strip():
            return "rechazada", "Falta el crédito de atribución para CC BY 4.0"
    return "apta", "Licencias y evidencia declaradas conforme a la política"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifiesto", type=Path)
    parser.add_argument("--exigir-aptas", action="store_true", help="Falla si algún lote carece de admisión")
    args = parser.parse_args()
    fuentes = json.loads(args.manifiesto.read_text(encoding="utf-8"))
    resultados = []
    for fuente in fuentes:
        estado, motivo = evaluar(fuente)
        resultados.append({"id": fuente["id"], "estado": estado, "motivo": motivo})
    print(json.dumps(resultados, ensure_ascii=False, indent=2))
    if args.exigir_aptas and (not resultados or any(r["estado"] != "apta" for r in resultados)):
        parser.exit(1)


if __name__ == "__main__":
    main()
