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


ESTADOS = ("aprobada", "condicionada", "pendiente", "rechazada")
# Solo estos estados permiten leer el contenido de una fuente. `pendiente` es la cuarentena.
LEIBLES = frozenset({"aprobada", "condicionada"})


def evaluar(fuente: dict) -> tuple[str, str]:
    """Clasifica una fuente en uno de `ESTADOS`.

    aprobada: licencias y evidencia conformes y sin obligaciones. condicionada: conformes, pero con
    una obligación que el corpus debe cumplir (atribución CC BY 4.0). pendiente: cuarentena, hay
    duda sobre los derechos (licencia sin declarar, lote sin verificar, web rastreada) y puede
    resolverse con evidencia. rechazada: fuera de la política (licencia declarada e incompatible) o
    sin evidencia, revisión o atribución que la sostengan. Dudar no es rechazar: una fuente dudosa
    no se lee, pero tampoco se descarta sin que alguien la revise.
    """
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
    if coleccion is None:
        return "pendiente", "Licencia de colección sin declarar"
    if not isinstance(coleccion, str) or coleccion not in PERMITIDAS:
        return "rechazada", "Licencia de colección fuera de la política"
    if contenido is not None and (not isinstance(contenido, str) or contenido not in PERMITIDAS):
        return "rechazada", "Licencia del contenido fuera de la política"
    if fuente.get("tipo") == "web_rastreada":
        if contenido is None:
            return "pendiente", "La licencia de colección no se extiende al contenido sin evidencia por página"
        return "pendiente", "La ficha de colección no acredita los derechos de cada página"
    if fuente.get("verificacion_pendiente", False) is not False:
        return "pendiente", "Falta verificar el alcance o los derechos del lote"
    if contenido is None:
        return "pendiente", "Licencia del contenido sin acreditar"
    if contenido == "ODC-By-1.0":
        return "rechazada", "ODC-By licencia la base de datos, no el contenido"
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}|sha256:[0-9a-f]{64}", revision):
        return "rechazada", "Falta fijar el lote con un commit o su huella SHA-256"
    if "CC-BY-4.0" in (coleccion, contenido):
        atribucion = fuente.get("atribucion")
        if not isinstance(atribucion, str) or not atribucion.strip():
            return "rechazada", "Falta el crédito de atribución para CC BY 4.0"
        return "condicionada", "Conforme a la política con la obligación de atribuir CC BY 4.0"
    return "aprobada", "Licencias y evidencia declaradas conforme a la política"


def obligaciones(fuente: dict) -> list[str]:
    """Obligaciones que el corpus y los modelos derivados deben conservar para esta fuente."""
    if "CC-BY-4.0" in (fuente.get("licencia_coleccion"), fuente.get("licencia_contenido")):
        return [f"Atribución CC BY 4.0: {fuente['atribucion']}"]
    return []


def exigir_leible(fuente: dict) -> None:
    """Puerta del pipeline de datos: ninguna fuente en cuarentena o rechazada se lee."""
    estado, motivo = evaluar(fuente)
    if estado not in LEIBLES:
        raise PermissionError(f"Fuente {fuente.get('id')} {estado}: {motivo}")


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
    if args.exigir_aptas and (not resultados or any(r["estado"] not in LEIBLES for r in resultados)):
        parser.exit(1)


if __name__ == "__main__":
    main()
