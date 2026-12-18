"""Auditoría de fugas exactas en salidas paralelas del piloto.

    python -m zenith_data.auditar_particiones SALIDAS_DIR

Lee los estados SQLite originales sin escribir en ellos. No requiere el corpus
crudo ni extrae texto. El informe no sustituye la deduplicación aproximada,
la comprobación semántica ni la verificación de los fragmentos de tokens.
"""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable


_PARTICIONES = {"entrenamiento": 1, "validacion": 2}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CONSULTA = """
    SELECT d.particion, d.familia, MIN(e.huella), COUNT(e.huella)
    FROM docs d
    LEFT JOIN exactos e ON e.doc = d.fuente || ':' || d.doc
    WHERE d.corpus = 'preentrenamiento' AND d.estado = 'aceptado'
    GROUP BY d.rowid
"""


def auditar_estados(origenes: Iterable[Path]) -> dict:
    """Comprueba familias y huellas exactas de los documentos aceptados.

    `origenes` recibe las carpetas de los procesos, no los índices fusionados.
    Las huellas de `exactos` son del texto normalizado previo al empaquetado.
    Una cobertura incompleta no es un resultado limpio. Solo devuelve recuentos,
    sin publicar identificadores, huellas ni contenido de documentos.
    """
    origenes = [Path(p).resolve() for p in origenes]
    if len(origenes) != len(set(origenes)):
        raise ValueError("No se puede auditar dos veces el mismo origen")
    por_particion = dict.fromkeys(_PARTICIONES, 0)
    huellas: dict[str, int] = {}
    familias: dict[str, int] = {}
    presentes = faltantes = sin_huella = sin_familia = particion_invalida = 0

    for origen in origenes:
        ruta = origen / "estado.db"
        if not ruta.is_file():
            faltantes += 1
            continue
        presentes += 1
        # mode=ro también evita que SQLite cree una base si no existe.
        try:
            with closing(sqlite3.connect(f"{ruta.as_uri()}?mode=ro", uri=True)) as db:
                db.execute("PRAGMA query_only=ON")
                for particion, familia, huella, numero_huellas in db.execute(_CONSULTA):
                    bit = _PARTICIONES.get(particion)
                    if bit is None:
                        particion_invalida += 1
                        continue
                    por_particion[particion] += 1
                    if numero_huellas != 1 or not isinstance(huella, str) or not _SHA256.fullmatch(huella):
                        sin_huella += 1
                    else:
                        huellas[huella] = huellas.get(huella, 0) | bit
                    if not isinstance(familia, str) or not familia.strip():
                        sin_familia += 1
                    else:
                        familias[familia] = familias.get(familia, 0) | bit
        except sqlite3.Error as exc:
            raise ValueError(f"No se pudo leer un estado del piloto: {exc}") from exc

    cobertura_completa = (
        presentes > 0 and not faltantes and all(por_particion.values())
        and not (sin_huella or sin_familia or particion_invalida)
    )
    cruces_exactos = sum(bits == 3 for bits in huellas.values())
    cruces_familia = sum(bits == 3 for bits in familias.values())
    return {
        "estados_revisados": presentes,
        "estados_faltantes": faltantes,
        "documentos_por_particion": por_particion,
        "documentos_sin_huella_univoca": sin_huella,
        "documentos_sin_familia": sin_familia,
        "documentos_con_particion_invalida": particion_invalida,
        "huellas_exactas_en_ambas_particiones": cruces_exactos,
        "familias_en_ambas_particiones": cruces_familia,
        "cobertura_completa": cobertura_completa,
        "apto_control_exacto": bool(cobertura_completa and not (cruces_exactos or cruces_familia)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salidas", type=Path)
    args = parser.parse_args()
    try:
        origenes = sorted(d for d in args.salidas.iterdir() if (d / "corpus").is_dir())
        resultado = auditar_estados(origenes)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    return 0 if resultado["apto_control_exacto"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
