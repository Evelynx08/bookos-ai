"""Une las salidas por proceso del piloto en un único `datos/`, `validacion/` y `tokenizer.json`.

    python -m zenith_data.fusion SALIDAS_DIR DESTINO

Cada proceso del piloto numera sus fragmentos desde 0, así que los nombres chocan. Se copian con el
nombre de su salida de origen como prefijo y se reescribe el índice con las huellas ya calculadas, que se
reverifican al copiar: un fragmento que no reproduce su huella aborta la fusión.
"""

import argparse
import json
import shutil
from pathlib import Path

from zenith_lm.lotes import escribir_indice, huella_archivo

PARTICIONES = {"entrenamiento": "datos", "validacion": "validacion"}


def fusionar(salidas: Path, destino: Path) -> dict:
    origenes = sorted(d for d in salidas.iterdir() if (d / "corpus").is_dir())
    tokenizador = salidas / "tok" / "tokenizer.json"
    vocabularios = set()
    resumen = {}
    for particion, carpeta in PARTICIONES.items():
        entradas = []
        for origen in origenes:
            directorio = origen / "corpus" / "preentrenamiento" / particion
            if not (directorio / "indice.json").is_file():
                continue
            indice = json.loads((directorio / "indice.json").read_text(encoding="utf-8"))
            vocabularios.add(indice["vocabulario"])
            for entrada in indice["fragmentos"]:
                if entrada.get("mascara"):
                    raise ValueError("El corpus piloto no lleva máscaras")
                nuevo = f"{origen.name}-{entrada['archivo']}"
                destino_archivo = destino / carpeta / nuevo
                destino_archivo.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(directorio / entrada["archivo"], destino_archivo)
                if huella_archivo(destino_archivo) != entrada["sha256"]:
                    raise ValueError(f"La copia de {nuevo} no reproduce su huella SHA-256")
                entradas.append({**entrada, "archivo": nuevo})
        if len(vocabularios) != 1:
            raise ValueError("Las salidas usan vocabularios distintos")
        # El índice se escribe el último: su presencia significa fusión completa de esa carpeta.
        escribir_indice(destino / carpeta, sorted(entradas, key=lambda e: e["archivo"]), vocabularios.copy().pop())
        por_idioma: dict[str, int] = {}
        for e in entradas:
            por_idioma[e["idioma"]] = por_idioma.get(e["idioma"], 0) + e["tokens"]
        resumen[particion] = por_idioma
    for sufijo in ("", ".sha256"):
        shutil.copyfile(Path(str(tokenizador) + sufijo), destino / f"tokenizer.json{sufijo}")
    meta = destino / "procedencia"
    meta.mkdir(exist_ok=True)
    for origen in origenes:
        for nombre in ("informe.json", "atribucion-en.jsonl"):
            if (origen / nombre).is_file():
                shutil.copyfile(origen / nombre, meta / f"{origen.name}-{nombre}")
    return resumen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salidas", type=Path)
    parser.add_argument("destino", type=Path)
    args = parser.parse_args()
    print(json.dumps(fusionar(args.salidas, args.destino), indent=2))


if __name__ == "__main__":
    main()
