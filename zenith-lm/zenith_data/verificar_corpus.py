"""Verifica una fusión ES/EN sin entrenar y cuenta las ventanas que realmente caben.

    python -m zenith_data.verificar_corpus RUTA_FUSION --contexto 2048

No demuestra licencias, deduplicación global ni ausencia de contaminación. Para documentos
y familias usa auditar_particiones sobre los estados de los procesos antes de fusionar.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from zenith_lm.lotes import VERSION_INDICE, huella_archivo
from zenith_lm.tokenizador import cargar


def verificar(raiz: Path, contexto: int = 2048) -> dict:
    if contexto < 1:
        raise ValueError("El contexto debe ser positivo")
    ruta_tok = raiz / "tokenizer.json"
    tok = cargar(ruta_tok)
    sha = huella_archivo(ruta_tok)
    vocab = tok.get_vocab_size()
    resultado = {}
    usados = set()
    for particion in ("datos", "validacion"):
        carpeta = raiz / particion
        indice = json.loads((carpeta / "indice.json").read_text(encoding="utf-8"))
        if indice.get("version") != VERSION_INDICE or indice.get("vocabulario") != vocab:
            raise ValueError(f"{particion}: índice o vocabulario incompatible")
        if indice.get("tokenizador_sha256") != sha:
            raise ValueError(f"{particion}: falta la identidad exacta del tokenizador")
        grupos = defaultdict(lambda: {"fragmentos": 0, "tokens_guardados": 0, "ventanas": 0})
        idi_con_ventanas = set()
        for entrada in indice["fragmentos"]:
            nombre, idioma, n = entrada["archivo"], entrada["idioma"], entrada["tokens"]
            if Path(nombre).name != nombre or not nombre.endswith(".tok"):
                raise ValueError(f"{particion}: nombre de fragmento inválido")
            if idioma not in ("es", "en") or type(n) is not int or n <= 0 or entrada.get("mascara"):
                raise ValueError(f"{particion}/{nombre}: idioma o formato no apto para el preentrenamiento ES/EN")
            if (particion, nombre) in usados:
                raise ValueError(f"{particion}/{nombre}: fragmento repetido en el índice")
            usados.add((particion, nombre))
            ruta = carpeta / nombre
            if ruta.stat().st_size != 2 * n or huella_archivo(ruta) != entrada["sha256"]:
                raise ValueError(f"{particion}/{nombre}: tamaño o huella incorrectos")
            if int(np.memmap(ruta, dtype="<u2", mode="r").max()) >= vocab:
                raise ValueError(f"{particion}/{nombre}: ID fuera del vocabulario")
            fuente = entrada.get("fuente") or "sin_fuente"
            grupo = grupos[(idioma, fuente)]
            grupo["fragmentos"] += 1
            grupo["tokens_guardados"] += n
            ventanas = (n - 1) // contexto
            grupo["ventanas"] += ventanas
            if ventanas:
                idi_con_ventanas.add(idioma)
        if idi_con_ventanas != {"es", "en"}:
            raise ValueError(f"{particion}: faltan ventanas completas de castellano o de inglés")
        resultado[particion] = [
            {"idioma": idioma, "fuente": fuente, **g, "objetivos_por_pasada": g["ventanas"] * contexto}
            for (idioma, fuente), g in sorted(grupos.items())
        ]
    return {"contexto": contexto, "tokenizador_sha256": sha, "vocabulario": vocab,
            "particiones": resultado}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raiz", type=Path)
    parser.add_argument("--contexto", type=int, default=2048)
    args = parser.parse_args()
    try:
        resultado = verificar(args.raiz, args.contexto)
    except (OSError, ValueError, KeyError) as err:
        parser.exit(2, f"Corpus no verificado: {err}\n")
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
