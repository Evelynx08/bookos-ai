"""Publica una única salida nueva del piloto, tras verificar sus fragmentos y su tokenizador.

    python -m zenith_data.fusion SALIDAS_DIR DESTINO_NUEVO

Usa una copia con SHA en una sola pasada y publica el directorio completo al final. No
modifica una fusión anterior. Los índices históricos sin huella solo se admiten con
--permitir-legado, para inspección, y no se marcan como verificados.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from zenith_lm.lotes import VERSION_INDICE, escribir_indice, huella_archivo
from zenith_lm.tokenizador import cargar

PARTICIONES = {"entrenamiento": "datos", "validacion": "validacion"}


def _copiar_verificando(ruta: Path, destino: Path, entrada: dict) -> None:
    esperado = entrada["tokens"]
    if type(esperado) is not int or esperado <= 0 or ruta.stat().st_size != 2 * esperado:
        raise ValueError(f"Tamaño inesperado: {ruta.name}")
    h = hashlib.sha256()
    leidos = 0
    with ruta.open("rb") as origen, destino.open("xb") as salida:
        while bloque := origen.read(1 << 20):
            leidos += len(bloque)
            h.update(bloque)
            salida.write(bloque)
    if leidos != 2 * esperado or h.hexdigest() != entrada["sha256"]:
        raise ValueError(f"Tamaño o SHA-256 incorrectos al copiar {ruta.name}")


def fusionar(salidas: Path, destino: Path, *, permitir_legado: bool = False) -> dict:
    if destino.exists() or destino.is_symlink():
        raise FileExistsError(f"El destino ya existe; usa un directorio nuevo: {destino}")
    origenes = sorted(d for d in salidas.iterdir() if (d / "corpus").is_dir())
    tok = salidas / "tok" / "tokenizer.json"
    vocab = cargar(tok).get_vocab_size()
    sha = huella_archivo(tok)
    resumen = {}
    sin_huella = set()
    destino.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".zenith-fusion-", dir=destino.parent) as tmp:
        temporal = Path(tmp) / "corpus"
        for particion, carpeta in PARTICIONES.items():
            entradas = []
            salida = temporal / carpeta
            salida.mkdir(parents=True)
            for origen in origenes:
                directorio = origen / "corpus" / "preentrenamiento" / particion
                if not (directorio / "indice.json").is_file():
                    continue
                indice = json.loads((directorio / "indice.json").read_text(encoding="utf-8"))
                if indice.get("version") != VERSION_INDICE or indice["vocabulario"] != vocab:
                    raise ValueError(f"Índice o vocabulario incompatibles: {origen.name}/{particion}")
                anterior = indice.get("tokenizador_sha256")
                if anterior is None:
                    if not permitir_legado:
                        raise ValueError(f"Índice sin identidad de tokenizador: {origen.name}/{particion}")
                    sin_huella.add(f"{origen.name}/{particion}")
                elif anterior != sha:
                    raise ValueError(f"Tokenizador distinto aunque coincida el vocabulario: {origen.name}/{particion}")
                for entrada in indice["fragmentos"]:
                    if entrada.get("mascara"):
                        raise ValueError("El corpus piloto no lleva máscaras")
                    nombre = entrada["archivo"]
                    if Path(nombre).name != nombre or not nombre.endswith(".tok"):
                        raise ValueError(f"Nombre de fragmento no válido: {nombre}")
                    nuevo = f"{origen.name}-{nombre}"
                    _copiar_verificando(directorio / nombre, salida / nuevo, entrada)
                    entradas.append({**entrada, "archivo": nuevo})
            por_idioma: dict[str, int] = {}
            for e in entradas:
                if e["idioma"] not in ("es", "en"):
                    raise ValueError(f"Idioma fuera del piloto ES/EN: {e['idioma']}")
                por_idioma[e["idioma"]] = por_idioma.get(e["idioma"], 0) + e["tokens"]
            if set(por_idioma) != {"es", "en"}:
                raise ValueError(f"{particion} debe contener castellano e inglés")
            resumen[particion] = por_idioma
            # Los índices finales se firman solo después de comprobar ambos splits.
            escribir_indice(salida, sorted(entradas, key=lambda e: e["archivo"]), vocab)
        if not sin_huella:
            for carpeta in PARTICIONES.values():
                salida = temporal / carpeta
                indice = json.loads((salida / "indice.json").read_text(encoding="utf-8"))
                escribir_indice(salida, indice["fragmentos"], vocab, sha)
        for sufijo in ("", ".sha256"):
            shutil.copyfile(Path(str(tok) + sufijo), temporal / f"tokenizer.json{sufijo}")
        cargar(temporal / "tokenizer.json")
        if huella_archivo(temporal / "tokenizer.json") != sha:
            raise ValueError("El tokenizador cambió durante la fusión")
        meta = temporal / "procedencia"
        meta.mkdir()
        for origen in origenes:
            for nombre in ("informe.json", "atribucion-en.jsonl"):
                if (origen / nombre).is_file():
                    shutil.copyfile(origen / nombre, meta / f"{origen.name}-{nombre}")
        (meta / "fusion.json").write_text(json.dumps({
            "version": 1, "tokenizador_sha256": sha,
            "tokenizador_verificado_en_indices": not sin_huella,
            "indices_legados": sorted(sin_huella), "tokens": resumen,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporal.rename(destino)
    return resumen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salidas", type=Path)
    parser.add_argument("destino", type=Path)
    parser.add_argument("--permitir-legado", action="store_true",
                        help="Solo inspección: índices antiguos sin huella de su tokenizador")
    args = parser.parse_args()
    print(json.dumps(fusionar(args.salidas, args.destino, permitir_legado=args.permitir_legado), indent=2))


if __name__ == "__main__":
    main()
