"""Corpus piloto inglés + castellano: lee los tramos descargados, entrena el tokenizador y pasa por el Canal.

    python -m zenith_data.piloto CRUDO SALIDA --solo tokenizador
    python -m zenith_data.piloto CRUDO SALIDA_EN_0 --tokenizador T --solo en --parte 0 4
    python -m zenith_data.piloto CRUDO SALIDA_ES_0 --tokenizador T --solo es --tramos 0

El Canal es secuencial y casi todo su tiempo es identificación de idioma en Python: se paraleliza lanzando
un proceso por tramo, cada uno con su salida y el mismo tokenizador. La deduplicación es por proceso.

Los tramos son rangos HTTP de ficheros fijados por commit (`descargar.sh` del directorio crudo): la
última línea de cada tramo y la primera de los que no empiezan en el byte 0 están cortadas y se descartan.
"""

import argparse
import json
import re
import zlib
from itertools import islice
from pathlib import Path

from zenith_lm import tokenizador

from .canal import Canal
from .filtros import normalizar

FUENTE_EN = "common-pile-doab-cc-by-4"
FUENTE_ES = "alia-dogv-es"
# Solo CC BY 4.0: la política admite esa y rechaza CC BY 3.0 y BY-SA, que sí vienen en el mismo conjunto.
LICENCIA_EN = "creativecommons.org/licenses/by/4.0"
# Un documento largo domina el vocabulario de un BPE: se entrena con trozos de hasta esta longitud.
CARACTERES_POR_DOCUMENTO_TOKENIZADOR = 20_000


def _lineas_gz_parcial(ruta: Path):
    descompresor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    resto = b""
    with ruta.open("rb") as f:
        while bloque := f.read(1 << 20):
            *lineas, resto = (resto + descompresor.decompress(bloque)).split(b"\n")
            yield from lineas


def _lineas_parcial(ruta: Path, descartar_primera: bool):
    with ruta.open("rb") as f:
        lineas = f.read().split(b"\n")[:-1]
    return lineas[1:] if descartar_primera else lineas


BLOQUE_CARACTERES = 20_000


def bloques(texto: str):
    """Trozos de ~BLOQUE_CARACTERES cortados en saltos de párrafo.

    El detector de idioma da un veredicto por documento y marca «multilingüe» con 3 palabras de otro
    idioma: sobre libros enteros (segmentos de 200.000 caracteres) descartó el 66 % de los tokens en
    inglés de DOAB por citas y bibliografía. Por bloques, una cita solo cuesta su bloque.
    """
    actual, largo = [], 0
    for parrafo in texto.split("\n\n"):
        actual.append(parrafo)
        largo += len(parrafo) + 2
        if largo >= BLOQUE_CARACTERES:
            yield "\n\n".join(actual)
            actual, largo = [], 0
    if actual:
        yield "\n\n".join(actual)


def documentos_en(ruta: Path, atribucion: list, parte: int = 0, partes: int = 1):
    """`atribucion` recibe título, URL y licencia de cada libro admitido (obligación de CC BY 4.0).

    `parte` de `partes` reparte los libros por número de línea entre procesos: el canal es secuencial.
    """
    for numero, linea in enumerate(_lineas_gz_parcial(ruta)):
        if numero % partes != parte:
            continue
        doc = json.loads(linea)
        meta = doc.get("metadata") or {}
        if LICENCIA_EN not in str(meta.get("license")):
            continue
        atribucion.append({"id": doc["id"], "titulo": meta.get("title"), "url": meta.get("url"),
                           "licencia": meta.get("license")})
        for n, bloque in enumerate(bloques(doc["text"])):
            # La familia reparte todos los bloques de un libro en la misma partición: sin ella, un libro
            # tendría bloques en entrenamiento y en validación y la validación saldría optimista.
            yield {"id": f"{doc['id']}#{n}", "texto": bloque, "familia": f"doab:{doc['id']}"}


def documentos_es(rutas: dict[int, Path]):
    for numero, ruta in rutas.items():
        for orden, linea in enumerate(_lineas_parcial(ruta, descartar_primera=numero > 0)):
            doc = json.loads(linea)
            if doc["language"] != "es":
                continue
            ruta_doc = (doc.get("metadata") or {}).get("path", "")
            firma = re.search(r"signatura=([^/]+?)(?:\.jsonl)?$", ruta_doc)
            # La signatura agrupa las variantes de un mismo texto para que no crucen la partición.
            yield {"id": f"t{numero}:{orden}", "texto": doc["text"], "signatura": firma.group(1) if firma else ruta_doc}


def textos_tokenizador(documentos, bytes_maximos: int):
    total = 0
    for doc in documentos:
        texto = normalizar(doc["texto"])[:CARACTERES_POR_DOCUMENTO_TOKENIZADOR]
        yield texto
        total += len(texto.encode())
        if total >= bytes_maximos:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crudo", type=Path)
    parser.add_argument("salida", type=Path)
    parser.add_argument("--solo", choices=("tokenizador", "en", "es"), required=True)
    parser.add_argument("--parte", type=int, nargs=2, metavar=("I", "N"), default=(0, 1),
                        help="Parte I de N de los libros en inglés")
    parser.add_argument("--en-fichero", default="en-doab-0000.parcial.json.gz")
    parser.add_argument("--tramos", type=int, nargs="+", help="Tramos de castellano de este proceso")
    parser.add_argument("--tokenizador", type=Path, help="Por defecto, SALIDA/tokenizer.json")
    parser.add_argument("--fuentes", type=Path, default=Path(__file__).resolve().parents[1] / "datos/fuentes.json")
    parser.add_argument("--limite", type=int, help="Documentos por fuente (para medir tiempos)")
    parser.add_argument("--bytes-tokenizador", type=int, default=100 * 2**20, help="Texto por idioma para el BPE")
    args = parser.parse_args()
    fuentes = {f["id"]: f for f in json.loads(args.fuentes.read_text(encoding="utf-8"))}
    ruta_en = args.crudo / args.en_fichero
    todos_es = {int(re.search(r"tramo(\d+)", r.name).group(1)): r for r in sorted(args.crudo.glob("es-dogv-tramo*.parcial.jsonl"))}
    args.salida.mkdir(parents=True, exist_ok=True)
    ruta_tok = args.tokenizador or args.salida / "tokenizer.json"

    def acotar(documentos):
        return documentos if args.limite is None else islice(documentos, args.limite)

    if args.solo == "tokenizador":
        muestra = list(textos_tokenizador(acotar(documentos_en(ruta_en, [])), args.bytes_tokenizador))
        muestra += list(textos_tokenizador(acotar(documentos_es(todos_es)), args.bytes_tokenizador))
        tokenizador.entrenar(muestra, ruta_tok)
        print(f"Tokenizador entrenado con {len(muestra)} trozos")
        return

    canal = Canal(args.salida, ruta_tok, detector=None, idiomas=("en", "es"))
    atribucion: list = []
    if args.solo == "en":
        canal.procesar(fuentes[FUENTE_EN], acotar(documentos_en(ruta_en, atribucion, *args.parte)), "preentrenamiento", "en")
        (args.salida / "atribucion-en.jsonl").write_text(
            "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in atribucion), encoding="utf-8")
    else:
        rutas = {n: todos_es[n] for n in args.tramos}
        canal.procesar(fuentes[FUENTE_ES], acotar(documentos_es(rutas)), "preentrenamiento", "es")
    informe = canal.informe()
    (args.salida / "informe.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(informe["tokens"]), json.dumps(informe["por_corpus_e_idioma"], ensure_ascii=False))
    canal.cerrar()


if __name__ == "__main__":
    main()
