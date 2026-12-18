"""Corpus piloto inglés + castellano: lee los tramos descargados, entrena el tokenizador y pasa por el Canal.

    python -m zenith_data.piloto CRUDO SALIDA --solo tokenizador
    python -m zenith_data.piloto CRUDO SALIDA_EN_0 --tokenizador T --solo en --parte 0 4
    python -m zenith_data.piloto CRUDO SALIDA_ES_0 --tokenizador T --solo es --tramos 0

El Canal es secuencial y casi todo su tiempo es identificación de idioma en Python: se paraleliza lanzando
un proceso por tramo, cada uno con su salida y el mismo tokenizador. La deduplicación es por proceso.

Los tramos son rangos HTTP de ficheros fijados por commit (`descargar.sh` del directorio crudo): la
última línea incompleta y la primera de los que no empiezan en el byte 0 se descartan. La política v2
separa por libro DOAB y signatura DOGV; requiere directorios nuevos, nunca se mezcla con el piloto v1.
Entrenar un BPE nuevo (solo con familias de entrenamiento) no cambia el tokenizador de pesos existentes.
"""

import argparse
import json
import re
import zlib
from hashlib import sha256
from itertools import islice
from pathlib import Path

from zenith_lm import tokenizador
from zenith_lm.procedencia import exigir_leible, obligaciones

from .canal import Canal, particion_por_hash
from .contaminacion import Detector
from .filtros import analizar_idioma, anonimizar, motivos_de_baja_calidad, normalizar

FUENTE_EN = "common-pile-doab-cc-by-4"
FUENTE_ES = "alia-dogv-es"
# Solo CC BY 4.0: la política admite esa y rechaza CC BY 3.0 y BY-SA, que sí vienen en el mismo conjunto.
LICENCIAS_EN = frozenset(f"{protocolo}://creativecommons.org/licenses/by/4.0"
                         for protocolo in ("http", "https"))
VERSION_PILOTO = 2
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
    """Emite solo líneas delimitadas enteras, sin cargar el tramo en memoria."""
    with ruta.open("rb") as f:
        if descartar_primera:
            next(f, None)
        for linea in f:
            # La última línea sin LF puede ser el corte de una petición Range.
            # Quitar solo LF conserva exactamente los bytes del split previo.
            if linea.endswith(b"\n"):
                yield linea[:-1]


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


def _familia_es(meta: dict, doc: str) -> str:
    ruta = meta.get("path")
    firma = re.search(r"(?:^|/)signatura=([^/]+?)\.jsonl$", ruta) if isinstance(ruta, str) else None
    if not firma or not normalizar(firma.group(1)):
        raise ValueError(f"{FUENTE_ES}: el documento {doc} no declara una signatura válida")
    return normalizar(firma.group(1)).casefold()


def _familia_en(meta: dict, doc: str) -> str:
    libro = meta.get("book_id")
    if not isinstance(libro, str) or not normalizar(libro):
        raise ValueError(f"{FUENTE_EN}: el documento {doc} no declara metadata.book_id válido")
    return "doab:" + normalizar(libro).casefold()


def documentos_en(ruta: Path, atribucion: list, parte: int = 0, partes: int = 1,
                  *, solo_entrenamiento: bool = False):
    """`atribucion` recibe título, URL y licencia de cada libro admitido (obligación de CC BY 4.0).

    `parte` de `partes` reparte los libros por número de línea entre procesos: el canal es secuencial.
    """
    for numero, linea in enumerate(_lineas_gz_parcial(ruta)):
        if numero % partes != parte:
            continue
        doc = json.loads(linea)
        meta = doc.get("metadata") or {}
        licencia = meta.get("license")
        if not isinstance(licencia, str) or licencia.strip().rstrip("/") not in LICENCIAS_EN:
            continue
        # DOAB ya trae capítulos como filas separadas. Un ID de fila no
        # agrupa los capítulos de un mismo libro cuando cambian de tramo.
        familia = _familia_en(meta, doc["id"])
        particion = particion_por_hash(familia)
        if solo_entrenamiento and particion != "entrenamiento":
            continue
        atribucion.append({"id": doc["id"], "libro": familia, "titulo": meta.get("title"),
                           "url": meta.get("url"), "licencia": licencia})
        for n, bloque in enumerate(bloques(doc["text"])):
            yield {"id": f"{doc['id']}#{n}", "texto": bloque, "familia": familia,
                   "particion": particion}


def documentos_es(rutas: dict[int, Path], *, solo_entrenamiento: bool = False):
    for numero, ruta in rutas.items():
        for orden, linea in enumerate(_lineas_parcial(ruta, descartar_primera=numero > 0)):
            doc = json.loads(linea)
            if doc["language"] != "es":
                continue
            identificador = f"t{numero}:{orden}"
            signatura = _familia_es(doc.get("metadata") or {}, identificador)
            particion = particion_por_hash(signatura)
            if solo_entrenamiento and particion != "entrenamiento":
                continue
            yield {"id": identificador, "texto": doc["text"], "signatura": signatura,
                   "particion": particion}


def textos_tokenizador(documentos, bytes_maximos: int, idioma: str, detector: Detector):
    total = 0
    por_familia: dict[str, int] = {}
    for doc in documentos:
        familia = doc.get("familia") or doc["signatura"]
        if doc["particion"] != "entrenamiento" or por_familia.get(familia, 0) >= 3:
            continue
        texto, _ = anonimizar(normalizar(doc["texto"])[:CARACTERES_POR_DOCUMENTO_TOKENIZADOR])
        if motivos_de_baja_calidad(texto):
            continue
        analisis = analizar_idioma(texto)
        if analisis.estado != "monolingue" or analisis.idioma != idioma or detector.contaminado(texto):
            continue
        n = len(texto.encode("utf-8"))
        if total + n > bytes_maximos:
            return
        por_familia[familia] = por_familia.get(familia, 0) + 1
        total += n
        yield texto
        if total == bytes_maximos:
            return


def escribir_atribucion_en(salida: Path, atribucion: list) -> None:
    with (salida / "atribucion-en.jsonl").open("w", encoding="utf-8") as archivo:
        for entrada in atribucion:
            archivo.write(json.dumps(entrada, ensure_ascii=False) + "\n")


def _registrar_salida(salida: Path, configuracion: dict) -> None:
    marca = salida / "piloto-config.json"
    if marca.exists():
        if json.loads(marca.read_text(encoding="utf-8")) != configuracion:
            raise ValueError("Configuración distinta: usa otra carpeta de salida para el piloto")
        return
    if any(salida.iterdir()):
        raise ValueError("La carpeta no está vacía ni tiene marca v2: no se mezcla con el piloto anterior")
    with marca.open("x", encoding="utf-8") as archivo:
        json.dump(configuracion, archivo, ensure_ascii=False, indent=2, sort_keys=True)
        archivo.write("\n")


def _huella_entrada(ruta: Path) -> dict:
    stat = ruta.stat()
    # Detecta cambios comunes de los tramos al reanudar, sin volver a leerlos
    # para calcular un hash. No acredita la descarga frente al origen remoto.
    return {"ruta": str(ruta.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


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
    if not 0 <= args.parte[0] < args.parte[1]:
        parser.error("--parte exige 0 <= I < N")
    if args.solo == "es" and (not args.tramos or len(args.tramos) != len(set(args.tramos))):
        parser.error("--solo es requiere --tramos sin repetir")
    if args.solo == "tokenizador" and (tuple(args.parte) != (0, 1) or args.tramos):
        parser.error("--solo tokenizador abarca todas las partes y todos los tramos")
    if args.bytes_tokenizador <= 0 or (args.limite is not None and args.limite <= 0):
        parser.error("Los límites de muestra deben ser positivos")
    fuentes = {f["id"]: f for f in json.loads(args.fuentes.read_text(encoding="utf-8"))}
    seleccion = {"en": (FUENTE_EN,), "es": (FUENTE_ES,), "tokenizador": (FUENTE_EN, FUENTE_ES)}[args.solo]
    for fuente in seleccion:
        exigir_leible(fuentes[fuente])
    ruta_en = args.crudo / args.en_fichero
    todos_es = {int(re.search(r"tramo(\d+)", r.name).group(1)): r for r in sorted(args.crudo.glob("es-dogv-tramo*.parcial.jsonl"))}
    if FUENTE_ES in seleccion and not todos_es:
        parser.error("No hay tramos DOGV en el directorio crudo")
    if args.solo == "es" and any(n not in todos_es for n in args.tramos):
        parser.error("Algún tramo solicitado no existe")
    rutas = {n: todos_es[n] for n in args.tramos} if args.solo == "es" else todos_es
    ruta_tok = args.tokenizador or args.salida / "tokenizer.json"
    if args.solo == "tokenizador":
        if ruta_tok.exists() or ruta_tok.with_suffix(ruta_tok.suffix + ".sha256").exists():
            parser.error("No se sobreescribe un tokenizador existente")
        huella_tokenizador = None
    else:
        huella_tokenizador = sha256(ruta_tok.read_bytes()).hexdigest()

    args.salida.mkdir(parents=True, exist_ok=True)
    _registrar_salida(args.salida, {
        "version": VERSION_PILOTO,
        "modo": args.solo,
        "fuentes": {f: {"revision": fuentes[f]["revision"], "obligaciones": obligaciones(fuentes[f])}
                    for f in seleccion},
        "entrada_en": _huella_entrada(ruta_en) if FUENTE_EN in seleccion else None,
        "entradas_es": [_huella_entrada(r) for r in rutas.values()] if FUENTE_ES in seleccion else [],
        "parte": list(args.parte),
        "limite": args.limite,
        "bytes_tokenizador": args.bytes_tokenizador if args.solo == "tokenizador" else None,
        "sha256_tokenizador": huella_tokenizador,
    })

    def acotar(documentos):
        return documentos if args.limite is None else islice(documentos, args.limite)

    if args.solo == "tokenizador":
        atribucion: list = []
        detector = Detector.desde_banco(semantico=False)
        ingles = list(textos_tokenizador(acotar(documentos_en(
            ruta_en, atribucion, solo_entrenamiento=True)), args.bytes_tokenizador, "en", detector))
        castellano = list(textos_tokenizador(acotar(documentos_es(
            rutas, solo_entrenamiento=True)), args.bytes_tokenizador, "es", detector))
        if not any(ingles) or not any(castellano):
            raise ValueError("El BPE requiere una muestra de entrenamiento en inglés y en castellano")
        tokenizador.entrenar(ingles + castellano, ruta_tok)
        escribir_atribucion_en(args.salida, atribucion)
        print(f"Tokenizador entrenado con {len(ingles)} trozos EN y {len(castellano)} ES")
        return

    canal = Canal(args.salida, ruta_tok, detector=Detector.desde_banco(semantico=False), idiomas=("en", "es"))
    atribucion: list = []
    if args.solo == "en":
        canal.procesar(fuentes[FUENTE_EN], acotar(documentos_en(ruta_en, atribucion, *args.parte)), "preentrenamiento", "en")
        escribir_atribucion_en(args.salida, atribucion)
    else:
        canal.procesar(fuentes[FUENTE_ES], acotar(documentos_es(rutas)), "preentrenamiento", "es")
    informe = canal.informe()
    (args.salida / "informe.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(informe["tokens"]), json.dumps(informe["por_corpus_e_idioma"], ensure_ascii=False))
    canal.cerrar()


if __name__ == "__main__":
    main()
