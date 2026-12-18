"""Prepara una cuarentena reproducible de OASST1. No aprueba filas ni carga pesos."""

import argparse
import json
import os
from pathlib import Path
import shutil
import zlib

from zenith_lm.piloto_bookos import BPE, SHA_BPE, borrador, escribir, regresiones, verificar
from zenith_lm.lotes import huella_archivo
from zenith_lm.tokenizador import cargar
from . import admision_sft as admision
from .captura_bookos import guardar

REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
ORIGEN = f"https://huggingface.co/datasets/OpenAssistant/oasst1/blob/{REVISION}"
ARCHIVO = "2023-04-12_oasst_ready.trees.jsonl.gz"
PREFIJO = "1d3efa242a6e9a52f232a33fb08ccaa1a3f4c49b841f8574ab1df6249a525270"
LICENCIA = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"

# Índices desde cero en el prefijo sellado. La puntuación por sí sola admitía
# una respuesta que invertía mal los papeles ante un espejo (fila 2653).
SELECCION = {
    336: "gentilicio", 976: "restriccion-formato", 1174: "tiempo-sin-datos",
    1547: "parentesco", 1673: "acertijo-nombre", 1843: "dato-implicito",
    1930: "dispersion", 2076: "orden-alfabetico", 2552: "abreviar",
    2710: "gravedad", 3058: "aclarar-preferencias", 3936: "capital",
}


def apto(mensaje):
    etiquetas = mensaje.get("labels") or {}
    return (mensaje.get("synthetic") is False and mensaje.get("deleted") is False
            and mensaje.get("review_result") is True and mensaje.get("review_count", 0) >= 2
            and etiquetas.get("quality", {}).get("value", 0) >= 0.6
            and all(etiquetas.get(k, {}).get("value") == 0 for k in (
                "spam", "lang_mismatch", "pii", "not_appropriate", "hate_speech", "sexual_content", "violence"))
            and not admision._EXTERNO.search(admision._visible(mensaje["text"])))


def extraer(arbol, tema):
    pregunta = arbol["prompt"]
    mejores = [r for r in pregunta["replies"] if r.get("rank") == 0]
    if (arbol["tree_state"] != "ready_for_export" or pregunta["role"] != "prompter"
            or pregunta["lang"] not in ("es", "en") or not apto(pregunta) or len(mejores) != 1):
        raise ValueError("Árbol sin pregunta apta o sin primera respuesta única")
    respuesta = mejores[0]
    if (respuesta["role"] != "assistant" or respuesta["lang"] != pregunta["lang"]
            or respuesta["parent_id"] != pregunta["message_id"] or not apto(respuesta)
            or respuesta["labels"].get("fails_task", {}).get("value") != 0):
        raise ValueError("Respuesta sin revisión suficiente o ajena al turno")
    return dict(id="oasst1/" + respuesta["message_id"], idioma=pregunta["lang"], tema=tema,
                familia="oasst1/" + tema, origen="humano", autor="oasst1/" + respuesta["user_id"],
                fuente=f"{ORIGEN}/{ARCHIVO}#{arbol['message_tree_id']}",
                pregunta=pregunta["text"], respuesta=respuesta["text"])


def preparar(prefijo, licencia, salida):
    if (prefijo.stat().st_size != 12 * 2**20 or huella_archivo(prefijo) != PREFIJO
            or huella_archivo(licencia) != LICENCIA):
        raise ValueError("La muestra o la licencia no corresponde a la revisión fijada")
    verificar(BPE, SHA_BPE)
    tok = cargar(BPE)
    vistos = admision._jsonl(regresiones())
    # Se descargó un rango de bytes. El último árbol puede estar incompleto.
    lineas = zlib.decompressobj(31).decompress(prefijo.read_bytes()).split(b"\n")[:-1]
    salida.mkdir(mode=0o700)
    for nombre in ("candidatos.jsonl", "reserva.jsonl"):
        (salida / nombre).touch(mode=0o600, exist_ok=False)
    trazas = []
    for indice, tema in SELECCION.items():
        arbol = json.loads(lineas[indice])
        fila = extraer(arbol, tema)
        guardar(salida, fila, vistos, tok)
        trazas.append(dict(indice=indice, id=fila["id"], pregunta_id=arbol["prompt"]["message_id"],
                           fila_sha256=admision.huella_fila(fila)))
    shutil.copyfile(licencia, salida / "LICENSE")
    borrador(salida)
    escribir(salida / "procedencia.json", dict(estado="pendiente", revision=REVISION,
             archivo=f"{ORIGEN}/{ARCHIVO}", prefijo_sha256=PREFIJO, bytes=prefijo.stat().st_size,
             licencia_sha256=LICENCIA, licencia_declarada="Apache-2.0", arboles=len(lineas), filas=trazas))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for nombre in ("prefijo", "licencia", "salida"):
        parser.add_argument(nombre, type=Path)
    args = parser.parse_args()
    preparar(args.prefijo, args.licencia, args.salida)
