"""Control interno del 125M en el corpus original. No mide conversación."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .generar import cargar_modelo
from .lotes import ConjuntoTokens
from .piloto_bookos import BASE, BPE, CASA, SHA_BASE, SHA_BPE, verificar
from .tokenizador import ESPECIALES, cargar

ENTRADA = CASA / "zenith-corpus/entrada"
VALIDACION = "5da2d7f7512d50d61bbf780412e8118412e8c143ebf162346c4e75b2ff512d01"


def medidas(nats, tokens, octetos):
    if not math.isfinite(nats) or nats < 0 or min(tokens, octetos) <= 0:
        raise ValueError("Pérdida o denominadores inválidos")
    return dict(tokens=tokens, bytes=octetos, nats=nats, perplejidad=math.exp(nats / tokens),
                bits_por_byte=nats / (octetos * math.log(2)))


def muestra(datos, indices, tok, cantidad):
    elegidas = []
    for indice in np.random.default_rng(18840).permutation(indices):
        x, y = datos.ventana(int(indice))
        objetivo = y[:512].tolist()
        # Un recorte puede partir un carácter UTF-8. Contar U+FFFD falsearía el BPB.
        if min(objetivo) < len(ESPECIALES):
            continue
        texto = tok.decode(objetivo)
        if tok.encode(texto).ids != objetivo:
            continue
        elegidas.append((int(indice), x[:512], y[:512], len(texto.encode())))
        if len(elegidas) == cantidad:
            return elegidas
    raise ValueError("Faltan ventanas reversibles sin marcadores")


@torch.inference_mode()
def evaluar():
    verificar(BASE, SHA_BASE)
    verificar(BPE, SHA_BPE)
    verificar(ENTRADA / "tokenizer.json", SHA_BPE)
    tok = cargar(BPE)
    datos = ConjuntoTokens(ENTRADA / "datos", 2048, 0)
    reserva = ConjuntoTokens(ENTRADA / "validacion", 2048, 0)
    punto = torch.load(BASE, map_location="meta", weights_only=True)
    if datos.huella != punto["huella_datos"] or reserva.huella != VALIDACION:
        raise ValueError("El corpus difiere del histórico")
    usados = {f["sha256"] for f in datos.entradas}
    if any(f["sha256"] in usados for f in reserva.entradas):
        raise ValueError("Fragmento compartido entre entrenamiento y validación")
    grupos = reserva.indices_por_idioma()
    lotes = {idioma: muestra(reserva, grupos[idioma], tok, 32) for idioma in ("es", "en")}
    torch.set_num_threads(4)
    modelo = cargar_modelo(BASE)
    informe = dict(base=SHA_BASE, bpe=SHA_BPE, entrenamiento=datos.huella, validacion=reserva.huella,
                   contexto=512, semilla=18840, idiomas={})
    for idioma, lote in lotes.items():
        nats = 0.
        tokens = octetos = 0
        for _, x, y, longitud in lote:
            suma, n = modelo.suma_perdida(torch.from_numpy(x[None]), torch.from_numpy(y[None]))
            nats += float(suma)
            tokens += int(n)
            octetos += longitud
        informe["idiomas"][idioma] = dict(medidas(nats, tokens, octetos), indices=[v[0] for v in lote])
    return informe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salida", type=Path)
    ruta = parser.parse_args().salida
    informe = evaluar()
    with ruta.open("x") as f:
        print(json.dumps(informe, indent=2, allow_nan=False), file=f)
