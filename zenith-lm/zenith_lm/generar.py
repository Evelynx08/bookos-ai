"""Genera texto con un punto de control de Zenith, en CPU.

    python -m zenith_lm.generar --punto punto-00018840.pt --tokenizador tokenizer.json "Había una vez"

Es una prueba cualitativa del modelo base: no tiene caché K/V, así que cada token recalcula todo el
contexto. Con 125 M de parámetros y unos cientos de tokens basta; no sirve para producción.
"""

import argparse
import json
from pathlib import Path

import torch

from . import punto_control, tokenizador
from .configuracion import PRESETS, ConfigZenith
from .modelo import ZenithModelo

# Los documentos del corpus acaban en <|eos|> y no llevan <|bos|>: se imita ese formato.
EOS = tokenizador.ESPECIALES.index("<|eos|>")


def cargar_modelo(ruta: Path) -> ZenithModelo:
    punto = punto_control.cargar(ruta)
    modelo = json.loads(punto["configuracion"])["modelo"]
    cfg = PRESETS[modelo] if isinstance(modelo, str) else ConfigZenith(**modelo)
    red = ZenithModelo(cfg)
    with torch.no_grad():
        for nombre, p in red.pesos().items():
            p.copy_(punto["pesos"][nombre])
    return red.eval()


@torch.no_grad()
def generar(red: ZenithModelo, ids: list[int], nuevos: int, temperatura: float, top_p: float,
            semilla: int) -> list[int]:
    azar = torch.Generator().manual_seed(semilla)
    ids = list(ids)
    for _ in range(nuevos):
        contexto = torch.tensor([ids[-red.cfg.contexto:]])
        logits = red(contexto)[0, -1].float()
        if temperatura == 0:
            siguiente = int(logits.argmax())
        else:
            probabilidades = torch.softmax(logits / temperatura, dim=-1)
            ordenadas, indices = probabilidades.sort(descending=True)
            # Se descarta la cola cuyo acumulado previo ya supera top_p; el primer token siempre se queda.
            fuera = ordenadas.cumsum(0) - ordenadas > top_p
            ordenadas[fuera] = 0
            siguiente = int(indices[torch.multinomial(ordenadas / ordenadas.sum(), 1, generator=azar)])
        if siguiente == EOS:
            break
        ids.append(siguiente)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--punto", type=Path, required=True)
    parser.add_argument("--tokenizador", type=Path, required=True)
    parser.add_argument("--nuevos", type=int, default=120)
    parser.add_argument("--temperatura", type=float, default=0.8, help="0 = voraz")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--semilla", type=int, default=0)
    args = parser.parse_args()
    tok = tokenizador.cargar(args.tokenizador)
    red = cargar_modelo(args.punto)
    entrada = tok.encode(args.prompt).ids
    salida = generar(red, entrada, args.nuevos, args.temperatura, args.top_p, args.semilla)
    print(tok.decode(salida))


if __name__ == "__main__":
    main()
