"""Repite la paridad HTTP de la suite y resume lo que devolvió llama-server en cada prefijo."""

import argparse
import json
import os
import subprocess
import sys
import unittest
from datetime import date
from hashlib import file_digest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_exportacion import TEXTOS, MotorReal
from zenith_bench.evidencias import huella_codigo
from zenith_bench.vigilancia import vigilar
from zenith_lm import referencia


def huella(ruta):
    with ruta.open("rb") as archivo:
        return file_digest(archivo, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeticiones", type=int, default=25)
    args = parser.parse_args()
    if args.repeticiones < 1:
        parser.error("Las repeticiones deben ser positivas")
    ejecutable = Path(os.environ.get("ZENITH_INFERENCE_LLAMA_SERVER") or os.environ["ASTER_LLAMA_SERVER"])
    comparar = MotorReal._comparar
    casos = []

    # Envuelve la comparación de la prueba para que peticiones y aserciones sean exactamente las suyas.
    def repetir(prueba, tok, cfg, pesos, peticion):
        vistas = []

        def anotar(ruta_http, cuerpo=None):
            respuesta = peticion(ruta_http, cuerpo)
            if ruta_http == "/completion":
                vistas.append((cuerpo, respuesta))
            return respuesta

        for _ in range(args.repeticiones):
            comparar(prueba, tok, cfg, pesos, anotar)
        for texto in TEXTOS:
            ids = tok.encode(texto).ids
            oraculo, _ = referencia.logits(cfg, pesos, ids)
            previsto = oraculo[-1] - np.logaddexp.reduce(oraculo[-1])
            propias = [(c, r) for c, r in vistas if c["prompt"] == ids]
            naturales = [r for c, r in propias if "logit_bias" not in c]
            registros = [r["completion_probabilities"][0] for _, r in propias if "completion_probabilities" in r]
            vectores = {tuple(sorted((p["id"], p["logprob"]) for p in r["top_logprobs"])) for r in registros}
            generados = {r["tokens"][0] for r in naturales}
            piezas = {p["id"]: bytes(p["bytes"]) for p in registros[0]["top_logprobs"]}
            casos.append({
                "texto": texto,
                "tokens_sin_sesgo": sorted(generados),
                "bytes_hex": [piezas[i].hex() for i in sorted(generados)],
                "respuestas_sin_sesgo_con_probabilidades": sum("completion_probabilities" in r for r in naturales),
                "vectores_distintos_con_y_sin_sesgo": len(vectores),
                "entradas_por_respuesta": sorted({len(v) for v in vectores}),
                "ids": [i for i, _ in next(iter(vectores))],
                "error_max_abs_logprobs": max(float(np.max(np.abs(previsto[[i for i, _ in v]] - [x for _, x in v])))
                                              for v in vectores),
            })

    with vigilar([ejecutable]) as eventos, patch.object(MotorReal, "_comparar", repetir):
        resultado = unittest.TextTestRunner().run(MotorReal("test_paridad_gguf_con_el_motor_de_aster"))
        version = subprocess.run([ejecutable, "--version"], capture_output=True, text=True, check=True)
    if not resultado.wasSuccessful() or resultado.skipped or any(not e["permitido"] for e in eventos):
        sys.exit(1)
    print(json.dumps({
        "fecha": date.today().isoformat(),
        "llama_server_version": (version.stdout + version.stderr).splitlines()[0].removeprefix("version: "),
        "llama_server_sha256": huella(ejecutable),
        "llama_server_impl_sha256": huella(ejecutable.with_name("libllama-server-impl.so")),
        "libllama_sha256": huella(ejecutable.with_name("libllama.so")),
        "repeticiones": args.repeticiones,
        "huella_codigo": huella_codigo(),
        "vigilancia": eventos,
        "sesgo": "[[id de 'a', 1000]]",
        "post_sampling_probs": False,
        "tolerancia_atol": 0.001,
        "tolerancia_rtol": 0,
        "casos": casos,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
