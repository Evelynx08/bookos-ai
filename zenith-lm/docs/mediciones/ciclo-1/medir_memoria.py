"""Mide dos actualizaciones sintéticas del 125M por escenario, sin guardar pesos."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from zenith_lm.configuracion import PRESETS, presupuesto_entrenamiento
from zenith_lm.entorno import informe
from zenith_lm.entrenamiento import ConfigEntrenamiento, Entrenador
from zenith_lm.lotes import escribir_fragmento, escribir_indice


def medir(contexto, recomputar, dispositivo, hilos):
    modelo = PRESETS["125m"]
    with TemporaryDirectory() as temporal:
        raiz = Path(temporal)
        ids = np.random.default_rng(7).integers(0, modelo.vocabulario, 2 * contexto + 1)
        entrada = escribir_fragmento(raiz, "aleatorio", ids)
        escribir_indice(raiz, [entrada], modelo.vocabulario)
        cfg = ConfigEntrenamiento(modelo="125m", datos=str(raiz), salida=str(raiz / "salida"), contexto=contexto,
                                  micro_lote=1, pasos=2, recomputar=recomputar, dispositivo=dispositivo, hilos=hilos)
        entrenador = Entrenador(cfg)
        resultados = [entrenador.paso() for _ in range(cfg.pasos)]
        if entrenador.estado.saltados or not entrenador.optimizador.state:
            raise RuntimeError("La prueba de memoria no completó la actualización")
    estimado = presupuesto_entrenamiento(modelo, contexto, recomputar=recomputar)
    mib = {clave: round(bytes_ / 2**20, 2) for clave, bytes_ in estimado.items()}
    return {"contexto": contexto, "recomputar": recomputar, "parametros": modelo.parametros(),
            "estimado_mib": mib, "estimado_subtotal_mib": round(sum(mib.values()), 2), "pasos": resultados}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--hilos", type=int, default=4)
    parser.add_argument("--contexto", type=int, choices=(256, 1024))
    parser.add_argument("--recomputar", action="store_true")
    args = parser.parse_args()
    dispositivo = "cuda" if args.cuda else "cpu"
    if args.cuda and not torch.cuda.is_available():
        parser.error("CUDA no está disponible en este intérprete")
    if args.contexto:
        print(json.dumps(medir(args.contexto, args.recomputar, dispositivo, args.hilos)))
        return
    resultados = []
    for contexto in (256, 1024):
        for recomputar in (False, True):
            orden = [sys.executable, __file__, "--hilos", str(args.hilos), "--contexto", str(contexto)]
            orden += ["--cuda"] if args.cuda else []
            orden += ["--recomputar"] if recomputar else []
            resultados.append(json.loads(subprocess.check_output(orden)))
    print(json.dumps({"entorno": informe(), "dispositivo": dispositivo, "precision": "fp32",
                      "hilos_por_proceso": args.hilos, "escenarios": resultados}, indent=2))


if __name__ == "__main__":
    main()
