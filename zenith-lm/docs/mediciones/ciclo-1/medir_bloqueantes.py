"""Mide diferencias finitas, aprendizaje y reanudación entre procesos."""

import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from test_pytorch import Gradientes, config_diminuta, modelo_con_pesos_de_numpy
from zenith_lm import entorno, modelo, punto_control
from zenith_lm.entrenamiento import Entrenador
from zenith_lm.humo import escribir_cadena
from zenith_lm.lotes import IGNORAR, ConjuntoTokens, escribir_fragmento, escribir_indice


def entropia_fp32(oculto, embedding, etiquetas):
    return F.cross_entropy(F.linear(oculto, embedding).float(), etiquetas, ignore_index=IGNORAR, reduction="sum")


def medir_gradientes():
    prueba = Gradientes()
    prueba.setUp()
    red, _ = modelo_con_pesos_de_numpy(prueba.cfg, np.float64)
    analiticos = prueba._gradientes(red)
    rng = np.random.default_rng(3)
    errores, cocientes = [], []
    h = 1e-5
    with torch.no_grad():
        for nombre, pesos in red.pesos().items():
            plano = pesos.view(-1)
            for indice in rng.integers(0, pesos.numel(), 3):
                original = float(plano[indice])
                perdidas = []
                for delta in (h, -h):
                    plano[indice] = original + delta
                    suma, validos = red.suma_perdida(prueba.ids, prueba.etiquetas)
                    perdidas.append(float(suma / validos))
                plano[indice] = original
                numerico = (perdidas[0] - perdidas[1]) / (2 * h)
                analitico = float(analiticos[nombre].view(-1)[indice])
                error = abs(numerico - analitico)
                errores.append(error)
                cocientes.append(error / (1e-6 * max(abs(numerico), abs(analitico)) + 1e-8))
    return {"diferencias": len(errores), "fallos": sum(c > 1 for c in cocientes),
            "max_error_absoluto": max(errores), "max_error_sobre_tolerancia": max(cocientes)}


def escribir_cadena_anterior(directorio, nombre, vocabulario, inicio, longitud, idioma):
    tokens = [inicio]
    for _ in range(longitud - 1):
        tokens.append((5 * tokens[-1] + 3) % 61)
    entrada = escribir_fragmento(directorio, nombre, tokens, idioma=idioma)
    escribir_indice(directorio, [entrada], vocabulario)


def medir_aprendizaje(escribir):
    with TemporaryDirectory() as temporal:
        raiz = Path(temporal)
        escribir(raiz / "train", "t", 64, 1, 4096, "es")
        escribir(raiz / "val", "v", 64, 29, 1024, "es")
        entrenador = Entrenador(config_diminuta(raiz / "train", raiz / "salida",
                                                datos_validacion=str(raiz / "val")))
        val = ConjuntoTokens(raiz / "val", 32, 7)
        ventanas_train = [entrenador.conjunto.ventana(i) for i in range(entrenador.conjunto.n_muestras)]
        ventanas_val = [val.ventana(i) for i in range(val.n_muestras)]
        pares_train = {(a, b) for x, y in ventanas_train for a, b in zip(x, y, strict=True)}
        pares_val = {(a, b) for x, y in ventanas_val for a, b in zip(x, y, strict=True)}
        for x, y in ventanas_train + ventanas_val:
            np.testing.assert_array_equal(x[1:], y[:-1])
            assert (y != IGNORAR).all()
        inicio = time.perf_counter()
        primero = entrenador.paso()
        entrenador.entrenar()
        segundos = time.perf_counter() - inicio
        registros = [json.loads(linea) for linea in (raiz / "salida/metricas.jsonl").read_text().splitlines()]
        return {"parametros": entrenador.config_modelo.parametros(), "pasos": entrenador.estado.paso,
                "saltados": entrenador.estado.saltados, "segundos": segundos, "tokens": entrenador.estado.tokens,
                "perdida_inicial": primero["perdida"], "perdida_entrenamiento_final": registros[-1]["perdida"],
                "lr": {str(paso): entrenador.lr(paso - 1) for paso in (1, 10, 11, 150, 300)},
                "norma_gradiente_inicial": primero["norma_gradiente"],
                "ventanas_train": len(ventanas_train), "ventanas_val": len(ventanas_val),
                "transiciones_train": len(pares_train), "transiciones_val": len(pares_val),
                "transiciones_val_vistas": len(pares_val & pares_train),
                "ventanas_iguales": len({tuple(x) for x, _ in ventanas_train} & {tuple(x) for x, _ in ventanas_val}),
                "validacion_prueba": entrenador.evaluar(val)["es"],
                "validacion_completa": entrenador.evaluar(val, max_por_idioma=val.n_muestras)["es"]}


def medir_reanudacion():
    with TemporaryDirectory() as temporal:
        raiz = Path(temporal)
        escribir_cadena(raiz / "train", "t", 64, 1, 4096)
        continua = config_diminuta(raiz / "train", raiz / "continua", pasos=12, cada_punto_control=6)
        partida = replace(continua, salida=str(raiz / "partida"))
        for cfg in (continua, partida):
            (raiz / Path(cfg.salida).name).with_suffix(".json").write_text(json.dumps(asdict(cfg)))
        procesos = {}
        for etiqueta, config, opciones in (("continua", "continua.json", []),
                                            ("corte", "partida.json", ["--hasta", "6"]),
                                            ("reanudada", "partida.json", ["--reanudar"])):
            comando = [sys.executable, "-m", "zenith_lm.entrenamiento", "--config", str(raiz / config), *opciones]
            with subprocess.Popen(comando, stdout=subprocess.PIPE, text=True) as proceso:
                salida, _ = proceso.communicate()
                if proceso.returncode:
                    raise subprocess.CalledProcessError(proceso.returncode, comando, output=salida)
                procesos[etiqueta] = {"pid": proceso.pid, **json.loads(salida)}
        assert len({p["pid"] for p in procesos.values()}) == 3
        estados = {}
        for paso in (6, 12):
            a, b = [punto_control.cargar(Path(cfg.salida) / punto_control.nombre(paso)) for cfg in (continua, partida)]
            assert a["estado"] == b["estado"]
            assert a["huella_pesos"] == b["huella_pesos"]
            assert a["optimizador"]["param_groups"] == b["optimizador"]["param_groups"]
            hash_adamw = hashlib.sha256()
            for id_parametro, estado in a["optimizador"]["state"].items():
                for clave in ("exp_avg", "exp_avg_sq", "step"):
                    esperado = estado[clave].numpy().tobytes()
                    assert esperado == b["optimizador"]["state"][id_parametro][clave].numpy().tobytes()
                    hash_adamw.update(esperado)
            estados[paso] = {"contadores": a["estado"], "versiones": a["versiones"],
                             "pesos_sha256": a["huella_pesos"], "adamw_sha256": hash_adamw.hexdigest(),
                             "rng_partida_sha256": hashlib.sha256(b["rng"]["cpu"].numpy().tobytes()).hexdigest()}
        assert estados[6]["rng_partida_sha256"] == estados[12]["rng_partida_sha256"]
        return {"procesos": procesos, "coincidencias": estados}


if __name__ == "__main__":
    with patch.object(modelo, "_suma_ce", entropia_fp32):
        gradientes_anteriores = medir_gradientes()
    print(json.dumps({"entorno": entorno.informe(),
                      "gradientes": {"con_redondeo_fp32": gradientes_anteriores, "fp64": medir_gradientes()},
                      "aprendizaje": {"regla_anterior": medir_aprendizaje(escribir_cadena_anterior),
                                      "regla_corregida": medir_aprendizaje(escribir_cadena)},
                      "reanudacion": medir_reanudacion()}, indent=2))
