"""Validaciones sin Torch y smoke real diminuto si Torch/Tokenizers están disponibles."""

from dataclasses import asdict, replace
import hashlib
from importlib.util import find_spec
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from zenith_lm.afinacion import pesos_de_base, validar_corpus_sft, validar_destinos
from zenith_lm.configuracion import ConfigZenith

CFG = ConfigZenith(16, 1, 2, 1, 8, 24, 288, 16, theta=1000.0)
SHA = "a" * 64


class Afinacion(unittest.TestCase):
    def test_solo_devuelve_pesos_y_comprueba_arquitectura_y_formas(self):
        pesos = {k: SimpleNamespace(shape=v) for k, v in CFG.formas().items()}
        punto = {"configuracion": json.dumps({"modelo": asdict(CFG)}), "pesos": pesos,
                 "optimizador": "NO_RESTAURAR", "rng": "NO_RESTAURAR", "estado": {"paso": 1234}}
        pasa = lambda p: isinstance(p, SimpleNamespace)
        self.assertIs(pesos_de_base(punto, CFG, pasa), pesos)
        with self.assertRaisesRegex(ValueError, "arquitectura"):
            pesos_de_base(punto, replace(CFG, theta=2000.0), pasa)
        primero = next(iter(pesos))
        pesos[primero] = SimpleNamespace(shape=(1,))
        with self.assertRaisesRegex(ValueError, "forma"):
            pesos_de_base(punto, CFG, pasa)
        pesos.pop(primero)
        with self.assertRaisesRegex(ValueError, "nombres"):
            pesos_de_base(punto, CFG, pasa)

    def test_destinos_nuevos_no_pueden_usar_directorio_base_o_compartir_ruta(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            base = raiz / "base.pt"
            base.write_bytes(b"demo")
            validar_destinos(base, raiz / "sft", raiz / "sft-espejo")
            with self.assertRaisesRegex(ValueError, "nuevos"):
                validar_destinos(base, raiz, None)
            with self.assertRaisesRegex(ValueError, "contenerse"):
                validar_destinos(base, raiz / "sft", raiz / "sft/subcarpeta")

    def test_exige_huella_de_bpe_y_mascara_supervisada(self):
        with TemporaryDirectory() as d:
            carpeta = Path(d)
            (carpeta / "f.tok").write_bytes(b"\x00" * 8)
            m = carpeta / "f.msk"
            m.write_bytes(b"\x00\x00\x01\x01")
            f = {"archivo": "f.tok", "mascara": "f.msk", "tokens": 4, "corpus": "bookos"}
            ruta = carpeta / "indice.json"
            ruta.write_text(json.dumps({"tokenizador_sha256": SHA, "fragmentos": [f]}))
            validar_corpus_sft(carpeta, SHA)
            with self.assertRaisesRegex(ValueError, "tokenizador"):
                validar_corpus_sft(carpeta, "b" * 64)
            m.write_bytes(b"\x01" * 4)
            with self.assertRaisesRegex(ValueError, "excluido"):
                validar_corpus_sft(carpeta, SHA)
            m.write_bytes(b"\x00\x01\x02\x01")
            with self.assertRaisesRegex(ValueError, "0/1"):
                validar_corpus_sft(carpeta, SHA)
            ruta.write_text(json.dumps({"tokenizador_sha256": SHA,
                                        "fragmentos": [{**f, "corpus": "preentrenamiento"}]}))
            with self.assertRaisesRegex(ValueError, "conversaciones"):
                validar_corpus_sft(carpeta, SHA)

    @unittest.skipUnless(find_spec("torch") and find_spec("tokenizers"), "sin Torch/Tokenizers")
    def test_canario_cpu_copia_pesos_sin_optimizador_y_reanuda_sft(self):
        import numpy as np
        import torch
        from zenith_lm import punto_control, tokenizador
        from zenith_lm.entrenamiento import ConfigEntrenamiento, Entrenador, main
        from zenith_lm.lotes import escribir_fragmento, escribir_indice
        from zenith_lm.modelo import ZenithModelo

        with TemporaryDirectory() as d:
            raiz = Path(d)
            ruta_tok = raiz / "tokenizer.json"
            tok = tokenizador.entrenar(["abc def tutorial BookOS", "manual xyz"] * 8, ruta_tok, 288)
            cfg_red = replace(CFG, vocabulario=tok.get_vocab_size())
            sha = hashlib.sha256(ruta_tok.read_bytes()).hexdigest()
            datos = raiz / "datos"
            numeros = np.tile(np.array([33, 37, 45, 59]), 33)
            mask = np.tile(np.array([0, 0, 1, 1]), 33)
            fragmento = escribir_fragmento(datos, "caso", numeros, mascara=mask, corpus="bookos", idioma="es")
            escribir_indice(datos, [fragmento], cfg_red.vocabulario, tokenizador_sha256=sha)
            salida = raiz / "sft"
            cfg = ConfigEntrenamiento(asdict(cfg_red), str(datos), str(salida), tokenizador=str(ruta_tok),
                                      sft=True, contexto=8, micro_lote=1, pasos=2, lr=1e-4, semilla=3,
                                      calentamiento=0, cada_punto_control=1, hilos=1)
            base = raiz / "base.pt"
            red = ZenithModelo(cfg_red)
            red.reiniciar(17)
            punto_control.guardar(base, {
                "pesos": red.pesos(), "configuracion": json.dumps({"modelo": asdict(cfg_red)}),
                "estado": {"paso": 1000, "muestras": 9999},
                "optimizador": {"estructura": "incompatible"}, "rng": {"cpu": "no importar"},
            })
            base_antes = base.read_bytes()
            entrenador = Entrenador(cfg, salida_nueva=True)
            with self.assertRaisesRegex(ValueError, "huella original"):
                entrenador.iniciar_sft(base, "b" * 64)
            entrenador.iniciar_sft(base, sha)
            for k, p in entrenador.modelo.pesos().items():
                self.assertTrue(torch.equal(p, red.peso(k)))
            self.assertEqual((entrenador.estado.paso, entrenador.estado.muestras), (0, 0))
            self.assertFalse(entrenador.optimizador.state)
            entrenador.entrenar(hasta=1)
            self.assertGreater(entrenador.estado.tokens, 0)
            sft = punto_control.ultimo(salida)
            self.assertEqual(punto_control.cargar(sft)["linaje_sft"]["tokenizador_sha256"], sha)
            nuevo = Entrenador(cfg)
            nuevo.restaurar(sft)
            self.assertEqual(nuevo.estado.paso, 1)
            self.assertTrue(nuevo.optimizador.state)
            nuevo.entrenar()
            self.assertEqual(nuevo.estado.paso, 2)
            self.assertEqual(base_antes, base.read_bytes())
            distinta = raiz / "cli-sft"
            config_cli = raiz / "config.json"
            config_cli.write_text(json.dumps({**asdict(cfg), "salida": str(distinta)}))
            orden = ["zenith_lm.entrenamiento", "--config", str(config_cli), "--iniciar-desde", str(base),
                     "--sha256-tokenizador-base", sha]
            with patch.object(sys, "argv", orden + ["--hasta", "3"]), self.assertRaises(SystemExit) as fallo:
                main()
            self.assertEqual(fallo.exception.code, 2)
            self.assertFalse(distinta.exists())
            with patch.object(sys, "argv", orden + ["--hasta", "1"]):
                main()
            self.assertEqual(punto_control.cargar(punto_control.ultimo(distinta))["estado"]["paso"], 1)
            self.assertEqual(base_antes, base.read_bytes())


if __name__ == "__main__":
    unittest.main()
