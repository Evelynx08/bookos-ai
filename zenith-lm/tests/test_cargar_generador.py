"""Contrato de carga defensiva del generador, con pesos diminutos y sin cómputo externo."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from zenith_lm import punto_control
from zenith_lm.configuracion import ConfigZenith
from zenith_lm.generar import cargar_modelo
from zenith_lm.modelo import ZenithModelo

CFG = ConfigZenith(16, 1, 2, 1, 8, 24, 32, contexto=32)


class CargarGenerador(unittest.TestCase):
    def setUp(self):
        self.temporal = TemporaryDirectory()
        self.addCleanup(self.temporal.cleanup)
        self.ruta = Path(self.temporal.name) / punto_control.nombre(17)
        self.original = ZenithModelo(CFG)
        self.original.reiniciar(12)
        self.pesos = {n: p.detach().clone() for n, p in self.original.pesos().items()}

    def guardar(self, modelo=None):
        punto_control.guardar(self.ruta, {
            "configuracion": json.dumps({"modelo": modelo if modelo is not None else asdict(CFG)}),
            "pesos": self.pesos, "estado": {"paso": 17},
        })

    def test_punto_ordinario_preserva_logits_y_embedding_atado(self):
        self.original.eval()
        self.guardar()
        red = cargar_modelo(self.ruta)
        self.assertFalse(red.training)
        self.assertNotIn("output.weight", red.pesos())
        entrada = torch.tensor([[5, 6, 9]])
        with torch.no_grad():
            torch.testing.assert_close(red(entrada), self.original(entrada), rtol=0, atol=0)

    def test_rechaza_tensores_extra_y_faltantes(self):
        del self.pesos["output_norm.weight"]
        self.pesos["output.weight"] = torch.zeros(CFG.vocabulario, CFG.dim)
        self.guardar()
        with self.assertRaisesRegex(ValueError, "faltan 1, sobran 1"):
            cargar_modelo(self.ruta)

    def test_no_acepta_una_forma_broadcastable(self):
        self.pesos["token_embd.weight"] = torch.zeros(1, CFG.dim)
        self.guardar()
        with self.assertRaisesRegex(ValueError, "Forma incompatible para token_embd.weight"):
            cargar_modelo(self.ruta)

    def test_rechaza_pesos_no_finitos_y_desbordamiento_al_convertir(self):
        for valor, tipo in ((float("nan"), torch.float32), (float("inf"), torch.float32), (1e100, torch.float64)):
            with self.subTest(valor=valor, tipo=tipo):
                self.pesos["output_norm.weight"] = torch.full((CFG.dim,), valor, dtype=tipo)
                self.guardar()
                with self.assertRaisesRegex(ValueError, "no finitos"):
                    cargar_modelo(self.ruta)

    def test_distingue_config_y_tipo_de_peso_incompatibles(self):
        self.guardar(modelo="preset-inexistente")
        with self.assertRaisesRegex(ValueError, "Configuración del modelo incompatible"):
            cargar_modelo(self.ruta)
        self.pesos["output_norm.weight"] = torch.ones(CFG.dim, dtype=torch.int64)
        self.guardar()
        with self.assertRaisesRegex(ValueError, "punto flotante"):
            cargar_modelo(self.ruta)
