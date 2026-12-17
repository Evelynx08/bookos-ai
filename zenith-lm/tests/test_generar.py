"""Generación de texto desde un punto de control (CPU)."""

import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from zenith_lm import punto_control
from zenith_lm.configuracion import ConfigZenith
from zenith_lm.generar import cargar_modelo, generar
from zenith_lm.modelo import ZenithModelo

CFG = ConfigZenith(32, 2, 4, 2, 8, 64, 64, 32, theta=1000.0)


class Generar(unittest.TestCase):
    def test_carga_los_pesos_del_punto_y_la_generacion_voraz_es_determinista(self):
        original = ZenithModelo(CFG)
        original.reiniciar(3)
        with TemporaryDirectory() as d:
            ruta = Path(d) / punto_control.nombre(5)
            punto_control.guardar(ruta, {
                "pesos": {n: p.detach() for n, p in original.pesos().items()},
                "configuracion": json.dumps({"modelo": asdict(CFG)}),
            })
            red = cargar_modelo(ruta)
        for nombre, p in original.pesos().items():
            self.assertTrue(torch.equal(p, red.peso(nombre)), nombre)
        a = generar(red, [5, 6, 7], 6, 0.0, 0.9, 0)
        self.assertEqual(a, generar(red, [5, 6, 7], 6, 0.0, 0.9, 1))
        self.assertEqual(a[:3], [5, 6, 7])
        self.assertLessEqual(len(a), 9)

    def test_el_muestreo_con_la_misma_semilla_repite_y_con_otra_cambia(self):
        red = ZenithModelo(CFG)
        red.reiniciar(3)
        corridas = {s: generar(red, [5], 12, 1.5, 1.0, s) for s in (0, 0, 1)}
        self.assertEqual(generar(red, [5], 12, 1.5, 1.0, 0), corridas[0])
        self.assertNotEqual(generar(red, [5], 12, 1.5, 1.0, 1), corridas[0])


if __name__ == "__main__":
    unittest.main()
