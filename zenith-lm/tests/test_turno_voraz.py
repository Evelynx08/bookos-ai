from dataclasses import replace
import unittest

import torch

from zenith_lm.configuracion import ConfigZenith
from zenith_lm.modelo import ZenithModelo
from zenith_lm.piloto_bookos import regresiones
from zenith_data import admision_sft as admision


class TurnoVoraz(unittest.TestCase):
    def setUp(self):
        self.cfg = ConfigZenith(dim=32, capas=2, cabezas=4, cabezas_kv=2, dim_cabeza=8,
                                ffn=64, vocabulario=64, contexto=24)
        self.red = ZenithModelo(self.cfg).eval()
        self.red.reiniciar(17)

    def test_prefijos_intercalados_no_comparten_memoria(self):
        a, b = self.red.turno_voraz(24), self.red.turno_voraz(24)
        for i in range(1, 21):
            for siguiente, ids in ((a, list(range(i))), (b, [42, 43, 44] + list(range(i)))):
                esperado = int(self.red(torch.tensor([ids]))[0, -1].argmax())
                self.assertEqual(siguiente(ids), esperado)

    def test_rechaza_cambio_de_prefijo_y_exceso(self):
        siguiente = self.red.turno_voraz(3)
        siguiente([1, 2])
        for ids in ([1, 3, 4], [1, 2, 3, 4], [], [1, 2]):
            with self.assertRaises(ValueError):
                siguiente(ids)

    def test_no_admite_entrenamiento_ni_variantes(self):
        for red in (self.red.train(), ZenithModelo(replace(self.cfg, canon="A")).eval()):
            with self.assertRaises(ValueError):
                red.turno_voraz(8)

    def test_se_excluyen_las_familias_de_desarrollo(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from zenith_lm.lotes import huella_archivo

        with TemporaryDirectory() as d:
            archivo = Path(d) / "reserva.jsonl"
            archivo.write_bytes(b"")
            with patch.multiple("zenith_lm.piloto_bookos", RESERVA=archivo, SHA_RESERVA=huella_archivo(archivo)):
                casos = admision._jsonl(regresiones())
        self.assertEqual(len(casos), 12)
        self.assertEqual(len({f["familia"] for f in casos}), 6)
