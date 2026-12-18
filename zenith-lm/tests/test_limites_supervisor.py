"""Prueba las decisiones de coste sin iniciar ningún proceso ni usar GPU."""
from argparse import ArgumentTypeError
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from colab.supervisor import _acortar_tope, _espera_latido, _positivo_cli, leer_control


class LimitesSupervisor(unittest.TestCase):
    def test_solo_valores_positivos_finitos(self):
        for valor in ("nan", "inf", "-inf", "0", "-1", "malo"):
            with self.subTest(valor=valor), self.assertRaises(ArgumentTypeError):
                _positivo_cli(valor)
        self.assertEqual(_positivo_cli("2.5"), 2.5)

    def test_control_no_levanta_tope(self):
        with TemporaryDirectory() as d:
            control = Path(d) / "CONTROL.txt"
            control.write_text("max_min=nan\nmax_min=120\nmax_min=10\nmax_min=90\nparar\n")
            self.assertEqual(leer_control(control), {"parar": True, "max_min": 10.0})
        self.assertEqual(_acortar_tope(15.0, 10.0), 10.0)
        self.assertEqual(_acortar_tope(10.0, 90.0), 10.0)
        self.assertEqual(_acortar_tope(10.0, None), 10.0)

    def test_latido_no_espera_mas_que_el_plazo_restante(self):
        self.assertEqual(_espera_latido(60, 59, 0, 1), 1)
        self.assertEqual(_espera_latido(60, 63, 0, 1), 0)
        self.assertEqual(_espera_latido(60, 0, 0, 2), 60)


if __name__ == "__main__":
    unittest.main()
