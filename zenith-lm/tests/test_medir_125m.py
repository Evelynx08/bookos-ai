import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "docs/mediciones"), *sys.path]):
    from medir_125m import HUELLAS, comprobar_referencia, PARADAS


class Paridad125M(unittest.TestCase):
    def test_exige_logit_por_token_y_caso_antes_de_vulkan(self):
        casos = [{"id": "es"}, {"id": "en"}]
        control = dict(gguf=HUELLAS["f32"], error_maximo=0.00002, primeros_iguales=2,
                       logits=65536, casos=casos)
        comprobar_referencia(control, casos)
        for cambio in (dict(gguf=HUELLAS["q8_0"]), dict(error_maximo=float("nan")),
                       dict(error_maximo=0.01), dict(primeros_iguales=1), dict(logits=32768),
                       dict(casos=casos[::-1])):
            with self.assertRaises(ValueError):
                comprobar_referencia(control | cambio, casos)

    def test_corta_fin_de_documento_y_delimitadores_del_chat(self):
        self.assertEqual(set(PARADAS), {2, 3, 4})
