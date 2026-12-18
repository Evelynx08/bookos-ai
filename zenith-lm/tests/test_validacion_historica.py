import math
import unittest
from unittest.mock import Mock

import numpy as np

from zenith_lm.validacion_historica import medidas, muestra


class ValidacionHistorica(unittest.TestCase):
    def test_denominadores_distintos_para_bytes_y_tokens(self):
        r = medidas(4 * math.log(2), 2, 4)
        self.assertAlmostEqual(r["perplejidad"], 4)
        self.assertAlmostEqual(r["bits_por_byte"], 1)

    def test_rechaza_medidas_invalidas(self):
        for datos in [(math.nan, 2, 4), (0., 0, 4), (0., 2, 0)]:
            with self.assertRaises(ValueError):
                medidas(*datos)

    def test_no_cuenta_marcadores_ni_recortes_irreversibles(self):
        datos, tok = Mock(), Mock()
        tok.encode.return_value.ids = [32]
        for objetivo in (2, 33):
            datos.ventana.return_value = (np.array([32]), np.array([objetivo]))
            with self.assertRaises(ValueError):
                muestra(datos, [0], tok, 1)
