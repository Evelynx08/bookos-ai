import math
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from zenith_bench.lenguaje import AGUJAS, bits_por_byte, recuperar_clave
from zenith_lm.configuracion import ConfigZenith
from zenith_lm.modelo import ZenithModelo
from zenith_lm.tokenizador import entrenar


class BancoLenguaje(unittest.TestCase):
    def test_bpb_cuenta_una_vez_cada_objetivo_y_usa_bytes_utf8(self):
        textos = [("es", "Línea\r\n<|im_start|>"), ("ca", "cafe\u0300 ☕"), ("es", "Ñ"), ("en", "")]
        with TemporaryDirectory() as temporal:
            tok = entrenar(["Un texto distinto para el vocabulario."], Path(temporal) / "tok.json", 384)
            bruto = tok.get_vocab_size()
            red = ZenithModelo(ConfigZenith(8, 1, 2, 1, 4, 16, bruto, 11), dtype=torch.float64)
            with torch.no_grad():
                for peso in red.parameters():
                    peso.zero_()
            for contexto in (1, 5, 11):
                resultado = bits_por_byte(red, tok, textos, contexto)
                self.assertEqual(resultado.keys(), {"es", "ca"})
                for idioma, datos in resultado.items():
                    documentos = [texto for lengua, texto in textos if idioma == lengua]
                    self.assertEqual(datos["tokens"], sum(len(tok.encode(t).ids) for t in documentos))
                    self.assertEqual(datos["bytes"], sum(len(t.encode("utf-8")) for t in documentos))
                    esperado = datos["tokens"] * math.log2(bruto) / datos["bytes"]
                    self.assertAlmostEqual(datos["bpb"], esperado, places=12)

    def test_recuperacion_mide_longitud_posicion_y_clave_exacta_en_las_tres_lenguas(self):
        with TemporaryDirectory() as temporal:
            tok = entrenar(["Textos distintos per a lesson."], Path(temporal) / "tok.json", 384)
            claves = set()

            def control(texto, semilla):
                self.assertEqual(semilla, 17)
                [clave] = re.findall(r"\b[0-9a-f]{12}\b", texto)
                claves.add(clave)
                return clave

            for idioma in AGUJAS:
                for contexto in (2048, 8192, 32768):
                    indices = []
                    for posicion in (0.0, 0.5, 1.0):
                        datos = recuperar_clave(tok, control, idioma, contexto, posicion, 17)
                        self.assertTrue(datos["acierto"])
                        self.assertLessEqual(datos["tokens"], contexto)
                        self.assertGreater(datos["tokens"], contexto - 100)
                        self.assertAlmostEqual(datos["posicion_token"] / datos["tokens"], posicion, delta=0.07)
                        indices.append(datos["posicion_token"])
                    self.assertLess(indices[0], indices[1])
                    self.assertLess(indices[1], indices[2])
                incorrecto = recuperar_clave(tok, lambda texto, semilla: f"La clave es {control(texto, semilla)}",
                                             idioma, 2048, 0.5, 17)
                self.assertFalse(incorrecto["acierto"])
            self.assertEqual(len(claves), 1)
