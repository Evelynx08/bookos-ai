import unittest

from bookos_assistant.ui import FALLBACK, paleta_de_aspecto


class PaletaDesdeElEscritorio(unittest.TestCase):
    def test_con_paleta_dinamica_mandan_sus_papeles(self):
        paleta = paleta_de_aspecto({
            "tema": "claro", "acento": "#007aff",
            "paleta": {"bg": "#F8F3EB", "blue": "#7C5D2E"},
        })
        self.assertEqual(paleta["bg"], "#F8F3EB")
        self.assertEqual(paleta["blue"], "#7C5D2E")
        # Lo que la paleta no trae sale del respaldo, no falta.
        self.assertEqual(paleta["on-accent"], FALLBACK["on-accent"])

    def test_sin_paleta_el_azul_es_el_acento_del_sistema(self):
        paleta = paleta_de_aspecto({"tema": "claro", "acento": "#af52de", "paleta": None})
        self.assertEqual(paleta["blue"], "#af52de")
        self.assertEqual(paleta["bg"], FALLBACK["bg"])

    def test_en_oscuro_el_respaldo_es_oscuro(self):
        paleta = paleta_de_aspecto({"tema": "oscuro", "acento": "#5c95ff", "paleta": None})
        self.assertEqual(paleta["bg"], "#000000")
        self.assertEqual(paleta["blue"], "#5c95ff")


if __name__ == "__main__":
    unittest.main()
