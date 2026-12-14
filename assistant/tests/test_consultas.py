import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bookos_assistant import consultas
from bookos_assistant.actions import interpretar


class PreguntasSobreElEquipo(unittest.TestCase):
    def test_se_reconocen_las_preguntas(self):
        casos = {
            "¿qué hora es?": "hora", "qué día es hoy": "fecha", "en qué año estamos": "anio",
            "cuánta batería me queda": "bateria", "qué versión de BookOS tengo": "version",
            "hay actualizaciones en la tienda": "actualizaciones", "cuánto espacio me queda": "espacio",
            "a qué wifi estoy conectado": "wifi", "a cuánto está el volumen": "volumen",
            "cuánto tiempo llevo encendido": "encendido",
        }
        for pregunta, consulta in casos.items():
            self.assertEqual(interpretar(pregunta), ("consulta", consulta), pregunta)

    def test_una_orden_no_es_una_pregunta(self):
        self.assertEqual(interpretar("pon el volumen al 30"), ("volumen", ("abs", 30)))
        self.assertEqual(interpretar("activa el ahorro de batería"), ("energia", "ahorro"))
        self.assertEqual(interpretar("apaga el wifi"), ("radio", ("wifi", False)))

    def test_actualizaciones_compara_el_catalogo_con_lo_instalado(self):
        with tempfile.TemporaryDirectory() as casa:
            catalogo = Path(casa, ".cache/bookos-store/catalog.json")
            catalogo.parent.mkdir(parents=True)
            catalogo.write_text(json.dumps({"apps": [
                {"pkg": "bookos-calc", "label": "Calculadora", "available": "0.7.0"},
                {"pkg": "bookos-explorer", "label": "Explorador", "available": "0.6.2"},
            ]}))
            instaladas = {"bookos-calc": "0.6.2", "bookos-explorer": "0.7.0"}
            with (
                patch.object(consultas.Path, "home", return_value=Path(casa)),
                patch.object(consultas, "_version_instalada", side_effect=instaladas.get),
            ):
                resultado = consultas.actualizaciones()
        self.assertTrue(resultado.ejecutado)
        self.assertIn("1 actualización en la Tienda: Calculadora", resultado.mensaje)

    def test_version_dice_si_no_consta_la_instalada(self):
        with tempfile.TemporaryDirectory() as casa:
            Path(casa, ".config").mkdir()
            Path(casa, ".config/bookos-release-cache").write_text("VERSION=0.7.0\nCHANNEL=dev\nINSTALLED=\n")
            with patch.object(consultas.Path, "home", return_value=Path(casa)):
                mensaje = consultas.version().mensaje
        self.assertIn("no tiene registrada la versión instalada", mensaje)
        self.assertIn("canal dev es la 0.7.0", mensaje)


if __name__ == "__main__":
    unittest.main()
