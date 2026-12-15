import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_procedencia import FUENTE
from zenith_data.profesores import ProfesorHTTP, ProfesorSimulado, exigir_profesor_apto, registrar_sesion

SIMULADA = dict(FUENTE, id="simulado-prueba", tipo="propia", licencia_coleccion="LicenseRef-BookOS",
                licencia_contenido="LicenseRef-BookOS", evidencia="LICENSE",
                revision="aebe466c489fc47c4e81d01f1f49ffcb8ca9e422", backend="simulado", estado="aprobada",
                salidas_autorizadas=True)


class Profesores(unittest.TestCase):
    def test_profesor_simulado_es_determinista_y_registra_sin_texto(self):
        profesor = ProfesorSimulado(SIMULADA, lambda msgs, p: f"{msgs[-1]['content']} {p['seed']}")
        parametros = dict(temperatura=0.2, top_p=0.9, semilla=3, max_tokens=50)
        mensajes = [{"role": "user", "content": "texto privado de prueba"}]
        a = profesor.generar(mensajes, **parametros)
        self.assertEqual(a, profesor.generar(mensajes, **parametros))
        with TemporaryDirectory() as d:
            ruta = Path(d) / "sesiones.jsonl"
            registrar_sesion(ruta, profesor, [(a, None), (a, "idioma")])
            contenido = ruta.read_text()
            self.assertNotIn(mensajes[0]["content"], contenido)
            self.assertEqual(json.loads(contenido)["tasa_aceptacion"], 0.5)

    def test_bloquea_destinos_externos_y_todas_las_fichas_candidatas(self):
        for base in ("http://localhost:123/v1", "https://example.org/v1", "http://127.0.0.1:123/otra"):
            with self.assertRaisesRegex(ValueError, "loopback"):
                ProfesorHTTP(SIMULADA, base, "control", Path("no-se-lee"))
        ruta = Path(__file__).resolve().parents[1] / "datos/profesores.json"
        for ficha in json.loads(ruta.read_text()):
            with self.subTest(profesor=ficha["id"]), self.assertRaises(PermissionError):
                exigir_profesor_apto(ficha)
        with TemporaryDirectory() as d:
            ruta = Path(d) / "control.gguf"
            ruta.write_bytes(b"datos de prueba")
            ficha = dict(SIMULADA, backend="llama-server", sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "huella"):
                ProfesorHTTP(ficha, "http://127.0.0.1:123/v1", "control", ruta)
