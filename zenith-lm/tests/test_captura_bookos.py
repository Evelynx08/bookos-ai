from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from zenith_data.captura_bookos import capturar, comprobar_turno, guardar, leer
from zenith_lm.tokenizador import entrenar


class CapturaBookOS(unittest.TestCase):
    def setUp(self):
        temporal = TemporaryDirectory()
        self.addCleanup(temporal.cleanup)
        self.lote = Path(temporal.name)
        for nombre in ("candidatos.jsonl", "reserva.jsonl"):
            (self.lote / nombre).touch()
        self.tok = entrenar(["prueba local de captura"], self.lote / "tok.json", vocabulario=384)
        self.fila = dict(id="uno", idioma="es", familia="serie", tema="prueba", fuente="local:prueba",
                         pregunta="¿Qué dato falta?", respuesta="Falta el nombre.", origen="humano", autor="prueba")

    def test_capturar_no_firma_ni_imprime_el_texto(self):
        salida = io.StringIO()
        with patch("builtins.input", side_effect=["uno", "serie", "local:prueba", "prueba", "prueba",
                                                  "¿Qué dato falta?", "Falta el nombre."]), redirect_stdout(salida):
            capturar(self.lote, "es", "ejemplo", [], self.tok)
        self.assertEqual(leer(self.lote, "candidatos.jsonl"), [self.fila])
        self.assertNotIn("nombre", salida.getvalue())
        self.assertFalse((self.lote / "revision.json").exists())

    def test_no_modifica_un_lote_en_revision(self):
        (self.lote / "revision.json").touch()
        with self.assertRaisesRegex(ValueError, "revisión"):
            guardar(self.lote, self.fila, [], self.tok)
        self.assertEqual(leer(self.lote, "candidatos.jsonl"), [])

    def test_separa_familias_en_ambos_sentidos(self):
        reserva = dict(id="dos", idioma="en", familia="SERIE", fuente="local:prueba", tipo="prosa",
                       pregunta="A fictitious passage for the test.")
        guardar(self.lote, reserva, [], self.tok)
        with self.assertRaisesRegex(ValueError, "Familia"):
            guardar(self.lote, self.fila, [], self.tok)
        guardar(self.lote, dict(self.fila, familia="otra"), [], self.tok)
        with self.assertRaisesRegex(ValueError, "Familia"):
            guardar(self.lote, dict(reserva, id="tres", familia="otra", pregunta="Another passage."), [], self.tok)

    def test_rechaza_regresion_datos_personales_y_herramientas(self):
        for pregunta in ("Consulta de regresión", "Escribe a prueba@example.org", "<tool_call>"):
            with self.assertRaises(ValueError):
                guardar(self.lote, dict(self.fila, pregunta=pregunta),
                        [dict(id="r", familia="regresion", pregunta="Consulta de regresión")], self.tok)
        self.assertFalse(leer(self.lote, "candidatos.jsonl"))

    def test_el_fin_ocupa_el_ultimo_token_del_presupuesto(self):
        usuario = dict(role="user", content="Pregunta")
        comprobar_turno(self.tok, [usuario, dict(role="assistant", content="7" * 63)])
        with self.assertRaisesRegex(ValueError, "64"):
            comprobar_turno(self.tok, [usuario, dict(role="assistant", content="7" * 64)])
