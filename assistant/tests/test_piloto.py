import json
import os
import unittest
from unittest.mock import patch

from bookos_assistant import actions, piloto


class Piloto(unittest.TestCase):
    def test_solo_texto_acotado(self):
        self.assertEqual(piloto.pregunta_local(b'{"preguntar":"$(ficticio)"}\n'), "$(ficticio)")
        for datos in (b'{}', b'{"preguntar":"x","orden":1}\n', b'{"preguntar":"x\\nsoltar"}\n',
                      b'{"preguntar":"' + b'a' * 4096 + b'"}\n', b'\xff\n'):
            self.assertIsNone(piloto.pregunta_local(datos))

    @patch.dict(os.environ, BOOKOS_ZENITH_PILOTO="1", BOOKOS_ZENITH_SHA256="a" * 64)
    @patch.object(actions, "interpretar", return_value=None)
    @patch.object(actions, "_agente_externo", side_effect=AssertionError)
    @patch("bookos_assistant.agente.ejecutar", side_effect=AssertionError)
    @patch("bookos_assistant.piloto.subprocess.Popen")
    def test_sin_delegacion_ni_despacho(self, proceso, agente, externo, interpretar):
        motor = proceso.return_value.__enter__.return_value
        motor.returncode = 0
        for salida in (b"{}", b"mal", b'{"sha256":"otro","respuesta":"hola"}'):
            motor.communicate.return_value = salida, None
            self.assertIn("verificar", actions.ejecutar("ficticia").mensaje)
        self.assertNotIn("ficticia", str(proceso.call_args))
        for respuesta in ("He abierto algo", "<tool_call>", "Done", "--help"):
            motor.communicate.return_value = json.dumps(dict(sha256="a" * 64, respuesta=respuesta)).encode(), None
            self.assertIn("verificar", actions.ejecutar("ficticia").mensaje)
        motor.communicate.return_value = json.dumps(dict(sha256="a" * 64, respuesta="¿Qué nombre?")).encode(), None
        resultado = actions.ejecutar("ficticia")
        self.assertEqual(resultado.mensaje, "¿Qué nombre?")
        self.assertFalse(resultado.ejecutado)
        proceso.side_effect = FileNotFoundError
        self.assertFalse(actions.ejecutar("ficticia").ejecutado)
        os.environ["BOOKOS_ZENITH_PILOTO"] = "0"
        externo.side_effect = None
        actions.ejecutar("ficticia")
        externo.assert_called_once()

    @patch.dict(os.environ, BOOKOS_ZENITH_SHA256="a" * 64)
    @patch("bookos_assistant.piloto.subprocess.Popen")
    def test_turno_obsoleto_detiene_motor(self, proceso):
        vigente = iter([True, False])
        self.assertIsNone(piloto.responder("ficticia", lambda: next(vigente)))
        proceso.return_value.__enter__.return_value.kill.assert_called_once()

    @patch.dict(os.environ, BOOKOS_ZENITH_PILOTO="solo-texto")
    @patch.object(actions, "interpretar", side_effect=AssertionError)
    @patch.object(actions, "_agente_externo", side_effect=AssertionError)
    @patch("bookos_assistant.agente.ejecutar", side_effect=AssertionError)
    @patch.object(piloto, "responder")
    def test_solo_texto_tambien_para_ordenes(self, responder, agente, externo, interpretar):
        for consulta, respuesta in (("Abre Ajustes", "¿Qué ajuste?"), ("Open Settings", None)):
            responder.return_value = respuesta
            resultado = actions.ejecutar(consulta)
            self.assertFalse(resultado.ejecutado)
            self.assertEqual(resultado.mensaje, respuesta or "No puedo verificarlo. / I can’t verify that.")
            self.assertEqual(responder.call_args.args[0], consulta)
        self.assertEqual(responder.call_count, 2)

    @patch.dict(os.environ, BOOKOS_ZENITH_PILOTO="solo-texto", BOOKOS_ZENITH_SHA256="a"*64)
    @patch.object(actions, "interpretar", side_effect=AssertionError)
    @patch("bookos_assistant.piloto.subprocess.Popen", side_effect=AssertionError)
    def test_solo_texto_turno_obsoleto_no_inicia_nada(self, iniciar, interpretar):
        resultado = actions.ejecutar("Abre Ajustes", vigente=lambda: False)
        self.assertFalse(resultado.ejecutado)
        self.assertIn("verificar", resultado.mensaje)

    @patch.dict(os.environ, BOOKOS_ZENITH_PILOTO="solo-texto")
    @patch.object(piloto, "responder", side_effect=AssertionError)
    @patch.object(actions, "interpretar", return_value=("brillo", ["subir", 2]))
    def test_simulacion_sigue_aislada(self, interpretar, responder):
        resultado = actions.ejecutar("Sube el brillo", simular=True)
        self.assertFalse(resultado.ejecutado)
        self.assertIn("Simulación", resultado.mensaje)

    @patch.dict(os.environ, BOOKOS_ZENITH_PILOTO="1")
    @patch.object(piloto, "responder", side_effect=AssertionError)
    @patch.object(actions, "interpretar", return_value=("mensaje", "Respuesta local"))
    def test_piloto_1_conserva_reglas(self, interpretar, responder):
        self.assertEqual(actions.ejecutar("hola").mensaje, "Respuesta local")
