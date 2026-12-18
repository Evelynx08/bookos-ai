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
