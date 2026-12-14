import unittest
import io
from pathlib import Path
from unittest.mock import Mock, patch

from bookos_assistant.stt import Grabador, microfono_silenciado


class CapturaDeAudio(unittest.TestCase):
    @patch("bookos_assistant.stt.subprocess.Popen")
    def test_pipewire_recibe_el_rol_de_captura(self, popen):
        grabador = Grabador(Path("/tmp/prueba.wav"))
        popen.return_value.stdout = io.BytesIO()
        grabador.iniciar()
        orden = popen.call_args.args[0]
        self.assertIn("--media-category=Capture", orden)
        self.assertIn("--media-role=Communication", orden)
        self.assertNotIn("--target", orden)
        grabador.cancelar()
        grabador._lector.join(timeout=2)

    @patch("bookos_assistant.stt.subprocess.run")
    def test_detecta_si_la_fuente_predeterminada_esta_silenciada(self, ejecutar):
        ejecutar.return_value = Mock(stdout="Volume: 1.000 [MUTED]\n")
        self.assertTrue(microfono_silenciado())
        self.assertEqual(
            ejecutar.call_args.args[0],
            ["wpctl", "get-volume", "@DEFAULT_AUDIO_SOURCE@"],
        )


if __name__ == "__main__":
    unittest.main()
