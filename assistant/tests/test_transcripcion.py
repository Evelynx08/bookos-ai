import os
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bookos_assistant import stt


class ConfianzaDelReconocimiento(unittest.TestCase):
    def setUp(self):
        self.carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(self.carpeta.cleanup)
        self.audio = Path(self.carpeta.name) / "voz.wav"
        with wave.open(str(self.audio), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(bytes(32000))
        self.entorno = patch.dict(os.environ, {}, clear=True)
        self.entorno.start()
        self.addCleanup(self.entorno.stop)

    def modelo(self, confianza):
        segmento = SimpleNamespace(text=" Abre Firefox.", tokens=[1, 2, 3], avg_logprob=confianza)
        return Mock(transcribe=Mock(return_value=(iter([segmento]), None)))

    def test_una_orden_dudosa_no_llega_al_ejecutor(self):
        with patch.object(stt, "_cargar_modelo", return_value=self.modelo(-1.25)):
            with self.assertRaisesRegex(stt.ErrorTranscripcion, "suficiente confianza"):
                stt.transcribir(self.audio)

    def test_mantiene_las_cinco_alternativas_sin_seis_reintentos_de_temperatura(self):
        modelo = self.modelo(-0.4)
        with patch.object(stt, "_cargar_modelo", return_value=modelo):
            self.assertEqual(stt.transcribir(self.audio), "Abre Firefox.")
        opciones = modelo.transcribe.call_args.kwargs
        self.assertEqual(opciones["beam_size"], 5)
        self.assertEqual(opciones["temperature"], 0.0)
        self.assertTrue(opciones["without_timestamps"])

    def test_el_reconocedor_externo_sigue_teniendo_prioridad(self):
        with patch.dict(os.environ, {"BOOKOS_STT_COMMAND": "reconocedor {audio}"}):
            with patch.object(stt, "_por_comando", return_value="texto externo") as externo:
                self.assertEqual(stt.transcribir(self.audio), "texto externo")
        externo.assert_called_once_with(self.audio, "reconocedor {audio}")

    def test_el_nombre_elegido_se_pasa_como_vocabulario_sin_forzar_la_llamada(self):
        modelo = self.modelo(-0.4)
        with patch.object(stt, "_cargar_modelo", return_value=modelo):
            stt.transcribir(self.audio, nombre_asistente="Jarvis")
        opciones = modelo.transcribe.call_args.kwargs
        # El nombre y «BookOS», que Whisper no conoce y escribía «Wukos» o «mucos».
        self.assertEqual(opciones["hotwords"], "Jarvis BookOS")
        self.assertNotIn("initial_prompt", opciones)
        self.assertNotIn("prefix", opciones)


if __name__ == "__main__":
    unittest.main()
