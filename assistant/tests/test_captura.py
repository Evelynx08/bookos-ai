import array
import io
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from bookos_assistant.stt import ErrorTranscripcion, Grabador
from bookos_assistant.voz import DetectorEnergia


class EntradaFragmentada(io.BytesIO):
    def __init__(self, fragmentos):
        super().__init__()
        self.fragmentos = iter(fragmentos)

    def read(self, cantidad=-1):
        return next(self.fragmentos, b"")


class CapturaContinua(unittest.TestCase):
    def _capturar(self, fragmentos, detector=None):
        directorio = tempfile.TemporaryDirectory(prefix="zenith-audio-pruebas-")
        self.addCleanup(directorio.cleanup)
        grabador = Grabador(Path(directorio.name) / "captura.wav")
        proceso = Mock(stdout=EntradaFragmentada(fragmentos))
        proceso.poll.return_value = None
        proceso.wait.return_value = 0
        with patch("bookos_assistant.stt.subprocess.Popen", return_value=proceso), patch(
            "bookos_assistant.stt.crear_detector", return_value=detector or DetectorEnergia()
        ):
            grabador.iniciar()
            grabador._lector.join(timeout=2)
        self.assertFalse(grabador._lector.is_alive(), "La lectura sintética debe alcanzar su EOF.")

        def cerrar():
            if grabador.proceso is not None:
                grabador.detener()

        self.addCleanup(cerrar)
        return grabador, proceso

    def test_parar_nosotros_no_es_un_fallo_aunque_pw_record_salga_con_1(self):
        # Medido: pw-record sale con 1 al recibir SIGTERM.
        pcm = array.array("h", [2000] * 16000).tobytes()
        grabador, proceso = self._capturar([pcm])
        proceso.wait.return_value = 1
        audio = grabador.detener()
        proceso.terminate.assert_called_once()
        self.assertTrue(audio.exists())

    def test_un_bloque_no_se_vuelve_a_contar_cuando_no_llegan_muestras(self):
        pcm = array.array("h", [2000] * 1600).tobytes()
        grabador, _ = self._capturar([pcm])
        niveles = grabador.niveles()
        self.assertEqual(len(niveles), 1)
        self.assertTrue(niveles[0].voz)
        self.assertEqual(grabador.niveles(), [])
        self.assertEqual(grabador.niveles(), [])

    def test_al_detener_se_guarda_exactamente_el_pcm_en_un_wav_mono_de_16_khz(self):
        pcm = array.array("h", [1000, -1000] * 1600).tobytes()
        grabador, proceso = self._capturar([pcm[:3200], pcm[3200:]])
        destino = grabador.detener()
        with wave.open(str(destino), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 16000))
            self.assertEqual(wav.getcomptype(), "NONE")
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)
        self.assertIsNone(grabador.proceso)
        self.assertTrue(proceso.stdout.closed)
        self.assertTrue(grabador._errores.closed)

    def test_las_lecturas_partidas_no_pierden_ni_inventan_muestras(self):
        pcm = array.array("h", [32767, -32768, 1234, -4321] * 400).tobytes()
        grabador, _ = self._capturar([pcm[:1], pcm[1:1001], pcm[1001:]])
        destino = grabador.detener()
        with wave.open(str(destino), "rb") as wav:
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)

    def test_un_error_del_detector_se_notifica_y_el_cierre_recoge_los_recursos(self):
        detector = Mock()
        detector.analizar.side_effect = RuntimeError("Fallo sintético de VAD")
        grabador, proceso = self._capturar([b"\x00\x00" * 1600], detector)
        with self.assertRaisesRegex(ErrorTranscripcion, "Fallo sintético de VAD"):
            grabador.niveles()
        with self.assertRaisesRegex(ErrorTranscripcion, "Fallo sintético de VAD"):
            grabador.detener()
        self.assertTrue(proceso.stdout.closed)
        self.assertTrue(grabador._errores.closed)

    def test_una_captura_sin_audio_no_deja_un_wav_aparentemente_valido(self):
        grabador, _ = self._capturar([])
        with self.assertRaisesRegex(ErrorTranscripcion, "No se ha recibido audio"):
            grabador.detener()
        self.assertFalse(grabador.destino.exists())
        self.assertTrue(grabador._errores.closed)

    def test_un_proceso_que_muere_con_pcm_suficiente_no_produce_un_wav_truncado(self):
        grabador, proceso = self._capturar([b"\x00\x00" * 1600])
        proceso.poll.return_value = 2
        proceso.wait.return_value = 2
        self.assertEqual(len(grabador._pcm), 3200)
        with self.assertRaisesRegex(ErrorTranscripcion, "código 2"):
            grabador.detener()
        self.assertFalse(grabador.destino.exists())
        self.assertTrue(grabador._errores.closed)
        proceso.terminate.assert_not_called()
        proceso.wait.assert_called_once_with(timeout=1)

    def test_el_proceso_muerto_se_notifica_sin_esperar_al_temporizador_de_silencio(self):
        grabador, proceso = self._capturar([b"\x00\x00" * 1600])
        proceso.poll.return_value = 2
        proceso.wait.return_value = 2
        inicio = time.monotonic()
        with self.assertRaisesRegex(ErrorTranscripcion, "código 2"):
            grabador.niveles()
        demora = time.monotonic() - inicio
        proceso.wait.assert_not_called()
        with self.assertRaisesRegex(ErrorTranscripcion, "código 2"):
            grabador.detener()
        self.assertLess(demora, 0.5, "El fallo debe salir en la consulta actual, sin esperar seis segundos.")
        self.assertFalse(grabador.destino.exists())

    def test_un_fallo_de_vad_conserva_su_causa_aunque_despues_muera_pipewire(self):
        fallo_vad = RuntimeError("Fallo sintético de VAD antes de morir PipeWire")
        detector = Mock()
        detector.analizar.side_effect = fallo_vad
        grabador, proceso = self._capturar([b"\x00\x00" * 1600], detector)
        proceso.poll.return_value = 2
        proceso.wait.return_value = 2
        with self.assertRaises(ErrorTranscripcion) as al_consultar:
            grabador.niveles()
        with self.assertRaises(ErrorTranscripcion) as al_detener:
            grabador.detener()
        self.assertIs(al_consultar.exception.__cause__, fallo_vad)
        self.assertIs(al_detener.exception.__cause__, fallo_vad)
        self.assertFalse(grabador.destino.exists())
        self.assertTrue(grabador._errores.closed)

    def test_si_pipewire_no_arranca_se_cierra_su_fichero_de_errores(self):
        archivo = tempfile.TemporaryFile()
        self.addCleanup(archivo.close)
        grabador = Grabador(Path("/tmp/zenith-audio-no-iniciado.wav"))
        with patch("bookos_assistant.stt.tempfile.TemporaryFile", return_value=archivo), patch(
            "bookos_assistant.stt.subprocess.Popen", side_effect=OSError("No existe pw-record sintético")
        ):
            with self.assertRaisesRegex(ErrorTranscripcion, "No se pudo abrir el micrófono"):
                grabador.iniciar()
        self.assertIsNone(grabador.proceso)
        self.assertTrue(archivo.closed)

    def test_cancelar_recoge_un_proceso_real_sin_abrir_el_microfono(self):
        directorio = tempfile.TemporaryDirectory(prefix="zenith-audio-cancelacion-")
        self.addCleanup(directorio.cleanup)
        grabador = Grabador(Path(directorio.name) / "descartado.wav")
        abrir_proceso = subprocess.Popen
        procesos = []

        def abrir_sintetico(orden, **opciones):
            self.assertIn("--raw", orden)
            self.assertIn("--latency=40ms", orden)
            self.assertEqual(orden[-1], "-")
            programa = "import sys, threading; sys.stdout.buffer.write(b'\\xe8\\x03' * 1600); sys.stdout.flush(); threading.Event().wait()"
            proceso = abrir_proceso([sys.executable, "-u", "-c", programa], **opciones)
            procesos.append(proceso)
            return proceso

        def recoger():
            for proceso in procesos:
                if proceso.poll() is None:
                    proceso.kill()
                proceso.wait(timeout=2)
            if grabador._lector is not None:
                grabador._lector.join(timeout=2)
            if grabador._errores is not None:
                grabador._errores.close()

        self.addCleanup(recoger)
        with patch("bookos_assistant.stt.subprocess.Popen", side_effect=abrir_sintetico), patch(
            "bookos_assistant.stt.crear_detector", return_value=DetectorEnergia()
        ):
            grabador.iniciar()
            limite = time.monotonic() + 2
            while not grabador.niveles() and time.monotonic() < limite:
                threading.Event().wait(0.005)
            self.assertTrue(grabador._pcm, "El hijo sintético debe haber emitido PCM antes de cancelar.")
            grabador.cancelar()
            procesos[0].wait(timeout=2)
            limite = time.monotonic() + 2
            while not grabador._errores.closed and time.monotonic() < limite:
                threading.Event().wait(0.005)
        self.assertIsNone(grabador.proceso)
        self.assertFalse(grabador._lector.is_alive())
        self.assertTrue(grabador._errores.closed)
        self.assertTrue(procesos[0].stdout.closed)
        self.assertFalse(grabador.destino.exists())


if __name__ == "__main__":
    unittest.main()
