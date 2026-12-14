import os
import io
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np

from bookos_assistant import continuo
from bookos_assistant import stt
from bookos_assistant.voz import DetectorEnergia


class FlujoDePrueba:
    def __init__(self):
        self.bloques = []
        self.pendiente = False
        self.cerrado = False
        self.opciones = {}

    def set_option(self, clave, valor):
        self.opciones[clave] = valor

    def accept_waveform(self, frecuencia, muestras):
        if frecuencia != 16000:
            raise ValueError("La prueba espera audio a 16 kHz")
        self.bloques.append(muestras.copy())
        self.pendiente = True

    def input_finished(self):
        self.cerrado = True


class ModeloDePrueba:
    def __init__(self):
        self.flujos = []
        self.decodificado = threading.Event()

    def create_stream(self):
        flujo = FlujoDePrueba()
        self.flujos.append(flujo)
        return flujo

    def is_ready(self, flujo):
        return flujo.pendiente

    def decode_stream(self, flujo):
        flujo.pendiente = False
        self.decodificado.set()

    def get_result(self, flujo):
        return "Abre los ajustes." if flujo.cerrado else "Abre Firefox"


class ReconocimientoDuranteLaCaptura(unittest.TestCase):
    def setUp(self):
        self.modelo = ModeloDePrueba()
        parche = patch.object(continuo, "preparar", return_value=self.modelo)
        parche.start()
        self.addCleanup(parche.stop)
        self.sesiones = []
        self.addCleanup(self.recoger)

    def recoger(self):
        for sesion in self.sesiones:
            sesion.cancelar()
            sesion._hilo.join(timeout=2)
            self.assertFalse(sesion._hilo.is_alive())

    def sesion(self):
        sesion = continuo.ReconocimientoContinuo()
        self.sesiones.append(sesion)
        return sesion

    def test_entrega_un_texto_provisional_antes_de_finalizar(self):
        sesion = self.sesion()
        sesion.recibir(np.full(1600, 1000, dtype="<i2").tobytes())
        limite = time.monotonic() + 2
        texto = None
        while texto is None and time.monotonic() < limite:
            texto = sesion.provisional()
            time.sleep(0.001)
        self.assertEqual(texto, "Abre Firefox")
        self.assertFalse(sesion._terminado.is_set())
        self.assertEqual(sesion.finalizar(), "Abre los ajustes.")
        self.assertEqual(self.modelo.flujos[0].opciones, {"language": "es-ES"})

    def test_finaliza_solo_despues_de_consumir_todo_el_audio(self):
        sesion = self.sesion()
        primero = np.full(641, -1234, dtype="<i2")
        segundo = np.full(1709, 2345, dtype="<i2")
        sesion.recibir(primero.tobytes())
        sesion.recibir(segundo.tobytes())
        sesion.finalizar()
        bloques = self.modelo.flujos[0].bloques
        np.testing.assert_array_equal(bloques[0], primero.astype(np.float32) / 32768)
        np.testing.assert_array_equal(bloques[1], segundo.astype(np.float32) / 32768)
        np.testing.assert_array_equal(bloques[2], np.zeros(9600, dtype=np.float32))
        self.assertEqual(sesion.muestras, len(primero) + len(segundo))
        self.assertTrue(self.modelo.flujos[0].cerrado)

    def test_cancelar_descarta_el_texto_y_no_confirma_la_orden(self):
        sesion = self.sesion()
        sesion.recibir(bytes(3200))
        sesion.cancelar()
        with self.assertRaisesRegex(continuo.ErrorContinuo, "cancelado"):
            sesion.finalizar()
        self.assertIsNone(sesion.provisional())

    def test_un_fallo_del_modelo_se_propaga_sin_aceptar_el_texto_parcial(self):
        self.modelo.decode_stream = Mock(side_effect=RuntimeError("Fallo sintético del motor"))
        sesion = self.sesion()
        sesion.recibir(bytes(3200))
        with self.assertRaisesRegex(continuo.ErrorContinuo, "Fallo sintético del motor"):
            sesion.finalizar()
        self.assertIsNone(sesion.provisional())

    def test_dos_turnos_comparten_pesos_pero_no_el_estado_del_audio(self):
        primero, segundo = self.sesion(), self.sesion()
        primero.recibir(np.full(1600, 1111, dtype="<i2").tobytes())
        segundo.recibir(np.full(1600, 2222, dtype="<i2").tobytes())
        primero.finalizar()
        segundo.finalizar()
        self.assertEqual(len(self.modelo.flujos), 2)
        self.assertIsNot(self.modelo.flujos[0], self.modelo.flujos[1])
        medias = sorted(round(float(f.bloques[0].mean()) * 32768) for f in self.modelo.flujos)
        self.assertEqual(medias, [1111, 2222])

    def test_un_cierre_atascado_se_cancela_y_falla_en_vez_de_aceptar_un_parcial(self):
        sesion = self.sesion()
        with patch.object(sesion._terminado, "wait", return_value=False):
            with self.assertRaisesRegex(continuo.ErrorContinuo, "doce segundos"):
                sesion.finalizar()
        self.assertTrue(sesion._cancelado.is_set())


class ConfiguracionDelModelo(unittest.TestCase):
    def test_la_exportacion_nemotron_usa_128_bandas_y_no_el_detector_de_fin_del_motor(self):
        modulo = Mock()
        with patch.dict("sys.modules", {"sherpa_onnx": modulo}), patch.object(
            continuo, "_modelo", None
        ), patch.object(continuo, "_carpeta_modelo", None), patch.dict(
            os.environ, {"BOOKOS_MODELO_VOZ": "/tmp/modelo-sintetico"}
        ):
            modelo = continuo.preparar()
            self.assertIs(continuo.preparar(), modelo)
        crear = modulo.OnlineRecognizer.from_transducer
        crear.assert_called_once()
        self.assertEqual(crear.call_args.kwargs["feature_dim"], 128)
        self.assertFalse(crear.call_args.kwargs["enable_endpoint_detection"])
        self.assertEqual(crear.call_args.kwargs["provider"], "cpu")


class IntegracionConLaCaptura(unittest.TestCase):
    def setUp(self):
        carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(carpeta.cleanup)
        self.audio = Path(carpeta.name) / "voz.wav"
        self.grabador = stt.Grabador(self.audio)
        self.grabador.continuo = Mock()

    def test_el_resultado_continuo_no_repite_toda_la_inferencia_en_whisper(self):
        self.grabador.continuo.finalizar.return_value = "Abre los ajustes."
        with patch.object(stt, "transcribir") as respaldo:
            self.assertEqual(self.grabador.reconocer(self.audio), "Abre los ajustes.")
        respaldo.assert_not_called()

    def test_un_resultado_vacio_utiliza_el_audio_conservado_con_whisper(self):
        self.grabador.continuo.finalizar.return_value = ""
        with patch.object(stt, "transcribir", return_value="Activa no molestar") as respaldo:
            self.assertEqual(self.grabador.reconocer(self.audio), "Activa no molestar")
        respaldo.assert_called_once_with(self.audio)

    def test_si_falla_el_motor_sigue_funcionando_el_reconocedor_local_anterior(self):
        self.grabador.continuo.finalizar.side_effect = continuo.ErrorContinuo("Fallo del modelo")
        with patch.object(stt, "transcribir", return_value="Abre Firefox") as respaldo:
            self.assertEqual(self.grabador.reconocer(self.audio), "Abre Firefox")
        respaldo.assert_called_once_with(self.audio)

    def test_cancelar_despues_de_detener_no_inicia_un_reconocimiento_de_respaldo(self):
        self.grabador.cancelar()
        self.grabador.continuo.cancelar.assert_called_once()
        with patch.object(stt, "transcribir") as respaldo:
            with self.assertRaisesRegex(stt.ErrorTranscripcion, "cancelado"):
                self.grabador.reconocer(self.audio)
        respaldo.assert_not_called()

    def test_un_error_del_reconocedor_externo_no_activa_nemotron(self):
        with patch.dict(os.environ, {"BOOKOS_STT_COMMAND": "reconocedor {audio}", "BOOKOS_MOTOR_VOZ": "nemotron"}):
            self.assertFalse(stt._usar_continuo())

    def test_el_decodificador_lento_no_frena_la_captura_ni_el_detector_de_silencio(self):
        modelo = ModeloDePrueba()
        entrada = threading.Event()
        liberar = threading.Event()
        decodificar = modelo.decode_stream

        def bloquear(flujo):
            entrada.set()
            liberar.wait(timeout=2)
            decodificar(flujo)

        modelo.decode_stream = bloquear
        proceso = Mock(stdout=io.BytesIO(bytes(16000)))
        proceso.poll.return_value = None
        proceso.wait.return_value = 0
        with patch.object(continuo, "preparar", return_value=modelo), patch.object(
            stt.subprocess, "Popen", return_value=proceso
        ), patch.object(stt, "crear_detector", return_value=DetectorEnergia()), patch.dict(
            os.environ, {"BOOKOS_MOTOR_VOZ": "nemotron", "BOOKOS_STT_COMMAND": ""}
        ):
            self.grabador.iniciar()
            try:
                self.assertTrue(entrada.wait(timeout=2))
                self.grabador._lector.join(timeout=1)
                self.assertFalse(self.grabador._lector.is_alive())
                self.assertEqual(len(self.grabador._pcm), 16000)
                self.assertEqual(len(self.grabador.niveles()), 5)
            finally:
                liberar.set()
                self.grabador.cancelar()
                self.grabador.continuo._hilo.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
