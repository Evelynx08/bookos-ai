import unittest
import tempfile
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QCoreApplication, QObject, QThreadPool

from bookos_assistant.isla import Zenith
from bookos_assistant.identidad import ErrorIdentidad, Identidad
from bookos_assistant.stt import ErrorTranscripcion
from bookos_assistant.voz import NivelAudio


class LatenciaDeLaIsla(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aplicacion = QCoreApplication.instance() or QCoreApplication([])

    def setUp(self):
        self.zenith = Zenith.__new__(Zenith)
        QObject.__init__(self.zenith)
        self.zenith.grabador = Mock()
        self.zenith.grabador.niveles.return_value = []
        self.zenith.grabador.provisional.return_value = None
        self.zenith.grabador.continuo = None
        self.zenith.reconociendo = None
        self.zenith.oido = ""
        self.zenith.estado = {"fase": "escuchando", "titulo": ""}
        self.zenith._enviar = Mock()
        self.zenith.vad = Mock()
        self.zenith.manos = False
        self.zenith.nivel = 0
        self.zenith.inicio = 8.0
        self.zenith.ultima_voz = 9.0
        self.zenith._publicar = Mock()

    @patch("bookos_assistant.isla.time.monotonic", return_value=10.0)
    def test_sin_audio_nuevo_el_bloque_antiguo_no_alarga_la_escucha(self, reloj):
        self.zenith._terminar_frase = Mock()
        self.zenith._escuchar()
        self.zenith._terminar_frase.assert_called_once()
        self.assertEqual(self.zenith.ultima_voz, 9.0)

    @patch("bookos_assistant.isla.time.monotonic", return_value=10.0)
    def test_el_ruido_nuevo_no_renueva_el_plazo_de_voz(self, reloj):
        self.zenith.grabador.niveles.return_value = [NivelAudio(10.0, 5000, False)]
        self.zenith._terminar_frase = Mock()
        self.zenith._escuchar()
        self.zenith._terminar_frase.assert_called_once()

    def test_publica_transcribiendo_sin_cerrar_el_grabador_en_el_hilo_de_interfaz(self):
        grabador = self.zenith.grabador
        self.zenith._en_segundo_plano = Mock()
        self.zenith._terminar_frase()
        grabador.detener.assert_not_called()
        self.zenith._publicar.assert_called_once_with("pensando", "", "Transcribiendo…")

    def test_el_audio_temporal_se_borra_aunque_falle_el_reconocimiento(self):
        grabador = self.zenith.grabador
        grabador.detener.return_value = Path("/tmp/no-se-lee.wav")
        grabador.reconocer.side_effect = ErrorTranscripcion("Audio dudoso")
        self.zenith._en_segundo_plano = Mock()
        self.zenith._terminar_frase()
        trabajo = self.zenith._en_segundo_plano.call_args.args[0]
        with self.assertRaisesRegex(ErrorTranscripcion, "Audio dudoso"):
            trabajo()
        grabador.limpiar.assert_called_once()

    def test_los_resultados_de_turnos_cancelados_no_reabren_la_isla(self):
        self.zenith.turno = 1
        self.zenith.pendientes = set()
        recibido = Mock()
        self.zenith._en_segundo_plano(lambda: "resultado", recibido)
        self.zenith.turno = 2
        self.assertTrue(QThreadPool.globalInstance().waitForDone(2000))
        self.aplicacion.processEvents()
        recibido.assert_not_called()
        self.assertFalse(self.zenith.pendientes)

    def test_una_respuesta_sin_accion_ensena_lo_que_entendio(self):
        from bookos_assistant.sistema import Resultado
        self.zenith.oido = "sube el brío máximo"
        self.zenith.apartar = Mock()
        self.zenith.inicio_accion = self.zenith.fin_voz = 0.0
        self.zenith.salida_voz = False
        self.zenith._reanudar_activacion = Mock()
        self.zenith._resultado(Resultado("No puedo cambiar el brillo.", False))
        self.zenith._publicar.assert_called_once_with("respuesta", "«sube el brío máximo»", "No puedo cambiar el brillo.")

    @patch("bookos_assistant.isla.time.monotonic", return_value=9.1)
    def test_el_texto_provisional_se_publica_sin_lanzar_acciones(self, reloj):
        self.zenith.grabador.provisional.return_value = "Abre Firefox"
        self.zenith._en_segundo_plano = Mock()
        self.zenith._escuchar()
        self.assertEqual(self.zenith.estado["titulo"], "Abre Firefox")
        self.assertEqual(self.zenith.estado["fase"], "escuchando")
        self.zenith._enviar.assert_called_once()
        self.zenith._en_segundo_plano.assert_not_called()

    @patch("bookos_assistant.isla.time.monotonic", return_value=9.1)
    def test_los_parciales_no_reabren_la_burbuja_minimizada(self, reloj):
        self.zenith.estado["fase"] = "minimizado"
        self.zenith.grabador.provisional.return_value = "Abre los ajustes"
        self.zenith._escuchar()
        self.assertEqual(self.zenith.estado["fase"], "minimizado")
        self.assertEqual(self.zenith.estado["titulo"], "Abre los ajustes")

    def test_conserva_el_provisional_mientras_confirma_el_audio_final(self):
        self.zenith.oido = "Abre Firefox"
        grabador = self.zenith.grabador
        grabador.continuo = Mock()
        self.zenith._en_segundo_plano = Mock()
        self.zenith._terminar_frase()
        self.zenith._publicar.assert_called_once_with("pensando", "Abre Firefox", "Confirmando…")
        grabador.reconocer.assert_not_called()

    def test_la_ruta_manual_no_verifica_la_voz(self):
        # Pulsar el atajo ya dice que estás delante; el perfil es de la llamada.
        with tempfile.TemporaryDirectory() as carpeta:
            audio = Path(carpeta) / "voz.wav"
            with wave.open(str(audio), "wb") as salida:
                salida.setnchannels(1)
                salida.setsampwidth(2)
                salida.setframerate(16000)
                salida.writeframes(bytes(64000))
            grabador = self.zenith.grabador
            grabador.detener.return_value = audio
            self.zenith.identidad = Identidad("Paco", True, [[1.0]])
            self.zenith.verificador = Mock()
            self.zenith._en_segundo_plano = Mock()
            self.zenith._terminar_frase()
            trabajo = self.zenith._en_segundo_plano.call_args.args[0]
            trabajo()
            self.zenith.verificador.verificar.assert_not_called()
            self.zenith.verificador.similitud.assert_not_called()
            grabador.reconocer.assert_called_once_with(audio)
            grabador.limpiar.assert_called_once()

    def test_la_carga_del_perfil_no_se_pierde_al_cambiar_de_turno(self):
        self.zenith.turno = 1
        self.zenith.pendientes = set()
        recibido = Mock()
        self.zenith._en_segundo_plano(lambda: "perfil", recibido, por_turno=False)
        self.zenith.turno += 1
        self.assertTrue(QThreadPool.globalInstance().waitForDone(2000))
        self.aplicacion.processEvents()
        recibido.assert_called_once_with("perfil")

    def test_una_llamada_manual_sin_peticion_no_se_envia_al_agente(self):
        self.zenith.identidad = Identidad("Paco")
        self.zenith.escuchar = Mock()
        self.zenith._en_segundo_plano = Mock()
        self.zenith._transcrito("Oye Paco")
        self.zenith.escuchar.assert_called_once()
        self.zenith._en_segundo_plano.assert_not_called()

    def test_no_reanuda_la_activacion_mientras_esta_hablando(self):
        self.zenith.activacion = Mock()
        self.zenith.apagando = False
        self.zenith.grabador = None
        self.zenith.hablando = Mock()
        self.zenith.fase = "respuesta"
        self.zenith.configuracion = None
        self.zenith._reanudar_activacion()
        self.zenith.activacion.reanudar.assert_not_called()
        self.zenith.hablando = None
        self.zenith._reanudar_activacion()
        self.zenith.activacion.reanudar.assert_called_once()

    def test_silenciar_antes_de_recibir_una_orden_impide_ejecutarla(self):
        self.zenith.activacion = Mock()
        self.zenith.activacion.pendientes.return_value = [("orden", "Abre Firefox")]
        self.zenith.hablando = None
        self.zenith._transcrito = Mock()
        self.zenith.cerrar = Mock()
        with patch("bookos_assistant.isla.microfono_silenciado", return_value=True):
            self.zenith._recibir_activacion()
        self.zenith.cerrar.assert_called_once()
        self.zenith._transcrito.assert_not_called()


if __name__ == "__main__":
    unittest.main()
