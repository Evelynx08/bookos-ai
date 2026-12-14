import threading
import time
import unittest
from unittest.mock import Mock, patch

import os
import tempfile
from pathlib import Path

from bookos_assistant.activacion import EscuchaActivacion, Segmentador, sesion_bloqueada, transcribir_pcm
from bookos_assistant.identidad import Identidad
from bookos_assistant.voz import NivelAudio


class SegmentacionDeLaEspera(unittest.TestCase):
    def enviar(self, segmentador, inicio, bloques, voz):
        ultimo = None
        for i in range(bloques):
            frase = segmentador.recibir(b"\x01\x00" * 1600, NivelAudio(inicio + i / 10, 1000, voz))
            if frase is not None:
                ultimo = frase
        return ultimo

    def test_el_silencio_no_acumula_audio_sin_limite(self):
        segmento = Segmentador()
        self.assertIsNone(self.enviar(segmento, 0, 1000, False))
        self.assertLessEqual(len(segmento.previo), 9600)
        self.assertFalse(segmento.frase)

    def test_conserva_el_inicio_y_entrega_la_frase_una_sola_vez(self):
        segmento = Segmentador()
        self.enviar(segmento, 0, 5, False)
        self.enviar(segmento, 0.5, 10, True)
        frase = self.enviar(segmento, 1.5, 10, False)
        self.assertIsNotNone(frase)
        self.assertTrue(frase.startswith(b"\x01\x00" * 4800))
        self.assertIsNone(self.enviar(segmento, 3, 20, False))

    def test_los_golpes_breves_no_disparan_el_reconocimiento(self):
        segmento = Segmentador()
        self.enviar(segmento, 0, 1, True)
        self.assertIsNone(self.enviar(segmento, 0.1, 10, False))

    def test_una_conversacion_larga_se_descarta_entera(self):
        segmento = Segmentador()
        self.enviar(segmento, 0, 500, True)
        self.assertLessEqual(len(segmento.frase), 12 * 32000)
        self.assertIsNone(self.enviar(segmento, 50, 10, False))
        self.assertFalse(segmento.descartando)

    def test_el_wav_de_activacion_se_borra_si_falla_la_transcripcion(self):
        ruta = None

        def fallar(audio, **opciones):
            nonlocal ruta
            ruta = audio
            self.assertTrue(audio.exists())
            raise RuntimeError("Fallo de prueba")

        with patch("bookos_assistant.activacion.transcribir", side_effect=fallar):
            with self.assertRaises(RuntimeError):
                transcribir_pcm(bytes(64000))
        self.assertFalse(ruta.exists())


class BloqueoDeSesion(unittest.TestCase):
    def test_sigue_el_marcador_del_compositor(self):
        with tempfile.TemporaryDirectory() as raiz, patch.dict(os.environ, {"XDG_RUNTIME_DIR": raiz}):
            os.environ.pop("BOOKOS_SESSION_LOCK_FILE", None)
            self.assertFalse(sesion_bloqueada())  # sin sesión BookOS no se pausa nunca
            sesion = Path(raiz, "bookos-session.abc")
            sesion.mkdir()
            self.assertTrue(sesion_bloqueada())
            (sesion / "unlocked").write_text("unlocked")
            self.assertFalse(sesion_bloqueada())


class ActivacionPorVoz(unittest.TestCase):
    def setUp(self):
        self.parches = []
        self.iniciada = threading.Event()
        grabador = Mock()
        grabador.iniciar.side_effect = self.iniciada.set
        self.crear_grabador = Mock(return_value=grabador)
        for nombre, valor in (("Grabador", self.crear_grabador), ("microfono_silenciado", Mock(return_value=False))):
            parche = patch(f"bookos_assistant.activacion.{nombre}", valor)
            parche.start()
            self.parches.append(parche)
        self.verificador = Mock()
        self.verificador.similitud.return_value = 0.9
        self.escucha = EscuchaActivacion(Identidad("Paco", True), self.verificador)
        self.escucha.reanudar()
        self.assertTrue(self.iniciada.wait(2))

    def tearDown(self):
        self.escucha.detener()
        self.escucha.hilo.join(2)
        self.assertFalse(self.escucha.hilo.is_alive())
        for parche in reversed(self.parches):
            parche.stop()

    def esperar(self, condicion):
        limite = time.perf_counter() + 2
        while not condicion():
            if time.perf_counter() >= limite:
                self.fail("La escucha no entregó el resultado en dos segundos.")
            time.sleep(0.01)

    def enviar(self):
        self.escucha.fragmentos.put((self.escucha.generacion, bytes(64000)), timeout=1)

    def test_la_voz_ajena_no_se_transcribe_ni_se_ejecuta(self):
        revisada = threading.Event()
        self.verificador.similitud.side_effect = lambda pcm: (revisada.set(), 0.1)[1]
        with patch("bookos_assistant.activacion.transcribir_pcm") as transcribir:
            self.enviar()
            self.assertTrue(revisada.wait(2))
            self.assertEqual(self.escucha.pendientes(), [])
            transcribir.assert_not_called()

    def test_una_voz_conocida_sin_llamada_no_se_convierte_en_orden(self):
        reconocida = threading.Event()

        def transcribir(pcm, **opciones):
            reconocida.set()
            return "Abre Firefox"

        with patch("bookos_assistant.activacion.transcribir_pcm", side_effect=transcribir):
            self.enviar()
            self.assertTrue(reconocida.wait(2))
            self.assertEqual(self.escucha.pendientes(), [])

    def test_una_llamada_verificada_entrega_solo_la_orden(self):
        with patch("bookos_assistant.activacion.transcribir_pcm", return_value="Oye Paco, abre Firefox"):
            self.enviar()
            self.esperar(lambda: not self.escucha.resultados.empty())
            self.assertEqual(self.escucha.pendientes(), [("orden", "abre Firefox")])

    def test_la_peticion_tras_una_llamada_verificada_no_se_vuelve_a_verificar(self):
        with patch("bookos_assistant.activacion.transcribir_pcm", side_effect=["Oye Paco", "Abre Firefox"]):
            self.enviar()
            self.esperar(lambda: not self.escucha.resultados.empty())
            self.assertEqual(self.escucha.pendientes(), [("llamada", "")])
            self.enviar()
            self.esperar(lambda: not self.escucha.resultados.empty())
            self.assertEqual(self.escucha.pendientes(), [("orden", "Abre Firefox")])
            self.assertEqual(self.verificador.similitud.call_count, 1)

    def test_cancelar_durante_la_inferencia_descarta_el_resultado(self):
        iniciada = threading.Event()
        terminar = threading.Event()

        def transcribir(pcm, **opciones):
            iniciada.set()
            terminar.wait(2)
            return "Oye Paco, abre Firefox"

        with patch("bookos_assistant.activacion.transcribir_pcm", side_effect=transcribir):
            self.enviar()
            self.assertTrue(iniciada.wait(2))
            self.escucha.pausar()
            terminar.set()
            self.escucha.detener()
            self.escucha.hilo.join(2)
            self.assertEqual(self.escucha.pendientes(), [])

    def test_los_resultados_encolados_no_sobreviven_a_una_pausa(self):
        self.escucha.resultados.put((self.escucha.generacion, "orden", "Abre Firefox"))
        self.escucha.pausar()
        self.escucha.reanudar()
        self.assertEqual(self.escucha.pendientes(), [])

    def test_una_peticion_en_curso_no_caduca_al_cumplirse_los_seis_segundos(self):
        with patch("bookos_assistant.activacion.transcribir_pcm", side_effect=["Oye Paco", "Abre Firefox"]):
            self.enviar()
            self.esperar(lambda: not self.escucha.resultados.empty())
            self.assertEqual(self.escucha.pendientes(), [("llamada", "")])
            recibir = self.crear_grabador.call_args.kwargs["al_bloque"]
            ahora = time.monotonic() + 7
            recibir(bytes(3200), NivelAudio(ahora, 1000, True))
            with patch("bookos_assistant.activacion.time.monotonic", return_value=ahora):
                self.enviar()
                self.esperar(lambda: not self.escucha.resultados.empty())
                self.assertEqual(self.escucha.pendientes(), [("orden", "Abre Firefox")])

    def test_los_errores_de_captura_se_notifican_sin_ejecutar_ordenes(self):
        with patch("bookos_assistant.activacion.Grabador") as grabador:
            grabador.return_value.iniciar.side_effect = RuntimeError("Sin micrófono")
            self.escucha.pausar()
            self.escucha.reanudar()
            self.esperar(lambda: not self.escucha.resultados.empty())
            self.assertIn("Sin micrófono", self.escucha.pendientes()[0][1])


if __name__ == "__main__":
    unittest.main()
