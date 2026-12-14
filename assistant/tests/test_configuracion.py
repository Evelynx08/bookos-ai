import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import QCoreApplication, QThreadPool

from bookos_assistant.configuracion import Configuracion, Registro
from bookos_assistant.identidad import ErrorIdentidad, Identidad, ruta_configuracion
from bookos_assistant.voz import NivelAudio


def muestra():
    return [1.0] + [0.0] * 191


def perfil():
    return [muestra() for _ in range(3)]


class ZenithDePrueba:
    """Lo que Configuracion usa de Zenith, sin D-Bus ni modelos."""

    def __init__(self, identidad=None, primera_vez=True):
        self.identidad = identidad or Identidad()
        self.primera_vez = primera_vez
        self.error_identidad = ""
        self.error_escucha = ""
        self.activacion = None
        self.cerrar = Mock()
        self._reanudar_activacion = Mock()

    def _aplicar_identidad(self, identidad):
        self.identidad = identidad
        self.primera_vez = False


class RegistroDesdeAjustes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.aplicacion = QCoreApplication.instance() or QCoreApplication([])

    def setUp(self):
        self.carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(self.carpeta.cleanup)
        entorno = patch.dict(os.environ, {"XDG_CONFIG_HOME": self.carpeta.name, "XDG_DATA_HOME": self.carpeta.name})
        entorno.start()
        self.addCleanup(entorno.stop)
        for nombre, valor in (("microfono_silenciado", False), ("identidad_preparada", True)):
            parche = patch(f"bookos_assistant.configuracion.{nombre}", return_value=valor)
            setattr(self, nombre, parche.start())
            self.addCleanup(parche.stop)
        parche = patch("bookos_assistant.configuracion.VerificadorVoz")
        self.Verificador = parche.start()
        self.addCleanup(parche.stop)
        self.zenith = ZenithDePrueba()
        self.config = Configuracion(self.zenith)
        self.addCleanup(self.config.detener)

    def esperar(self):
        self.assertTrue(QThreadPool.globalInstance().waitForDone(2000))
        self.aplicacion.processEvents()

    def empezar(self, nombre="Paco"):
        estado = json.loads(self.config.StartEnrollment(nombre, ""))
        self.assertTrue(estado["ok"], estado)
        self.esperar()

    def en_revision(self, nombre="Paco"):
        self.empezar(nombre)
        r = self.config.registro
        r.tomas, r.fase = perfil(), "revision"

    def grabar_toma(self, reconocido="Oye Paco, esta es mi voz", segundos_voz=3.0):
        carpeta = Path(self.carpeta.name) / "voz.wav"
        with wave.open(str(carpeta), "wb") as salida:
            salida.setnchannels(1)
            salida.setsampwidth(2)
            salida.setframerate(16000)
            salida.writeframes(bytes(96000))
        grabador = Mock()
        grabador.detener.return_value = carpeta
        self.config.grabador = grabador
        self.config.registro.fase = "grabando"
        self.config.segundos_voz = segundos_voz
        self.config.verificador = Mock()
        self.config.verificador.extraer.return_value = muestra()
        with patch("bookos_assistant.configuracion.transcribir", return_value=reconocido) as transcribir:
            self.config.FinishTake()
            self.esperar()
        return grabador, transcribir

    # ── Primera vez ───────────────────────────────────────────────────────

    def test_la_primera_vez_propone_zenith_sin_perfil_ni_escucha(self):
        estado = json.loads(self.config.GetState())
        self.assertTrue(estado["primera_vez"])
        self.assertEqual(estado["nombre"], "Zenith")
        self.assertFalse(estado["perfil"])
        self.assertEqual(estado["escucha"], "apagada")
        self.assertIsNone(estado["registro"])

    def test_un_nombre_invalido_no_empieza_el_registro(self):
        respuesta = json.loads(self.config.StartEnrollment("a", ""))
        self.assertFalse(respuesta["ok"])
        self.assertIn("2 a 24", respuesta["error"])
        self.assertIsNone(self.config.registro)
        self.zenith.cerrar.assert_not_called()

    def test_las_frases_llevan_el_nombre_elegido(self):
        self.empezar("Jarvis")
        estado = json.loads(self.config.estado_json())
        self.assertEqual(len(estado["registro"]["frases"]), 3)
        self.assertTrue(all("Jarvis" in frase for frase in estado["registro"]["frases"]))
        self.assertEqual(estado["registro"]["fase"], "lista")

    def test_empezar_cierra_la_isla_antes_de_abrir_el_micro(self):
        self.empezar()
        self.zenith.cerrar.assert_called_once()
        self.zenith._reanudar_activacion.assert_not_called()

    def test_sin_modelo_espera_permiso_antes_de_descargar(self):
        self.identidad_preparada.return_value = False
        with patch("bookos_assistant.configuracion.preparar_identidad") as preparar:
            self.empezar()
            self.assertEqual(self.config.registro.fase, "preparar")
            preparar.assert_not_called()
            self.config.PrepareModel()
            self.esperar()
        preparar.assert_called_once()
        self.assertEqual(self.config.registro.fase, "lista")

    def test_un_fallo_de_descarga_permite_reintentar(self):
        self.identidad_preparada.return_value = False
        self.empezar()
        with patch("bookos_assistant.configuracion.preparar_identidad", side_effect=OSError("Sin red")):
            self.config.PrepareModel()
            self.esperar()
        self.assertEqual(self.config.registro.fase, "preparar")
        self.assertIn("conexión a Internet", self.config.registro.error)

    # ── Micrófono y grabación ─────────────────────────────────────────────

    def test_un_microfono_silenciado_no_se_activa_automaticamente(self):
        self.empezar()
        self.microfono_silenciado.return_value = True
        with patch("bookos_assistant.configuracion.Grabador") as grabador, \
                patch("bookos_assistant.configuracion.activar_microfono") as activar:
            respuesta = json.loads(self.config.RecordTake())
        grabador.assert_not_called()
        activar.assert_not_called()
        self.assertFalse(respuesta["ok"])
        self.assertIn("silenciado", respuesta["error"])
        self.assertEqual(self.config.registro.fase, "lista")

    def test_silenciar_mientras_graba_descarta_la_toma(self):
        self.empezar()
        with patch("bookos_assistant.configuracion.Grabador") as grabador:
            self.config.RecordTake()
        self.microfono_silenciado.return_value = True
        self.config._vigilar_microfono()
        grabador.return_value.cancelar.assert_called_once()
        self.assertEqual(self.config.registro.fase, "lista")
        self.assertTrue(json.loads(self.config.estado_json())["microfono_silenciado"])

    def test_activar_el_microfono_solo_a_peticion(self):
        self.empezar()
        with patch("bookos_assistant.configuracion.activar_microfono") as activar:
            self.config.UnmuteMicrophone()
        activar.assert_called_once()

    def test_un_error_al_abrir_el_microfono_vuelve_con_el_motivo(self):
        from bookos_assistant.stt import ErrorTranscripcion

        self.empezar()
        with patch("bookos_assistant.configuracion.Grabador") as grabador:
            grabador.return_value.iniciar.side_effect = ErrorTranscripcion("No se pudo abrir el micrófono: x")
            respuesta = json.loads(self.config.RecordTake())
        self.assertFalse(respuesta["ok"])
        grabador.return_value.limpiar.assert_called_once()
        self.assertIsNone(self.config.grabador)

    def test_sin_voz_termina_con_instrucciones(self):
        self.empezar()
        with patch("bookos_assistant.configuracion.Grabador") as grabador:
            grabador.return_value.niveles.return_value = []
            self.config.RecordTake()
            self.config.inicio -= 7
            self.config._vigilar_grabacion()
        grabador.return_value.cancelar.assert_called_once()
        self.assertEqual(self.config.registro.fase, "lista")
        self.assertIn("No te he oído", self.config.registro.error)

    def test_los_segundos_de_voz_son_tiempo_real_no_bloques(self):
        self.empezar()
        with patch("bookos_assistant.configuracion.Grabador") as grabador:
            self.config.RecordTake()
            ahora = self.config.inicio
            # Diez bloques de 65 ms, como los medidos en la tubería de pw-record.
            grabador.return_value.niveles.return_value = [
                NivelAudio(ahora + i * 0.065, 3000, True) for i in range(10)
            ]
            self.config._vigilar_grabacion()
        self.assertAlmostEqual(self.config.segundos_voz, 9 * 0.065, places=3)

    def test_un_golpe_antes_de_hablar_no_corta_la_toma(self):
        self.empezar()
        with patch("bookos_assistant.configuracion.Grabador") as grabador:
            self.config.RecordTake()
            ahora = self.config.inicio
            # Un golpe de 0,3 s al pulsar «Grabar», antes de empezar a hablar.
            grabador.return_value.niveles.return_value = [
                NivelAudio(ahora + i * 0.065, 3000, True) for i in range(5)
            ]
            self.config._vigilar_grabacion()
            grabador.return_value.niveles.return_value = []
            self.config.ultima_voz -= 2
            self.config._vigilar_grabacion()
        self.assertEqual(self.config.registro.fase, "grabando")

    def test_el_nivel_se_publica_sin_salir_de_la_grabacion(self):
        self.empezar()
        recibido = []
        self.config.StateChanged.connect(recibido.append)
        with patch("bookos_assistant.configuracion.Grabador") as grabador:
            self.config.RecordTake()
            grabador.return_value.niveles.return_value = [NivelAudio(self.config.inicio, 4000, True)]
            self.config._vigilar_grabacion()
        estado = json.loads(recibido[-1])["registro"]
        self.assertEqual(estado["fase"], "grabando")
        self.assertGreater(estado["nivel"], 0)

    # ── Tomas ─────────────────────────────────────────────────────────────

    def test_una_toma_valida_avanza_y_borra_el_audio(self):
        self.empezar()
        grabador, transcribir = self.grabar_toma()
        self.assertEqual(self.config.registro.toma, 1)
        self.assertEqual(self.config.registro.fase, "lista")
        transcribir.assert_called_once()
        self.assertEqual(transcribir.call_args.kwargs, {"nombre_asistente": "Paco"})
        grabador.limpiar.assert_called_once()
        self.assertEqual(Identidad.cargar().muestras, [])

    def test_una_toma_corta_se_rechaza_y_se_puede_repetir(self):
        self.empezar()
        grabador, _ = self.grabar_toma(segundos_voz=0.3)
        r = self.config.registro
        self.assertEqual((r.fase, r.toma, r.tomas[0]), ("lista", 0, None))
        self.assertIn("demasiado corta", r.error)
        grabador.limpiar.assert_called_once()

    def test_si_no_oye_el_nombre_dice_lo_que_entendio(self):
        self.empezar()
        self.grabar_toma(reconocido="Oye Taco, esta es mi voz")
        r = self.config.registro
        self.assertIsNone(r.tomas[0])
        self.assertEqual(r.oido, "Oye Taco, esta es mi voz")
        self.assertIn("mi nombre", r.error)

    def test_una_voz_distinta_no_entra_en_el_perfil(self):
        self.empezar()
        self.config.registro.tomas[0] = muestra()
        self.config.registro.toma = 1
        with patch("bookos_assistant.configuracion.VerificadorVoz.comprobar_registro",
                   side_effect=ErrorIdentidad("Las grabaciones no coinciden.")):
            self.grabar_toma()
        r = self.config.registro
        self.assertEqual((r.toma, r.tomas[1]), (1, None))
        self.assertIn("no coinciden", r.error)

    def test_la_tercera_toma_lleva_a_revision_sin_guardar(self):
        self.empezar()
        for _ in range(3):
            self.grabar_toma()
        self.assertEqual(self.config.registro.fase, "revision")
        self.assertEqual(Identidad.cargar().muestras, [])

    def test_repetir_cualquier_toma_la_vacia_y_vuelve_a_ella(self):
        self.en_revision()
        self.config.RepeatTake(1)
        r = self.config.registro
        self.assertEqual((r.fase, r.toma, r.tomas[1]), ("lista", 1, None))
        self.assertIsNotNone(r.tomas[0])
        self.assertFalse(json.loads(self.config.SaveEnrollment())["ok"])

    def test_cancelar_la_toma_mientras_comprueba_ignora_el_resultado(self):
        self.empezar()
        self.config.verificador = Mock()
        grabador = Mock()
        self.config.grabador = grabador
        self.config.registro.fase = "grabando"
        self.config.segundos_voz = 3.0
        grabador.detener.side_effect = ErrorIdentidad("tarde")
        self.config.FinishTake()
        self.config.CancelTake()
        self.esperar()
        r = self.config.registro
        self.assertEqual((r.fase, r.error), ("lista", ""))
        self.assertFalse(self.config.pendientes)

    # ── Cancelar y guardar ────────────────────────────────────────────────

    def test_cancelar_deja_el_perfil_anterior_y_reanuda_la_escucha(self):
        anterior = Identidad("Paco", True, perfil())
        anterior.guardar()
        self.zenith.identidad = anterior
        self.zenith.primera_vez = False
        self.empezar()
        self.config.registro.tomas[0] = [0.0, 1.0] + [0.0] * 190
        with patch("bookos_assistant.configuracion.Grabador"):
            self.config.RecordTake()
        grabador = self.config.grabador
        self.config.CancelEnrollment()
        grabador.cancelar.assert_called_once()
        self.assertIsNone(self.config.registro)
        self.assertEqual(Identidad.cargar().muestras, perfil())
        self.assertTrue(Identidad.cargar().activacion)
        self.zenith._reanudar_activacion.assert_called()

    def test_un_resultado_tardio_tras_cancelar_no_toca_nada(self):
        self.empezar()
        recibido = Mock()
        self.config._trabajar(lambda: "tarde", recibido, Mock())
        self.config.CancelEnrollment()
        self.esperar()
        recibido.assert_not_called()
        self.assertFalse(self.config.pendientes)

    def test_guardar_no_activa_la_escucha(self):
        self.en_revision()
        estado = json.loads(self.config.SaveEnrollment())
        self.assertTrue(estado["perfil"])
        self.assertFalse(estado["activacion"])
        self.assertEqual(estado["escucha"], "apagada")
        self.assertIsNone(estado["registro"])
        guardada = Identidad.cargar()
        self.assertEqual((guardada.nombre, guardada.activacion, len(guardada.muestras)), ("Paco", False, 3))

    def test_volver_a_registrar_no_apaga_lo_que_estaba_encendido(self):
        anterior = Identidad("Paco", True, perfil())
        anterior.guardar()
        self.zenith.identidad = anterior
        self.zenith.primera_vez = False
        self.en_revision()
        self.config.SaveEnrollment()
        self.assertTrue(Identidad.cargar().activacion)

    # ── Interruptor y nombre ──────────────────────────────────────────────

    def test_el_interruptor_exige_un_perfil_valido(self):
        respuesta = json.loads(self.config.SetListening(True))
        self.assertFalse(respuesta["ok"])
        self.assertIn("tres muestras", respuesta["error"])
        self.assertFalse(ruta_configuracion().exists())

    def test_un_perfil_danado_no_deja_activar(self):
        self.zenith.identidad = Identidad("Paco", False, perfil())
        self.zenith.error_identidad = "No se puede utilizar tu perfil de voz."
        self.assertFalse(json.loads(self.config.SetListening(True))["ok"])

    def test_el_interruptor_activa_y_apaga_con_perfil(self):
        self.zenith.identidad = Identidad("Paco", False, perfil())
        self.zenith.primera_vez = False
        self.assertTrue(json.loads(self.config.SetListening(True))["activacion"])
        self.assertTrue(Identidad.cargar().activacion)
        self.assertFalse(json.loads(self.config.SetListening(False))["activacion"])
        self.assertFalse(Identidad.cargar().activacion)

    def test_cambiar_el_nombre_conserva_la_voz_y_la_escucha(self):
        self.zenith.identidad = Identidad("Paco", True, perfil())
        self.zenith.primera_vez = False
        estado = json.loads(self.config.SetName("Jarvis"))
        self.assertEqual(estado["nombre"], "Jarvis")
        guardada = Identidad.cargar()
        self.assertEqual((guardada.nombre, guardada.activacion, len(guardada.muestras)), ("Jarvis", True, 3))

    def test_durante_el_registro_no_se_cambia_ni_nombre_ni_escucha(self):
        self.en_revision()
        self.assertFalse(json.loads(self.config.SetName("Otro"))["ok"])
        self.assertFalse(json.loads(self.config.SetListening(True))["ok"])

    # ── Estado real de la escucha ─────────────────────────────────────────

    def test_el_estado_de_escucha_refleja_lo_que_pasa(self):
        z = self.zenith
        z.identidad = Identidad("Paco", True, perfil())
        z.primera_vez = False
        self.assertEqual(self.config.estado()["escucha"], "preparando")
        z.activacion = SimpleNamespace(habilitada=Mock(is_set=Mock(return_value=True)))
        self.assertEqual(self.config.estado()["escucha"], "activa")
        z.activacion.habilitada.is_set.return_value = False
        self.assertEqual(self.config.estado()["escucha"], "pausada")
        self.config.silenciado = True
        self.assertEqual(self.config.estado()["escucha"], "silenciada")
        self.config.silenciado = False
        self.config.registro = Registro("Paco", "lista")
        self.assertEqual(self.config.estado()["escucha"], "pausada")
        self.config.registro = None
        z.error_escucha = "Falta el modelo"
        self.assertEqual(self.config.estado()["escucha"], "error")

    def test_detener_con_registro_cierra_el_microfono(self):
        self.empezar()
        with patch("bookos_assistant.configuracion.Grabador") as grabador:
            self.config.RecordTake()
        self.config.detener()
        grabador.return_value.cancelar.assert_called_once()
        self.assertIsNone(self.config.registro)


if __name__ == "__main__":
    unittest.main()
