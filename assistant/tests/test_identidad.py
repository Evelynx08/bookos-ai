import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from bookos_assistant.identidad import (
    ErrorIdentidad, Identidad, VerificadorVoz, extraer_orden, ruta_configuracion, validar_nombre,
)


def vector(indice=0):
    datos = [0.0] * 192
    datos[indice] = 1.0
    return datos


class NombreDeActivacion(unittest.TestCase):
    def test_admite_los_nombres_personalizados_y_las_dos_llamadas(self):
        for nombre in ("Zenith", "Jarvis", "Paco", "GPT", "María Sol"):
            for llamada in ("Oye", "Okey", "Okay", "Ok"):
                with self.subTest(nombre=nombre, llamada=llamada):
                    self.assertEqual(extraer_orden(f"¡{llamada} {nombre}, abre Firefox!", nombre), "abre Firefox!")

    def test_una_llamada_sin_orden_abre_el_turno(self):
        self.assertEqual(extraer_orden("Oye Paco.", "Paco"), "")

    def test_admite_las_transcripciones_habituales_de_zenith_y_gpt(self):
        self.assertEqual(extraer_orden("Oye cenit, abre Firefox", "Zenith"), "abre Firefox")
        self.assertEqual(extraer_orden("Hola Zenith, esta es mi voz", "Zenith"), "esta es mi voz")
        self.assertIsNone(extraer_orden("Hola, ¿qué tal con Zenith?", "Zenith"))
        self.assertEqual(extraer_orden("Okey ge pe te, abre Firefox", "GPT"), "abre Firefox")
        self.assertEqual(extraer_orden("Oye G. P. T., abre Firefox", "GPT"), "abre Firefox")

    def test_no_despierta_por_nombres_parecidos_ni_menciones_en_una_conversacion(self):
        for texto in ("Oye Pacorro, abre Firefox", "Le dije oye Paco", "Paco, abre Firefox", "Oye hola Paco", "Oye Jarvis, abre Firefox"):
            with self.subTest(texto=texto):
                self.assertIsNone(extraer_orden(texto, "Paco"))

    def test_valida_el_nombre_antes_de_guardarlo(self):
        self.assertEqual(validar_nombre("  María   Sol  "), "María Sol")
        for nombre in ("", "a", "Oye", "OK", "Paco; abre Firefox", "x" * 25):
            with self.subTest(nombre=nombre), self.assertRaises(ErrorIdentidad):
                validar_nombre(nombre)


class PerfilPersistente(unittest.TestCase):
    def setUp(self):
        self.carpeta = tempfile.TemporaryDirectory()
        self.addCleanup(self.carpeta.cleanup)
        entorno = patch.dict(os.environ, {"XDG_CONFIG_HOME": self.carpeta.name})
        entorno.start()
        self.addCleanup(entorno.stop)

    def test_no_hay_escucha_automatica_sin_configuracion(self):
        self.assertEqual(Identidad.cargar(), Identidad())

    def test_guarda_el_nombre_y_el_perfil_sin_audio_y_con_permisos_privados(self):
        identidad = Identidad("Paco", True, [vector()] * 3)
        identidad.guardar()
        self.assertEqual(Identidad.cargar(), identidad)
        self.assertEqual(stat.S_IMODE(ruta_configuracion().stat().st_mode), 0o600)
        self.assertEqual(list(ruta_configuracion().parent.iterdir()), [ruta_configuracion()])

    def test_no_sobrescribe_el_perfil_anterior_si_falla_el_guardado(self):
        Identidad("Paco").guardar()
        with patch("bookos_assistant.identidad.json.dump", side_effect=OSError("Disco lleno")):
            with self.assertRaises(OSError):
                Identidad("Jarvis").guardar()
        self.assertEqual(Identidad.cargar().nombre, "Paco")
        self.assertEqual(len(list(ruta_configuracion().parent.iterdir())), 1)

    def test_un_perfil_danado_o_de_otro_modelo_no_habilita_la_escucha(self):
        for cambio in ({"modelo_sha256": "otro"}, {"muestras": [[0.0] * 192] * 3},
                       {"muestras": []}, {"activacion": "sí"}, {"muestras": [vector()] * 2}):
            with self.subTest(cambio=cambio):
                Identidad("Paco", True, [vector()] * 3).guardar()
                datos = json.loads(ruta_configuracion().read_text())
                datos.update(cambio)
                ruta_configuracion().write_text(json.dumps(datos))
                with self.assertRaises(ErrorIdentidad):
                    Identidad.cargar()

    def test_un_perfil_del_metodo_anterior_pide_volver_a_registrar(self):
        Identidad("Paco", True, [vector()] * 3).guardar()
        datos = json.loads(ruta_configuracion().read_text())
        datos["version"] = 1
        ruta_configuracion().write_text(json.dumps(datos))
        with self.assertRaisesRegex(ErrorIdentidad, "Vuelve a registrar"):
            Identidad.cargar()

    def test_no_permite_activar_la_escucha_sin_registrar_tres_muestras(self):
        with self.assertRaises(ErrorIdentidad):
            Identidad("Paco", True).guardar()

    def test_un_nombre_de_tipo_incorrecto_no_hace_caer_el_servicio(self):
        Identidad("Paco").guardar()
        datos = json.loads(ruta_configuracion().read_text())
        datos["nombre"] = 123
        ruta_configuracion().write_text(json.dumps(datos))
        with self.assertRaises(ErrorIdentidad):
            Identidad.cargar()


class VerificacionDeHablante(unittest.TestCase):
    def setUp(self):
        self.verificador = VerificadorVoz.__new__(VerificadorVoz)
        self.verificador.perfil = np.asarray(vector(), dtype=np.float32)
        self.verificador.extraer = Mock(return_value=vector())

    def test_acepta_una_voz_que_coincide_y_rechaza_la_ajena(self):
        self.assertTrue(self.verificador.verificar(bytes(64000)))
        self.verificador.extraer.return_value = vector(1)
        self.assertFalse(self.verificador.verificar(bytes(64000)))

    def test_no_acepta_un_cambio_de_hablante_al_final_de_una_orden_larga(self):
        self.verificador.extraer.side_effect = [vector(), vector(1)]
        self.assertFalse(self.verificador.verificar(bytes(256000)))
        self.assertEqual(self.verificador.extraer.call_count, 2)

    def test_el_registro_rechaza_muestras_de_voces_distintas(self):
        with self.assertRaises(ErrorIdentidad):
            VerificadorVoz.comprobar_registro([vector(), vector(1), vector()])

    def test_el_registro_no_acepta_vectores_invalidos(self):
        for datos in ([float("nan")] * 192, [0.0] * 192):
            with self.subTest(datos=datos[:1]), self.assertRaises(ErrorIdentidad):
                VerificadorVoz.comprobar_registro([datos])

    def test_no_se_abre_un_modelo_cuya_huella_no_coincide(self):
        with tempfile.NamedTemporaryFile() as archivo:
            with self.assertRaisesRegex(ErrorIdentidad, "dañado"):
                VerificadorVoz([], Path(archivo.name))


if __name__ == "__main__":
    unittest.main()
