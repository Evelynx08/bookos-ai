import array
import unittest

import numpy as np

from bookos_assistant.voz import DetectorEnergia, DetectorVoz


class DeteccionDeVoz(unittest.TestCase):
    def test_el_detector_neuronal_descarta_ruido_aunque_tenga_mucha_energia(self):
        detector = DetectorVoz(modelo=lambda muestras: np.zeros(len(muestras) // 512))
        nivel = detector.analizar(array.array("h", [4000] * 1600).tobytes(), 3.5)
        self.assertEqual(nivel.instante, 3.5)
        self.assertEqual(nivel.rms, 4000)
        self.assertFalse(nivel.voz)

    def test_el_detector_neuronal_acepta_voz_suave_sin_exigir_el_umbral_de_energia(self):
        detector = DetectorVoz(modelo=lambda muestras: np.full(len(muestras) // 512, 0.8))
        nivel = detector.analizar(array.array("h", [100] * 1600).tobytes(), 2.0)
        self.assertEqual(nivel.rms, 100)
        self.assertTrue(nivel.voz)

    def test_la_voz_antigua_de_la_ventana_no_renueva_el_ultimo_instante_de_voz(self):
        def probabilidades(muestras):
            resultado = np.ones(len(muestras) // 512)
            resultado[-2:] = 0.0
            return resultado

        detector = DetectorVoz(modelo=probabilidades)
        detector.analizar(array.array("h", [2000] * 15360).tobytes(), 1.0)
        nivel = detector.analizar(array.array("h", [0] * 1024).tobytes(), 2.0)
        self.assertFalse(nivel.voz)

    def test_silero_recibe_pcm_normalizado_y_completa_su_ultimo_bloque(self):
        recibidas = []

        def probabilidades(muestras):
            recibidas.append(muestras.copy())
            return np.zeros(len(muestras) // 512)

        detector = DetectorVoz(modelo=probabilidades)
        detector.analizar(array.array("h", [-32768, 0, 16384]).tobytes(), 1.0)
        self.assertEqual(recibidas[0].dtype, np.float32)
        self.assertEqual(len(recibidas[0]), 512)
        np.testing.assert_array_equal(recibidas[0][:3], [-1.0, 0.0, 0.5])
        self.assertTrue(np.all(recibidas[0][3:] == 0))

    def test_la_ventana_no_crece_con_la_duracion_de_la_captura(self):
        recibidas = []

        def probabilidades(muestras):
            recibidas.append(muestras.copy())
            return np.zeros(len(muestras) // 512)

        detector = DetectorVoz(modelo=probabilidades)
        detector.analizar(array.array("h", [1000] * 16000).tobytes(), 1.0)
        detector.analizar(array.array("h", [2000] * 16000).tobytes(), 2.0)
        self.assertLessEqual(len(recibidas[-1]), 16384)
        np.testing.assert_array_equal(recibidas[-1][-16000:], np.full(16000, 2000 / 32768.0))

    def test_la_alternativa_por_energia_distingue_silencio_y_voz(self):
        detector = DetectorEnergia()
        self.assertFalse(detector.analizar(array.array("h", [0] * 1600).tobytes(), 1.0).voz)
        self.assertTrue(detector.analizar(array.array("h", [1000] * 1600).tobytes(), 2.0).voz)


if __name__ == "__main__":
    unittest.main()
