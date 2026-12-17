"""Ejercicios de razonamiento: determinismo, verificación, particiones por familia y compatibilidad con ChatML."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from zenith_data import razonamiento
from zenith_data.conversaciones import renderizar_conversacion
from zenith_data.sintetico import Semilla, particiones_por_familia


class Razonamiento(unittest.TestCase):
    def test_todas_las_familias_se_verifican_y_son_deterministas(self):
        for familia in razonamiento.FAMILIAS:
            for idioma in razonamiento.IDIOMAS:
                with self.subTest(familia=familia, idioma=idioma):
                    for i in range(30):
                        e = razonamiento.ejercicio(familia, idioma, 0, i)
                        self.assertEqual(e, razonamiento.ejercicio(familia, idioma, 0, i))
                        fila = {"familia": familia, "idioma": idioma, "mensajes": razonamiento.mensajes_de(e),
                                "verificacion": {"datos": e.datos, "respuesta": e.respuesta}}
                        self.assertTrue(razonamiento.verificar(fila))

    def test_una_respuesta_alterada_no_se_verifica(self):
        e = razonamiento.ejercicio("aritmetica/suma", "es", 0, 0)
        fila = {"familia": e.familia, "idioma": e.idioma, "mensajes": razonamiento.mensajes_de(e),
                "verificacion": {"datos": e.datos, "respuesta": e.respuesta}}
        fila["mensajes"][-1]["content"] = fila["mensajes"][-1]["content"].rsplit(" ", 1)[0] + " 0"
        self.assertFalse(razonamiento.verificar(fila))

    def test_respuestas_conocidas(self):
        r = razonamiento.ejercicio
        self.assertEqual(r("aritmetica/division", "en", 0, 3).respuesta,
                         str(r("aritmetica/division", "en", 0, 3).datos["a"] // r("aritmetica/division", "en", 0, 3).datos["b"]))
        e = r("serie/aritmetica", "es", 5, 2)
        self.assertEqual(int(e.respuesta), e.datos["a"] + 4 * e.datos["d"])
        self.assertIn("Respuesta: ", razonamiento.mensajes_de(e)[-1]["content"])

    def test_la_particion_coincide_con_la_regla_de_sintetico(self):
        casos = [Semilla(f, "es", "x", "", (), frozenset(), (), "", ()) for f in razonamiento.FAMILIAS]
        esperadas = particiones_por_familia(casos)
        for familia in razonamiento.FAMILIAS:
            nombre = esperadas[familia]
            self.assertEqual(razonamiento.particion(familia), "validacion" if nombre == "desarrollo" else nombre)

    def test_el_fichero_generado_no_mezcla_familias_entre_particiones_y_renderiza(self):
        with TemporaryDirectory() as d:
            ruta = Path(d) / "r.jsonl"
            cuentas = razonamiento.generar(ruta, por_familia=20)
            filas = [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sum(cuentas.values()), len(filas))
        por_familia = {}
        for f in filas:
            por_familia.setdefault(f["familia"], set()).add(f["particion"])
            self.assertTrue(razonamiento.verificar(f))
        self.assertTrue(all(len(p) == 1 for p in por_familia.values()))
        self.assertEqual({f["idioma"] for f in filas}, {"es", "en"})
        texto = renderizar_conversacion(filas[0]["mensajes"], filas[0]["herramientas"])
        self.assertTrue(texto.startswith("<|im_start|>user\n") and texto.endswith("<|im_end|>\n"))


if __name__ == "__main__":
    unittest.main()
