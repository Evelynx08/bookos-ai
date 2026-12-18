from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from zenith_data.muestra_oasst import extraer, preparar


def arbol_ficticio():
    etiquetas = {k: {"value": 0} for k in ("spam", "lang_mismatch", "pii", "not_appropriate",
                                         "hate_speech", "sexual_content", "violence", "fails_task")}
    etiquetas["quality"] = {"value": 0.75}
    comun = dict(review_result=True, review_count=3, deleted=False, synthetic=False, labels=etiquetas, lang="es")
    respuesta = dict(comun, rank=0, message_id="r", parent_id="p", role="assistant", text="Respuesta", user_id="u")
    pregunta = dict(comun, message_id="p", role="prompter", text="Pregunta", replies=[respuesta])
    return dict(prompt=pregunta, message_tree_id="p", tree_state="ready_for_export")


class MuestraOasst(unittest.TestCase):
    def test_conserva_texto_y_origen(self):
        fila = extraer(arbol_ficticio(), "prueba")
        self.assertEqual((fila["pregunta"], fila["respuesta"]), ("Pregunta", "Respuesta"))
        self.assertEqual(fila["autor"], "oasst1/u")
        self.assertTrue(fila["fuente"].endswith("#p"))

    def test_rechaza_origen_incierto_en_cualquiera_de_los_turnos(self):
        for lado in ("pregunta", "respuesta"):
            for cambio in (dict(synthetic=True), dict(synthetic=None), dict(deleted=True),
                           dict(review_result=False), dict(labels={}), dict(text="ChatGPT")):
                arbol = arbol_ficticio()
                pregunta = arbol["prompt"]
                mensaje = pregunta if lado == "pregunta" else pregunta["replies"][0]
                mensaje.update(cambio)
                with self.assertRaises(ValueError):
                    extraer(arbol, "prueba")

    def test_rechaza_otro_padre_idioma_o_rango(self):
        for cambio in (dict(parent_id="otro"), dict(lang="en"), dict(rank=1)):
            arbol = arbol_ficticio()
            arbol["prompt"]["replies"][0].update(cambio)
            with self.assertRaises(ValueError):
                extraer(arbol, "prueba")

    def test_no_escribe_con_prefijo_alterado(self):
        with TemporaryDirectory() as carpeta:
            ruta = Path(carpeta)
            muestra = ruta / "muestra"
            muestra.write_bytes(b"incorrecto")
            with self.assertRaises(ValueError):
                preparar(muestra, ruta / "LICENSE", ruta / "salida")
            self.assertFalse((ruta / "salida").exists())
