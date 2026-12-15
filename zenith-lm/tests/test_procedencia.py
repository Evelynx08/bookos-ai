import json
import unittest
from pathlib import Path

from zenith_lm.procedencia import evaluar

FUENTE = {
    "licencia_coleccion": "ODC-By-1.0", "licencia_contenido": "MIT",
    "evidencia": "https://example.org/licencia", "fecha_evidencia": "2024-01-01",
    "revision": "a" * 40,
}


class Procedencia(unittest.TestCase):
    def test_licencias_separadas_y_evidencia_obligatoria(self):
        base = FUENTE
        for licencia in ("Apache-2.0", "MIT", "CC0-1.0"):
            self.assertEqual(evaluar(dict(base, licencia_contenido=licencia))[0], "apta")
        for licencia in (None, "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-ND-4.0",
                         "GPL-3.0-only", "Gemma-ToS", "Llama-Community", "ODC-By-1.0"):
            self.assertEqual(evaluar(dict(base, licencia_contenido=licencia))[0], "rechazada")
        self.assertEqual(evaluar(dict(base, fecha_evidencia=""))[0], "rechazada")
        self.assertEqual(evaluar(dict(base, evidencia="https://"))[0], "rechazada")
        self.assertEqual(evaluar(dict(base, evidencia=123))[0], "rechazada")
        for licencia in (None, "ODC-By-1.0", "CC-BY-4.0"):
            self.assertEqual(evaluar(dict(base, tipo="web_rastreada", licencia_contenido=licencia))[0],
                             "requiere_decision")
        self.assertEqual(evaluar(dict(base, tipo="web_rastreada", licencia_contenido="CC-BY-SA-4.0"))[0],
                         "rechazada")
        self.assertEqual(evaluar(dict(base, licencia_coleccion="LicenseRef-BookOS"))[0], "rechazada")

    def test_revision_inmutable_obligatoria(self):
        fuente_sin_revision = {k: v for k, v in FUENTE.items() if k != "revision"}
        self.assertIn("commit", evaluar(fuente_sin_revision)[1])
        for revision in (None, "", "main", "latest", "a" * 39):
            with self.subTest(revision=revision):
                self.assertEqual(evaluar(dict(FUENTE, revision=revision))[0], "rechazada")
        self.assertEqual(evaluar(dict(FUENTE, revision="sha256:" + "b" * 64))[0], "apta")

    def test_verificacion_pendiente_bloquea_incluso_con_licencia(self):
        for pendiente in (True, "false", None):
            with self.subTest(pendiente=pendiente):
                estado, motivo = evaluar(dict(FUENTE, verificacion_pendiente=pendiente))
                self.assertEqual(estado, "rechazada")
                self.assertIn("verificar", motivo)

    def test_atribucion_obligatoria_para_cc_by_en_ambos_niveles(self):
        for campo in ("licencia_coleccion", "licencia_contenido"):
            fuente = dict(FUENTE, **{campo: "CC-BY-4.0"})
            self.assertEqual(evaluar(fuente)[0], "rechazada")
            for atribucion in (None, " ", 42):
                with self.subTest(campo=campo, atribucion=atribucion):
                    self.assertEqual(evaluar(dict(fuente, atribucion=atribucion))[0], "rechazada")
            self.assertEqual(evaluar(dict(fuente, atribucion="Crédito de la fuente"))[0], "apta")

    def test_manifiesto_mantiene_aisladas_las_fuentes_no_autorizadas(self):
        fuentes = Path(__file__).resolve().parents[1] / "datos" / "fuentes.json"
        estados = {f["id"]: evaluar(f)[0] for f in json.loads(fuentes.read_text(encoding="utf-8"))}
        self.assertEqual({id_fuente for id_fuente, estado in estados.items() if estado == "apta"}, {
            "catalog-dogc-ca", "catalog-dogv-ca", "catalog-les-corts-ca", "alia-dogv-es", "carpentries-shell-en",
        })
        self.assertEqual(estados["bookos-acciones-existentes"], "rechazada")
        self.assertEqual(estados["fineweb-2-es-ca"], "requiere_decision")
