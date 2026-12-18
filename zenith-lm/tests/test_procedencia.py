import json
import unittest
from pathlib import Path

from zenith_lm.procedencia import ESTADOS, evaluar, exigir_leible, obligaciones

FUENTE = {
    "licencia_coleccion": "ODC-By-1.0", "licencia_contenido": "MIT",
    "evidencia": "https://example.org/licencia", "fecha_evidencia": "2024-01-01",
    "revision": "a" * 40,
}


class Procedencia(unittest.TestCase):
    def test_licencias_separadas_y_evidencia_obligatoria(self):
        base = FUENTE
        for licencia in ("Apache-2.0", "MIT", "CC0-1.0"):
            self.assertEqual(evaluar(dict(base, licencia_contenido=licencia))[0], "aprobada")
        for licencia in ("CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-ND-4.0",
                         "GPL-3.0-only", "Gemma-ToS", "Llama-Community", "ODC-By-1.0"):
            self.assertEqual(evaluar(dict(base, licencia_contenido=licencia))[0], "rechazada")
        # Sin declarar no es incompatible: cuarentena hasta que alguien aporte la licencia.
        self.assertEqual(evaluar(dict(base, licencia_contenido=None))[0], "pendiente")
        self.assertEqual(evaluar(dict(base, licencia_coleccion=None))[0], "pendiente")
        # Una licencia declarada e incompatible sigue siendo un rechazo.
        self.assertEqual(evaluar(dict(base, licencia_coleccion="CC-BY-SA-4.0"))[0], "rechazada")
        self.assertEqual(evaluar(dict(base, fecha_evidencia=""))[0], "rechazada")
        self.assertEqual(evaluar(dict(base, evidencia="https://"))[0], "rechazada")
        self.assertEqual(evaluar(dict(base, evidencia=123))[0], "rechazada")
        for licencia in (None, "ODC-By-1.0", "CC-BY-4.0"):
            self.assertEqual(evaluar(dict(base, tipo="web_rastreada", licencia_contenido=licencia))[0],
                             "pendiente")
        self.assertEqual(evaluar(dict(base, tipo="web_rastreada", licencia_contenido="CC-BY-SA-4.0"))[0],
                         "rechazada")
        self.assertEqual(evaluar(dict(base, licencia_coleccion="LicenseRef-BookOS"))[0], "rechazada")

    def test_cc0_del_contenedor_web_no_autoriza_el_contenido(self):
        fuente = dict(FUENTE, tipo="web_rastreada", licencia_coleccion="CC0-1.0", licencia_contenido=None)
        estado, motivo = evaluar(fuente)
        self.assertEqual(estado, "pendiente")
        self.assertIn("por página", motivo)
        with self.assertRaises(PermissionError):
            exigir_leible(fuente)

    def test_revision_inmutable_obligatoria(self):
        fuente_sin_revision = {k: v for k, v in FUENTE.items() if k != "revision"}
        self.assertIn("commit", evaluar(fuente_sin_revision)[1])
        for revision in (None, "", "main", "latest", "a" * 39):
            with self.subTest(revision=revision):
                self.assertEqual(evaluar(dict(FUENTE, revision=revision))[0], "rechazada")
        self.assertEqual(evaluar(dict(FUENTE, revision="sha256:" + "b" * 64))[0], "aprobada")

    def test_verificacion_pendiente_deja_en_cuarentena_incluso_con_licencia(self):
        for pendiente in (True, "false", None):
            with self.subTest(pendiente=pendiente):
                estado, motivo = evaluar(dict(FUENTE, verificacion_pendiente=pendiente))
                self.assertEqual(estado, "pendiente")
                self.assertIn("verificar", motivo)
                with self.assertRaises(PermissionError):
                    exigir_leible(dict(FUENTE, verificacion_pendiente=pendiente))

    def test_atribucion_obligatoria_para_cc_by_en_ambos_niveles(self):
        for campo in ("licencia_coleccion", "licencia_contenido"):
            fuente = dict(FUENTE, **{campo: "CC-BY-4.0"})
            self.assertEqual(evaluar(fuente)[0], "rechazada")
            for atribucion in (None, " ", 42):
                with self.subTest(campo=campo, atribucion=atribucion):
                    self.assertEqual(evaluar(dict(fuente, atribucion=atribucion))[0], "rechazada")
            fuente = dict(fuente, atribucion="Crédito de la fuente")
            self.assertEqual(evaluar(fuente)[0], "condicionada")
            self.assertEqual(obligaciones(fuente), ["Atribución CC BY 4.0: Crédito de la fuente"])
        self.assertEqual(obligaciones(dict(FUENTE, licencia_contenido="MIT")), [])

    def test_manifiesto_mantiene_aisladas_las_fuentes_no_autorizadas(self):
        fuentes = Path(__file__).resolve().parents[1] / "datos" / "fuentes.json"
        manifiesto = {f["id"]: f for f in json.loads(fuentes.read_text(encoding="utf-8"))}
        estados = {id_fuente: evaluar(f)[0] for id_fuente, f in manifiesto.items()}
        self.assertEqual({i for i, estado in estados.items() if estado == "aprobada"},
                         {"catalog-dogc-ca", "catalog-dogv-ca", "catalog-les-corts-ca"})
        self.assertEqual({i for i, estado in estados.items() if estado == "condicionada"},
                         {"alia-dogv-es", "carpentries-shell-en"})
        # En cuarentena: hay duda sobre los derechos, no una licencia incompatible.
        self.assertEqual({i for i, estado in estados.items() if estado == "pendiente"},
                         {"bookos-acciones-existentes", "fineweb-2-es-ca", "catalog-completo", "lexboe-es",
                          "pressbooks-en", "pg19-en", "tldr-pages", "rust-book-en", "carpentries-otras-lecciones",
                          "kubernetes-docs", "common-pile-cc0-by", "common-pile-doab-cc-by-4"})
        self.assertEqual({i for i, estado in estados.items() if estado == "rechazada"},
                         {"wikipedia-es-ca-en", "archwiki", "mdn-prosa", "fedora-docs", "pro-git"})
        self.assertTrue(set(estados.values()) <= set(ESTADOS))

    def test_el_pipeline_solo_lee_fuentes_aprobadas_o_condicionadas(self):
        for fuente, lee in ((FUENTE, True), (dict(FUENTE, licencia_contenido="CC-BY-4.0", atribucion="x"), True),
                            (dict(FUENTE, tipo="web_rastreada"), False), (dict(FUENTE, revision=None), False)):
            with self.subTest(fuente=fuente):
                if lee:
                    exigir_leible(fuente)
                else:
                    with self.assertRaises(PermissionError):
                        exigir_leible(fuente)
