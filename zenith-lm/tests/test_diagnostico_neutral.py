"""Fixtures ficticios para probar el empaquetado. No forman parte de un reservado real."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from zenith_lm import diagnostico_neutral as n
from zenith_lm.evaluar_bookos import leer_casos


def huella(datos):
    return hashlib.sha256(datos).hexdigest()


class Diagnostico(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raiz = Path(temp.name)
        self.manifiesto = self.raiz / "manifiesto.json"
        self.salida = self.raiz / "fuera"
        self.docs = []
        for idioma, textos in {
            "es": ("Éste es sólo un texto de prueba.\r\nCon acentos.", "Prueba de otra familia."),
            "en": ("This text is just a fixture.\nSecond line.", "An independent fixture."),
        }.items():
            for i, texto in enumerate(textos):
                id_ = f"{idioma}-{i}"
                datos = texto.encode()
                ruta = self.raiz / f"{id_}.txt"
                ruta.write_bytes(datos)
                self.docs.append({"id": id_, "idioma": idioma, "familia": f"fixture-{id_}",
                                  "genero": ["narrativa", "explicativa"][i], "ruta": ruta.name,
                                  "sha256": huella(datos), "origen": "humano_original", "permiso": "mock",
                                  "corte_bytes": datos.index(b" ") + 1 if i == 0 else None})

    def escribir_manifiesto(self):
        datos = json.dumps({"version": 1, "uso": n.USO, "fuera_de_entrenamiento": True,
                            "aprobacion_local": "fixture-prueba", "documentos": self.docs}).encode()
        self.manifiesto.write_bytes(datos)
        return huella(datos)

    def cli(self, extras=(), sha=None):
        args = ["--manifiesto", str(self.manifiesto), "--sha256-manifiesto",
                sha if sha is not None else self.escribir_manifiesto(), "--salida", str(self.salida), *extras]
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            codigo = n.main(args)
        return codigo, out.getvalue(), err.getvalue()

    def test_check_determinista_y_cli_comparten_contrato_con_el_evaluador(self):
        codigo, comprobado, _ = self.cli(["--check"])
        self.assertEqual(codigo, 0)
        self.assertFalse(self.salida.exists())
        codigo, escrito, _ = self.cli()
        self.assertEqual((codigo, escrito), (0, comprobado))
        casos_ruta = self.salida / "casos-neutrales.jsonl"
        casos, sha = leer_casos(casos_ruta)
        self.assertEqual(sha, huella(casos_ruta.read_bytes()))
        self.assertEqual(len([c for c in casos if c["tipo"] == "manual"]), 2)
        self.assertEqual(len([c for c in casos if c["tipo"] == "prosa"]), 4)
        es = next(c for c in casos if c["id"] == "neutral:es-0:prosa")
        self.assertEqual(es["texto"].encode(), (self.raiz / "es-0.txt").read_bytes())
        ref = (self.salida / "referencias-continuacion.jsonl").read_text()
        self.assertNotIn("referencia_real_no_unica", casos_ruta.read_text())
        self.assertIn("es sólo", ref)
        informe = json.loads((self.salida / "informe-neutral.json").read_text())
        self.assertEqual(informe["exclusion"]["estado"], "solo_reserva_declarada_sin_inventario")
        self.assertNotIn("fixture-es-0", escrito)
        self.assertEqual(self.cli()[0], 2)
        self.assertEqual(sha, huella(casos_ruta.read_bytes()))

    def test_hash_o_autoria_no_admisible_impiden_escribir(self):
        self.escribir_manifiesto()
        self.assertIn("huella aprobada", self.cli(sha="0" * 64)[2])
        self.docs[0]["origen"] = "generado_por_gpt"
        self.assertIn("origen humano", self.cli()[2])
        self.assertFalse(self.salida.exists())

    def test_rechaza_familias_duplicadas_y_corte_utf8(self):
        self.docs[0]["corte_bytes"] = 1  # divide la É
        self.assertIn("UTF-8", self.cli()[2])
        self.docs[0]["corte_bytes"] = 5
        self.docs[1]["familia"] = self.docs[0]["familia"]
        self.assertIn("duplicado por familia", self.cli()[2])

    def test_rechaza_enlace_a_documento_externo(self):
        entrada = self.raiz / "en-0.txt"
        with TemporaryDirectory() as d:
            externo = Path(d) / "privado.txt"
            externo.write_bytes(entrada.read_bytes())
            entrada.unlink()
            entrada.symlink_to(externo)
            self.assertIn("enlace apunta fuera", self.cli()[2])
        self.assertFalse(self.salida.exists())

    def test_inventario_conocido_coteja_familia_y_requiere_su_hash(self):
        ruta = self.raiz / "exclusiones.jsonl"
        fila = {"fase": "base", "familia": "externa", "sha256": "a" * 64}
        datos = json.dumps(fila).encode()
        ruta.write_bytes(datos)
        extras = ["--check", "--exclusiones", str(ruta), "--sha256-exclusiones", huella(datos)]
        codigo, out, _ = self.cli(extras)
        self.assertEqual(codigo, 0)
        self.assertEqual(json.loads(out)["exclusion"]["entradas_por_fase"], {"base": 1})
        fila["familia"] = "  FIXTURE-es-0 "
        datos = json.dumps(fila).encode()
        ruta.write_bytes(datos)
        self.assertIn("no reproduce", self.cli(extras)[2])
        extras[-1] = huella(datos)
        self.assertIn("coincide con entrenamiento", self.cli(extras)[2])
        self.assertFalse(self.salida.exists())


if __name__ == "__main__":
    unittest.main()
