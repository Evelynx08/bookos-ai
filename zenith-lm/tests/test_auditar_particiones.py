import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from zenith_data.auditar_particiones import auditar_estados


class AuditoriaParticionesTests(unittest.TestCase):
    def setUp(self):
        temporal = tempfile.TemporaryDirectory()
        self.addCleanup(temporal.cleanup)
        self.raiz = Path(temporal.name)

    def estado(self, nombre, filas):
        """Cada fila fija partición, familia, identidad de texto y estado."""
        origen = self.raiz / nombre
        origen.mkdir()
        with closing(sqlite3.connect(origen / "estado.db")) as db, db:
            db.executescript("""
                CREATE TABLE docs (fuente TEXT, doc TEXT, corpus TEXT,
                    estado TEXT, particion TEXT, familia TEXT);
                CREATE TABLE exactos (huella TEXT PRIMARY KEY, doc TEXT NOT NULL);
            """)
            for n, (particion, familia, texto, estado) in enumerate(filas):
                db.execute(
                    "INSERT INTO docs VALUES (?, ?, 'preentrenamiento', ?, ?, ?)",
                    (nombre, f"libro#{n}", estado, particion, familia),
                )
                if texto is not None:
                    db.execute("INSERT INTO exactos VALUES (?, ?)", (
                        hashlib.sha256(texto.encode()).hexdigest(), f"{nombre}:libro#{n}",
                    ))
        return origen

    def test_detecta_texto_exacto_y_familia_entre_procesos(self):
        en = self.estado("enb0", [
            ("entrenamiento", "a", "mismo texto", "aceptado"),
            ("entrenamiento", "familia común", "versión original", "aceptado"),
        ])
        es = self.estado("esb0", [
            ("validacion", "b", "mismo texto", "aceptado"),
            ("validacion", "familia común", "versión distinta", "aceptado"),
        ])
        r = auditar_estados([en, es])
        self.assertTrue(r["cobertura_completa"])
        self.assertFalse(r["apto_control_exacto"])
        self.assertEqual(r["huellas_exactas_en_ambas_particiones"], 1)
        self.assertEqual(r["familias_en_ambas_particiones"], 1)
        self.assertNotIn("familia común", str(r))

    def test_familia_en_mismo_split_y_no_aceptados_no_cuentan(self):
        uno = self.estado("p?uno", [
            ("entrenamiento", "a", "texto común", "aceptado"),
            ("validacion", "b", "otro texto", "aceptado"),
        ])
        dos = self.estado("dos", [
            ("entrenamiento", "a", "texto común", "aceptado"),
            ("validacion", "a", "rechazado", "rechazado"),
        ])
        antes = (uno / "estado.db").read_bytes()
        r = auditar_estados([dos, uno])
        self.assertTrue(r["apto_control_exacto"])
        self.assertEqual(r["documentos_por_particion"], {"entrenamiento": 2, "validacion": 1})
        self.assertEqual((uno / "estado.db").read_bytes(), antes)

    def test_cobertura_incompleta_no_equivale_a_cero_fugas(self):
        uno = self.estado("uno", [
            ("entrenamiento", "a", None, "aceptado"),
            ("validacion", None, "texto", "aceptado"),
            ("prueba", "a", "otro texto", "aceptado"),
        ])
        r = auditar_estados([uno, self.raiz / "falta"])
        self.assertFalse(r["cobertura_completa"])
        self.assertFalse(r["apto_control_exacto"])
        self.assertEqual(r["estados_faltantes"], 1)
        self.assertEqual(r["documentos_sin_huella_univoca"], 1)
        self.assertEqual(r["documentos_sin_familia"], 1)
        self.assertEqual(r["documentos_con_particion_invalida"], 1)
        self.assertFalse((self.raiz / "falta" / "estado.db").exists())
        self.assertFalse(auditar_estados([])["apto_control_exacto"])

    def test_un_documento_con_dos_huellas_descarta_cobertura(self):
        uno = self.estado("uno", [
            ("entrenamiento", "a", "texto de entrenamiento", "aceptado"),
            ("validacion", "b", "texto de validación", "aceptado"),
        ])
        with closing(sqlite3.connect(uno / "estado.db")) as db, db:
            db.execute("INSERT INTO exactos VALUES (?, ?)", ("f" * 64, "uno:libro#0"))
        r = auditar_estados([uno])
        self.assertFalse(r["apto_control_exacto"])
        self.assertEqual(r["documentos_sin_huella_univoca"], 1)
        self.assertEqual(r["documentos_por_particion"]["entrenamiento"], 1)


if __name__ == "__main__":
    unittest.main()
