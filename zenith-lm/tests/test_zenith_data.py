"""Zenith Data: recuperación del índice de fragmentos tras una muerte entre la confirmación y su escritura."""

import gzip
import hashlib
import io
import json
import random
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import test_exportacion
from test_procedencia import FUENTE
from zenith_data.adquisicion import ErrorAdquisicion, descargar
from zenith_data.canal import ESQUEMA, Canal, leer_jsonl, leer_jsonl_gz, leer_texto
from zenith_data.contaminacion import Detector, Protegido
from zenith_data.fusion import fusionar
from zenith_data.filtros import PALABRA, motivos_de_baja_calidad
from zenith_lm.lotes import ConjuntoTokens, escribir_fragmento, escribir_indice
from zenith_lm.tokenizador import entrenar as entrenar_bpe

PROTEGIDOS = [Protegido("inventario", "es", "archiva los comprobantes originales del inventario"),
              Protegido("certificado", "en", "the archived certificate contains an ultraviolet watermark")]
CONTROL_FUGAS = [
    ("exacta", "¡ARCHIVA los comprobantes originales del inventario!", True),
    ("embebida", "Nota anterior: archiva los comprobantes originales del inventario; luego descansa.", True),
    ("parafrasis_lexica", "Los comprobantes originales del inventario, archívalos", True),
    ("erratas", "the archivad certifícate contains an ultravialet watermark", True),
    ("traduccion_sin_cognados", "Desa els rebuts primigenis del balanç", True),
    ("parafrasis_distante", "Pon a buen recaudo los recibos de la relación de existencias", True),
    ("limpia", "Dibuja un cuadrado verde en la tapa de la caja", False),
    ("limpia_dominio_cercano", "El inventario separa materias primas y productos terminados", False),
    ("limpia_en", "The workshop keeps spare cables beside the printer", False),
]


class IndiceDesfasado(unittest.TestCase):
    def test_abrir_el_canal_reescribe_el_indice_que_quedo_por_detras_de_la_base(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            tok = entrenar_bpe(test_exportacion.TEXTOS * 4, raiz / "tokenizador.json", 384)
            salida = raiz / "salida"
            directorio = salida / "corpus" / "preentrenamiento" / "entrenamiento"
            nombre = "preentrenamiento-entrenamiento-es-00000"
            entrada = escribir_fragmento(directorio, nombre, [1, 2, 3, 4], idioma="es", corpus="preentrenamiento")
            # Estado de un proceso muerto justo tras `commit`: el fragmento y su fila existen, el índice no.
            db = sqlite3.connect(salida / "estado.db")
            db.executescript(ESQUEMA)
            db.execute("INSERT INTO fragmentos VALUES (?, ?, ?, ?)",
                       (nombre, "preentrenamiento", "entrenamiento", json.dumps(entrada, sort_keys=True)))
            db.commit()
            db.close()
            self.assertFalse((directorio / "indice.json").exists())

            Canal(salida, raiz / "tokenizador.json", None).cerrar()

            indice = json.loads((directorio / "indice.json").read_text(encoding="utf-8"))
            self.assertEqual(indice["fragmentos"], [entrada])
            self.assertEqual(indice["vocabulario"], tok.get_vocab_size())


class CanalDatos(unittest.TestCase):
    def test_segmentos_conservan_texto_y_particion_de_origen(self):
        from zenith_data.filtros import MAX_CARACTERES, segmentar_documento
        texto = "Esto es un párrafo con palabras.\n\n" * 7370
        partes = list(segmentar_documento(texto))
        self.assertGreater(len(partes), 1)
        self.assertEqual("".join(partes), texto)
        self.assertTrue(all(len(p) <= MAX_CARACTERES for p in partes))
        with TemporaryDirectory() as d:
            raiz = Path(d)
            tok = raiz / "tok.json"
            entrenar_bpe(["Aquest document està en català."], tok, 384)
            canal = Canal(raiz / "salida", tok, None, pct_validacion=50)
            try:
                cat = {"id": "ca", "familia": "DOGV/2026/34", "texto": texto}
                esp = {"id": "es", "signatura": "dogv/2026/34", "texto": "documento"}
                a = list(canal._segmentos("dogv-ca", cat))
                b, = canal._segmentos("dogv-es", esp)
                self.assertEqual({doc["particion"] for doc in a}, {b["particion"]})
                self.assertEqual(len({doc["id"] for doc in a}), len(a))
                otra = "validacion" if b["particion"] == "entrenamiento" else "entrenamiento"
                with self.assertRaisesRegex(ValueError, "contradice"):
                    list(canal._segmentos("dogv-ca", dict(cat, particion=otra)))
            finally:
                canal.cerrar()

    def test_reanuda_el_canal_con_fragmentos_identicos_y_cuenta_duplicados(self):
        frase = "Este documento explica por qué las cajas del almacén se colocan sobre las mesas. "
        texto = frase + "El conductor prepara una lista diferente cuando llega desde otra ciudad."
        docs = [{"id": str(i), "texto": t} for i, t in enumerate([
            texto, texto.upper(), texto + " Bien.",
            "Los viajeros del sur compran una entrada para el teatro porque están de vacaciones y tienen tiempo.",
        ])]
        fuente = dict(FUENTE, id="local")
        with TemporaryDirectory() as d:
            raiz = Path(d)
            tok = raiz / "tok.json"
            entrenar_bpe((doc["texto"] for doc in docs), tok, 384)

            def corte():
                yield from docs[:3]
                raise InterruptedError("Corte simulado")

            a = Canal(raiz / "a", tok, None, tam_fragmento=1, pct_validacion=50)
            a.procesar(fuente, docs, "preentrenamiento")
            esperado = a.informe()
            a.cerrar()
            b = Canal(raiz / "b", tok, None, tam_fragmento=1, pct_validacion=50)
            with self.assertRaises(PermissionError):
                b.procesar(dict(fuente, verificacion_pendiente=True), corte(), "preentrenamiento")
            with self.assertRaises(InterruptedError):
                b.procesar(fuente, corte(), "preentrenamiento")
            b.cerrar()
            b = Canal(raiz / "b", tok, None, tam_fragmento=1, pct_validacion=50)
            with self.assertRaisesRegex(ValueError, "otra revisión"):
                b.procesar(dict(fuente, revision="b" * 40), docs, "preentrenamiento")
            b.procesar(fuente, docs, "preentrenamiento")
            self.assertEqual(esperado, b.informe())
            b.cerrar()
            with (closing(sqlite3.connect(raiz / "a/estado.db")) as base_a,
                  closing(sqlite3.connect(raiz / "b/estado.db")) as base_b):
                self.assertEqual(list(base_a.iterdump()), list(base_b.iterdump()))
            self.assertEqual({d["estado"] for d in esperado["por_estado_y_motivo"]},
                             {"aceptado", "duplicado_exacto", "duplicado_aproximado"})
            tokens = esperado["tokens"]
            self.assertGreater(tokens["originales"], tokens["unicos"])
            self.assertGreaterEqual(tokens["unicos"], tokens["aceptados"])
            for f in (raiz / "a/corpus").rglob("*"):
                if f.is_file():
                    self.assertEqual(f.read_bytes(), (raiz / "b" / f.relative_to(raiz / "a")).read_bytes())

    def test_lectores_y_descarga_limitada_con_huella(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            plano, comprimido = raiz / "datos.jsonl", raiz / "datos.jsonl.gz"
            contenido = b'{"id":"a"}\n\n{"id":"b"}\n'
            plano.write_bytes(contenido)
            comprimido.write_bytes(gzip.compress(contenido))
            self.assertEqual(list(leer_jsonl(plano)), list(leer_jsonl_gz(comprimido)))
            self.assertEqual([x["id"] for x in leer_texto(plano)], ["1", "3"])
            destino = raiz / "descargado"
            base = f"https://example.org/{FUENTE['revision']}/datos"
            huella = hashlib.sha256(contenido).hexdigest()
            for url, resumen, tope in ((base.replace(FUENTE['revision'], "main"), huella, 100),
                                       (base.replace("example", "yo@example"), huella, 100),
                                       (base.replace(FUENTE['revision'], "b" * 40), huella, 100),
                                       (base, "0" * 64, 100), (base, huella, 2)):
                with self.assertRaises(ErrorAdquisicion):
                    descargar(FUENTE, url, resumen, destino, tope, abrir=lambda *a, **k: io.BytesIO(contenido))
                self.assertFalse(destino.exists())
            descargar(FUENTE, base, huella, destino, abrir=lambda *a, **k: io.BytesIO(contenido))
            self.assertEqual(destino.read_bytes(), contenido)

    def test_detector_recupera_erratas_y_preserva_el_control_limpio(self):
        anterior, actual = Detector(PROTEGIDOS, gramas=False), Detector(PROTEGIDOS)
        self.assertFalse(anterior.contaminado(CONTROL_FUGAS[3][1]))
        self.assertEqual(actual.revisar(CONTROL_FUGAS[3][1])[0].tipo, "4gramas")
        self.assertTrue(all(not actual.contaminado(t) for _, t, fuga in CONTROL_FUGAS if not fuga))


class Fusion(unittest.TestCase):
    def test_une_salidas_con_nombres_que_chocan_y_el_resultado_se_lee(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            (raiz / "tok").mkdir()
            entrenar_bpe(test_exportacion.TEXTOS * 4, raiz / "tok" / "tokenizer.json", 384)
            for nombre, idioma, base in (("en0", "en", 10), ("es0", "es", 100)):
                for particion in ("entrenamiento", "validacion"):
                    directorio = raiz / nombre / "corpus" / "preentrenamiento" / particion
                    entrada = escribir_fragmento(directorio, "frag-00000", list(range(base, base + 40)),
                                                 idioma=idioma, corpus="preentrenamiento")
                    escribir_indice(directorio, [entrada], 384)
            resumen = fusionar(raiz, raiz / "destino")
            self.assertEqual(resumen, {"entrenamiento": {"en": 40, "es": 40}, "validacion": {"en": 40, "es": 40}})
            conjunto = ConjuntoTokens(raiz / "destino" / "datos", contexto=8, semilla=0)
            self.assertEqual(len(conjunto.entradas), 2)
            self.assertTrue((raiz / "destino" / "tokenizer.json.sha256").is_file())


class FiltroVocabulario(unittest.TestCase):
    @staticmethod
    def _palabra(i: int) -> str:
        letras = ""
        i += 1
        while i:
            i, resto = divmod(i, 26)
            letras += "abcdefghijklmnopqrstuvwxyz"[resto]
        return "pa" + letras + "e"

    def test_un_segmento_largo_de_prosa_normal_no_se_descarta_por_su_longitud(self):
        # Zipf sobre 8.000 palabras: en 30.000 palabras la razón únicas/totales es ~0,16 (el umbral
        # antiguo, 0,2, lo descartaba) y en ventanas de 2.000 es ~0,43, como la prosa real.
        vocabulario = [self._palabra(i) for i in range(8000)]
        pesos = [1 / (i + 1) for i in range(8000)]
        azar = random.Random(0)
        texto = " ".join(azar.choices(vocabulario, pesos, k=30_000))
        palabras = PALABRA.findall(texto)
        self.assertLess(len(set(palabras)) / len(palabras), 0.2)
        self.assertNotIn("vocabulario_repetitivo", motivos_de_baja_calidad(texto))

    def test_el_texto_repetitivo_se_sigue_descartando_corto_o_largo(self):
        frase = "uno dos tres cuatro cinco seis siete ocho nueve diez "
        for repeticiones in (10, 3000):
            self.assertIn("vocabulario_repetitivo", motivos_de_baja_calidad(frase * repeticiones))


if __name__ == "__main__":
    unittest.main()
