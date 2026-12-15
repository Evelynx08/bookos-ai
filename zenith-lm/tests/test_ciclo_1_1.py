"""Pruebas específicas del Ciclo 1.1: idioma detallado, E5 local, detección semántica y canal."""

from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from test_procedencia import FUENTE
from test_profesores import SIMULADA
from test_zenith_data import CONTROL_FUGAS, PROTEGIDOS
from zenith_bench.casos import banco
from zenith_data import filtros
from zenith_data.canal import Canal
from zenith_data.contaminacion import (
    CSLS_MIN_FAMILIAS,
    Detector,
    Protegido,
    _tramos_semanticos,
)
from zenith_data.filtros import (
    ESTADOS_IDIOMA,
    IDIOMAS_OBJETIVO,
    ResultadoIdioma,
    analizar_idioma,
    identificar_idioma,
)
from zenith_data.profesores import ProfesorSimulado
from zenith_data.semantico import (
    RECURSO_E5_DIR,
    RECURSO_E5_LICENCIA,
    RECURSO_E5_MODELO,
    RECURSO_E5_REVISION,
    codificador_e5_local,
    verificar_recurso_e5,
)
from zenith_data.sintetico import generar, particiones_por_familia, semillas, validar_parafrasis
from zenith_lm.tokenizador import entrenar as entrenar_bpe


class _CodificadorFalso:
    """Codificador ortogonal determinista por texto para pruebas unitarias aisladas."""

    def __init__(self, vectores: dict[str, tuple[list[float], list[float], float]]):
        self.vectores = vectores
        self.llamadas: list[tuple[str, str | None]] = []

    def codificar_representacion(self, texto: str, idioma: str | None = None):
        self.llamadas.append((texto, idioma))
        if texto in self.vectores:
            q, p, d = self.vectores[texto]
        else:
            q, p, d = [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 1.0
        return np.array(q, dtype=np.float32), np.array(p, dtype=np.float32), float(d)


class IdiomaDetallado(unittest.TestCase):
    def test_distingue_monolingue_multilingue_ambiguo_y_no_identificable(self):
        casos = [
            ("Abre el archivo ahora.", "monolingue", "es"),
            ("Obre el fitxer ara.", "monolingue", "ca"),
            ("Open the file now.", "monolingue", "en"),
            ("Reinicia el router wifi y comprueba la conexión ethernet desde la terminal.", "monolingue", "es"),
            ("Reinicia el router wifi i comprova la connexió ethernet des de la terminal.", "monolingue", "ca"),
            ("Restart the wifi router and check ethernet status from the terminal.", "monolingue", "en"),
            ("Revisa el grifo de la cocina. Then shut the main valve quickly.", "multilingue", None),
            ("Obre els calaixos nous and check whether the rails fit.", "multilingue", None),
            ("Activa la carpeta de música", "ambiguo", None),
            ("Control local normal", "ambiguo", None),
            ("Aujourd'hui nous allons préparer la soupe aux légumes.", "no_identificable", None),
            ("Heute regnet es stark und wir bleiben im Haus.", "no_identificable", None),
            ("Сегодня мы проверим телескоп на крыше дома.", "no_identificable", None),
            ("https://recursos.local/manual.pdf 12345 67890", "no_identificable", None),
            ("   ", "no_identificable", None),
            ("xkq zrtp mnbv plkm", "no_identificable", None),
        ]
        for texto, estado_esp, idioma_esp in casos:
            with self.subTest(texto=texto):
                res = analizar_idioma(texto)
                self.assertIsInstance(res, ResultadoIdioma)
                self.assertIn(res.estado, ESTADOS_IDIOMA)
                self.assertEqual(set(res.puntuaciones), set(IDIOMAS_OBJETIVO))
                self.assertEqual(res.estado, estado_esp)
                self.assertEqual(res.idioma, idioma_esp)
                compat_lang, compat_margin = identificar_idioma(texto)
                if estado_esp == "monolingue":
                    self.assertEqual(compat_lang, idioma_esp)
                    self.assertEqual(compat_margin, res.margen)
                    self.assertEqual(res.idiomas, (idioma_esp,))
                    self.assertEqual(res.motivo, "")
                    self.assertGreater(res.margen, 0.0)
                else:
                    self.assertEqual((compat_lang, compat_margin), (None, 0.0))
                    self.assertTrue(res.motivo)
                    if estado_esp in ("multilingue", "ambiguo"):
                        self.assertGreaterEqual(len(res.idiomas), 2)
                    else:
                        self.assertEqual(res.idiomas, ())

    def test_vocabularios_exclusivos_son_disjuntos_entre_si(self):
        conjuntos = {
            "pal_es": filtros.PALABRAS["es"],
            "pal_ca": filtros.PALABRAS["ca"],
            "pal_en": filtros.PALABRAS["en"],
            "lex_es": filtros._LEXICO_EXCLUSIVO["es"],
            "lex_ca": filtros._LEXICO_EXCLUSIVO["ca"],
            "lex_en": filtros._LEXICO_EXCLUSIVO["en"],
            "comp_es_ca": filtros._COMPARTIDAS_ES_CA,
            "comp_3": filtros._COMPARTIDAS_TRES,
            "prestamos": filtros._PRESTAMOS,
            "otros": filtros._OTROS_IDIOMAS_PALABRAS,
        }
        nombres = list(conjuntos)
        for i in range(len(nombres)):
            for j in range(i + 1, len(nombres)):
                solape = conjuntos[nombres[i]] & conjuntos[nombres[j]]
                self.assertEqual(solape, set(), f"Solape entre {nombres[i]} y {nombres[j]}: {solape}")


class RecursoSemanticoLocal(unittest.TestCase):
    def test_verificacion_sha256_y_rechazo_de_alteracion_o_ausencia(self):
        info = verificar_recurso_e5(RECURSO_E5_DIR)
        self.assertEqual(info["modelo"], RECURSO_E5_MODELO)
        self.assertEqual(info["revision"], RECURSO_E5_REVISION)
        self.assertEqual(info["licencia"], RECURSO_E5_LICENCIA)
        self.assertEqual(set(info["archivos"]), {"model_qint8_avx512_vnni.onnx", "tokenizer.json"})

        with TemporaryDirectory() as d:
            carpeta = Path(d)
            with self.assertRaises(FileNotFoundError):
                verificar_recurso_e5(carpeta)
            (carpeta / "model_qint8_avx512_vnni.onnx").write_bytes(b"alterado")
            (carpeta / "tokenizer.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                verificar_recurso_e5(carpeta)

    def test_determinismo_unitario_y_separacion_de_zenith_lm(self):
        cod = codificador_e5_local()
        self.assertIs(cod, codificador_e5_local())
        frases = [
            ("es", "Taladra la pared de ladrillo con broca de widia antes de meter el taco"),
            ("ca", "Forada el mur d'obra amb punta per a pedra abans d'encaixar-hi el tac"),
            ("en", "A very long sentence in English that tests unit inference independence from other items"),
        ]
        primero = [cod.codificar_representacion(t, l) for l, t in frases]
        cod._cache.clear()
        segundo = [cod.codificar_representacion(t, l) for l, t in reversed(frases)][::-1]
        for (q1, p1, d1), (q2, p2, d2) in zip(primero, segundo, strict=True):
            np.testing.assert_array_equal(q1, q2)
            np.testing.assert_array_equal(p1, p2)
            self.assertEqual(d1, d2)
        self.assertAlmostEqual(cod.similitud(frases[0][1], frases[0][1], "es", "es"), 1.0, places=5)

        zenith_lm_dir = Path(__file__).resolve().parents[1] / "zenith_lm"
        for archivo in zenith_lm_dir.rglob("*.py"):
            contenido = archivo.read_text(encoding="utf-8")
            self.assertNotIn("semantico", contenido, str(archivo))
            self.assertNotIn(".recursos", contenido, str(archivo))
            self.assertNotIn("onnxruntime", contenido, str(archivo))


class DetectorSemantico(unittest.TestCase):
    def test_inyeccion_de_codificador_umbral_prioridad_tramos_y_csls(self):
        # 1) _tramos_semanticos no parte nombres de archivo con punto ni URLs.
        tramos = _tramos_semanticos("Open the file faro-17.ods inside github.com/bookos-os. Then wait quietly.")
        self.assertIn("Open the file faro-17.ods inside github.com/bookos-os", tramos)
        self.assertIn("Then wait quietly", tramos)

        # 2) Prioridad léxica sin duplicar claves + umbral configurable.
        prots = [Protegido("p1/es", "es", "archiva los comprobantes originales del inventario")]
        falso = _CodificadorFalso({
            "archiva los comprobantes originales del inventario": ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0),
            "archiva los comprobantes originales del inventario ahora": ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0),
            "pon a resguardo todos los recibos": ([0.8, 0.6, 0.0], [0.8, 0.6, 0.0], 1.0),
        })
        det = Detector(prots, codificador=falso, umbral_semantico=0.75)
        h_lex = det.revisar("archiva los comprobantes originales del inventario ahora")
        self.assertEqual(len(h_lex), 1)
        self.assertEqual(h_lex[0].tipo, "contenido")

        h_sem = det.revisar("pon a resguardo todos los recibos")
        self.assertEqual(len(h_sem), 1)
        self.assertEqual((h_sem[0].tipo, h_sem[0].clave), ("semantica", "p1/es"))
        self.assertFalse(Detector(prots, codificador=falso, umbral_semantico=0.85).contaminado("pon a resguardo todos los recibos"))

        # 3) Penalización CSLS activa solo cuando hay >= CSLS_MIN_FAMILIAS familias distintas.
        prots_densos = [Protegido(f"f{i}/es", "es", f"protegido numero {i}") for i in range(CSLS_MIN_FAMILIAS)]
        vecs_densos = {p.texto: ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0) for p in prots_densos}
        det_denso = Detector(prots_densos, codificador=_CodificadorFalso(vecs_densos))
        self.assertTrue(np.all(det_denso._sem_penalizacion > 0.0))

    def test_detector_e5_recupera_traduccion_y_preserva_controles_limpios(self):
        det = Detector(PROTEGIDOS, gramas=True, semantico=True, codificador=codificador_e5_local())
        por_tipo = {tipo: (det.revisar(texto), fuga) for tipo, texto, fuga in CONTROL_FUGAS}
        # Recupera las 4 léxicas + la traducción sin cognados (5/6 fugas) con 0 falsos positivos (0/3 limpios).
        for tipo in ("exacta", "embebida", "parafrasis_lexica", "erratas", "traduccion_sin_cognados"):
            self.assertTrue(por_tipo[tipo][0], tipo)
        self.assertEqual(por_tipo["traduccion_sin_cognados"][0][0].tipo, "semantica")
        for tipo in ("limpia", "limpia_dominio_cercano", "limpia_en"):
            self.assertFalse(por_tipo[tipo][0], tipo)
        # Paráfrasis distante en mismo idioma con vocabularios distintos también se detecta cuando supera UMBRAL_SEMANTICO.
        det_cocina = Detector([Protegido("cocina/es", "es", "Cuece los garbanzos a fuego lento con laurel durante dos horas")],
                              gramas=True, semantico=True, codificador=codificador_e5_local())
        hall = det_cocina.revisar("Deja hervir las legumbres despacio en la olla con una hoja aromática un par de horas")
        self.assertTrue(hall)
        self.assertEqual(hall[0].tipo, "semantica")

    def test_detector_desde_banco_activa_semantico_y_preserva_semillas_limpias(self):
        det = Detector.desde_banco()
        self.assertIsNotNone(det._codificador)
        # Traducción / paráfrasis cercana de un caso de banco() en otro idioma debe detectarse.
        self.assertTrue(det.contaminado("Disminueix la lluminositat de la pantalla perquè em fan mal els ulls."))
        # Las semillas limpias en desarrollo y entrenamiento deben poder generar >30 conversaciones.
        parts = particiones_por_familia(semillas())
        aceptadas = sum(
            1
            for s in semillas()
            if parts[s.familia] != "evaluacion" and validar_parafrasis(s, s.solicitud, det) is None
        )
        self.assertGreater(aceptadas, 30)


class CanalYSinteticoIntegrados(unittest.TestCase):
    def test_canal_registra_motivos_detallados_y_reanuda_con_semantico(self):
        det = Detector.desde_banco()
        caso_es = next(c for c in banco() if c.clave == "dificil-001" and c.idioma == "es")
        docs = [
            {"id": "ok-es", "texto": "Necesitamos ajustar los tornillos del estante antes de colocar todos los libros nuevos del despacho."},
            {"id": "ok-ca", "texto": "Necessitem estrènyer tots els cargols del prestatge abans de col·locar els llibres nous del despatx."},
            {"id": "ok-en", "texto": "We need to tighten every shelf screw before placing the heavy reference books inside the office."},
            {"id": "multi", "texto": "Ajusta los tornillos del estante. Afterward tighten the lower metal brackets carefully."},
            {"id": "ambig", "texto": "Activa la carpeta de música, la pantalla de casa, la ruta del sistema, la foto normal."},
            {"id": "no-id", "texto": "Aujourd'hui nous allons préparer la soupe aux légumes frais dans la grande cuisine."},
            {"id": "no-lat", "texto": "Сегодня утром мы тщательно проверили все шкафы, книги и полки в мастерской."},
            {"id": "fuga-lex", "texto": caso_es.texto + " Además revisa los cuadernos sobre la mesa del estudio."},
            {"id": "fuga-sem", "texto": "Disminueix la lluminositat de la pantalla perquè em fan mal els ulls. Posa les ulleres sobre la taula."},
        ]
        fuente = dict(FUENTE, id="canal-c11")
        with TemporaryDirectory() as d:
            raiz = Path(d)
            tok = raiz / "tok.json"
            entrenar_bpe((doc["texto"] for doc in docs), tok, 384)

            def corte():
                yield from docs[:4]
                raise InterruptedError("Corte simulado")

            canal_a = Canal(raiz / "a", tok, det, tam_fragmento=1, pct_validacion=0)
            canal_a.procesar(fuente, docs, "preentrenamiento")
            informe_a = canal_a.informe()
            filas_a = dict(canal_a.db.execute("SELECT doc, motivo FROM docs"))
            canal_a.cerrar()

            self.assertEqual(filas_a["ok-es"], "")
            self.assertEqual(filas_a["ok-ca"], "")
            self.assertEqual(filas_a["ok-en"], "")
            self.assertTrue(filas_a["multi"].startswith("idioma_multilingue:"))
            self.assertTrue(filas_a["ambig"].startswith("idioma_ambiguo:"))
            self.assertEqual(filas_a["no-id"], "idioma_no_identificable:otro_idioma")
            self.assertEqual(filas_a["no-lat"], "idioma_no_identificable:escritura_no_latina")
            self.assertEqual(filas_a["fuga-lex"], "contaminacion:contenido")
            self.assertEqual(filas_a["fuga-sem"], "contaminacion:semantica")

            # Reanudación determinista tras corte con detector semántico activo.
            canal_b = Canal(raiz / "b", tok, det, tam_fragmento=1, pct_validacion=0)
            with self.assertRaises(InterruptedError):
                canal_b.procesar(fuente, corte(), "preentrenamiento")
            canal_b.cerrar()
            canal_b = Canal(raiz / "b", tok, det, tam_fragmento=1, pct_validacion=0)
            canal_b.procesar(fuente, docs, "preentrenamiento")
            self.assertEqual(informe_a, canal_b.informe())
            canal_b.cerrar()
            with (
                closing(sqlite3.connect(raiz / "a/estado.db")) as db_a,
                closing(sqlite3.connect(raiz / "b/estado.db")) as db_b,
            ):
                self.assertEqual(list(db_a.iterdump()), list(db_b.iterdump()))

    def test_sintetico_rechaza_multilingue_ambiguo_y_fuga_semantica(self):
        det = Detector.desde_banco()
        sem = next(s for s in semillas() if s.idioma == "es" and s.tipo == "accion")
        self.assertEqual(validar_parafrasis(sem, "Abre el archivo now please.", det), "idioma")
        self.assertEqual(validar_parafrasis(sem, "La empresa informa de la nota normal", det), "idioma")
        # Fuga semántica frente a banco() usando un caso real traducido sin el literal original.
        self.assertEqual(
            validar_parafrasis(sem, "Disminueix la lluminositat de la pantalla perquè em fan mal els ulls", det),
            "contaminacion",
        )
        # También en el mismo idioma: paráfrasis semántica sin coincidencia léxica ni 4-gramas.
        sem_ca = next(s for s in semillas() if s.idioma == "ca" and s.tipo == "accion")
        self.assertEqual(
            validar_parafrasis(sem_ca, "Disminueix la lluminositat de la pantalla perquè em fan mal els ulls", det),
            "contaminacion",
        )
        # Generar con simulado mantiene el filtro activo sin fallos.
        with TemporaryDirectory() as d:
            ruta = Path(d)
            inf = generar(
                semillas()[:6],
                ProfesorSimulado(SIMULADA, lambda msgs, p: msgs[-1]["content"]),
                ruta / "datos.jsonl",
                ruta / "sesiones.jsonl",
                detector=det,
            )
            self.assertGreater(inf["aceptadas"], 0)


class HigieneEIndependenciaCiclo11(unittest.TestCase):
    def test_recursos_ignorado_por_git_y_conjuntos_disjuntos_por_familia(self):
        raiz = Path(__file__).resolve().parents[1]
        if shutil.which("git"):
            res = subprocess.run(
                ["git", "check-ignore", str(RECURSO_E5_DIR / "model_qint8_avx512_vnni.onnx")],
                cwd=raiz,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

        dir_med = raiz / "docs/mediciones/ciclo-1-1"
        datos_id = json.loads((dir_med / "conjuntos_idioma.json").read_text(encoding="utf-8"))
        datos_c = json.loads((dir_med / "conjuntos_contaminacion.json").read_text(encoding="utf-8"))
        fam_id_aj = {x["familia"] for x in datos_id["ajuste"]}
        fam_id_ev = {x["familia"] for x in datos_id["evaluacion"]}
        self.assertEqual(fam_id_aj & fam_id_ev, set())

        fam_c_aj = {x["familia"] for x in datos_c["ajuste"]["casos"]}
        fam_c_ev = {x["familia"] for x in datos_c["evaluacion"]["casos"]}
        self.assertEqual(fam_c_aj & fam_c_ev, set())


if __name__ == "__main__":
    unittest.main()
