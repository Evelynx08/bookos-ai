"""Ciclo 2.2: ela geminada (A3-6), segmentación (A3-4) y partición por familia con barrido de retenidos (A3-5)."""

import itertools
import unicodedata
import unittest
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Regex, pre_tokenizers

from test_procedencia import FUENTE
from zenith_bench.casos import banco
from zenith_data.canal import Canal
from zenith_data.contaminacion import MIN_VENTANAS, VENTANA, Detector
from zenith_data.filtros import MAX_CARACTERES, MIN_CARACTERES, normalizar, segmentar_documento
from zenith_data.similitud import huella_exacta
from zenith_lm.tokenizador import PATRON, entrenar as entrenar_bpe

# Hash del patrón qwen2 tal y como lo interpreta llama.cpp (ADR-004): si cambia, hay que reabrir A3-6.
SHA_PATRON = "c44a912d90a3fa0951a201b559433f35d8816c26b4be8b3cbd00670bcd985398"


def _pretokens(texto: str) -> list[str]:
    return [t for t, _ in pre_tokenizers.Split(Regex(PATRON), behavior="isolated").pre_tokenize_str(texto)]


class ElaGeminada(unittest.TestCase):
    GRAFIAS = ("col·legi", "coŀlegi", "col⋅legi", "col·legi")

    def test_las_cuatro_grafias_convergen_en_la_misma_cadena(self):
        self.assertEqual({normalizar(g) for g in self.GRAFIAS}, {"col·legi"})
        self.assertEqual(normalizar("COĿLEGI Ŀ"), "COL·LEGI L·")

    def test_convergen_tambien_el_pretokenizado_y_la_huella_de_deduplicacion(self):
        # Sin normalizar, las grafías se separan: es el defecto que motivó el mapa.
        self.assertNotEqual(len(_pretokens("coŀlegi")), len(_pretokens("col·legi")))
        self.assertNotEqual(huella_exacta("coŀlegi"), huella_exacta("col·legi"))
        self.assertEqual({tuple(_pretokens(normalizar(g))) for g in self.GRAFIAS}, {tuple(_pretokens("col·legi"))})
        self.assertEqual({huella_exacta(normalizar(g)) for g in self.GRAFIAS}, {huella_exacta("col·legi")})

    def test_u22c5_solo_cambia_entre_eles_dentro_de_palabra(self):
        for intacto in ("a⋅b", "2⋅3", "l⋅l", "x l⋅l y", "ll⋅", "⋅legi", "cal⋅cular"):
            self.assertEqual(normalizar(intacto), intacto, intacto)
        self.assertEqual(normalizar("il⋅lusió"), "il·lusió")

    def test_no_es_nfkc_global(self):
        # NFKC destruiría estas formas; la política conserva Unicode exacto en rutas y JSON.
        for texto in ("ﬁnal", "m²", "ＡＢＣ", "col.legi", "/home/usuari/informe_col·legi.ods"):
            self.assertEqual(normalizar(texto), unicodedata.normalize("NFC", texto), texto)

    def test_es_idempotente(self):
        # La última lleva la `è` descompuesta: la regex de U+22C5 debe verla ya compuesta.
        for texto in ("coŀlegi\r\nCOĿLEGI", "il⋅lusió\n\n\n\nx", "ŀ", "cèl⋅lula"):
            self.assertEqual(normalizar(normalizar(texto)), normalizar(texto))

    def test_el_patron_qwen2_no_cambia(self):
        self.assertEqual(sha256(PATRON.encode()).hexdigest(), SHA_PATRON)


class Segmentacion(unittest.TestCase):
    @staticmethod
    def _texto(n: int) -> str:
        parrafo = "Esto es un párrafo con palabras variadas.\n\n"
        return (parrafo * (n // len(parrafo) + 1))[:n]

    def test_ningun_segmento_queda_fuera_de_los_limites_y_el_texto_se_conserva(self):
        for n in (MAX_CARACTERES + 1, MAX_CARACTERES + MIN_CARACTERES - 1, MAX_CARACTERES + MIN_CARACTERES,
                  2 * MAX_CARACTERES, 2 * MAX_CARACTERES + 1, 3 * MAX_CARACTERES + 7):
            for texto in (self._texto(n), "x" * n):
                partes = list(segmentar_documento(texto))
                self.assertEqual("".join(partes), texto, n)
                self.assertTrue(all(MIN_CARACTERES <= len(p) <= MAX_CARACTERES for p in partes),
                                (n, [len(p) for p in partes]))

    def test_un_texto_corto_sale_entero(self):
        self.assertEqual(list(segmentar_documento("abc")), ["abc"])

    def test_no_corta_entre_una_letra_y_su_marca_combinante(self):
        # La marca cae justo en el límite: sin espacios ni saltos el corte duro la separaría de la `e`.
        texto = "x" * (MAX_CARACTERES - 1) + "e" + "́" * 3 + "y" * 1000
        partes = list(segmentar_documento(texto))
        self.assertEqual("".join(partes), texto)
        self.assertGreater(len(partes), 1)
        self.assertTrue(all(not unicodedata.category(p[0]).startswith("M") for p in partes))

    def test_la_cola_normalizada_no_baja_del_minimo(self):
        # El corte cae antes de blancos: en bruto la cola mide 64, pero `normalizar` le quita el blanco
        # inicial y el canal la rechazaría como `muy_corto` (medido: [200000, 64] -> [200000, 63]).
        cola = "b" * (MIN_CARACTERES - 1)
        for separador in (" ", "\n\n", "\n", "  "):
            texto = "a" * MAX_CARACTERES + separador + cola
            with self.subTest(separador=separador):
                partes = list(segmentar_documento(texto))
                self.assertEqual([len(normalizar(p)) for p in partes][-1] >= MIN_CARACTERES, True,
                                 [len(normalizar(p)) for p in partes])
                self.assertEqual("".join(normalizar(p) for p in partes).replace("\n", "").replace(" ", ""),
                                 texto.replace("\n", "").replace(" ", ""))
                self.assertTrue(all(len(p) <= MAX_CARACTERES for p in partes))

    def test_un_blanco_largo_antes_de_una_cola_corta_termina_y_conserva_el_texto(self):
        for texto in ("a" * 10 + " " * MAX_CARACTERES + "b" * 30,
                      "a" * (MAX_CARACTERES + 5) + " " * (2 * MAX_CARACTERES) + "b" * 30):
            with self.subTest(longitud=len(texto)):
                partes = list(itertools.islice(segmentar_documento(texto), 20))
                self.assertLess(len(partes), 20, "el generador no termina")
                self.assertTrue(all(partes))
                self.assertEqual("".join(partes), texto)
                self.assertTrue(all(len(p) <= MAX_CARACTERES for p in partes))

    def test_el_canal_no_pierde_la_cola_por_muy_corto(self):
        palabras = ("casa", "camino", "ciudad", "vecinos", "mercado", "ventana", "invierno", "cuaderno")
        texto = " ".join(palabras[(i * 7 + i // 3) % len(palabras)] + str(i % 97) for i in range(40_000))
        texto = texto[:MAX_CARACTERES] + " " + "final del documento con cola breve"
        with TemporaryDirectory() as d:
            raiz = Path(d)
            tok = raiz / "tok.json"
            entrenar_bpe([texto[:5000]], tok, 384)
            canal = Canal(raiz / "salida", tok, None)
            try:
                canal.procesar(dict(FUENTE, id="largo"), [{"id": "1", "texto": texto}], "preentrenamiento")
                motivos = [m for (m,) in canal.db.execute("SELECT motivo FROM docs")]
                self.assertGreater(len(motivos), 1)
                self.assertFalse([m for m in motivos if "muy_" in m], motivos)
            finally:
                canal.cerrar()


def _pares_dogv() -> list[tuple[str, str]]:
    por: dict[str, dict[str, str]] = {}
    for caso in banco():
        if caso.clave.startswith("dificil"):
            por.setdefault(caso.clave, {})[caso.idioma] = caso.texto
    claves = sorted(por)
    # Cinco frases por documento: con una sola no pasan el mínimo de caracteres.
    return [(" ".join(por[k]["ca"] for k in claves[i:i + 5]), " ".join(por[k]["es"] for k in claves[i:i + 5]))
            for i in range(0, 40, 5)][:7]


class ParticionPorFamilia(unittest.TestCase):
    def _canal(self, raiz: Path, textos: list[str], **opciones) -> Canal:
        tok = raiz / "tok.json"
        entrenar_bpe(textos, tok, 384)
        return Canal(raiz / "salida", tok, opciones.pop("detector", None), pct_validacion=50, **opciones)

    def test_ningun_par_traducido_cruza_y_el_auditor_detecta_una_alteracion(self):
        pares = _pares_dogv()
        textos = [t for par in pares for t in par]
        docs_ca = [{"id": f"ca-{i}", "familia": f"DOGV/2026/{i}", "texto": ca} for i, (ca, _) in enumerate(pares)]
        docs_es = [{"id": f"es-{i}", "signatura": f"dogv/2026/{i}", "texto": es} for i, (_, es) in enumerate(pares)]
        with TemporaryDirectory() as d:
            canal = self._canal(Path(d), textos)
            try:
                # Precondición: sin familia, el hash del contenido sí separaría al menos un par. Si no,
                # la prueba no distinguiría una partición por familia de una por hash.
                self.assertTrue(any(canal._particion(ca) != canal._particion(es) for ca, es in pares))
                canal.procesar(dict(FUENTE, id="dogv-ca"), docs_ca, "preentrenamiento", "ca")
                canal.procesar(dict(FUENTE, id="dogv-es"), docs_es, "preentrenamiento", "es")
                filas = canal.db.execute("SELECT familia, particion FROM docs WHERE estado = 'aceptado'").fetchall()
                self.assertGreaterEqual(len(filas), 12)
                self.assertEqual(len({f for f, _ in filas}), len(pares))
                self.assertEqual({p for _, p in filas}, {"entrenamiento", "validacion"})
                self.assertEqual(canal.auditar_particiones(), [])

                # Control negativo: una fila a la otra partición debe aparecer en la auditoría.
                familia, particion = filas[0]
                otra = "validacion" if particion == "entrenamiento" else "entrenamiento"
                canal.db.execute("UPDATE docs SET particion = ? WHERE familia = ? AND estado = 'aceptado' "
                                 "AND doc = (SELECT MIN(doc) FROM docs WHERE familia = ? AND estado = 'aceptado')",
                                 (otra, familia, familia))
                self.assertEqual(canal.auditar_particiones(), [familia])
            finally:
                canal.cerrar()

    def test_los_segmentos_de_un_documento_largo_guardan_la_familia(self):
        texto = "Esto es un párrafo con palabras.\n\n" * 7370
        with TemporaryDirectory() as d:
            canal = self._canal(Path(d), ["Aquest document està en català."])
            try:
                canal.procesar(dict(FUENTE, id="largo"), [{"id": "1", "familia": "Tesis/1", "texto": texto}],
                               "preentrenamiento")
                familias = {f for (f,) in canal.db.execute("SELECT familia FROM docs")}
                self.assertEqual(familias, {"tesis/1"})
                self.assertGreater(canal.db.execute("SELECT COUNT(*) FROM docs").fetchone()[0], 1)
            finally:
                canal.cerrar()

    def test_una_familia_vacia_falla_en_vez_de_dejar_el_documento_sin_proteger(self):
        with TemporaryDirectory() as d:
            canal = self._canal(Path(d), ["Aquest document està en català."])
            try:
                for vacio in ("", "  "):
                    with self.assertRaisesRegex(ValueError, "familia o signatura"):
                        list(canal._segmentos("f", {"id": "1", "familia": vacio, "texto": "x"}))
            finally:
                canal.cerrar()


RETENIDO = (
    "La biblioteca municipal abrió sus puertas a las nueve de la mañana, y los vecinos del barrio fueron "
    "llegando despacio con libros bajo el brazo. Algunos buscaban novelas antiguas, otros preferían los mapas "
    "de la región, y los más jóvenes se sentaban junto a las ventanas para leer tebeos durante horas. La "
    "bibliotecaria conocía a casi todos por su nombre y recordaba qué título había pedido cada uno la semana anterior."
)
AJENO = (
    "El taller de bicicletas cierra los lunes porque el dueño aprovecha para visitar a su hermana en el pueblo, "
    "y durante el resto de la semana atiende a quienes necesitan cambiar una cadena o ajustar los frenos antes de salir."
)


class BarridoDeRetenidos(unittest.TestCase):
    def test_detecta_el_retenido_embebido_con_errata_y_con_otra_grafia_de_la_ela(self):
        detector = Detector.desde_textos([("es", RETENIDO)], con_banco=False)
        hallazgo = detector.revisar("Nota previa del archivo. " + RETENIDO + " Fin de la nota.")
        self.assertEqual([h.tipo for h in hallazgo], ["ventanas"])
        self.assertEqual(hallazgo[0].clave, "zb-lm/es/0")
        # Una errata en medio deja ventanas intactas a ambos lados.
        con_errata = RETENIDO.replace("mapas de la región", "mapes de la región")
        self.assertTrue(detector.revisar(con_errata))
        con_ela = Detector.desde_textos([("ca", "El col·legi del poble obre les portes a les vuit del matí i els "
                                                  "infants entren a poc a poc amb les motxilles carregades de llibres")],
                                        con_banco=False)
        self.assertTrue(con_ela.revisar("El coŀlegi del poble obre les portes a les vuit del matí i els infants "
                                        "entren a poc a poc amb les motxilles carregades de llibres"))

    def test_no_marca_texto_ajeno_ni_comparte_solo_una_ventana(self):
        detector = Detector.desde_textos([("es", RETENIDO)], con_banco=False)
        self.assertEqual(detector.revisar(AJENO), [])
        palabras = RETENIDO.split()
        # Exactamente una ventana compartida y nada más: queda por debajo de MIN_VENTANAS.
        una = " ".join(palabras[:VENTANA])
        self.assertGreaterEqual(MIN_VENTANAS, 2)
        self.assertEqual(detector.revisar(AJENO + " " + una + " zzz"), [])

    def test_un_retenido_que_no_da_el_minimo_de_ventanas_se_protege_como_frase(self):
        corto = "Cierra todas las ventanas abiertas"
        self.assertLess(len(corto.split()), VENTANA + MIN_VENTANAS - 1)
        detector = Detector.desde_textos([("es", corto)], con_banco=False)
        self.assertEqual([h.tipo for h in detector.revisar("cierra todas las ventanas abiertas!")], ["exacto"])
        # Exactamente una ventana de palabras: como frase, no por ventanas.
        ocho = "La luna llena iluminaba el camino de piedra"
        self.assertEqual(len(ocho.split()), VENTANA)
        detector = Detector.desde_textos([("es", ocho)], con_banco=False)
        self.assertEqual([h.tipo for h in detector.revisar(ocho)], ["exacto"])
        # Un retenido corto con `ŀ` se indexa normalizado; el canal normaliza el documento antes de revisarlo.
        detector = Detector.desde_textos([("ca", "El coŀlegi obre")], con_banco=False)
        self.assertEqual([h.tipo for h in detector.revisar("El col·legi obre")], ["exacto"])
        # El detector no depende de que el llamador normalice: las dos grafías dan el mismo hallazgo.
        protegido = Detector.desde_textos([("ca", "El col·legi obre")], con_banco=False)
        self.assertEqual(protegido.revisar("El coŀlegi obre"), protegido.revisar("El col·legi obre"))
        self.assertEqual([h.tipo for h in protegido.revisar("El coŀlegi obre")], ["exacto"])

    def test_con_banco_conserva_la_proteccion_del_banco(self):
        frase = next(c.texto for c in banco() if c.idioma == "es" and len(c.texto) > 25)
        self.assertTrue(Detector.desde_textos([("es", RETENIDO)]).revisar(frase))
        self.assertFalse(Detector.desde_textos([("es", RETENIDO)], con_banco=False).revisar(frase))

    def test_el_canal_rechaza_el_retenido_embebido_y_deja_pasar_el_ajeno(self):
        docs = [{"id": "retenido", "texto": "Parte previa de la crónica del barrio, sin relación. " + RETENIDO},
                {"id": "ajeno", "texto": AJENO}]
        with TemporaryDirectory() as d:
            raiz = Path(d)
            tok = raiz / "tok.json"
            entrenar_bpe([RETENIDO, AJENO], tok, 384)
            canal = Canal(raiz / "salida", tok, Detector.desde_textos([("es", RETENIDO)], con_banco=False))
            try:
                canal.procesar(dict(FUENTE, id="local"), docs, "preentrenamiento")
                estados = dict(canal.db.execute("SELECT doc, estado || ':' || motivo FROM docs"))
                self.assertEqual(estados, {"retenido": "rechazado:contaminacion:ventanas", "ajeno": "aceptado:"})
            finally:
                canal.cerrar()

    def test_el_canal_normaliza_el_texto_de_usuario_antes_del_detector(self):
        detector = Detector.desde_textos([("ca", "El col·legi obre les portes")], con_banco=False)
        conversacion = [{"role": "user", "content": "El coŀlegi obre les portes"},
                        {"role": "assistant", "content": "Entesos, ho tinc en compte."}]
        with TemporaryDirectory() as d:
            raiz = Path(d)
            tok = raiz / "tok.json"
            entrenar_bpe(["El col·legi obre les portes. Entesos, ho tinc en compte."], tok, 384)
            canal = Canal(raiz / "salida", tok, detector)
            try:
                canal.procesar(dict(FUENTE, id="chat"), [{"id": "c1", "mensajes": conversacion}], "instrucciones")
                estado = canal.db.execute("SELECT estado || ':' || motivo FROM docs").fetchone()[0]
                self.assertEqual(estado, "rechazado:contaminacion:exacto")
            finally:
                canal.cerrar()


if __name__ == "__main__":
    unittest.main()
