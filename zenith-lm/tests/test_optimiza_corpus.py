"""Paridad del lector de rangos y del análisis de idioma cacheado."""

from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from zenith_data import filtros
from zenith_data.piloto import _lineas_parcial


class TramosParciales(TestCase):
    def test_equivale_al_lector_historico_en_los_bordes(self):
        class SoloIterador(BytesIO):
            def read(self, n=-1):
                raise AssertionError("El lector no debe leer/copiar el tramo completo")

        for datos in (b"", b"cortada", b"completa\n", b"a\r\n\ncortada", b"a\nb\n",
                      "¿Podrá salir?\nÚltima línea".encode()):
            for descartar in (False, True):
                with self.subTest(datos=datos, descartar=descartar):
                    with patch.object(Path, "open", return_value=SoloIterador(datos)):
                        self.assertEqual(list(_lineas_parcial(Path("prueba"), descartar)),
                                         datos.split(b"\n")[int(descartar):-1])

    def test_limite_temprano_no_lee_lineas_siguientes(self):
        class UnaLinea(BytesIO):
            veces = 0

            def __next__(self):
                self.veces += 1
                if self.veces > 1:
                    raise AssertionError("El consumidor solo ha pedido un documento")
                return super().__next__()

        with patch.object(Path, "open", return_value=UnaLinea(b"uno\ndos\n")):
            lector = _lineas_parcial(Path("prueba"), False)
            self.assertEqual(next(lector), b"uno")
            lector.close()


class IdiomaCacheado(TestCase):
    def test_mismos_resultados_sin_cache_y_con_cache_caliente(self):
        textos = [
            "The children should walk carefully because the streets are still flooded. "
            "I would never ignore their messages.",
            "Aunque las cajas estén vacías, el empleado debería revisar sus etiquetas. ¿Podrá hacerlo hoy?",
            "She never forgets the evidence we collected. Quiero separar nuestros registros porque son distintos.",
            "No siempre puedes copiar el informe del director Roberto; si tienes alguna duda, pregunta.",
            "Árbol " * 15 + "x" * 70,
        ]
        filtros._RASGOS_TOKEN_CACHE.cache_clear()
        esperado = [filtros.analizar_idioma(t) for t in textos]
        cache = filtros._RASGOS_TOKEN_CACHE
        aciertos_antes = cache.cache_info().hits
        self.assertEqual([filtros.analizar_idioma(t) for t in textos], esperado)
        self.assertGreater(cache.cache_info().hits, aciertos_antes)
        with patch.object(filtros, "_RASGOS_TOKEN_CACHE", filtros._rasgos_token):
            self.assertEqual([filtros.analizar_idioma(t) for t in textos], esperado)


class FamiliaPilotoV2(TestCase):
    def _clave(self, prefijo, particion):
        from zenith_data.canal import particion_por_hash

        return next(v for i in range(1000) if particion_por_hash(prefijo + (v := f"ejemplo-{i}")) == particion)

    def test_particion_por_libro_con_capitulos_en_diferentes_procesos(self):
        import gzip
        import json
        from tempfile import TemporaryDirectory
        from zenith_data.piloto import documentos_en

        libro = self._clave("doab:", "validacion")
        fila = {
            "id": "libro.1",
            "text": "The first chapter explains how it works.",
            "metadata": {"book_id": libro, "license": "https://creativecommons.org/licenses/by/4.0/"},
        }
        with TemporaryDirectory() as d:
            ruta = Path(d) / "mini.gz"
            otra_licencia = {**fila, "metadata": {"license": "https://creativecommons.org/licenses/by-sa/4.0/"}}
            ruta.write_bytes(gzip.compress("".join(json.dumps(f) + "\n" for f in [
                fila, {**fila, "id": "libro.2"}, otra_licencia
            ]).encode()))
            atribucion = []
            parte0, = documentos_en(ruta, atribucion, 0, 2)
            parte1, = documentos_en(ruta, atribucion, 1, 2)
            self.assertNotEqual(parte0["id"], parte1["id"])
            self.assertEqual(parte0["familia"], parte1["familia"])
            self.assertEqual(parte0["particion"], "validacion")
            self.assertEqual(parte0["particion"], parte1["particion"])
            self.assertEqual(len(atribucion), 2)
            self.assertEqual(list(documentos_en(ruta, [], solo_entrenamiento=True)), [])

    def test_ausencia_de_familia_no_tiene_fallback_a_id_de_fila(self):
        from zenith_data.piloto import _familia_en, _familia_es

        for valor in ({}, {"book_id": ""}, {"book_id": 42}, {"book_id": "\t"}):
            with self.subTest(valor=valor), self.assertRaisesRegex(ValueError, "book_id"):
                _familia_en(valor, "doc-1")
        for valor in ({}, {"path": "foo.jsonl"}, {"path": "signatura=.jsonl"}):
            with self.subTest(valor=valor), self.assertRaisesRegex(ValueError, "signatura"):
                _familia_es(valor, "t0:1")

    def test_no_reanuda_el_piloto_anterior_ni_con_otra_configuracion(self):
        from tempfile import TemporaryDirectory
        from zenith_data.piloto import _registrar_salida

        with TemporaryDirectory() as d:
            raiz = Path(d)
            previo = raiz / "v1"
            previo.mkdir()
            (previo / "estado.db").touch()
            with self.assertRaisesRegex(ValueError, "no se mezcla"):
                _registrar_salida(previo, {"version": 2})
            nueva = raiz / "v2"
            nueva.mkdir()
            _registrar_salida(nueva, {"version": 2})
            _registrar_salida(nueva, {"version": 2})
            with self.assertRaisesRegex(ValueError, "Configuración distinta"):
                _registrar_salida(nueva, {"version": 2, "modo": "en"})

    def test_bpe_solo_recibe_familias_de_entrenamiento_y_respeta_cuarentena(self):
        import gzip
        import json
        from tempfile import TemporaryDirectory
        from zenith_data import piloto

        with TemporaryDirectory() as d:
            raiz = Path(d)
            crudo = raiz / "crudo"
            crudo.mkdir()
            salida = raiz / "salida"
            fuentes = raiz / "fuentes.json"
            en = []
            es = []
            texto_en = ("The river rose overnight after heavy rain, and the neighbours helped each other. "
                        "They checked the footbridge before letting children walk across it.")
            texto_es = ("El río creció durante la noche por la lluvia, y los vecinos se ayudaron entre ellos. "
                        "Después revisaron el puente antes de dejar que pasaran los niños.")
            for particion in ("entrenamiento", "validacion"):
                libro = self._clave("doab:", particion)
                signo = self._clave("", particion)
                en.append({"id": f"{libro}.1", "metadata": {"book_id": libro,
                           "license": "https://creativecommons.org/licenses/by/4.0/"}, "text": texto_en if particion == "entrenamiento" else texto_en + " RESERVED"})
                es.append({"language": "es", "metadata": {"path": f"es/signatura={signo}.jsonl"},
                           "text": texto_es if particion == "entrenamiento" else texto_es + " RESERVADO"})
            es.append({"language": "va", "text": "va_no_debe_pasar"})
            (crudo / "en-doab-0000.parcial.json.gz").write_bytes(gzip.compress(
                "".join(json.dumps(f) + "\n" for f in en).encode()))
            (crudo / "es-dogv-tramo0.parcial.jsonl").write_text(
                "".join(json.dumps(f) + "\n" for f in es), encoding="utf-8")
            plantilla = {"tipo": "coleccion", "licencia_coleccion": "CC-BY-4.0",
                         "licencia_contenido": "CC-BY-4.0", "atribucion": "Fixture sintético",
                         "revision": "a" * 40, "evidencia": "https://example.com/sintetico",
                         "fecha_evidencia": "2024-01-01"}
            manifiesto = [{**plantilla, "id": piloto.FUENTE_EN}, {**plantilla, "id": piloto.FUENTE_ES}]
            fuentes.write_text(json.dumps(manifiesto), encoding="utf-8")
            argv = ["piloto", str(crudo), str(salida), "--solo", "tokenizador", "--fuentes", str(fuentes)]
            # Verifica las muestras sin entrenar ni siquiera el BPE de prueba.
            with patch("sys.argv", argv), patch.object(piloto.tokenizador, "entrenar") as entrenar:
                piloto.main()
                entrenar.assert_called_once_with([texto_en, texto_es],
                                                salida / "tokenizer.json")
            manifiesto[0]["verificacion_pendiente"] = True
            fuentes.write_text(json.dumps(manifiesto), encoding="utf-8")
            with patch("sys.argv", argv), patch.object(piloto, "documentos_en") as leer:
                with self.assertRaises(PermissionError):
                    piloto.main()
                leer.assert_not_called()
