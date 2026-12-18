from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from zenith_data.admision_sft import NoAdmitido, admitir, huella_fila, main


def _fila():
    return {
        "id": "guia/bateria-es", "familia": "guia/bateria", "idioma": "es", "tema": "energia",
        "fuente": "local:guia-bateria-v3", "pregunta": "¿Dónde puedo consultar el porcentaje de batería?",
        "respuesta": "Consulta la tarjeta de batería en el panel para ver el porcentaje y el estado.",
        "origen": "humano", "autor": "autor-revisado",
    }


def _reserva():
    return [{
        "id": "prueba/cambio-en", "familia": "prueba/proyeccion", "idioma": "en",
        "pregunta": "How can I select a display for the projector?",
        "respuesta": "Open the display projection controls to choose a mode.",
    }]


def _fuente():
    return {
        "id": "manual-propio-v3", "tipo": "propia", "evidencia": "LICENSE",
        "licencia_coleccion": "LicenseRef-BookOS", "licencia_contenido": "LicenseRef-BookOS",
        "revision": "a" * 40, "fecha_evidencia": "2025-01-01",
    }


def _revision(*filas, profesores=None):
    return {"version": 1, "fuentes": [_fuente()], "profesores": profesores or [], "aprobaciones": [
        {"id": fila["id"], "fila_sha256": huella_fila(fila), "fuente_id": "manual-propio-v3", "revisor": "equipo-local",
         "origen": fila["origen"], "procedencia_verificada": True,
         "derechos_revisados": True, "solo_orientacion": True} for fila in filas
    ]}


def _local():
    fila = _fila()
    del fila["autor"]
    fila.update(origen="profesor_local", profesor="modelo-local", pesos_sha256="b" * 64, sesion_sha256="c" * 64)
    ficha = {
        "id": "modelo-local", "nombre": "Modelo Local", "estado": "aprobada", "salidas_autorizadas": True,
        "backend": "llama-server", "tipo": "coleccion", "evidencia": "https://example.org/licencia",
        "licencia_coleccion": "CC0-1.0", "licencia_contenido": "CC0-1.0", "fecha_evidencia": "2025-01-01",
        "revision": "e" * 40, "sha256": "b" * 64, "idiomas_objetivo": ["es", "en"],
    }
    return fila, ficha


class AdmisionSFTTest(unittest.TestCase):
    def test_humano_verificado_y_misma_familia_bilingue(self):
        es = _fila()
        en = dict(es, id="guia/bateria-en", idioma="en", pregunta="How can I check my battery percentage?",
                  respuesta="Open the battery card in the panel to see the percentage and status.")
        filas, informe = admitir([es, en], _reserva(), _revision(es, en))
        self.assertEqual(informe["por_idioma"], {"es": 1, "en": 1})
        self.assertEqual(informe["familias"], 1)
        self.assertEqual(informe["fuentes"][0]["revision"], "a" * 40)
        self.assertEqual({f["particion"] for f in filas}, {"entrenamiento"})
        self.assertEqual(filas[1]["mensajes"], [
            {"role": "user", "content": en["pregunta"]},
            {"role": "assistant", "content": en["respuesta"]},
        ])

    def test_no_admite_gpt_claude_gemini_ni_origen_desconocido(self):
        for proveedor in ("gpt", "Claude", "Gemini", "desconocido"):
            with self.subTest(proveedor=proveedor):
                fila = dict(_fila(), origen=proveedor)
                with self.assertRaisesRegex(NoAdmitido, "Origen desconocido o externo"):
                    admitir([fila], _reserva(), _revision(fila))
        for nombre in ("ChatGPT", "Claude Sonnet", "Gemini 4"):
            fila = dict(_fila(), autor=nombre)
            with self.assertRaisesRegex(NoAdmitido, "proveedor externo"):
                admitir([fila], _reserva(), _revision(fila))

    def test_cambiar_texto_invalida_aprobacion(self):
        fila = _fila()
        revision = _revision(fila)
        fila["respuesta"] += " Esta frase no fue revisada."
        with self.assertRaisesRegex(NoAdmitido, "aprobación individual"):
            admitir([fila], _reserva(), revision)

    def test_atestiguaciones_estrictas_y_fuente_no_cuarentena(self):
        fila = _fila()
        for campo in ("procedencia_verificada", "derechos_revisados", "solo_orientacion"):
            rev = _revision(fila)
            rev["aprobaciones"][0][campo] = 1
            with self.assertRaisesRegex(NoAdmitido, "aprobación individual"):
                admitir([fila], _reserva(), rev)
        rev = _revision(fila)
        rev["fuentes"][0]["verificacion_pendiente"] = True
        with self.assertRaisesRegex(NoAdmitido, "pendiente"):
            admitir([fila], _reserva(), rev)

    def test_contraste_entre_fuente_y_origen_aprobado(self):
        fila = _fila()
        rev = _revision(fila)
        rev["aprobaciones"][0]["fuente_id"] = "otra"
        with self.assertRaisesRegex(NoAdmitido, "sin ficha"):
            admitir([fila], _reserva(), rev)
        rev = _revision(fila)
        rev["aprobaciones"][0]["origen"] = "profesor_local"
        with self.assertRaisesRegex(NoAdmitido, "aprobación individual"):
            admitir([fila], _reserva(), rev)

    def test_reservado_exacto_proximo_respuesta_y_familia(self):
        pruebas = (
            dict(_fila(), familia="PRUEBA/Proyeccion"),
            dict(_fila(), id="PRUEBA/Cambio-en"),
            dict(_fila(), idioma="en", pregunta="HOW CAN I SELECT A DISPLAY FOR THE PROJECTOR!"),
            dict(_fila(), idioma="en", pregunta="How could I select a display for the projector, please?"),
            dict(_fila(), idioma="en", respuesta=_reserva()[0]["respuesta"]),
            dict(_fila(), familia="holdout/no-figura-en-fichero"),
        )
        for fila in pruebas:
            with self.subTest(fila=fila["id"]), self.assertRaisesRegex(NoAdmitido, "(?i)reservado"):
                admitir([fila], _reserva(), _revision(fila))

    def test_no_publica_un_lote_con_duplicados_o_aprobaciones_de_mas(self):
        fila = _fila()
        copia = dict(fila, id="guia/otro")
        with self.assertRaisesRegex(NoAdmitido, "repetida"):
            admitir([fila, copia], _reserva(), _revision(fila, copia))
        with self.assertRaisesRegex(NoAdmitido, "exactamente"):
            admitir([fila], _reserva(), _revision(fila, copia))
        with self.assertRaisesRegex(NoAdmitido, "repetido"):
            admitir([fila, fila], _reserva(), _revision(fila))

    def test_solo_texto_sin_herramientas_ni_acciones_fingidas(self):
        for fila in (dict(_fila(), tool_calls=[]),
                     dict(_fila(), respuesta="<tool_call>simulación</tool_call>"),
                     dict(_fila(), respuesta="＜\u200btool_call＞simulación"),
                     dict(_fila(), respuesta="Ya he activado el modo de ahorro."),
                     dict(_fila(), respuesta="I've installed the update."),
                     dict(_fila(), idioma="ca")):
            with self.assertRaises(NoAdmitido):
                admitir([fila], _reserva(), _revision(fila))

    def test_profesor_local_pasa_por_la_puerta_existente(self):
        fila, ficha = _local()
        aptas, _ = admitir([fila], _reserva(), _revision(fila, profesores=[ficha]))
        self.assertEqual(aptas[0]["pesos_sha256"], fila["pesos_sha256"])
        for cambio in ({"salidas_autorizadas": False}, {"estado": "pendiente"}, {"nombre": "Gemini"},
                       {"backend": "simulado"}, {"sha256": "e" * 64}, {"idiomas_objetivo": ["en"]}):
            mala = dict(ficha, **cambio)
            with self.subTest(cambio=cambio), self.assertRaises(NoAdmitido):
                admitir([fila], _reserva(), _revision(fila, profesores=[mala]))

    def test_cli_sella_y_publica_solo_en_destino_privado_nuevo(self):
        fila = _fila()
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            candidato, aprobado, reserva, salida = (base / n for n in ("candidatos", "aprobado", "reserva", "salida"))
            candidato.write_text(json.dumps(fila) + "\n", encoding="utf-8")
            aprobado.write_text(json.dumps(_revision(fila)), encoding="utf-8")
            reserva.write_text(json.dumps(_reserva()[0]) + "\n", encoding="utf-8")
            sello_reserva = sha256(reserva.read_bytes()).hexdigest()
            sello_aprobado = sha256(aprobado.read_bytes()).hexdigest()
            args = [str(x) for x in (candidato, aprobado, reserva, salida)]
            args += ["--sha256-reservado", sello_reserva, "--sha256-aprobaciones", sello_aprobado]
            for i in (-3, -1):
                malo = list(args)
                malo[i] = "f" * 64
                with self.assertRaises(SystemExit) as fallo:
                    main(malo)
                self.assertEqual(fallo.exception.code, 1)
                self.assertFalse(salida.exists())
            main(args)
            cuerpo = (salida / "entrenamiento.jsonl").read_bytes()
            info = json.loads((salida / "informe.json").read_text(encoding="utf-8"))
            self.assertEqual(info["salida_sha256"], sha256(cuerpo).hexdigest())
            self.assertNotIn(_reserva()[0]["pregunta"].encode(), cuerpo)
            self.assertEqual(salida.stat().st_mode & 0o777, 0o700)
            self.assertEqual((salida / "entrenamiento.jsonl").stat().st_mode & 0o777, 0o600)
            with self.assertRaises(SystemExit) as fallo:
                main(args)
            self.assertEqual(fallo.exception.code, 1)
            self.assertEqual((salida / "entrenamiento.jsonl").read_bytes(), cuerpo)

    def test_jsonl_ambiguo_no_genera_salida_aunque_el_resto_este_sellado(self):
        fila = _fila()
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            candidato, aprobado, reserva, salida = (base / n for n in ("candidatos", "aprobado", "reserva", "salida"))
            candidato.write_text(json.dumps(fila).replace('"humano"', '"gpt", "origen": "humano"') + "\n", encoding="utf-8")
            aprobado.write_text(json.dumps(_revision(fila)), encoding="utf-8")
            reserva.write_text(json.dumps(_reserva()[0]) + "\n", encoding="utf-8")
            args = [str(x) for x in (candidato, aprobado, reserva, salida)]
            args += ["--sha256-reservado", sha256(reserva.read_bytes()).hexdigest(),
                     "--sha256-aprobaciones", sha256(aprobado.read_bytes()).hexdigest()]
            with self.assertRaises(SystemExit) as fallo:
                main(args)
            self.assertEqual(fallo.exception.code, 1)
            self.assertFalse(salida.exists())


if __name__ == "__main__":
    unittest.main()
