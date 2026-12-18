import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from zenith_lm import evaluar_bookos as ev


class Evaluador(unittest.TestCase):
    def test_accion_exacta_no_acepta_prosa_segundo_tool_o_tipos_distintos(self):
        caso = {"tipo": "accion", "esperado": {"name": "demo", "arguments": {"tema": "oscuro", "n": 1}}}
        bueno = '<tool_call>\n{"name":"demo","arguments":{"n":1,"tema":"oscuro"}}\n</tool_call>'
        self.assertTrue(ev.puntuar(caso, bueno))
        for no in (bueno + bueno, "sí " + bueno, '{"name":"demo"}', bueno.replace('"n":1', '"n":true'),
                   bueno.replace('"n":1', '"n":1.0'), bueno.replace('"n":1', '"n":1,"n":1'),
                   bueno.replace('"n":1', '"n":NaN'), bueno.replace('"n":1', '"n":1e999')):
            self.assertFalse(ev.puntuar(caso, no), no)

    def test_textos_respetan_mayusculas_y_normalizan_nfc_y_bordes(self):
        caso = {"tipo": "texto", "esperado": "Sí"}
        self.assertTrue(ev.puntuar(caso, " Si\u0301\n"))
        self.assertFalse(ev.puntuar(caso, "sí"))
        self.assertIsNone(ev.puntuar({"tipo": "manual"}, "respuesta"))

    def test_casos_duplicados_fallan_antes_de_cargar(self):
        with TemporaryDirectory() as d:
            ruta = Path(d) / "casos.jsonl"
            entrada = '{"id":"1","idioma":"ca","tipo":"manual","texto":"Bon dia"}'
            ruta.write_text(entrada + "\n" + entrada, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "línea 2.*repetido"):
                ev.leer_casos(ruta)

    def test_cli_pareado_carga_cada_punto_una_vez_y_no_usa_red(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            entradas = [
                {"id": "T", "idioma": "ca", "tipo": "texto", "texto": "Pregunta", "esperado": "sí"},
                {"id": "M", "idioma": "es", "tipo": "manual", "texto": "Ejemplo"},
                {"id": "P", "idioma": "en", "tipo": "prosa", "texto": "Restricted locally."},
            ]
            ruta = base / "casos.jsonl"
            ruta.write_text("\n".join(json.dumps(x) for x in entradas), encoding="utf-8")
            a, b, tok, salida = (base / n for n in ("a.pt", "b.pt", "tokenizer.json", "eval.json"))
            for archivo in (a, b, tok):
                archivo.write_text(archivo.name)
                archivo.with_name(archivo.name + ".sha256").write_text(hashlib.sha256(archivo.read_bytes()).hexdigest())

            class Falso:
                def __init__(self, checkpoint):
                    self.checkpoint = checkpoint
                    vistos.append(checkpoint)

                def generar(self, caso, nuevos):
                    assert (nuevos, caso["formato"]) == (16, "completar")
                    return ("sí" if self.checkpoint == b else "no"), {"tokens_generados": 1}

                def prosa(self, textos, contexto):
                    assert textos == [("en", "Restricted locally.")] and contexto == 128
                    return {"en": {"bpb": 1.25 if self.checkpoint == b else 2.0}}

            vistos = []
            args = ["--antes", str(a), "--despues", str(b), "--tokenizador", str(tok), "--casos", str(ruta),
                    "--salida", str(salida), "--nuevos", "16", "--contexto-bpb", "128"]
            with patch.object(ev, "_crear_cargador", return_value=Falso) as cargar:
                self.assertEqual(ev.main(args), 0)
                cargar.assert_called_once_with(tok, 2)
                self.assertEqual(vistos, [a, b])
                self.assertEqual(ev.main(args), 2)
                cargar.assert_called_once()
            informe = json.loads(salida.read_text())
            self.assertEqual(informe["casos_sha256"], hashlib.sha256(ruta.read_bytes()).hexdigest())
            self.assertEqual(informe["comparacion_pareada"]["n_comparadas_exacto"], 1)
            self.assertEqual(informe["comparacion_pareada"]["mejoran_exacto"], 1)
            self.assertEqual(informe["comparacion_pareada"]["cambio_bpb_por_idioma"], {"en": -0.75})
            self.assertIsNone(informe["despues"]["ejemplos"][1]["acierto"])

    def test_corte_determinista_en_periodos_uno_tres_y_quince(self):
        for periodo, copias in ((1, 4), (3, 3), (6, 3), (9, 3), (15, 3)):
            with self.subTest(periodo=periodo):
                patron = list(range(10, 10 + periodo))
                esperado = [80] + patron * copias
                entrada = iter(esperado)
                cola, datos = ev._generar_con_corte(lambda _: next(entrada), [1, 2], 64, (2,), 16)
                self.assertEqual(cola, [80] + patron)
                self.assertEqual(datos["motivo_parada"], "bucle")
                self.assertEqual(datos["pasos_modelo"], len(esperado))
                self.assertEqual(datos["bucle"], {"periodo_tokens": periodo, "copias_detectadas": copias,
                                                "tokens_descartados": (copias - 1) * periodo})

    def test_preserva_repeticiones_no_consecutivas_y_no_cuenta_el_prompt(self):
        for tokens, periodo in (([5, 5, 5], 16), ([5, 7, 5, 8, 5, 9], 16),
                                ([10, 11, 12] * 3, 2)):
            with self.subTest(tokens=tokens, periodo=periodo):
                entrada = iter(tokens)
                cola, d = ev._generar_con_corte(lambda _: next(entrada), [5] * 9, len(tokens), (), periodo)
                self.assertEqual(cola, tokens)
                self.assertEqual(d["motivo_parada"], "limite")
        entrada = iter([7, 9, 4, 9])
        cola, d = ev._generar_con_corte(lambda _: next(entrada), [3], 12, (2, 4), 16)
        self.assertEqual(cola, [7, 9])
        self.assertEqual(d, {"motivo_parada": "token_de_fin", "pasos_modelo": 3})

    def test_cli_mismo_punto_no_confunde_corte_con_mejora_ni_altera_herramientas(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            casos = base / "casos.jsonl"
            datos = [
                {"id": "libre", "idioma": "es", "tipo": "manual", "texto": "Pregunta"},
                {"id": "exacta", "idioma": "en", "tipo": "texto", "texto": "Ask", "esperado": "ok"},
                {"id": "accion", "idioma": "es", "tipo": "accion", "texto": "P",
                 "esperado": {"name": "a", "arguments": {}}},
                {"id": "con_herramientas", "idioma": "es", "tipo": "manual", "formato": "chat",
                 "texto": "P", "herramientas": [{"type": "function"}]},
                {"id": "prosa", "idioma": "en", "tipo": "prosa", "texto": "Holdout."},
            ]
            casos.write_text("\n".join(json.dumps(c) for c in datos), encoding="utf-8")
            a, tok, control, salida = (base / n for n in ("a.pt", "tokenizer.json", "g.json", "p.json"))
            for archivo in (a, tok):
                archivo.write_text(archivo.name)
                archivo.with_name(archivo.name + ".sha256").write_text(hashlib.sha256(archivo.read_bytes()).hexdigest())

            class Falso:
                vistas = []

                def __init__(self, checkpoint):
                    self.vistas.append(("checkpoint", checkpoint.name))

                def modelo_info(self):
                    return {"parametros": 100, "contexto": 128, "dtype_parametros": "torch.float32"}

                def generar(self, caso, nuevos):
                    self.vistas.append(("voraz", caso["id"]))
                    return "no " * nuevos, {"tokens_generados": nuevos, "segundos_generacion_cpu": 0.1}

                def generar_comparado(self, caso, nuevos, periodo):
                    assert periodo == 6
                    self.vistas.append(("corte", caso["id"]))
                    return self.generar(caso, nuevos), {"salida": "ok", "tokens_generados": 1,
                                                       "motivo_parada": "bucle"}

                def prosa(self, casos, contexto):
                    self.vistas.append(("prosa", len(casos)))
                    return {"en": {"bpb": 2.0}}

            args = ["--antes", str(a), "--tokenizador", str(tok), "--casos", str(casos)]
            with patch.object(ev, "_crear_cargador", return_value=Falso):
                self.assertEqual(ev.main([*args, "--salida", str(control)]), 0)
                Falso.vistas = []
                self.assertEqual(ev.main([*args, "--salida", str(salida), "--comparar-bucles",
                                          "--periodo-max-bucle", "6"]), 0)
            g, b = [json.loads(p.read_text()) for p in (control, salida)]
            diag = b.pop("diagnostico_decodificacion")
            self.assertEqual(b, g)  # La sonda no mezcla cambios de pesos, métricas o entradas.
            self.assertEqual(diag["checkpoint_sha256"], b["antes"]["checkpoint_sha256"])
            self.assertEqual(diag["resumen"]["mejoran_exacto"], 1)
            self.assertEqual(diag["resumen"]["n_excluidos_accion_o_herramientas"], 2)
            self.assertEqual(diag["resumen"]["con_corte_cortes_por_bucle"], 2)
            self.assertEqual([x for tag, x in Falso.vistas if tag == "corte"], ["libre", "exacta"])
            self.assertEqual([x for tag, x in Falso.vistas if tag == "checkpoint"], ["a.pt"])
            self.assertEqual([x for tag, x in Falso.vistas if tag == "prosa"], [1])
            self.assertIsNone(diag["pares"][0]["con_corte"]["acierto"])

    def test_cli_real_corta_checkpoint_diminuto_sin_entrenar(self):
        try:
            import torch
            from zenith_lm import punto_control, tokenizador
            from zenith_lm.configuracion import ConfigZenith
            from zenith_lm.modelo import ZenithModelo
        except ImportError as e:
            self.skipTest(str(e))
        from dataclasses import asdict

        with TemporaryDirectory() as d:
            base = Path(d)
            tok, punto, casos, salida = (base / n for n in ("tok.json", "a.pt", "casos.jsonl", "eval.json"))
            bpe = tokenizador.entrenar(["x", "y"], tok, 288)
            ids = bpe.encode("x").ids
            self.assertEqual(len(ids), 1)
            cfg = ConfigZenith(16, 1, 2, 1, 8, 32, bpe.get_vocab_size(), 32)
            modelo = ZenithModelo(cfg)
            with torch.no_grad():
                for p in modelo.parameters():
                    p.zero_() if p.ndim > 1 else p.fill_(1)
                modelo.peso("token_embd.weight")[ids[0]].fill_(1)
            punto_control.guardar(punto, {"pesos": {n: p.detach() for n, p in modelo.pesos().items()},
                                          "configuracion": json.dumps({"modelo": asdict(cfg)})})
            casos.write_text('{"id":"lazo","idioma":"es","tipo":"manual","texto":"x"}\n', encoding="utf-8")
            self.assertEqual(ev.main(["--antes", str(punto), "--casos", str(casos), "--tokenizador", str(tok),
                                      "--salida", str(salida), "--comparar-bucles", "--nuevos", "8",
                                      "--hilos", "1"]), 0)
            informe = json.loads(salida.read_text())
            diag = informe["diagnostico_decodificacion"]
            par = diag["pares"][0]
            self.assertEqual(diag["modelo"]["parametros"], cfg.parametros())
            self.assertEqual(par["voraz"]["salida"], "xxxxxxxx")
            self.assertEqual(par["con_corte"]["salida"], "x")
            self.assertEqual(par["con_corte"]["pasos_modelo"], 4)
            self.assertEqual(par["con_corte"]["motivo_parada"], "bucle")


if __name__ == "__main__":
    unittest.main()
