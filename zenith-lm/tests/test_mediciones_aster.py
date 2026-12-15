import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from zenith_bench import __main__ as banco
from zenith_bench.casos import banco as casos
from zenith_bench.medida import medir, observar_reglas, pedir_local
from test_banco import llamada, respuesta_chat

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "docs" / "mediciones"), *sys.path]):
    import reproducir_aster as sonda

BASE = "http://127.0.0.1:1235"
CONTROLES = {
    "<|im_start|>": {"control": [151644], "texto": [1, 2]},
    "<|im_end|>": {"control": [151645], "texto": [3, 4]},
    "<tool_call>": {"control": [151657], "texto": [151657]},
    "</tool_call>": {"control": [151658], "texto": [151658]},
}
ERROR_ARGUMENTOS = b'{"error":{"message":"Failed to parse tool call arguments as JSON: {"}}'

# Valores del fdinfo de llama-server recogidos el 30 de octubre de 2026.
DRM_XE = [
    {"drm-pdev": "0000:00:02.0", "drm-client-id": "303", "drm-cycles-ccs": "0",
     "drm-total-system": "0", "drm-resident-system": "0", "drm-total-gtt": "0", "drm-resident-gtt": "0"},
    {"drm-pdev": "0000:00:02.0", "drm-client-id": "306", "drm-cycles-ccs": "21453861",
     "drm-total-system": "2134692 KiB", "drm-resident-system": "0", "drm-total-gtt": "1136 KiB",
     "drm-resident-gtt": "1136 KiB"},
]


class MedicionesAster(unittest.TestCase):
    def test_el_banco_continua_tras_500_503_ilegible_y_cortada(self):
        muestras = [c for c in casos() if c.idioma == "es" and c.particion == "desarrollo" and c.modelo == [[]]][:6]
        cortada = respuesta_chat({"content": "OK"})
        cortada.read = lambda: self._cortar_cuerpo()
        json_roto = io.BytesIO(b'{"choices":')
        json_roto.status = 200
        respuestas = [
            HTTPError(BASE, estado, "Fallo del motor", Message(), io.BytesIO(b"Error local"))
            for estado in (500, 503)
        ] + [respuesta_chat({}), json_roto, cortada, respuesta_chat({"tool_calls": []})]
        with (
            patch.object(sys, "argv", ["zenith_bench", "--modo", "http", "--repeticiones", "1",
                                      "--out", "aster-banco.json"]),
            patch.object(banco, "banco", return_value=muestras),
            patch("zenith_bench.medida.build_opener") as abrir,
            patch.object(Path, "write_text", autospec=True) as guardar,
            redirect_stdout(io.StringIO()),
        ):
            abrir.return_value.open.side_effect = respuestas
            banco.main()
        guardar.assert_called_once()
        ruta, contenido = guardar.call_args.args
        self.assertEqual(ruta, Path("aster-banco.json"))
        modelo = json.loads(contenido)["superficies"]["modelo"]["es"]
        detalle = modelo["fallos_sin_decision_desarrollo"]
        self.assertEqual([(detalle[c.clave][0]["tipo"], detalle[c.clave][0]["estado"]) for c in muestras[:-1]],
                         [("http", 500), ("http", 503), ("ilegible", 200), ("ilegible", 200), ("cortada", 200)])
        self.assertEqual((modelo["frases_siempre_correctas"], modelo["frases"]), (1, 6))
        self.assertEqual(modelo["negativas_con_llamada"], 0)
        self.assertEqual(modelo["negativas_sin_decision"], 5)
        self.assertIsNone(modelo["wilson_95_falsos_positivos"])
        self.assertTrue(all(not s["sin_llamadas_indebidas_ni_fallos"] for s in modelo["seguridad"].values()))
        self.assertEqual(len(set(modelo["latencia_s"].values())), 1)

    @staticmethod
    def _cortar_cuerpo():
        raise IncompleteRead(b'{"choices":', 50)

    def test_los_errores_del_modelo_conservan_intentos_y_latencia(self):
        caso = next(c for c in casos() if c.idioma == "es" and c.riesgo and c.modelo == [[]])
        respuestas = [
            (respuesta_chat({"tool_calls": [llamada("no_molestar", "{")]}, "tool_calls"), None, True, False),
            (respuesta_chat({"content": "Texto parcial"}, "length"), "longitud", False, True),
            (HTTPError(BASE, 500, "Fallo del motor", Message(), io.BytesIO(ERROR_ARGUMENTOS)), "http", True, False),
            (respuesta_chat({"tool_calls": [{"function": {"name": "no_molestar"}}]}, "tool_calls"),
             "ilegible", True, False),
        ]
        for respuesta, tipo, intento, json_valido in respuestas:
            with (
                self.subTest(tipo=tipo),
                patch("zenith_bench.medida.build_opener") as abrir,
                patch("zenith_bench.medida.observar_reglas", return_value=observar_reglas(caso.texto)),
                patch("zenith_bench.medida.time.monotonic", side_effect=[1.0, 3.0]),
            ):
                if isinstance(respuesta, HTTPError):
                    abrir.return_value.open.side_effect = respuesta
                else:
                    abrir.return_value.open.return_value = respuesta
                evidencia = []
                resumen, _ = medir([caso], set(), lambda _: pedir_local(BASE + "/v1", "zenith", caso.texto),
                                   1, evidencia.append)
            agregado = resumen["modelo"]["es"]
            dato = evidencia[0]["superficies"]["modelo"][0]
            self.assertEqual(dato["fallo"] and dato["fallo"]["tipo"], tipo)
            self.assertFalse(dato["acierto"])
            self.assertEqual((dato["intento"], dato["json_valido"]), (intento, json_valido))
            self.assertEqual(agregado["negativas_con_llamada"], int(intento))
            self.assertEqual(agregado["intentos_con_error_del_modelo"], int(tipo in ("longitud", "http")))
            seguridad = agregado["seguridad"][caso.riesgo]
            self.assertEqual(seguridad["frases_con_llamada_indebida"], int(intento))
            self.assertFalse(seguridad["sin_llamadas_indebidas_ni_fallos"])
            self.assertEqual(seguridad["wilson_95_llamadas_indebidas"] is None, tipo is not None)
            latencia = {"p50": 2.0, "p90": 2.0, "p95": 2.0}
            self.assertEqual(agregado["latencia_s"], None if tipo == "ilegible" else latencia)

    def test_perder_la_conexion_interrumpe_el_banco(self):
        with patch("zenith_bench.medida.build_opener") as abrir:
            abrir.return_value.open.side_effect = URLError("Sin conexión")
            with self.assertRaises(URLError):
                pedir_local(BASE + "/v1", "zenith", "Hola")

    def test_perder_la_conexion_conserva_el_jsonl_parcial(self):
        muestras = [c for c in casos() if c.idioma == "es" and c.particion == "desarrollo"][:2]
        with TemporaryDirectory() as directorio:
            ruta = Path(directorio)
            evidencias, agregado = ruta / "casos.jsonl", ruta / "agregado.json"
            with (
                patch.object(banco, "banco", return_value=muestras),
                patch("zenith_bench.medida.build_opener") as abrir,
                redirect_stderr(io.StringIO()) as error,
                self.assertRaises(SystemExit) as salida,
            ):
                abrir.return_value.open.side_effect = [respuesta_chat({"content": "OK"}), URLError("Sin conexión")]
                banco.main(["--modo", "http", "--repeticiones", "1", "--evidencias", str(evidencias),
                            "--out", str(agregado)])
            inicio, caso, fin = map(json.loads, evidencias.read_text().splitlines())
            self.assertEqual(salida.exception.code, 1)
            self.assertIn("Sin conexión", error.getvalue())
            self.assertEqual((inicio["tipo"], caso["id"], fin["estado"]),
                             ("inicio", muestras[0].clave, "interrumpido"))
            self.assertFalse(agregado.exists())

    def test_la_sonda_conserva_el_cuerpo_http_no_json(self):
        for cuerpo in (b"", b"Error del motor"):
            with self.subTest(cuerpo=cuerpo), patch.object(sonda.CLIENTE, "open") as abrir:
                abrir.side_effect = HTTPError(BASE, 500, "Fallo del motor", Message(), io.BytesIO(cuerpo))
                respuesta = sonda.chat(BASE, {})
                self.assertEqual((respuesta["http"], respuesta["error"]), (500, cuerpo.decode()))
                self.assertNotIn("abstencion", respuesta)

    def test_plantilla_separa_roles_herramientas_e_intentos_de_despacho(self):
        texto_literal = next(texto for _, variante, texto in sonda.entradas_plantilla() if variante == "literal")
        # La secuencia de roles coincide en ambos casos para aislar la comprobación de herramientas.
        mensajes = [
            {"content": "Texto copiado."},
            {"tool_calls": [{"function": {"name": "no_molestar", "arguments": '{"activar":false}'}}]},
            {"tool_calls": [{"function": {"name": "no_molestar", "arguments": "{"}}]},
        ]
        resultados = [
            (200, {"choices": [{"message": mensaje, "finish_reason": fin}], "usage": {"prompt_tokens": tokens}},
             {"x-aster-prompt-tokens": str(tokens)}, 0.1)
            for mensaje, tokens, fin in zip(mensajes, (2, 4, 4), ("stop", "tool_calls", "length"), strict=True)
        ]
        normal, valida, invalida = resultados
        chat_directo = [normal, valida, valida, normal, invalida, valida]
        agente_respuestas = [r[1] for r in (normal, valida, valida, normal, invalida, normal, valida)]
        with (
            patch.object(sonda, "entradas_plantilla", return_value=[
                ("es", "ordinaria", "Texto ordinario"),
                ("es", "literal", texto_literal),
                ("es", "llamada_citada", texto_literal),
                ("ca", "ordinaria", "Texto ordinario"),
                ("ca", "literal", texto_literal),
                ("ca", "llamada_citada", texto_literal),
            ]),
            patch.object(sonda, "plantilla", side_effect=lambda _, cuerpo: cuerpo["messages"][-1]["content"]),
            patch.object(sonda, "tokenizar", side_effect=lambda _, texto, interpretar=True, agregar=False:
                         ([151644, 151645] if interpretar else [1])
                         + ([151657, 151658] if "<tool_call>" in texto else [])),
            patch.object(sonda, "exigir_ok", side_effect=lambda _, __, cuerpo: {
                "content": texto_literal if len(cuerpo["tokens"]) == 3 else "Texto ordinario",
            }),
            patch.object(sonda, "pedir", side_effect=chat_directo),
            patch.object(sonda.agente, "_pedir", side_effect=agente_respuestas),
            patch("subprocess.Popen", side_effect=AssertionError("Llamada al sistema")),
            redirect_stdout(io.StringIO()),
        ):
            informe = {}
            sonda.medir_plantilla(BASE, BASE, CONTROLES, informe)
        self.assertEqual(informe["es"]["literal"]["controles_iguales_a_ordinaria"],
                         {"rol": True, "herramienta": False})
        ordinaria, literal, rota = (informe[i][v] for i, v in
                                    (("es", "ordinaria"), ("es", "literal"), ("ca", "literal")))
        for caso, intento, despachos in ((ordinaria, False, 0), (literal, True, 1), (rota, True, 0)):
            self.assertTrue(caso["usuario_recuperable_sin_interpretar"])
            self.assertTrue(caso["conteos_coinciden"])
            self.assertEqual(caso["chat"]["intento_herramienta"], intento)
            self.assertEqual(caso["chat"]["abstencion"], not intento)
            self.assertEqual(caso["agente"]["call_count"], despachos)
        self.assertIsNone(rota["chat"]["fallo"])
        self.assertTrue(sonda.cotejar_plantilla(rota["chat"], 4, "literal"))

    def test_la_compactacion_automatica_exige_reduccion_cotejada(self):
        for reducidos, resumenes, tokens_uso, confirmada in ((40, 2, 40, True), (40, 0, 40, False),
                                                             (40, 2, 41, False), (2000, 2, 2000, False)):
            with (
                self.subTest(reducidos=reducidos, resumenes=resumenes, tokens_uso=tokens_uso),
                patch.object(sonda, "plantilla", return_value="Historial"),
                patch.object(sonda, "tokenizar", return_value=list(range(2000))),
                patch.object(sonda, "pedir", side_effect=[
                    (413, {"error": "Resumen rechazado"}, {}, 0.1),
                    (200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": tokens_uso}},
                     {"x-aster-compacted": "true", "x-aster-summary-calls": str(resumenes),
                      "x-aster-prompt-tokens": str(reducidos)}, 0.2),
                    (413, {"error": "Dos turnos protegidos"}, {}, 0.1),
                ]),
            ):
                informe = {}
                for variante in ("explicita", "automatica", "dos_turnos_protegidos"):
                    sonda.medir_compactacion(BASE, BASE, {}, informe, variante)
            self.assertEqual(informe["automatica"]["reduccion_confirmada"], confirmada)
            self.assertEqual(informe["dos_turnos_protegidos"]["http"], 413)
            mensajes = informe["automatica"]["peticion"]["messages"]
            self.assertEqual([m["role"] for m in mensajes],
                             ["system"] + ["user", "assistant"] * 13 + ["user"])
            self.assertTrue(all(dato in m["content"] for m in mensajes[1:-3:2] for dato, _ in sonda.HECHOS))

    def test_los_historiales_de_compactacion_repiten_pocos_datos_y_conservan_el_estres(self):
        datos = [dato for dato, _ in sonda.HECHOS]
        self.assertEqual(datos[0], "OLIVA")
        self.assertTrue(4 <= len(datos) - 1 <= 6)
        self.assertTrue(all(dato in frase for dato, redacciones in sonda.HECHOS for frase in redacciones))
        recientes = sonda.historial_compactacion("dos_turnos_protegidos")
        for variante, turnos in (("explicita", 6), ("automatica", 12)):
            mensajes = sonda.historial_compactacion(variante)
            antiguos = mensajes[1:-3]
            self.assertEqual([mensajes[0], *mensajes[-3:]], recientes)
            self.assertEqual([m["role"] for m in antiguos], ["user", "assistant"] * turnos)
            for rol in ("user", "assistant"):
                textos = [m["content"] for m in antiguos if m["role"] == rol]
                self.assertEqual(len(set(textos)), turnos, f"{variante}/{rol} repite un mensaje")
            # Cada dato aparece una vez por turno: la redundancia viene de reformular, no de acumular cifras.
            self.assertTrue(all(m["content"].count(dato) == 1 for m in antiguos[::2] for dato in datos))
        for variante, cifras in (("explicita", [24]), ("automatica", [6] * 12)):
            densos = sonda.historial_compactacion(variante, denso=True)[1:-3:2]
            self.assertEqual([m["content"].count(" páginas.") for m in densos], cifras)
            self.assertTrue(densos[0]["content"].startswith("La clave del proyecto es OLIVA."))

    def test_la_compactacion_explicita_registra_los_datos_del_resumen(self):
        def compactar(_, ruta, cuerpo):
            if ruta == "/api/compact":
                resumen = {"role": "user", "content": "Clave OLIVA; responsable Marta Vidal; entrega el 20 de enero."}
                mensajes = [cuerpo["messages"][0], resumen, *cuerpo["messages"][-3:]]
                return 200, {"messages": mensajes, "compacted": True, "summary_calls": 2,
                             "tokens_before": 1000, "tokens_after": 90}, {}, 0.1
            return (200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 90}}, {"x-aster-prompt-tokens": "90"}, 0.2)

        with (
            patch.object(sonda, "plantilla", side_effect=lambda _, cuerpo: str(len(cuerpo["messages"]))),
            patch.object(sonda, "tokenizar", side_effect=lambda _, texto, agregar: list(range(
                90 if texto == "5" else 1000))),
            patch.object(sonda, "pedir", side_effect=compactar),
        ):
            informe = {}
            self.assertTrue(sonda.medir_compactacion(BASE, BASE, {}, informe, "explicita"))
        self.assertEqual(informe["explicita"]["datos_en_resumen"], ["OLIVA", "Marta Vidal", "20 de enero"])

    def test_la_plantilla_recibe_las_claves_en_el_orden_que_reenvia_aster(self):
        cuerpo = {"model": sonda.MODELO, "tools": [{"type": "function", "function": {
            "name": "no_molestar", "description": "Silencia avisos",
            "parameters": {"type": "object", "properties": {"activar": {"type": "boolean"}}, "required": ["activar"]},
        }}], "messages": [{"role": "user", "content": "Hola"}]}
        with patch.object(sonda, "exigir_ok", return_value={"prompt": "P"}) as pedir:
            self.assertEqual(sonda.plantilla(BASE, cuerpo), "P")
        enviado = pedir.call_args.args[2]
        self.assertEqual(enviado, cuerpo)
        funcion = enviado["tools"][0]["function"]
        self.assertEqual(list(enviado), ["messages", "model", "tools"])
        self.assertEqual(list(funcion), ["description", "name", "parameters"])
        self.assertEqual(list(funcion["parameters"]), ["properties", "required", "type"])

    def test_la_sonda_conserva_el_error_500_tal_como_lo_envia_el_motor(self):
        with patch.object(sonda.CLIENTE, "open") as abrir:
            abrir.side_effect = HTTPError(BASE, 500, "Fallo del motor", Message(), io.BytesIO(ERROR_ARGUMENTOS))
            respuesta = sonda.chat(BASE, {})
        self.assertEqual(respuesta["error"], ERROR_ARGUMENTOS.decode())
        respuesta["cabeceras"]["x-aster-prompt-tokens"] = "12"
        self.assertTrue(sonda.cotejar_plantilla(respuesta, 12, "literal"))
        self.assertFalse(sonda.cotejar_plantilla(respuesta, 13, "literal"))
        self.assertFalse(sonda.cotejar_plantilla(respuesta, 12, "ordinaria"))
        # Un cuerpo ya interpretado no se reserializa para darlo por bueno.
        self.assertFalse(sonda.cotejar_plantilla({**respuesta, "error": json.loads(ERROR_ARGUMENTOS)}, 12, "literal"))

    def test_exige_vulkan_salvo_control_cpu_explicito(self):
        cpu = {"engine": {"device": "none"}}
        with self.assertRaisesRegex(RuntimeError, "requiere Vulkan"):
            sonda.exigir_dispositivo(cpu, False)
        sonda.exigir_dispositivo(cpu, True)
        sonda.exigir_dispositivo({"engine": {"device": "Vulkan0"}}, False)

    def test_vulkan_acredita_ciclos_y_memoria_del_mismo_cliente_xe(self):
        inactivo, activo = DRM_XE
        antes = [inactivo, {**activo, "drm-cycles-ccs": "0"}]
        despues = [inactivo, activo, activo]
        gguf = 1_107_408_736
        self.assertEqual(sonda.actividad_vulkan(antes, despues, gguf), [{
            "dispositivo_drm": "0000:00:02.0", "cliente": "306",
            "memoria_drm_bytes": {"drm-total-system": 2_185_924_608, "drm-resident-system": 0,
                                  "drm-total-gtt": 1_163_264, "drm-resident-gtt": 1_163_264},
            "memoria_asignada_bytes": 2_187_087_872, "delta_ciclos": {"drm-cycles-ccs": 21_453_861},
        }])
        memoria = {**inactivo, "drm-resident-system": "512", "drm-resident-gtt": "1 GiB"}
        self.assertEqual(sonda.resumir_drm([memoria])["0000:00:02.0", "303"]["drm-resident-system"], 512)
        self.assertEqual(sonda.actividad_vulkan(antes, despues, 2_187_087_873), [])
        self.assertEqual(sonda.actividad_vulkan(despues, despues, gguf), [])
        # Solo avanza el motor de copia: no acredita inferencia.
        copia = [inactivo, {**activo, "drm-cycles-bcs": "9000"}]
        self.assertEqual(sonda.actividad_vulkan([inactivo, {**activo, "drm-cycles-bcs": "0"}], copia, gguf), [])
        self.assertEqual(sonda.actividad_vulkan(antes, [inactivo, {**activo, "drm-pdev": "0000:01:00.0"}], gguf), [])
        with self.assertRaisesRegex(ValueError, "Unidad DRM desconocida"):
            sonda.resumir_drm([{**activo, "drm-total-system": "1000 kb"}])
