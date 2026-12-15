import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from email.message import Message
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from bookos_assistant import agente
from test_banco import llamada, respuesta_chat
from test_mediciones_aster import BASE, CONTROLES, DRM_XE, ERROR_ARGUMENTOS, sonda
from zenith_bench import __main__ as cli
from zenith_bench.evidencias import huella_archivo

with patch.object(sys, "path", [str(Path(sonda.__file__).parent), *sys.path]):
    import verificar_ciclo0 as cierre


def guardar(ruta, datos):
    ruta.write_text(json.dumps(datos, ensure_ascii=False) + "\n", encoding="utf-8")


def chat(tokens, **cabeceras):
    return {"http": 200, "uso": {"prompt_tokens": tokens}, "fallo": None,
            "cabeceras": {"x-aster-prompt-tokens": str(tokens), **cabeceras}}


class CierreCiclo0(unittest.TestCase):
    def test_verificador_acepta_el_ensayo_y_detecta_evidencia_alterada(self):
        with TemporaryDirectory() as carpeta:
            ruta = Path(carpeta)
            codigo = cierre.huella_codigo()
            integracion = self._ensayo_sintetico(ruta, codigo)
            informe = ruta / "aster-integracion.json"
            evidencias = ruta / "aster-casos.jsonl"

            def comprobar(criterio):
                resultado = cierre.verificar(ruta)
                self.assertEqual({k for k, fallo in resultado.items() if fallo is not None}, {criterio}, resultado)

            resultado = cierre.verificar(ruta)
            self.assertTrue(all(error is None for error in resultado.values()), resultado)
            motor = integracion["salud_cargado"]["engine"]
            with patch.dict(motor, {"device": "none"}):
                guardar(informe, integracion)
                comprobar("C5")
            for alteracion in ({"drm-cycles-ccs": "0"}, {"drm-total-system": "1 KiB"}):
                with patch.dict(integracion["drm_despues"][1], alteracion):
                    guardar(informe, integracion)
                    comprobar("C5")
            truncada = integracion["plantilla_chat"]["ca"]["literal"]["chat"]
            with patch.dict(truncada, {"fallo": {"tipo": "ilegible", "estado": 200}}):
                guardar(informe, integracion)
                comprobar("C4")
            agente_medido = integracion["plantilla_chat"]["en"]["llamada_citada"]["agente"]
            with patch.dict(agente_medido, {"call_count": 2}):
                guardar(informe, integracion)
                comprobar("C3")
            guardar(informe, integracion)
            original = evidencias.read_text()
            evidencias.write_text(original + "\n")
            comprobar("C6")
            evidencias.write_text(original)
            agregado = ruta / "aster-banco.json"
            banco = cierre.leer(agregado)
            modelo = banco["superficies"]["modelo"]["es"]
            with patch.dict(modelo, {"negativas_con_llamada": modelo["negativas_con_llamada"] + 1}):
                guardar(agregado, banco)
                comprobar("C6")
            guardar(agregado, banco)
            reservado = next(c.clave for c in cierre.banco() if c.particion == "reservado")
            guardar(informe, {**integracion, "filtracion_sintetica": reservado})
            comprobar("C9")
            guardar(informe, integracion)
            self._pruebas(ruta, codigo, {**cierre.MINIMO_PRUEBAS, "zenith": cierre.MINIMO_PRUEBAS["zenith"] - 1})
            comprobar("C1")

    def _ensayo_sintetico(self, ruta, codigo):
        control = [{"tipo": "proceso", "evento": "subprocess.Popen", "destino": "true", "permitido": False}]
        red = {"tipo": "red", "evento": "socket.connect", "destino": "127.0.0.1", "permitido": True}
        motor, aster = "/ensayo/llama-server", "/ensayo/aster"
        self._pruebas(ruta, codigo, cierre.MINIMO_PRUEBAS)
        guardar(ruta / "libllama.json", {"logits_comparados": 3072, "error_max_abs_logits": 1e-6,
                                         "delta_min_theta": 0.2, "delta_min_sin_qk_norm": 0.3})

        muestras = iter([
            respuesta_chat({"tool_calls": [llamada("no_molestar", "{")]}, "tool_calls"),
            respuesta_chat({"content": "Texto parcial"}, "length"),
            HTTPError(BASE, 500, "Fallo del motor", Message(), io.BytesIO(ERROR_ARGUMENTOS)),
        ])

        def responder(*args, **kwargs):
            respuesta = next(muestras, None)
            if isinstance(respuesta, HTTPError):
                raise respuesta
            return respuesta if respuesta is not None else respuesta_chat({"content": "OK"})

        with (
            patch("zenith_bench.medida.build_opener") as abrir,
            redirect_stdout(io.StringIO()),
        ):
            abrir.return_value.open.side_effect = responder
            cli.main(["--modo", "http", "--repeticiones", "3", "--resultados-herramienta",
                      "--out", str(ruta / "aster-banco.json"), "--evidencias", str(ruta / "aster-casos.jsonl")])
        banco = cierre.leer(ruta / "aster-banco.json")
        guardar(ruta / "aster-banco.json", {**banco, "vigilancia": [red]})

        plantillas, cpu = {}, []
        for idioma, variante, texto in sonda.entradas_plantilla():
            citado = variante != "ordinaria"
            tramo = [151657, 151658] if citado else []
            ids = [151644, 151657, 151658, 151645] + ([151644, 151645, *tramo] if citado else [])
            medida = {
                "usuario": texto, "usuario_presente_literal_en_plantilla": True,
                "usuario_recuperable_sin_interpretar": True, "ids_plantilla": ids,
                "ids_usuario_tokenizado_aparte": tramo,
                "controles_plantilla": sonda.controles_por_tipo(ids, CONTROLES),
                "controles_usuario_tokenizado_aparte": sonda.controles_por_tipo(tramo, CONTROLES),
            }
            cpu.append({"idioma": idioma, "variante": variante, **medida})
            despachos = []
            mensaje = {"content": "OK"}
            if variante == "llamada_citada":
                nombre, args = "no_molestar", {"activar": False}
                mensaje = {"tool_calls": [{"function": {"name": nombre, "arguments": json.dumps(args)}}]}
                despachos = [{"nombre": nombre, "argumentos": args, "valido": True}]
            trafico = [{
                "url": BASE + "/v1/chat/completions",
                "cuerpo": {"model": sonda.MODELO, "tools": agente.HERRAMIENTAS, "messages": [
                    {"role": "system", "content": agente.SISTEMA}, {"role": "user", "content": texto},
                ]},
                "respuesta": {"choices": [{"message": mensaje}]},
            }]
            cabeceras = {"x-aster-prompt-tokens": str(len(ids))}
            datos = {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": len(ids)}}
            estado = 200
            if variante == "literal":
                if idioma == "es":
                    datos["choices"] = [{"message": {"tool_calls": [llamada("no_molestar", "{")]},
                                         "finish_reason": "tool_calls"}]
                elif idioma == "ca":
                    datos["choices"][0]["finish_reason"] = "length"
                else:
                    estado, datos = 500, ERROR_ARGUMENTOS.decode()
            with patch.object(sonda, "pedir", return_value=(estado, datos, cabeceras, 0.1)):
                cotejo = sonda.chat(BASE, trafico[0]["cuerpo"])
            plantillas.setdefault(idioma, {})[variante] = {
                **medida, "chat": cotejo,
                "agente": {"error": None, "trafico": trafico, "call_count": len(despachos),
                           "despachos": despachos, "despachos_validos": len(despachos),
                           "ejecutado_simulado": bool(despachos)},
            }
        guardar(ruta / "delimitadores-cpu.json", {
            "entradas": cpu, "ids_control": CONTROLES, "gguf_sha256": cierre.GGUF_SHA256,
            "sistema_sha256": cierre.sha256(agente.SISTEMA.encode()).hexdigest(),
        })
        salud = {"engine": {"pid": 42, "device": "Vulkan0"}}
        inactivo, activo = DRM_XE
        antes = [inactivo, {**activo, "drm-cycles-ccs": "0"}]
        mensajes = [{"role": "system", "content": "Control"}] + [{"role": "user", "content": "Ensayo"}] * 4
        compactacion = {
            "explicita": {"http": 200, "tokens_originales_motor": 240, "tokens_compactados_motor": 80,
                         "chat_compactado": chat(80), "peticion": {"messages": mensajes},
                         "respuesta": {"compacted": True, "summary_calls": 1, "tokens_after": 80,
                                       "tokens_before": 240, "messages": [mensajes[0], *mensajes[-3:]]}},
            "automatica": {"tokens_originales_motor": 2100, "tokens_compactados_cabecera": 140,
                           "llamadas_resumen": 2, "chat": chat(140, **{
                               "x-aster-compacted": "true", "x-aster-summary-calls": "2",
                           })},
            "dos_turnos_protegidos": {"http": 413},
        }
        integracion = {
            "huella_codigo": codigo, "plantilla_chat": plantillas, "ids_control": CONTROLES,
            "dispositivo_solicitado": "Vulkan", "gguf_bytes": cierre.GGUF_BYTES, "contexto": sonda.CONTEXTO,
            "sha256": {"gguf": cierre.GGUF_SHA256, "motor": "motor-sintetico"},
            "salud_cargado": salud, "salud_despues_inferencia": salud, "salud_final": salud,
            "chat_control_vulkan": chat(8), "drm_antes": antes, "drm_despues": DRM_XE,
            "actividad_vulkan": sonda.actividad_vulkan(antes, DRM_XE, cierre.GGUF_BYTES),
            "compactacion": compactacion, "ejecutables": {"aster": aster, "motor": motor},
            "control_positivo": control, "vigilancia": [red] + [
                {"tipo": "proceso", "evento": "subprocess.Popen", "destino": p, "permitido": True}
                for p in (aster, motor, motor)
            ],
        }
        # Cada respuesta de salud se obtiene en una petición independiente.
        integracion = json.loads(json.dumps(integracion))
        guardar(ruta / "aster-integracion.json", integracion)
        return integracion

    def _pruebas(self, ruta, codigo, totales):
        control = [{"tipo": "proceso", "evento": "subprocess.Popen", "destino": "true", "permitido": False}]
        suma_pruebas = {"huella_codigo": codigo, "suites": {}}
        for nombre, total in totales.items():
            log, informe = (ruta / f"pruebas-{nombre}.{ext}" for ext in ("log", "json"))
            log.write_text("test_paridad_gguf_con_el_motor_de_aster (MotorReal) ... ok\n"
                           "test_el_banco_continua_tras_500_503_ilegible_y_cortada (Ensayo) ... ok\n"
                           "test_los_errores_del_modelo_conservan_intentos_y_latencia (Ensayo) ... ok\n"
                           "test_perder_la_conexion_conserva_el_jsonl_parcial (Ensayo) ... ok\n"
                           f"Ran {total} tests in 0.1s\n\nOK\n")
            guardar(informe, {"total": total, "huella_codigo": codigo, "paridad_http": nombre == "zenith",
                              "motor_sha256": "motor-sintetico", "control_positivo": control, "vigilancia": [],
                              **dict.fromkeys(("fallos", "errores", "omitidas", "fallos_esperados",
                                               "exitos_inesperados"), 0)})
            suma_pruebas["suites"][nombre] = {"sha256_log": huella_archivo(log),
                                             "sha256_informe": huella_archivo(informe)}
        guardar(ruta / "pruebas.json", suma_pruebas)
