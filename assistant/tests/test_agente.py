import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from bookos_assistant import agente
from bookos_assistant.actions import ejecutar
from bookos_assistant.sistema import Resultado


def llamada(nombre, **args):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": f"c-{nombre}", "type": "function", "function": {"name": nombre, "arguments": json.dumps(args)}}
        ],
    }


class ServidorFalso(unittest.TestCase):
    """Un /v1 que contesta lo que diga el guion, y recuerda lo que le pidieron."""

    def setUp(self):
        self.guion: list[dict] = []
        self.peticiones: list[dict] = []
        pruebas = self

        class Manejador(BaseHTTPRequestHandler):
            def do_GET(self):
                self._responder({"data": [{"id": "falso"}]})

            def do_POST(self):
                cuerpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                pruebas.peticiones.append(cuerpo)
                self._responder({"choices": [{"message": pruebas.guion.pop(0)}]})

            def _responder(self, datos):
                crudo = json.dumps(datos).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(crudo)))
                self.end_headers()
                self.wfile.write(crudo)

            def log_message(self, *_):
                pass

        self.servidor = ThreadingHTTPServer(("127.0.0.1", 0), Manejador)
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()
        entorno = patch.dict(
            "os.environ",
            {"BOOKOS_LLM_URL": f"http://127.0.0.1:{self.servidor.server_port}/v1", "BOOKOS_LLM_MODEL": ""},
        )
        entorno.start()
        self.addCleanup(entorno.stop)
        self.addCleanup(self.servidor.shutdown)

    def test_abre_la_web_que_nombra_sin_consultar_internet(self):
        self.guion = [llamada("abrir_url", url="https://www.apple.com")]
        with patch("bookos_assistant.actions._abrir_url", return_value=Resultado("He abierto www.apple.com.", True)) as abrir:
            resultado = agente.ejecutar("abre la web de apple")
        abrir.assert_called_once_with("https://www.apple.com")
        self.assertEqual(resultado, Resultado("He abierto www.apple.com.", True))

    def test_no_ofrece_herramientas_de_red(self):
        self.guion = [{"role": "assistant", "content": "No puedo buscar."}]
        agente.ejecutar("busca recetas de lentejas")
        nombres = {h["function"]["name"] for h in self.peticiones[0]["tools"]}
        self.assertFalse(nombres & {"buscar_web", "leer_pagina"})

    def test_si_todo_sale_bien_no_pide_una_segunda_respuesta(self):
        doble = llamada("ajustar_volumen", cambio=-10)
        doble["tool_calls"] += llamada("radio", dispositivo="bluetooth", activar=False)["tool_calls"]
        self.guion = [doble]
        with (
            patch("bookos_assistant.sistema.ajustar_volumen", return_value=Resultado("Volumen al 30 %.", True)) as volumen,
            patch("bookos_assistant.sistema.radio", return_value=Resultado("Bluetooth desactivado.", True)) as radio,
        ):
            resultado = agente.ejecutar("baja el volumen y apaga el bluetooth")
        volumen.assert_called_once_with("rel", -10)
        radio.assert_called_once_with("bluetooth", False)
        self.assertEqual(resultado, Resultado("Volumen al 30 %. Bluetooth desactivado.", True))
        self.assertEqual(len(self.peticiones), 1)

    def test_si_una_accion_falla_vuelve_al_modelo(self):
        self.guion = [llamada("radio", dispositivo="wifi", activar=True), {"role": "assistant", "content": "No hay wifi."}]
        with patch("bookos_assistant.sistema.radio", return_value=Resultado("No pude cambiar wifi: sin tarjeta", False)):
            resultado = agente.ejecutar("enciende el wifi")
        self.assertEqual(resultado, Resultado("No hay wifi.", False))
        self.assertEqual(self.peticiones[1]["messages"][-1]["content"], "No pude cambiar wifi: sin tarjeta")

    def test_argumentos_que_no_son_json_no_rompen_el_bucle(self):
        mala = llamada("abrir_url")
        mala["tool_calls"][0]["function"]["arguments"] = "{url: esto no es json"
        self.guion = [mala, {"role": "assistant", "content": "No entendí."}]
        resultado = agente.ejecutar("abre algo")
        self.assertEqual(resultado.mensaje, "No entendí.")
        self.assertIn("JSON", self.peticiones[1]["messages"][-1]["content"])

    def test_para_tras_el_maximo_de_pasos(self):
        self.guion = [llamada("abrir_url", url="https://a.example")] * agente.MAX_PASOS
        # Una acción que falla siempre obliga a volver al modelo en cada paso.
        with patch("bookos_assistant.actions._abrir_url", return_value=Resultado("falló", False)):
            resultado = agente.ejecutar("bucle infinito")
        self.assertIn("sin pasos", resultado.mensaje)
        self.assertEqual(len(self.peticiones), agente.MAX_PASOS)


class SinModelo(unittest.TestCase):
    def test_sin_servidor_todo_sigue_como_antes(self):
        with patch.dict("os.environ", {"BOOKOS_LLM_URL": "http://127.0.0.1:9/v1", "BOOKOS_LLM_MODEL": ""}):
            self.assertIsNone(agente.ejecutar("lo que sea"))
            resultado = ejecutar("cuéntame un chiste")
        self.assertFalse(resultado.ejecutado)
        self.assertIn("Todavía no sé hacer eso", resultado.mensaje)

    def test_las_reglas_van_antes_que_el_modelo(self):
        with patch("bookos_assistant.agente.ejecutar") as modelo, patch(
            "bookos_assistant.sistema.no_molestar", return_value=Resultado("ok", True)
        ):
            ejecutar("activa el no molestar")
        modelo.assert_not_called()


if __name__ == "__main__":
    unittest.main()
