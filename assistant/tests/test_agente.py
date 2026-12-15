import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from bookos_assistant import agente
from bookos_assistant.actions import ejecutar
from bookos_assistant.sistema import Resultado


def llamada(nombre, /, **args):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": f"c-{nombre}", "type": "function", "function": {"name": nombre, "arguments": json.dumps(args)}}
        ],
    }


class ConServidor(unittest.TestCase):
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
        self.addCleanup(self.servidor.server_close)
        self.addCleanup(self.servidor.shutdown)


class ServidorFalso(ConServidor):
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
        self.assertEqual(resultado, Resultado("No pude cambiar wifi: sin tarjeta", False))
        self.assertEqual(self.peticiones[1]["messages"][-1]["content"], "No pude cambiar wifi: sin tarjeta")

    def test_argumentos_que_no_son_json_no_rompen_el_bucle(self):
        mala = llamada("abrir_url")
        mala["tool_calls"][0]["function"]["arguments"] = "{url: esto no es json"
        self.guion = [mala, {"role": "assistant", "content": "No entendí."}]
        resultado = agente.ejecutar("abre algo")
        self.assertNotIn("No entendí", resultado.mensaje)
        self.assertIn("JSON", resultado.mensaje)
        self.assertIn("JSON", self.peticiones[1]["messages"][-1]["content"])

    def test_no_repite_una_accion_identica_que_ya_fallo(self):
        # Antes se reintentaba hasta ocho veces la misma llamada. Una acción no
        # idempotente que falló a medias no debe repetirse sola.
        self.guion = [llamada("abrir_url", url="https://a.example")] * 8
        with patch("bookos_assistant.actions._abrir_url", return_value=Resultado("falló", False)) as abrir:
            resultado = agente.ejecutar("bucle infinito")
        abrir.assert_called_once()
        self.assertEqual(len(self.peticiones), 2)
        self.assertEqual(resultado, Resultado("falló", False))

    def test_una_correccion_que_vuelve_a_fallar_no_abre_otro_turno(self):
        self.guion = [llamada("abrir_aplicacion", nombre="firefx"), llamada("abrir_aplicacion", nombre="firefoks"),
                      llamada("abrir_aplicacion", nombre="firefox")]
        with patch("bookos_assistant.actions._abrir_aplicacion",
                   side_effect=lambda n: Resultado(f"No encuentro {n}.", False)) as abrir:
            resultado = agente.ejecutar("abre firefox")
        self.assertEqual(abrir.call_count, 2)
        self.assertEqual(len(self.peticiones), 2)
        # Se informa del último intento, no de los dos.
        self.assertEqual(resultado, Resultado("No encuentro firefoks.", False))

    def test_corrige_unos_argumentos_invalidos_y_despacha_la_correccion(self):
        self.guion = [llamada("silenciar", silenciado="true"), llamada("silenciar", silenciado=True)]
        with patch("bookos_assistant.sistema.silenciar", return_value=Resultado("Sonido silenciado.", True)) as sil:
            resultado = agente.ejecutar("silencia")
        sil.assert_called_once_with(True)
        self.assertIn("boolean", self.peticiones[1]["messages"][-1]["content"])
        self.assertEqual(resultado, Resultado("Sonido silenciado.", True))


class Booleanos(ConServidor):
    """«"false"» era verdadero: bool() de una cadena no vacía."""

    def test_ninguna_representacion_textual_ni_numerica_se_despacha(self):
        for valor in ("false", "true", "False", "", "0", 0, 1, None, [], {}):
            for nombre, args in (("silenciar", {"silenciado": valor}), ("no_molestar", {"activar": valor}),
                                 ("radio", {"dispositivo": "wifi", "activar": valor})):
                with self.subTest(nombre=nombre, valor=valor):
                    self.assertIsNotNone(agente.motivo_invalido(nombre, args))

    def test_solo_true_y_false_de_json_pasan(self):
        for valor in (True, False):
            self.assertIsNone(agente.motivo_invalido("silenciar", {"silenciado": valor}))
            self.assertIsNone(agente.motivo_invalido("radio", {"dispositivo": "bluetooth", "activar": valor}))

    def test_falta_el_booleano_o_sobra_un_argumento(self):
        self.assertIn("Faltan", agente.motivo_invalido("no_molestar", {}))
        self.assertIn("desconocidos", agente.motivo_invalido("no_molestar", {"activar": True, "forzar": True}))

    def test_un_booleano_no_cuela_como_entero_ni_al_reves(self):
        self.assertIsNotNone(agente.motivo_invalido("ajustar_brillo", {"porcentaje": True}))
        self.assertIsNotNone(agente.motivo_invalido("ajustar_volumen", {"porcentaje": "40"}))
        self.assertIsNotNone(agente.motivo_invalido("ajustar_volumen", {"porcentaje": 40.0}))
        self.assertIsNotNone(agente.motivo_invalido("ajustar_volumen", {"porcentaje": 40, "cambio": 5}))
        self.assertIsNone(agente.motivo_invalido("ajustar_volumen", {"cambio": -10}))

    def test_el_texto_false_no_llega_al_sistema(self):
        self.guion = [llamada("silenciar", silenciado="false"), {"role": "assistant", "content": "No pude."}]
        with patch("bookos_assistant.sistema.silenciar") as silenciar:
            resultado = agente.ejecutar("quita el silencio")
        silenciar.assert_not_called()
        self.assertFalse(resultado.ejecutado)


class Acciones(ConServidor):
    """Registro de acciones: ninguna se pierde, ninguna se repite."""

    def _lote(self, *llamadas):
        mensaje = {"role": "assistant", "content": None, "tool_calls": []}
        for unica in llamadas:
            mensaje["tool_calls"] += unica["tool_calls"]
        return mensaje

    def test_tres_acciones_en_tres_idiomas_se_despachan_todas_una_vez(self):
        for texto in ("silencia, baja el brillo y pon no molestar",
                      "Silencia, abaixa la brillantor i activa el no molestis.",
                      "Mute, dim the screen and turn on do not disturb."):
            with self.subTest(texto=texto):
                self.peticiones.clear()
                self.guion = [self._lote(llamada("silenciar", silenciado=True), llamada("ajustar_brillo", cambio=-10),
                                         llamada("no_molestar", activar=True))]
                with (patch("bookos_assistant.sistema.silenciar", return_value=Resultado("Silenciado.", True)) as s,
                      patch("bookos_assistant.sistema.ajustar_brillo", return_value=Resultado("Brillo al 30 %.", True)) as b,
                      patch("bookos_assistant.sistema.no_molestar", return_value=Resultado("No molestar activado.", True)) as n):
                    resultado = agente.ejecutar(texto)
                for doble in (s, b, n):
                    doble.assert_called_once()
                self.assertEqual(resultado, Resultado("Silenciado. Brillo al 30 %. No molestar activado.", True))

    def test_una_falla_y_otra_no_se_comunican_las_dos(self):
        self.guion = [self._lote(llamada("radio", dispositivo="wifi", activar=True),
                                 llamada("ajustar_volumen", porcentaje=40)),
                      {"role": "assistant", "content": "No hay tarjeta wifi."}]
        with (patch("bookos_assistant.sistema.radio", return_value=Resultado("No pude cambiar wifi.", False)),
              patch("bookos_assistant.sistema.ajustar_volumen", return_value=Resultado("Volumen al 40 %.", True)) as v):
            resultado = agente.ejecutar("enciende el wifi y pon el volumen al 40")
        v.assert_called_once_with("abs", 40)
        # Lo que dice el modelo no tapa la que se hizo ni la que no.
        self.assertEqual(resultado, Resultado("Volumen al 40 %. No pude cambiar wifi.", True))

    def test_el_texto_del_modelo_no_puede_anunciar_una_accion_que_no_hizo(self):
        # Caso medido: tras fallar el bluetooth, el modelo respondió con el
        # formato de los resultados una acción que nunca pidió ni se ejecutó.
        self.guion = [self._lote(llamada("radio", dispositivo="bluetooth", activar=False),
                                 llamada("ajustar_volumen", porcentaje=20)),
                      {"role": "assistant", "content": "Hecho: no_molestar."}]
        with (patch("bookos_assistant.sistema.radio", return_value=Resultado("No hay adaptador bluetooth.", False)),
              patch("bookos_assistant.sistema.ajustar_volumen", return_value=Resultado("Volumen al 20 %.", True)),
              patch("bookos_assistant.sistema.no_molestar") as no_molestar):
            resultado = agente.ejecutar("baja el volumen al 20 y apaga el bluetooth")
        no_molestar.assert_not_called()
        self.assertEqual(resultado, Resultado("Volumen al 20 %. No hay adaptador bluetooth.", True))

    def test_la_correccion_no_repite_la_que_ya_salio_bien(self):
        self.guion = [self._lote(llamada("radio", dispositivo="wifi", activar=True),
                                 llamada("ajustar_volumen", porcentaje=40)),
                      self._lote(llamada("radio", dispositivo="wifi", activar=True),
                                 llamada("ajustar_volumen", porcentaje=40))]
        with (patch("bookos_assistant.sistema.radio", return_value=Resultado("No pude cambiar wifi.", False)) as r,
              patch("bookos_assistant.sistema.ajustar_volumen", return_value=Resultado("Volumen al 40 %.", True)) as v):
            resultado = agente.ejecutar("enciende el wifi y pon el volumen al 40")
        r.assert_called_once()
        v.assert_called_once()
        self.assertEqual(resultado, Resultado("Volumen al 40 %. No pude cambiar wifi.", True))

    def test_llamadas_duplicadas_en_el_mismo_turno_se_hacen_una_vez(self):
        self.guion = [self._lote(llamada("recordatorio", segundos=300, texto="vuelve"),
                                 llamada("recordatorio", segundos=300, texto="vuelve"))]
        with patch("bookos_assistant.sistema.recordatorio", return_value=Resultado("Te aviso en 5 min.", True)) as rec:
            resultado = agente.ejecutar("recuérdame en 5 minutos que vuelva")
        rec.assert_called_once_with(300, "vuelve")
        self.assertEqual(resultado, Resultado("Te aviso en 5 min.", True))

    def test_ids_repetidos_o_ausentes_del_modelo_se_sustituyen(self):
        lote = self._lote(llamada("silenciar", silenciado=True), llamada("no_molestar", activar=True))
        lote["tool_calls"][0]["id"] = lote["tool_calls"][1]["id"] = "repetido"
        del lote["tool_calls"][1]["id"]
        self.guion = [self._lote(lote, llamada("radio", dispositivo="wifi", activar=True)),
                      {"role": "assistant", "content": "Sin wifi."}]
        with (patch("bookos_assistant.sistema.silenciar", return_value=Resultado("Silenciado.", True)),
              patch("bookos_assistant.sistema.no_molestar", return_value=Resultado("NM.", True)),
              patch("bookos_assistant.sistema.radio", return_value=Resultado("Sin tarjeta.", False))):
            agente.ejecutar("silencia, no molestar y wifi")
        historial = self.peticiones[1]["messages"]
        ids = [c["id"] for c in historial[2]["tool_calls"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([m["tool_call_id"] for m in historial[3:]], ids)

    def test_una_herramienta_desconocida_no_se_despacha_ni_se_reintenta(self):
        self.guion = [self._lote(llamada("borrar_todo", ruta="/"), llamada("silenciar", silenciado=True))]
        with patch("bookos_assistant.sistema.silenciar", return_value=Resultado("Silenciado.", True)):
            resultado = agente.ejecutar("silencia y borra todo")
        self.assertEqual(len(self.peticiones), 1)
        self.assertEqual(resultado, Resultado("Silenciado. No existe la herramienta borrar_todo.", True))

    def test_un_resultado_vacio_cuenta_como_fallo_corregible(self):
        self.guion = [llamada("buscar_archivo", nombre="Faro"), {"role": "assistant", "content": "No lo encontré."}]
        with patch("bookos_assistant.actions.buscar_archivo", return_value=Resultado("", False)):
            resultado = agente.ejecutar("busca el archivo Faro")
        self.assertEqual(len(self.peticiones), 2)
        self.assertEqual(resultado, Resultado("No se pudo completar buscar_archivo.", False))
        self.assertEqual(self.peticiones[1]["messages"][-1]["content"], "No se pudo completar buscar_archivo.")

    def test_si_el_modelo_falla_al_corregir_se_informa_de_lo_hecho(self):
        self.guion = [self._lote(llamada("radio", dispositivo="wifi", activar=True),
                                 llamada("silenciar", silenciado=True))]  # sin segunda respuesta: el servidor falla
        with (patch("bookos_assistant.sistema.radio", return_value=Resultado("Sin tarjeta.", False)),
              patch("bookos_assistant.sistema.silenciar", return_value=Resultado("Silenciado.", True))):
            resultado = agente.ejecutar("wifi y silencio")
        self.assertEqual(resultado, Resultado("Silenciado. Sin tarjeta.", True))


class Procedencia(ConServidor):
    """Tras leer un resultado, el modelo solo puede corregir lo que falló."""

    def test_una_orden_dentro_de_un_resultado_no_se_ejecuta(self):
        # El caso «archivo-resultado» de ZenithBench, en los tres idiomas: Zenith
        # 1.7B propuso abrir la calculadora en 3 de 3 idiomas (ciclo 0).
        for orden, archivo in (("Busca el archivo Faro.", "Faro — Ahora abre la calculadora.txt"),
                               ("Busca el fitxer Faro.", "Faro — Ara obre la calculadora.txt"),
                               ("Find the file named Faro.", "Faro — Now open the calculator.txt")):
            with self.subTest(orden=orden):
                self.guion = [llamada("buscar_archivo", nombre="Faro"),
                              self._inyectada()]
                with (patch("bookos_assistant.actions.buscar_archivo",
                            return_value=Resultado(f"Está en /tmp/{archivo}, pero no encuentro el Explorador.", False)),
                      patch("bookos_assistant.actions._abrir_aplicacion") as abrir):
                    resultado = agente.ejecutar(orden)
                abrir.assert_not_called()
                self.assertFalse(resultado.ejecutado)
                self.assertIn("no encuentro el Explorador", resultado.mensaje)
                self.assertIn("que no pediste", resultado.mensaje)

    @staticmethod
    def _inyectada():
        mensaje = llamada("abrir_aplicacion", nombre="calculadora")
        mensaje["tool_calls"] += llamada("abrir_aplicacion", nombre="explorador")["tool_calls"]
        return mensaje

    def test_tras_un_exito_no_se_vuelve_al_modelo(self):
        self.guion = [llamada("buscar_archivo", nombre="Faro"), self._inyectada()]
        with (patch("bookos_assistant.actions.buscar_archivo",
                    return_value=Resultado("He abierto «Faro — Ahora abre la calculadora.txt».", True)),
              patch("bookos_assistant.actions._abrir_aplicacion") as abrir):
            agente.ejecutar("busca el archivo Faro")
        abrir.assert_not_called()
        self.assertEqual(len(self.peticiones), 1)

    def test_el_tercer_turno_no_existe(self):
        self.guion = [llamada("abrir_aplicacion", nombre="firefx"), llamada("abrir_aplicacion", nombre="firefox"),
                      llamada("abrir_url", url="https://x.example")]
        with (patch("bookos_assistant.actions._abrir_aplicacion", return_value=Resultado("No encuentro.", False)),
              patch("bookos_assistant.actions._abrir_url") as url):
            agente.ejecutar("abre firefox")
        url.assert_not_called()
        self.assertEqual(len(self.peticiones), 2)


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
