"""Regresiones de la frontera entre modelo, vista previa y ejecutor.

Nada de este módulo abre sockets, lanza aplicaciones ni toca el equipo.
"""

import contextlib
import io
import json
import unittest
from unittest.mock import patch

from bookos_assistant import actions, agente, simular
from bookos_assistant.sistema import Resultado


def _llamada(argumentos='{"porcentaje": 40}'):
    return {"type": "function", "function": {"name": "ajustar_volumen", "arguments": argumentos}}


def _respuesta(llamadas, contenido=None, fin="tool_calls"):
    return {"choices": [{"finish_reason": fin, "message": {
        "role": "assistant", "content": contenido, "tool_calls": llamadas,
    }}]}


class FronteraDelModelo(unittest.TestCase):
    def probar(self, *respuestas):
        with (
            patch("bookos_assistant.agente._modelo", return_value="modelo-de-prueba"),
            patch("bookos_assistant.agente._pedir", side_effect=respuestas) as pedir,
            patch("bookos_assistant.agente._ejecutar_herramienta",
                  return_value=("Resultado local.", True)) as despacho,
        ):
            resultado = agente.ejecutar("Pon el volumen al 40")
        return resultado, pedir, despacho

    def test_texto_y_accion_mezclados_no_se_despachan(self):
        r, pedir, despacho = self.probar(_respuesta([_llamada()], "¿Al 40 % o al 50 %?"))
        self.assertFalse(r.ejecutado)
        self.assertIn("mezcla texto y acciones", r.mensaje)
        pedir.assert_called_once()
        despacho.assert_not_called()

    def test_una_respuesta_truncada_o_mal_formada_no_despacha_el_prefijo(self):
        casos = [
            _respuesta([_llamada()], fin="length"),
            _respuesta([_llamada(), None]),
            _respuesta([_llamada(), {"function": []}]),
            _respuesta({"function": _llamada()}),
        ]
        for mensaje in casos:
            with self.subTest(mensaje=mensaje):
                r, pedir, despacho = self.probar(mensaje)
                self.assertFalse(r.ejecutado)
                pedir.assert_called_once()
                despacho.assert_not_called()

    def test_solo_texto_es_una_respuesta_no_una_accion(self):
        r, pedir, despacho = self.probar(_respuesta([], "¿A qué nivel?", "stop"))
        self.assertEqual(r, Resultado("¿A qué nivel?", False))
        pedir.assert_called_once()
        despacho.assert_not_called()

    def test_argumento_repetido_no_se_interpreta_por_precedencia(self):
        r, pedir, despacho = self.probar(
            _respuesta([_llamada('{"porcentaje": 40, "porcentaje": 50}')]),
            _respuesta([], "¿A qué nivel?", "stop"),
        )
        self.assertFalse(r.ejecutado)
        self.assertIn("claves repetidas", r.mensaje)
        self.assertEqual(pedir.call_count, 2)
        despacho.assert_not_called()

    def test_llamada_estructurada_valida_se_despacha_una_vez(self):
        r, pedir, despacho = self.probar(_respuesta([_llamada(), _llamada()]))
        self.assertEqual(r, Resultado("Resultado local.", True))
        pedir.assert_called_once()
        despacho.assert_called_once_with("ajustar_volumen", {"porcentaje": 40})


class SimulacionLocal(unittest.TestCase):
    def test_dry_run_no_llama_al_ejecutor_ni_a_los_proveedores(self):
        with (
            patch("bookos_assistant.sistema.ajustar_volumen") as volumen,
            patch("bookos_assistant.sistema.recordatorio") as recordatorio,
            patch("bookos_assistant.actions._agente_externo") as externa,
            patch("bookos_assistant.agente.ejecutar") as modelo,
        ):
            vista = actions.ejecutar("pon el volumen al 40", simular=True)
            aviso = actions.ejecutar("recuérdame regar las plantas en 5 minutos", simular=True)
            duda = actions.ejecutar("explícamelo", simular=True)
        for doble in (volumen, recordatorio, externa, modelo):
            doble.assert_not_called()
        self.assertFalse(vista.ejecutado)
        self.assertFalse(aviso.ejecutado)
        self.assertFalse(duda.ejecutado)
        self.assertIn("volumen ('abs', 40)", vista.mensaje)
        self.assertIn("recordatorio", aviso.mensaje)
        self.assertIn("ninguna regla local", duda.mensaje)

    def test_cli_de_simulacion_declara_cero_acciones(self):
        out = io.StringIO()
        with patch("bookos_assistant.actions._abrir_aplicacion") as abrir, contextlib.redirect_stdout(out):
            self.assertEqual(simular.main(["abre Firefox"]), 0)
        abrir.assert_not_called()
        self.assertFalse(json.loads(out.getvalue())["ejecutado"])


if __name__ == "__main__":
    unittest.main()
