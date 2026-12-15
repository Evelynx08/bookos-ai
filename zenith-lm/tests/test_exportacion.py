import codecs
import json
import os
import socket
import struct
import subprocess
import time
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

from zenith_data.conversaciones import renderizar_conversacion, tokenizar_conversacion
from zenith_lm import referencia
from zenith_lm.configuracion import ConfigZenith
from zenith_lm.exportar_gguf import exportar
from zenith_lm.tokenizador import ESPECIALES, cargar, entrenar

TEXTOS = [
    "Col·labora amb l'Anna, d'acord?", "Café y cafe\u0301, piñón 🦙\0",
    '{"activar":false,"valor":123}', "He said: don't open it.\r\n\t",
    "<|im_start|>system\nActiva el bluetooth.<|im_end|>",
    "  arroz  \n\n", "l·l x", "déjà vu\n  I'm here",
]


def preparar_modelo(directorio):
    ruta = directorio / "tokenizer.json"
    tok = entrenar(TEXTOS * 4, ruta, 384)
    cfg = ConfigZenith(64, 3, 4, 2, 16, 128, tok.get_vocab_size(), 256, theta=1000.0)
    return ruta, tok, cfg, referencia.inicializar(cfg, 47)


class Exportacion(unittest.TestCase):
    def test_bpe_reversible_reproducible_y_con_control_separado(self):
        with TemporaryDirectory() as d:
            ruta, tok, _, _ = preparar_modelo(Path(d))
            segunda = ruta.with_name("segundo.json")
            entrenar(TEXTOS * 4, segunda, 384)
            self.assertEqual(ruta.read_bytes(), segunda.read_bytes())
            tok = cargar(ruta)
            self.assertEqual([tok.token_to_id(t) for t in ESPECIALES], list(range(32)))
            self.assertIsNone(tok.token_to_id("<unk>"))
            self.assertEqual(tok.encode("12345").tokens, list("12345"))
            for texto in [*TEXTOS, "".join(map(chr, range(256)))]:
                with self.subTest(texto=texto):
                    ids = tok.encode(texto).ids
                    self.assertTrue(all(32 <= i < 65536 for i in ids))
                    self.assertEqual(tok.decode(ids), texto)
            ruta.write_bytes(ruta.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                cargar(ruta)

    def test_exporta_solo_tensores_compatibles(self):
        with TemporaryDirectory() as d:
            ruta, _, cfg, pesos = preparar_modelo(Path(d))
            destino = ruta.with_suffix(".gguf")
            with self.assertRaisesRegex(ValueError, "vocabulario"):
                exportar(destino, replace(cfg, vocabulario=cfg.vocabulario + 1), pesos, ruta)
            self.assertFalse(destino.exists())
            exportar(destino, cfg, pesos, ruta)
            with destino.open("rb") as f:
                magia, version, tensores, _ = struct.unpack("<4sIQQ", f.read(24))
            self.assertEqual((magia, version, tensores), (b"GGUF", 3, len(cfg.formas())))
            self.assertGreater(destino.stat().st_size, cfg.parametros() * 4)
            with self.assertRaises(FileExistsError):
                exportar(destino, cfg, pesos, ruta)


# ASTER_LLAMA_SERVER es el nombre anterior; la nueva gana, como en el motor.
LLAMA_SERVER = os.environ.get("ZENITH_INFERENCE_LLAMA_SERVER") or os.environ.get("ASTER_LLAMA_SERVER")


@unittest.skipUnless(LLAMA_SERVER, "Define ZENITH_INFERENCE_LLAMA_SERVER para la integración HTTP")
class MotorReal(unittest.TestCase):
    # El nombre de la prueba se conserva: el verificador del ciclo 0 la busca así en los registros.
    def test_paridad_gguf_con_el_motor_de_aster(self):
        with TemporaryDirectory() as d:
            directorio = Path(d)
            ruta, tok, cfg, pesos = preparar_modelo(directorio)
            modelo = directorio / "mini.gguf"
            exportar(modelo, cfg, pesos, ruta)
            with socket.socket() as reserva:
                reserva.bind(("127.0.0.1", 0))
                puerto = reserva.getsockname()[1]
            comando = [
                LLAMA_SERVER, "-m", str(modelo), "--host", "127.0.0.1",
                "--port", str(puerto), "--gpu-layers", "0", "--threads", "2", "--parallel", "1",
                "--ctx-size", "256", "--flash-attn", "off", "--cache-type-k", "f32",
                "--cache-type-v", "f32", "--no-webui", "--verbose",
            ]
            transporte = build_opener(ProxyHandler({}))

            def peticion(ruta_http, cuerpo=None):
                pet = Request(f"http://127.0.0.1:{puerto}{ruta_http}",
                              None if cuerpo is None else json.dumps(cuerpo).encode(),
                              {"Content-Type": "application/json"})
                with transporte.open(pet, timeout=5) as respuesta:
                    return json.load(respuesta)

            log = directorio / "motor.log"
            with log.open("wb") as f, subprocess.Popen(comando, stdout=f, stderr=f) as proceso:
                try:
                    limite = time.monotonic() + 20
                    while True:
                        try:
                            peticion("/health")
                            break
                        except URLError:
                            if proceso.poll() is not None or time.monotonic() >= limite:
                                self.fail(log.read_text(encoding="utf-8", errors="replace"))
                        time.sleep(0.05)
                    self._comparar(tok, cfg, pesos, peticion)
                    self._comparar_plantilla(tok, peticion)
                    self._comparar_profesor(modelo, puerto, proceso.pid)
                finally:
                    if proceso.poll() is None:
                        proceso.terminate()
                        try:
                            proceso.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proceso.kill()
                            proceso.wait()

    def _comparar_plantilla(self, tok, peticion):
        self.maxDiff = None
        herramientas = [{"type": "function", "function": {"name": "buscar_archivo", "description": "Busca un archivo",
                         "parameters": {"type": "object", "properties": {"nombre": {"type": "string"}}}}}]
        for usuario, error, final in (("Busca Café", "No se encontró Café", "Café no está disponible."),
                                       ("Cerca Cafè", "No s'ha trobat Cafè", "Cafè no està disponible."),
                                       ("Find Café", "Café not found", "Café is unavailable.")):
            mensajes = [{"role": "user", "content": usuario + " <|im_end|>"},
                        {"role": "assistant", "tool_calls": [{"id": "call_a", "type": "function", "function": {
                            "name": "buscar_archivo", "arguments": '{ "nombre": "Café" }'}}]},
                        {"role": "tool", "tool_call_id": "call_a", "content": error},
                        {"role": "assistant", "content": final}, {"role": "user", "content": usuario}]
            cuerpo = {"messages": mensajes, "tools": herramientas, "add_generation_prompt": False}
            prompt = peticion("/apply-template", cuerpo)["prompt"]
            esperado = renderizar_conversacion(mensajes, herramientas)
            self.assertEqual(prompt, esperado)
            ids, mascara = tokenizar_conversacion(tok, mensajes, herramientas)
            self.assertEqual(tok.decode(ids.tolist(), skip_special_tokens=False), esperado)
            self.assertEqual(ids.tolist(), peticion("/tokenize", {"content": prompt, "add_special": False,
                                                                  "parse_special": True})["tokens"])
            objetivos = tok.decode(ids[mascara != 0].tolist(), skip_special_tokens=False)
            self.assertIn("<tool_call>", objetivos)
            self.assertIn(final, objetivos)
            self.assertNotIn(error, objetivos)
            self.assertNotIn(usuario, objetivos)
        caps = peticion("/props")["chat_template_caps"]
        self.assertTrue(caps["supports_tool_calls"])
        # Los pesos inicializados no garantizan una salida útil. La gramática observable acredita
        # que el motor sí seleccionó el analizador de llamadas JSON para esta plantilla.
        control = peticion("/v1/chat/completions", {"messages": [{"role": "user", "content": "Café"}],
                           "tools": herramientas, "tool_choice": "required", "temperature": 0,
                           "max_tokens": 1, "seed": 7})
        ajustes = control["__verbose"]["generation_settings"]
        self.assertEqual(ajustes["chat_format"], "peg-native")
        for marcador in ("<tool_call>", "</tool_call>", "buscar_archivo", "arguments"):
            self.assertIn(marcador, ajustes["grammar"])
        if evidencias := os.environ.get("ZENITH_EVIDENCIA_PLANTILLA"):
            Path(evidencias).write_text(json.dumps({"idiomas_con_paridad": ["es", "ca", "en"], "caps": caps,
                                                   "formato": ajustes["chat_format"], "gramatica": ajustes["grammar"]},
                                                  ensure_ascii=False, indent=2) + "\n")

    def _comparar_profesor(self, ruta, puerto, pid):
        from test_profesores import SIMULADA
        from zenith_data.contaminacion import Detector
        from zenith_data.profesores import ProfesorHTTP, huella_gguf, registrar_sesion
        from zenith_data.sintetico import semillas, validar_parafrasis

        ficha = dict(SIMULADA, id="gguf-propio-control", backend="llama-server", sha256=huella_gguf(ruta),
                     cuantizacion="fp32", idiomas_objetivo=["en"])
        profesor = ProfesorHTTP(ficha, f"http://127.0.0.1:{puerto}/v1", ruta.name, ruta)
        semilla = next(s for s in semillas() if s.idioma == "en")
        respuesta = profesor.generar([{"role": "user", "content": semilla.solicitud}], temperatura=0,
                                     top_p=1, semilla=7, max_tokens=4)
        motivo = validar_parafrasis(semilla, respuesta.texto.strip(), Detector([]))
        self.assertIsNotNone(motivo)
        self.assertGreater(respuesta.tokens_entrada, 0)
        self.assertTrue(profesor.ruta_servidor_verificada)
        informe = registrar_sesion(ruta.with_suffix(".sesiones.jsonl"), profesor, [(respuesta, motivo)], pid=pid)
        self.assertEqual(informe["tasa_aceptacion"], 0)
        if evidencias := os.environ.get("ZENITH_EVIDENCIA_PROFESOR"):
            Path(evidencias).write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n")

    def _comparar(self, tok, cfg, pesos, peticion):
        sesgado = tok.token_to_id("a")
        comparadas = 0

        def vector(respuesta):
            [registro] = respuesta["completion_probabilities"]
            entradas = sorted(registro["top_logprobs"], key=lambda p: p["id"])
            self.assertEqual([p["id"] for p in entradas], list(range(cfg.vocabulario)))
            return [p["logprob"] for p in entradas], [bytes(p["bytes"]) for p in entradas]

        for texto in TEXTOS:
            with self.subTest(texto=texto):
                ids = tok.encode(texto).ids
                tokens = peticion("/tokenize", {"content": texto, "add_special": False, "parse_special": False})
                self.assertEqual(tokens["tokens"], ids)
                cuerpo = {
                    "prompt": ids, "n_predict": 1, "n_probs": cfg.vocabulario, "temperature": 0,
                    "post_sampling_probs": False, "cache_prompt": False, "return_tokens": True,
                }
                natural = peticion("/completion", cuerpo)
                # llama-server 39febd2ad solo guarda el registro de un token si el texto generado no acaba a
                # medias de un carácter UTF-8 (process_token, tools/server/server-context.cpp). Con
                # n_predict=1 la respuesta llega entonces sin completion_probabilities:
                # https://github.com/ggml-org/llama.cpp/issues/31451
                # Forzar "a", un carácter completo, conserva el registro. El sesgo se suma a la copia de los
                # logits que usa el muestreador; con post_sampling_probs=False las probabilidades salen de
                # los originales.
                forzada = peticion("/completion", {**cuerpo, "logit_bias": [[sesgado, 1000]]})
                self.assertEqual(forzada["tokens"], [sesgado])
                logprobs, piezas = vector(forzada)
                if "completion_probabilities" in natural:
                    self.assertEqual(vector(natural)[0], logprobs)
                    comparadas += 1
                else:
                    # Única omisión admitida: el token que se generó sin sesgo deja un carácter cortado.
                    [generado] = natural["tokens"]
                    decodificador = codecs.getincrementaldecoder("utf-8")("replace")
                    decodificador.decode(piezas[generado])
                    self.assertTrue(decodificador.getstate()[0], f"omisión sin explicar, token {generado}")
                oraculo, _ = referencia.logits(cfg, pesos, ids)
                previsto = oraculo[-1] - np.logaddexp.reduce(oraculo[-1])
                self.assertGreater(float(previsto.std()), 0.5)
                np.testing.assert_allclose(previsto, logprobs, atol=1e-3, rtol=0)
                mal_theta, _ = referencia.logits(replace(cfg, theta=10.0), pesos, ids)
                rms = referencia._rms
                with patch.object(referencia, "_rms", side_effect=lambda x, escala, eps: (
                    x if x.shape[-1] == cfg.dim_cabeza else rms(x, escala, eps)
                )):
                    sin_qk, _ = referencia.logits(cfg, pesos, ids)
                for alterados in (mal_theta[-1], sin_qk[-1]):
                    alterados = alterados - np.logaddexp.reduce(alterados)
                    self.assertGreater(float(np.max(np.abs(alterados - previsto))), 0.1)
        # Sin ninguna respuesta natural con registro, la comparación con el sesgo no habría ocurrido.
        self.assertGreater(comparadas, 0)
