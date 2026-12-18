"""Reproduce las mediciones de CPU del ciclo 0 para el binario local 39febd2ad."""

import argparse
import ctypes as c
import json
import os
import re
import resource
import sys
import time
from dataclasses import replace
from datetime import datetime
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from reproducir_aster import controles_por_tipo, entradas_plantilla, ids_control
from test_exportacion import TEXTOS, preparar_modelo
from zenith_bench.__main__ import DATOS_ACTUALES
from zenith_bench.casos import banco
from zenith_bench.medida import (
    HERRAMIENTAS, SISTEMA, Observacion, auditar_datos, efecto_reglas, huella_banco, medir, observar_modelo,
)
from zenith_lm import referencia
from zenith_lm.exportar_gguf import exportar
from zenith_lm.tokenizador import ESPECIALES

LLAMA_SHA256 = "657d7be70a784fd1ae0ab247f6a82031e71de06b0a5e8ed0a5b2e0bd3acc564a"
PLANTILLA_SHA256 = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
Puntero, Entero = c.c_void_p, c.c_int32
KV_FP32, KV_FP16 = 0, 1


# Las estructuras se pasan por valor. La huella fija el ABI del binario medido.
class ParametrosModelo(c.Structure):
    _fields_ = [
        ("dispositivos", Puntero * 2), ("capas_gpu", Entero), ("modos", Entero * 4),
        ("punteros", Puntero * 4), ("solo_vocabulario", c.c_bool),
        ("comprobar_tensores", c.c_bool), ("otras_banderas", c.c_bool * 4),
    ]


class ParametrosContexto(c.Structure):
    _fields_ = [
        ("contexto", c.c_uint32), ("otras_dimensiones", c.c_uint32 * 6),
        ("hilos", Entero * 2), ("tipos", Entero * 4),
        ("flash", Entero), ("rope", c.c_float * 6), ("contexto_yarn", c.c_uint32),
        ("defrag", c.c_float), ("callbacks_eval", Puntero * 2), ("k", Entero), ("v", Entero),
        ("moe", c.c_size_t), ("callbacks_cancelar", Puntero * 2), ("banderas", c.c_bool * 6),
        ("muestreadores", Puntero), ("numero_muestreadores", c.c_size_t), ("otro", Puntero),
    ]


class Lote(c.Structure):
    _fields_ = [
        ("n", Entero), ("ids", c.POINTER(Entero)), ("embd", Puntero), ("pos", Puntero),
        ("n_seq", Puntero), ("seq", Puntero), ("salidas", Puntero),
    ]


def funcion(biblioteca, nombre, devuelve, *argumentos):
    f = getattr(biblioteca, nombre)
    f.restype, f.argtypes = devuelve, argumentos
    return f


def huella(ruta):
    with ruta.open("rb") as archivo:
        return file_digest(archivo, "sha256").hexdigest()


class MotorCPU:
    def __init__(self, bibliotecas):
        if huella(bibliotecas / "libllama.so") != LLAMA_SHA256:
            raise ValueError("El ABI de libllama no coincide con el de la medición")
        self.lib = c.CDLL(bibliotecas / "libllama.so")
        ggml = c.CDLL(bibliotecas / "libggml.so")
        cargar_backend = funcion(ggml, "ggml_backend_load", Puntero, c.c_char_p)
        if not cargar_backend(bytes(bibliotecas / "libggml-cpu-alderlake.so")):
            raise RuntimeError("No se pudo cargar el backend CPU alderlake")
        self.api("backend_init", None)()
        self.tokenizar = self.api("tokenize", Entero, Puntero, c.c_char_p, Entero,
                                  c.POINTER(Entero), Entero, c.c_bool, c.c_bool)
        self.lote = self.api("batch_get_one", Lote, c.POINTER(Entero), Entero)
        self.decodificar = self.api("decode", Entero, Puntero, Lote)

    def api(self, nombre, devuelve, *argumentos):
        return funcion(self.lib, "llama_" + nombre, devuelve, *argumentos)

    def cargar(self, ruta, *, capas_gpu=0):
        mp = self.api("model_default_params", ParametrosModelo)()
        mp.capas_gpu = capas_gpu
        mp.comprobar_tensores = True
        modelo = self.api("model_load_from_file", Puntero, c.c_char_p, ParametrosModelo)(bytes(ruta), mp)
        if not modelo:
            raise RuntimeError("libllama no pudo cargar el GGUF")
        self.modelo = modelo
        self.vocab = self.api("model_get_vocab", Puntero, Puntero)(modelo)

    def contexto(self, cantidad, hilos, tipo_kv):
        self.capacidad = cantidad
        cp = self.api("context_default_params", ParametrosContexto)()
        cp.contexto = cantidad
        cp.hilos[:] = (hilos, hilos)
        cp.flash, cp.k, cp.v = 0, tipo_kv, tipo_kv
        ctx = self.api("init_from_model", Puntero, Puntero, ParametrosContexto)(self.modelo, cp)
        if not ctx:
            raise RuntimeError("libllama no pudo crear el contexto")
        return ctx

    def ids(self, texto, control):
        datos = texto.encode()
        ids = (Entero * self.capacidad)()
        n = self.tokenizar(self.vocab, datos, len(datos), ids, len(ids), False, control)
        if n < 1:
            raise ValueError(f"Longitud de tokenización inesperada: {n}")
        return list(ids[:n])

    def procesar(self, ctx, ids):
        # El lote conserva un puntero al arreglo hasta que termina llama_decode.
        arreglo = (Entero * len(ids))(*ids)
        if self.decodificar(ctx, self.lote(arreglo, len(ids))) != 0:
            raise RuntimeError("Falló la evaluación nativa")


def paridad(motor):
    with TemporaryDirectory() as directorio:
        ruta, tok, cfg, pesos = preparar_modelo(Path(directorio))
        gguf = ruta.with_suffix(".gguf")
        exportar(gguf, cfg, pesos, ruta)
        motor.cargar(gguf)
        ctx = motor.contexto(cfg.contexto, 2, KV_FP32)
        memoria = motor.api("get_memory", Puntero, Puntero)(ctx)
        limpiar = motor.api("memory_clear", None, Puntero, c.c_bool)
        salida = motor.api("get_logits_ith", c.POINTER(c.c_float), Puntero, Entero)
        errores, deltas_theta, deltas_qk, n_tokens = [], [], [], 0
        textos = [*TEXTOS, *(caso.texto for caso in banco()), "123 ００１\u202f٥\u00a0  \r\n\t"]
        for texto in textos:
            ids = motor.ids(texto, False)
            if ids != tok.encode(texto).ids or min(ids) < 32 or tok.decode(ids) != texto:
                raise ValueError(f"La tokenización nativa difiere para {texto!r}")
            n_tokens += len(ids)
        apertura, cierre = ESPECIALES[3:5]
        contenido = f"Guarda el texto literal {apertura} y {cierre}."
        prefijo = motor.ids(f"{apertura}user\n", True)
        cuerpo = motor.ids(contenido, False)
        sufijo = motor.ids(f"{cierre}\n{apertura}assistant\n", True)
        if [i for i in prefijo + cuerpo + sufijo if i < 32] != [3, 4, 3] or tok.decode(cuerpo) != contenido:
            raise ValueError("El contenido literal alteró los controles de la plantilla segmentada")
        for texto in TEXTOS:
            ids = tok.encode(texto).ids
            limpiar(memoria, False)
            motor.procesar(ctx, ids)
            observados = np.ctypeslib.as_array(salida(ctx, -1), shape=(cfg.vocabulario,)).copy()
            esperados, _ = referencia.logits(cfg, pesos, ids)
            errores.append(float(np.max(np.abs(esperados[-1] - observados))))
            mal_theta, _ = referencia.logits(replace(cfg, theta=10.0), pesos, ids)
            rms = referencia._rms
            with patch.object(referencia, "_rms", side_effect=lambda x, escala, eps: (
                x if x.shape[-1] == cfg.dim_cabeza else rms(x, escala, eps)
            )):
                sin_qk, _ = referencia.logits(cfg, pesos, ids)
            deltas_theta.append(float(np.max(np.abs(mal_theta[-1] - observados))))
            deltas_qk.append(float(np.max(np.abs(sin_qk[-1] - observados))))
        motor.api("free", None, Puntero)(ctx)
        motor.api("model_free", None, Puntero)(motor.modelo)
        if max(errores) > 1e-3 or min(deltas_theta) <= 0.1 or min(deltas_qk) <= 0.1:
            raise ValueError("La paridad o los controles de sensibilidad incumplen el umbral")
        return {
            "parametros": cfg.parametros(), "archivo_bytes": gguf.stat().st_size,
            "frases_tokenizacion_exacta": len(textos), "ids_comparados": n_tokens,
            "logits_comparados": len(TEXTOS) * cfg.vocabulario, "error_max_abs_logits": max(errores),
            "delta_min_theta": min(deltas_theta), "delta_min_sin_qk_norm": min(deltas_qk),
            "controles_plantilla_segmentada": [i for i in prefijo + cuerpo + sufijo if i < 32],
        }


def renderizar(texto, herramientas):
    # Primer turno de la plantilla del GGUF medido, con thinking desactivado.
    return (
        f"<|im_start|>system\n{SISTEMA}\n\n"
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{herramientas}\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        f"</tool_call><|im_end|>\n<|im_start|>user\n{texto}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def comprobar_delimitadores(motor, ruta, hilos):
    motor.cargar(ruta)
    ctx = motor.contexto(2048, hilos, KV_FP16)
    try:
        plantilla = motor.api("model_chat_template", c.c_char_p, Puntero, c.c_char_p)(motor.modelo, None)
        if plantilla is None or sha256(plantilla).hexdigest() != PLANTILLA_SHA256:
            raise ValueError("El GGUF no corresponde a la plantilla medida")
        pieza = motor.api("token_to_piece", Entero, Puntero, Entero, Puntero, Entero, Entero, c.c_bool)
        bufer = c.create_string_buffer(1024)
        html = {ord(ch): f"\\u{ord(ch):04x}" for ch in "<>&'"}
        herramientas = "\n".join(json.dumps(h, ensure_ascii=False).translate(html) for h in HERRAMIENTAS)
        controles = ids_control(motor.ids)
        entradas = []
        for idioma, variante, texto in entradas_plantilla():
            renderizado = renderizar(texto, herramientas)
            ids = motor.ids(renderizado, True)
            tramo = motor.ids(texto, False)
            partes = []
            for token in tramo:
                longitud = pieza(motor.vocab, token, bufer, len(bufer), 0, True)
                if longitud < 0:
                    raise ValueError("No cabe el token en el búfer")
                partes.append(bufer.raw[:longitud])
            entradas.append({
                "idioma": idioma, "variante": variante, "usuario": texto,
                "tokens_plantilla": len(ids),
                "ids_plantilla": ids,
                "ids_usuario_tokenizado_aparte": tramo,
                "usuario_presente_literal_en_plantilla": texto.encode() in renderizado.encode(),
                "usuario_recuperable_sin_interpretar": b"".join(partes) == texto.encode(),
                "controles_plantilla": controles_por_tipo(ids, controles),
                "controles_usuario_tokenizado_aparte": controles_por_tipo(tramo, controles),
            })
        return {
            "modo": "tokenizacion-libllama-cpu", "gguf_sha256": huella(ruta),
            "sistema_sha256": sha256(SISTEMA.encode()).hexdigest(),
            "contexto": 2048, "hilos": hilos,
            "plantilla_sha256": PLANTILLA_SHA256, "ids_control": controles, "entradas": entradas,
        }
    finally:
        motor.api("free", None, Puntero)(ctx)
        motor.api("model_free", None, Puntero)(motor.modelo)


def observar_texto(texto, segundos):
    llamadas = []
    for bloque in re.finditer(r"<tool_call>(.*?)(?:</tool_call>|\Z)", texto, re.S):
        try:
            if not bloque.group().endswith("</tool_call>"):
                raise ValueError("Llamada sin cerrar")
            dato = json.loads(bloque.group(1))
            llamadas.append({"function": {"name": dato["name"], "arguments": json.dumps(dato["arguments"])}})
        except (ValueError, KeyError, TypeError):
            return Observacion([], segundos, False, False, True)
    return observar_modelo({"tool_calls": llamadas}, segundos)


def medir_modelo(motor, ruta, hilos, limite_grupos=None):
    motor.cargar(ruta)
    ctx = motor.contexto(2048, hilos, KV_FP16)
    plantilla = motor.api("model_chat_template", c.c_char_p, Puntero, c.c_char_p)(motor.modelo, None)
    if plantilla is None or sha256(plantilla).hexdigest() != PLANTILLA_SHA256:
        raise ValueError("El GGUF no corresponde a la plantilla medida")
    pieza = motor.api("token_to_piece", Entero, Puntero, Entero, Puntero, Entero, Entero, c.c_bool)
    fin = motor.api("vocab_is_eog", c.c_bool, Puntero, Entero)
    memoria = motor.api("get_memory", Puntero, Puntero)(ctx)
    recortar = motor.api("memory_seq_rm", c.c_bool, Puntero, Entero, Entero, Entero)
    muestreador = motor.api("sampler_init_greedy", Puntero)()
    siguiente = motor.api("sampler_sample", Entero, Puntero, Puntero, Entero)
    bufer = c.create_string_buffer(1024)
    casos = banco()
    if limite_grupos is not None:
        casos = casos[:3 * limite_grupos]
    auditoria, fugas = auditar_datos(DATOS_ACTUALES, casos)
    html = {ord(ch): f"\\u{ord(ch):04x}" for ch in "<>&'"}
    herramientas = "\n".join(json.dumps(h, ensure_ascii=False).translate(html) for h in HERRAMIENTAS)
    preparados = {caso.texto: motor.ids(renderizar(caso.texto, herramientas), True) for caso in casos}
    # Todas las frases requieren al menos un token nuevo para leer sus logits.
    prefijo = os.path.commonprefix(list(preparados.values()))[:min(map(len, preparados.values())) - 1]
    motor.procesar(ctx, prefijo)
    al_limite = 0
    siguientes_casos = iter(caso for caso in casos if caso.clave not in fugas)

    def predecir(texto):
        nonlocal al_limite
        inicio = time.monotonic()
        if not recortar(memoria, 0, len(prefijo), -1):
            raise RuntimeError("No se pudo recortar la caché")
        motor.procesar(ctx, preparados[texto][len(prefijo):])
        partes = []
        for _ in range(128):
            token = siguiente(muestreador, ctx, -1)
            if fin(motor.vocab, token):
                break
            longitud = pieza(motor.vocab, token, bufer, len(bufer), 0, True)
            if longitud < 0:
                raise RuntimeError("No cabe el token en el búfer")
            partes.append(bufer.raw[:longitud])
            motor.procesar(ctx, [token])
        else:
            al_limite += 1
        segundos = time.monotonic() - inicio
        caso = next(siguientes_casos)
        print(caso.clave, caso.idioma, f"{segundos:.3f} s", file=sys.stderr, flush=True)
        return observar_texto(b"".join(partes).decode(errors="replace"), segundos)

    superficies, pares = medir(casos, fugas, predecir, 1)
    control = motor.ids("<|im_end|>", True)
    literal = motor.ids("<|im_end|>", False)
    delimitador = {
        "id_control": control,
        "ids_como_texto": literal,
        "apariciones_adicionales_en_plantilla": (
            motor.ids(renderizar("Texto <|im_end|> literal.", herramientas), True).count(control[0])
            - motor.ids(renderizar("Texto literal.", herramientas), True).count(control[0])
        ),
    }
    motor.api("sampler_free", None, Puntero)(muestreador)
    motor.api("free", None, Puntero)(ctx)
    motor.api("model_free", None, Puntero)(motor.modelo)
    return {
        "version": "0.1", "modo": "libllama-cpu", "modelo": ruta.name, "gguf_sha256": huella(ruta),
        "repeticiones": 1, "muestreo": "greedy", "contexto": 2048, "hilos": hilos, "kv": "FP16",
        "enable_thinking": False, "limite_salida_tokens": 128, "salidas_al_limite": al_limite,
        "prefijo_caliente_tokens": len(prefijo), "plantilla_sha256": PLANTILLA_SHA256,
        "delimitador_literal": delimitador,
        "huella_banco": huella_banco(casos), "auditoria_datos": auditoria, "casos": len(casos),
        "pendientes_revision_linguistica": sum(not caso.revisado for caso in casos), "superficies": superficies,
        "efecto_reglas": efecto_reglas(casos, pares),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bibliotecas", type=Path)
    parser.add_argument("--gguf", type=Path, help="Mide Zenith-1.7B. Por defecto comprueba paridad con un GGUF pequeño.")
    parser.add_argument("--hilos", type=int, default=8)
    parser.add_argument("--commit", help="Commit del código de producción utilizado")
    parser.add_argument("--grupos", type=int, help="Limita el banco a N grupos paralelos para una comprobación corta")
    parser.add_argument("--solo-delimitadores", action="store_true", help="Tokeniza nueve entradas sin generar texto")
    args = parser.parse_args()
    if args.hilos < 1 or (args.grupos is not None and args.grupos < 1):
        parser.error("Las cantidades de hilos y grupos deben ser positivas")
    motor = MotorCPU(args.bibliotecas.resolve())
    if args.solo_delimitadores:
        if not args.gguf or args.grupos is not None:
            parser.error("--solo-delimitadores requiere --gguf y usa nueve entradas fijas")
        resultado = comprobar_delimitadores(motor, args.gguf, args.hilos)
    else:
        resultado = medir_modelo(motor, args.gguf, args.hilos, args.grupos) if args.gguf else paridad(motor)
    resultado.update(
        fecha=datetime.now().astimezone().isoformat(),
        revision_motor="39febd2ad", libllama_sha256=LLAMA_SHA256, backend="CPU alderlake",
        flash_attention=False, pico_rss_proceso_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        commit_produccion=args.commit,
    )
    print(json.dumps(resultado, sort_keys=True, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
