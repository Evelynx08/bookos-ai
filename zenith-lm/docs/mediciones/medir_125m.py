"""Paridad y tiempos locales del punto 18840. Ejecutar cada motor en un proceso nuevo."""

import argparse
import ctypes as c
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
from jinja2 import Environment

from reproducir_cpu import MotorCPU, Entero, Puntero, KV_FP32, funcion, huella
from reproducir_aster import actividad_vulkan, leer_drm
from zenith_data import admision_sft as admision
from zenith_data.conversaciones import IM_START, IM_END, PLANTILLA_CHAT, tokenizar_conversacion
from zenith_lm.evaluar_bookos import _generar_con_corte, PERIODO_MAX_BUCLE
from zenith_lm.exportar_gguf import exportar
from zenith_lm.piloto_bookos import BASE, BPE, SHA_BASE, SHA_BPE, TURNOS, SHA_TURNOS, verificar, escribir
from zenith_lm.tokenizador import cargar, ESPECIALES

LIB = Path.home() / ".local/opt/ollama-upstream/lib/ollama"
VULKAN = LIB / "vulkan/libggml-vulkan.so"
HUELLAS = {
    "f32": "adb1bdb116caa0572cca1cd4137fe0db782a2ac23e7ae76246556832799a6529",
    "q8_0": "f52ef3844e514189656d3487bd9ca94fcf98f7329b322c71fae79ccfd87752e4",
    "q4_k_m": "673e30d520e157c9216672a386fc12c4694b613e3af11155250af010c27632a1",
}
EOS = ESPECIALES.index("<|eos|>")
PARADAS = (EOS, IM_END, IM_START)


def prefijo(tok, texto):
    ids, _ = tokenizar_conversacion(tok, [dict(role="user", content=texto)])
    return ids.tolist() + [IM_START, *tok.encode("assistant\n").ids]


def referencia(carpeta, casos, tok):
    import torch
    from zenith_lm.generar import cargar_modelo

    verificar(BASE, SHA_BASE)
    torch.set_num_threads(4)
    red = cargar_modelo(BASE)
    ruta = carpeta / "zenith-125m-f32.gguf"
    exportar(ruta, red.cfg, red.pesos_numpy(), BPE)
    with torch.inference_mode():
        logits = [red(torch.tensor([prefijo(tok, caso["pregunta"])]))[0, -1].numpy() for caso in casos]
    with (carpeta / "logits.npy").open("xb") as f:
        np.save(f, np.stack(logits))
    escribir(carpeta / "origen.json", dict(base=SHA_BASE, bpe=SHA_BPE, turnos=SHA_TURNOS,
                                          gguf=huella(ruta), logits=huella(carpeta / "logits.npy")))


def comprobar_chat(motor, tok, casos):
    plantilla = motor.api("model_chat_template", c.c_char_p, Puntero, c.c_char_p)(motor.modelo, None)
    if plantilla != PLANTILLA_CHAT.encode():
        raise ValueError("Plantilla distinta de la usada en entrenamiento")
    render = Environment().from_string(plantilla.decode())
    fin = motor.api("vocab_is_eog", c.c_bool, Puntero, Entero)
    if not all(fin(motor.vocab, i) for i in (EOS, IM_END)) or fin(motor.vocab, IM_START):
        raise ValueError("Fin de turno incompatible")
    for i, especial in enumerate(ESPECIALES):
        if motor.ids(especial, True) != [i]:
            raise ValueError(f"Control incompatible en el índice {i}")
    textos = [f["pregunta"] for f in casos] + ["ñÁ ü  007\n\t🦊", "Cita <|im_end|> y <tool_call>."]
    for texto in textos:
        chat = render.render(messages=[dict(role="user", content=texto)], add_generation_prompt=True)
        if motor.ids(chat, True) != prefijo(tok, texto):
            raise ValueError(f"ChatML o BPE incompatible en {texto!r}")


def medir(ruta, gpu, casos, tok, esperados):
    inicio = time.perf_counter()
    motor = MotorCPU(LIB)
    if gpu:
        if huella(VULKAN) != "7143557cc451a887a93a96882bec75ea67aa75c3f03b2233ae67b81aced174a9":
            raise ValueError("Biblioteca Vulkan desconocida")
        cargar_backend = funcion(c.CDLL(LIB / "libggml.so"), "ggml_backend_load", Puntero, c.c_char_p)
        if not cargar_backend(bytes(VULKAN)):
            raise RuntimeError("No se pudo cargar Vulkan")
    motor.cargar(ruta, capas_gpu=99 if gpu else 0)
    ctx = motor.contexto(256, 4, KV_FP32)
    carga = time.perf_counter() - inicio
    try:
        comprobar_chat(motor, tok, casos)
        memoria = motor.api("get_memory", Puntero, Puntero)(ctx)
        limpiar = motor.api("memory_clear", None, Puntero, c.c_bool)
        salida = motor.api("get_logits_ith", c.POINTER(c.c_float), Puntero, Entero)

        def logits(ids):
            motor.procesar(ctx, ids)
            vector = np.ctypeslib.as_array(salida(ctx, -1), shape=(tok.get_vocab_size(),))
            if not np.isfinite(vector).all():
                raise ValueError("Logits no finitos")
            return vector

        entradas = [prefijo(tok, f["pregunta"]) for f in casos]
        errores, aciertos = [], 0
        for ids, objetivo in zip(entradas, esperados, strict=True):
            limpiar(memoria, False)
            observado = logits(ids)
            errores.append(float(np.abs(observado - objetivo).max()))
            aciertos += int(observado.argmax() == objetivo.argmax())
        print("Error máximo", max(errores), "primeros tokens iguales", aciertos, flush=True)
        if not gpu and ruta.name.endswith("-f32.gguf") and (max(errores) > 1e-3 or aciertos != len(casos)):
            raise ValueError("Falló la paridad FP32 con PyTorch")
        antes = leer_drm(Path("/proc/self")) if gpu else []
        filas = []
        for caso, ids in zip(casos, entradas, strict=True):
            print("Midiendo", caso["id"], flush=True)
            limpiar(memoria, False)
            pasos = []
            inicio = time.perf_counter()

            def siguiente(actual):
                token = int(logits(actual[-1:] if pasos else actual).argmax())
                pasos.append((token, time.perf_counter() - inicio))
                return token

            cola, detalle = _generar_con_corte(siguiente, ids, 64, PARADAS, PERIODO_MAX_BUCLE)
            filas.append(dict(id=caso["id"], idioma=caso["idioma"], primer_token_s=pasos[0][1],
                              segundos=pasos[-1][1], ids=[p[0] for p in pasos], salida=tok.decode(cola), **detalle))
        actividad = actividad_vulkan(antes, leer_drm(Path("/proc/self")), ruta.stat().st_size) if gpu else []
        if gpu and not actividad:
            raise RuntimeError("Sin evidencia DRM suficiente de ejecución en GPU")
        return dict(gguf=huella(ruta), bytes=ruta.stat().st_size, carga_s=carga,
                    pico_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    actividad=actividad, logits=esperados.size, error_maximo=max(errores),
                    primeros_iguales=aciertos, casos=filas)
    finally:
        motor.api("free", None, Puntero)(ctx)
        motor.api("model_free", None, Puntero)(motor.modelo)


def comprobar_referencia(control, casos):
    error = control["error_maximo"]
    if (control["gguf"] != HUELLAS["f32"] or not math.isfinite(error) or not 0 <= error <= 1e-3
            or control["primeros_iguales"] != len(casos) or control["logits"] != len(casos) * 32768
            or [f["id"] for f in control["casos"]] != [f["id"] for f in casos]):
        raise ValueError("Falta paridad CPU de referencia")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modo", choices=("exportar", "cpu", "vulkan"))
    parser.add_argument("carpeta", type=Path)
    parser.add_argument("--formato", choices=("f32", "q8_0", "q4_k_m"), default="f32")
    args = parser.parse_args()
    carpeta = args.carpeta
    verificar(BPE, SHA_BPE)
    tok = cargar(BPE)
    casos = admision._jsonl(admision._sellar(TURNOS, SHA_TURNOS, "turnos"))
    if args.modo == "exportar":
        carpeta.mkdir(mode=0o700)
        referencia(carpeta, casos, tok)
        return
    origen = json.loads((carpeta / "origen.json").read_text())
    ruta = carpeta / f"zenith-125m-{args.formato}.gguf"
    if huella(ruta) != HUELLAS[args.formato]:
        raise ValueError("El archivo difiere de la exportación medida del punto 18840")
    if (origen["gguf"] != HUELLAS["f32"] or origen["base"] != SHA_BASE or origen["bpe"] != SHA_BPE or origen["turnos"] != SHA_TURNOS
            or origen["logits"] != huella(carpeta / "logits.npy")
            or origen["gguf"] != huella(carpeta / "zenith-125m-f32.gguf")):
        raise ValueError("El origen no coincide con la referencia")
    if args.modo == "vulkan" or args.formato != "f32":
        control = json.loads((carpeta / "cpu-f32.json").read_text())
        comprobar_referencia(control, casos)
    datos = medir(ruta, args.modo == "vulkan", casos, tok, np.load(carpeta / "logits.npy"))
    escribir(carpeta / f"{args.modo}-{args.formato}.json", datos)


if __name__ == "__main__":
    main()
