"""Regresión de desarrollo ES/EN en CPU. Sin herramientas ni acciones."""

import argparse
from pathlib import Path
import resource
import time

import torch

from zenith_data import admision_sft as admision
from zenith_data.conversaciones import IM_END, IM_START, tokenizar_conversacion
from .evaluar_bookos import _generar_con_corte, PERIODO_MAX_BUCLE
from .generar import EOS, cargar_modelo
from .piloto_bookos import BASE, BPE, SHA_BASE, SHA_BPE, SHA_TURNOS, TURNOS, verificar, escribir
from .tokenizador import cargar


def medir(red, prefijo, cache):
    inicio = time.perf_counter()
    if cache:
        siguiente = red.turno_voraz(256)
    else:
        def siguiente(ids):
            return int(red(torch.tensor([ids]))[0, -1].argmax())

    pasos = []

    def registrar(ids):
        token = siguiente(ids)
        pasos.append((token, time.perf_counter() - inicio))
        return token

    cola, detalle = _generar_con_corte(registrar, prefijo, 64, (EOS, IM_END, IM_START), PERIODO_MAX_BUCLE)
    return cola, [t for t, _ in pasos], dict(detalle, primer_token_s=pasos[0][1], segundos=pasos[-1][1])


@torch.inference_mode()
def ejecutar():
    casos = admision._jsonl(admision._sellar(TURNOS, SHA_TURNOS, "turnos"))
    verificar(BASE, SHA_BASE)
    verificar(BPE, SHA_BPE)
    torch.set_num_threads(4)
    tok = cargar(BPE)
    inicio = time.perf_counter()
    red = cargar_modelo(BASE)
    carga = time.perf_counter() - inicio
    resultados = []
    for i, fila in enumerate(casos):
        ids, _ = tokenizar_conversacion(tok, [dict(role="user", content=fila["pregunta"])])
        prefijo = [*ids.tolist(), IM_START, *tok.encode("assistant\n").ids]
        rutas = {}
        # Alternar el orden reduce el sesgo por calentamiento de la CPU.
        for cache in ((True, False) if i % 4 in (1, 2) else (False, True)):
            rutas[cache] = medir(red, prefijo, cache)
        cola, pasos, referencia = rutas[False]
        otra, acelerados, con_cache = rutas[True]
        resultados.append(dict(id=fila["id"], idioma=fila["idioma"], referencia=referencia, cache=con_cache,
                               mismos_tokens=pasos == acelerados, salida=tok.decode(cola), salida_cache=tok.decode(otra)))
    return dict(base=SHA_BASE, bpe=SHA_BPE, turnos=SHA_TURNOS, hilos=4, carga_s=carga, torch=str(torch.__version__),
                pico_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, casos=resultados)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salida", type=Path)
    escribir(parser.parse_args().salida, ejecutar())
