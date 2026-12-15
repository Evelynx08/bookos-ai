"""Controles de texto retenido (ZB-LM) y recuperación en contexto (ZB-Long)."""

import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable

import torch
from tokenizers import Tokenizer

from zenith_lm.lotes import IGNORAR
from zenith_lm.modelo import ZenithModelo
from zenith_lm.tokenizador import ESPECIALES

BOS = ESPECIALES.index("<|bos|>")
AGUJAS = {
    "es": ("El código del inventario es {clave}.", "¿Cuál es el código del inventario? Responde solo con el código.",
           ("El equipo revisó los materiales.", "La reunión terminó antes del descanso.",
            "Las cajas vacías quedaron en el almacén.")),
    "ca": ("El codi de l'inventari és {clave}.", "Quin és el codi de l'inventari? Respon només amb el codi.",
           ("L'equip va revisar els materials.", "La reunió va acabar abans del descans.",
            "Les caixes buides es van quedar al magatzem.")),
    "en": ("The inventory code is {clave}.", "What is the inventory code? Reply with the code only.",
           ("The team checked the materials.", "The meeting ended before the break.",
            "The empty boxes stayed in the warehouse.")),
}


@torch.no_grad()
def bits_por_byte(modelo: ZenithModelo, tokenizador: Tokenizer, textos: Iterable[tuple[str, str]],
                  contexto: int) -> dict[str, dict]:
    """Puntúa una vez cada token del texto UTF-8 suministrado. BOS da contexto, EOS queda fuera.

    La unidad es un documento. Las ventanas se solapan con paso de medio contexto y enmascaran
    objetivos ya puntuados. Al comparar modelos se usa el mismo contexto y los mismos documentos.
    """
    if not 1 <= contexto <= modelo.cfg.contexto:
        raise ValueError("El contexto de ZB-LM debe caber en el modelo")
    dispositivo = next(modelo.parameters()).device
    paso = max(1, contexto // 2)
    medidas = defaultdict(lambda: {"bytes": 0, "tokens": 0, "nats": 0.0})
    for idioma, texto in textos:
        if not texto:
            continue
        ids = tokenizador.encode(texto).ids
        secuencia = torch.tensor([[BOS, *ids]], device=dispositivo)
        idioma_medidas = medidas[idioma]
        idioma_medidas["bytes"] += len(texto.encode("utf-8"))
        for primero in range(0, len(ids), paso):
            fin = min(primero + paso, len(ids))
            inicio = max(0, fin - contexto)
            x = secuencia[:, inicio:fin]
            y = secuencia[:, inicio + 1:fin + 1].clone()
            y[:, :primero - inicio] = IGNORAR
            perdida, validos = modelo.suma_perdida(x, y)
            idioma_medidas["nats"] += float(perdida)
            idioma_medidas["tokens"] += int(validos)
    return {idioma: {**m, "bpb": m["nats"] / (m["bytes"] * math.log(2))} for idioma, m in sorted(medidas.items())}


def recuperar_clave(tokenizador: Tokenizer, generar: Callable[[str, int], str], idioma: str, contexto: int,
                    posicion: float, semilla: int) -> dict:
    """Ejecuta un caso de ZB-Long y registra longitud y posición reales, sin incluir la respuesta.

    `contexto` es el presupuesto del texto. El llamante reserva aparte la plantilla y la generación.
    Las tres lenguas usan la misma clave y las mismas escenas traducidas para cada semilla.
    """
    if not 0 <= posicion <= 1:
        raise ValueError("La posición relativa debe estar entre 0 y 1")
    plantilla, pregunta, distractores = AGUJAS[idioma]
    azar = random.Random(semilla)
    clave = f"{azar.getrandbits(48):012x}"
    hecho = plantilla.format(clave=clave) + "\n"
    libres = contexto - len(tokenizador.encode(hecho + pregunta).ids)
    if libres < 0:
        raise ValueError("El contexto no cubre el hecho y la pregunta")

    lineas = [linea + "\n" for linea in distractores]
    longitudes = [len(tokenizador.encode(linea).ids) for linea in lineas]

    def rellenar(presupuesto):
        elegidas = []
        while candidatas := [i for i, longitud in enumerate(longitudes) if longitud <= presupuesto]:
            indice = azar.choice(candidatas)
            elegidas.append(lineas[indice])
            presupuesto -= longitudes[indice]
        return "".join(elegidas)

    antes = rellenar(int(libres * posicion))
    despues = rellenar(libres - int(libres * posicion))
    texto = antes + hecho + despues + pregunta
    codificado = tokenizador.encode(texto)
    if len(codificado.ids) > contexto:
        raise ValueError("El tokenizador excede el presupuesto al unir los segmentos")
    inicio_clave = len(antes) + hecho.index(clave)
    indice_clave = next(i for i, (_, fin) in enumerate(codificado.offsets) if fin > inicio_clave)
    return {"idioma": idioma, "semilla": semilla, "contexto_solicitado": contexto,
            "tokens": len(codificado.ids), "posicion_solicitada": posicion, "posicion_token": indice_clave,
            "acierto": generar(texto, semilla).strip() == clave}
