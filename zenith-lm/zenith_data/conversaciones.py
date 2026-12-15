"""Tokenización de conversaciones con máscara de pérdida solo sobre el asistente.

Formato PROVISIONAL de plantilla (Ciclo 1): `<|im_start|>rol\\ncontenido<|im_end|>\\n`, con las
llamadas a herramienta como JSON en el turno del asistente. El formato definitivo se decide al
alinearlo con el motor de inferencia; hasta entonces los IDs de control se insertan por ID, nunca
a partir de texto, para que el contenido del usuario no pueda fabricarlos.
"""

import json

import numpy as np

from zenith_lm.tokenizador import ESPECIALES

IM_START, IM_END = ESPECIALES.index("<|im_start|>"), ESPECIALES.index("<|im_end|>")
ROLES = ("system", "user", "assistant", "tool")


def contenido_de(mensaje: dict) -> str:
    """Texto del turno: el contenido, o las llamadas serializadas de forma canónica."""
    llamadas = mensaje.get("tool_calls")
    if llamadas:
        cuerpo = [{"herramienta": ll["function"]["name"], "argumentos": json.loads(ll["function"]["arguments"])}
                  for ll in llamadas]
        return json.dumps(cuerpo, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return mensaje["content"] or ""


def tokenizar_conversacion(tokenizador, mensajes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """IDs y máscara (1 = la pérdida debe predecir este token)."""
    ids, mascara = [], []

    def añadir(nuevos, entrenar):
        ids.extend(nuevos)
        mascara.extend([1 if entrenar else 0] * len(nuevos))

    for mensaje in mensajes:
        rol = mensaje["role"]
        if rol not in ROLES:
            raise ValueError(f"Rol desconocido: {rol}")
        asistente = rol == "assistant"
        añadir([IM_START], False)
        añadir(tokenizador.encode(f"{rol}\n").ids, False)
        añadir(tokenizador.encode(contenido_de(mensaje)).ids, asistente)
        añadir([IM_END], asistente)
        añadir(tokenizador.encode("\n").ids, False)
    return np.array(ids, dtype=np.int64), np.array(mascara, dtype=np.uint8)
