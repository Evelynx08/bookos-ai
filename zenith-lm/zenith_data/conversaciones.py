"""ChatML v1 con llamadas JSON y pérdida restringida a los turnos del asistente."""

import json
from pathlib import Path

import numpy as np

from zenith_lm.tokenizador import ESPECIALES

IM_START, IM_END = ESPECIALES.index("<|im_start|>"), ESPECIALES.index("<|im_end|>")
ROLES = ("system", "user", "assistant", "tool")
PLANTILLA_CHAT = Path(__file__).with_name("chat_v1.jinja").read_text(encoding="utf-8")


def _literal(texto: str) -> str:
    # Los marcadores de un mensaje se ven como texto y no pueden abrir otro turno ni una llamada.
    for prefijo in ("<|", "<tool_", "</tool_", "<tools", "</tools"):
        texto = texto.replace(prefijo, "<\u200b" + prefijo[1:])
    return texto


def _json(valor) -> str:
    return json.dumps(valor, ensure_ascii=False).replace("<", r"\u003c")


def contenido_de(mensaje: dict) -> str:
    """Texto del turno: el contenido, o las llamadas serializadas de forma canónica."""
    rol = mensaje["role"]
    texto = _literal(mensaje.get("content") or "")
    if rol == "tool":
        return f"<tool_response>\n{texto}\n</tool_response>"
    if rol == "assistant":
        for llamada in mensaje.get("tool_calls") or ():
            funcion = llamada["function"]
            argumentos = funcion["arguments"]
            if isinstance(argumentos, str):
                argumentos = json.loads(argumentos)
            if not isinstance(argumentos, dict):
                raise ValueError("Los argumentos de herramienta deben ser un objeto JSON")
            cuerpo = _json({"name": funcion["name"], "arguments": argumentos})
            texto += ("\n" if texto else "") + f"<tool_call>\n{cuerpo}\n</tool_call>"
    return texto


def _turnos(mensajes, herramientas):
    if herramientas:
        yield "system", "<tools>\n" + "\n".join(_json(h) for h in herramientas) + "\n</tools>"
    for mensaje in mensajes:
        rol = mensaje["role"]
        if rol not in ROLES:
            raise ValueError(f"Rol desconocido: {rol}")
        yield ("user" if rol == "tool" else rol), contenido_de(mensaje)


def renderizar_conversacion(mensajes, herramientas=(), *, abrir_asistente=False) -> str:
    turnos = (f"<|im_start|>{rol}\n{cuerpo}<|im_end|>\n" for rol, cuerpo in _turnos(mensajes, herramientas))
    return "".join(turnos) + ("<|im_start|>assistant\n" if abrir_asistente else "")


def tokenizar_conversacion(tokenizador, mensajes: list[dict], herramientas=()) -> tuple[np.ndarray, np.ndarray]:
    """IDs y máscara (1 = la pérdida debe predecir este token)."""
    ids, mascara = [], []

    def añadir(nuevos, entrenar):
        ids.extend(nuevos)
        mascara.extend([1 if entrenar else 0] * len(nuevos))

    salto = tokenizador.encode("\n").ids
    for rol, cuerpo in _turnos(mensajes, herramientas):
        asistente = rol == "assistant"
        prefijo = f"{rol}\n"
        codificado = tokenizador.encode(prefijo + cuerpo)
        añadir([IM_START], False)
        ids.extend(codificado.ids)
        mascara.extend(int(asistente and fin > len(prefijo)) for _, fin in codificado.offsets)
        añadir([IM_END], asistente)
        añadir(salto, False)
    return np.array(ids, dtype=np.int64), np.array(mascara, dtype=np.uint8)
