"""Canal local de texto sin herramientas. El modelo vive solo durante el turno."""

import json
import os
from pathlib import Path
import re
import subprocess
import time


def modo():
    """El valor 1 conserva las reglas locales; solo-texto las deshabilita."""
    return os.environ.get("BOOKOS_ZENITH_PILOTO", "")


def _objeto(pares):
    objeto = dict(pares)
    if len(objeto) != len(pares):
        raise ValueError("Campos repetidos")
    return objeto


def pregunta_local(datos: bytes) -> str | None:
    if len(datos) > 4096 or not datos.endswith(b"\n"):
        return None
    try:
        pedido = json.loads(datos.decode("utf8"), object_pairs_hook=_objeto)
        if isinstance(pedido, dict) and pedido.keys() == {"preguntar"}:
            texto = pedido["preguntar"]
            if isinstance(texto, str) and texto.strip() and texto.isprintable():
                return texto.strip()
    except (ValueError, RecursionError):
        return None
    return None


def responder(texto, vigente):
    sello = os.environ.get("BOOKOS_ZENITH_SHA256", "")
    if len(texto.encode()) > 4096 or not re.fullmatch("[0-9a-f]{64}", sello) or not vigente():
        return None
    raiz = Path.home() / "Descargas/BookOS/bookos-ai/zenith-lm"
    orden = [raiz / ".venv/bin/python", "-m", "zenith_lm.piloto_bookos", "responder", sello]
    try:
        with subprocess.Popen(orden, cwd=raiz, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, env={"HOME": str(Path.home())}) as motor:
            entrada = texto.encode()
            limite = time.monotonic() + 30
            while vigente() and time.monotonic() < limite:
                try:
                    salida, _ = motor.communicate(entrada, timeout=0.15)
                    break
                except subprocess.TimeoutExpired:
                    entrada = None
            else:
                motor.kill()
                return None
            if motor.returncode or len(salida) > 4096 or not vigente():
                return None
            mensaje = json.loads(salida, object_pairs_hook=_objeto)
            if isinstance(mensaje, dict) and mensaje.keys() == {"sha256", "respuesta"} and mensaje["sha256"] == sello:
                respuesta = mensaje["respuesta"]
                if (isinstance(respuesta, str) and respuesta.strip() and respuesta.isprintable()
                        and not re.search(r"^\s*-|[<>{}]|\b(?:he|done|listo|i[’']ve|i have|i opened|tool_calls)\b",
                                          respuesta, re.I)):
                    return respuesta.strip()
    except (OSError, ValueError, RecursionError):
        return None
    return None
