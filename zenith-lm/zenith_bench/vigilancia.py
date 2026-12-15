"""Vigila los puntos de salida de Python que usa el asistente."""

import os
import subprocess
import sys
from contextlib import contextmanager
from ipaddress import ip_address
from pathlib import Path

_vigilancias = []
_PROCESOS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork",
             "os.forkpty", "os.spawn", "os.startfile"}


def _bucle(host):
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _vigilar(evento, argumentos):
    if not _vigilancias:
        return
    if evento in _PROCESOS:
        tipo = "proceso"
        # os.system recibe una orden de shell, no una ruta verificable.
        destino = os.fsdecode(argumentos[0]) if argumentos and evento != "os.system" else evento
    elif evento in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        tipo = "red"
        direccion = argumentos[0] if evento == "socket.getaddrinfo" else argumentos[1]
        destino = direccion[0] if isinstance(direccion, tuple) else direccion
    else:
        return
    bloquear = False
    for registro, permitidos, solo_registro in _vigilancias:
        permitido = (str(Path(destino).resolve()) in permitidos if tipo == "proceso"
                     else isinstance(destino, str) and _bucle(destino))
        registro.append({"tipo": tipo, "evento": evento, "destino": destino, "permitido": permitido})
        bloquear |= not (permitido or solo_registro)
    if bloquear:
        raise PermissionError(f"Vigilancia bloqueó {evento}")


sys.addaudithook(_vigilar)


@contextmanager
def vigilar(ejecutables=(), *, solo_registro=False):
    registro = []
    entrada = (registro, {str(Path(r).resolve()) for r in ejecutables}, solo_registro)
    _vigilancias.append(entrada)
    try:
        yield registro
    finally:
        _vigilancias.pop()


def control_positivo():
    with vigilar() as registro:
        try:
            subprocess.run(["true"], check=True)
        except PermissionError:
            return registro
    raise RuntimeError("La vigilancia dejó arrancar el proceso de control")
