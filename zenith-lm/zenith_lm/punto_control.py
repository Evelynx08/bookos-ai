"""Puntos de control atómicos con huella SHA-256 al lado, en el mismo patrón que el exportador GGUF.

La carga verifica la huella antes de deserializar y usa `weights_only=True`: un archivo manipulado
o a medio escribir se rechaza sin ejecutar nada de su contenido.
"""

import hashlib
import os
import re
from pathlib import Path

import torch

VERSION = 1


def _ruta_huella(ruta: Path) -> Path:
    return ruta.with_name(ruta.name + ".sha256")


def _huella(ruta: Path) -> str:
    resumen = hashlib.sha256()
    with ruta.open("rb") as f:
        while bloque := f.read(1 << 20):
            resumen.update(bloque)
    return resumen.hexdigest()


def nombre(paso: int) -> str:
    return f"punto-{paso:08d}.pt"


def guardar(ruta: Path, contenido: dict) -> str:
    """Escribe en un temporal, sincroniza y publica con `os.replace`. La huella se publica la última:
    un corte entre ambos deja un punto sin huella, que `cargar` rechaza."""
    temporal = ruta.with_name(f".{ruta.name}.tmp")
    torch.save({"version": VERSION, **contenido}, temporal)
    with temporal.open("rb") as f:
        os.fsync(f.fileno())
    huella = _huella(temporal)
    os.replace(temporal, ruta)
    huella_tmp = _ruta_huella(ruta).with_name(f".{_ruta_huella(ruta).name}.tmp")
    huella_tmp.write_text(huella + "\n", encoding="ascii")
    os.replace(huella_tmp, _ruta_huella(ruta))
    return huella


def cargar(ruta: Path) -> dict:
    try:
        esperada = _ruta_huella(ruta).read_text(encoding="ascii").strip()
    except FileNotFoundError:
        raise ValueError(f"Falta la huella SHA-256 de {ruta.name}: punto incompleto") from None
    if _huella(ruta) != esperada:
        raise ValueError(f"La huella SHA-256 no coincide: {ruta.name}")
    contenido = torch.load(ruta, map_location="cpu", weights_only=True)
    if contenido.get("version") != VERSION:
        raise ValueError("Versión de punto de control no soportada")
    return contenido


def _completos(directorio: Path) -> list[Path]:
    """Puntos con más pasos al final; los incompletos (sin huella) se ignoran."""
    return sorted(
        (p for p in directorio.glob("punto-*.pt")
         if re.fullmatch(r"punto-\d{8}\.pt", p.name) and _ruta_huella(p).exists()),
        key=lambda p: p.name)


def ultimo(directorio: Path) -> Path | None:
    """El punto con más pasos cuya huella existe; los incompletos se ignoran."""
    candidatos = _completos(directorio)
    return candidatos[-1] if candidatos else None


def rotar(directorio: Path, conservar: int) -> list[Path]:
    """Borra los puntos completos más antiguos y deja los `conservar` últimos; devuelve los borrados.

    Existe porque cada punto del 125M ocupa en torno a 1,5 GB (pesos FP32 más dos momentos de AdamW,
    estimación del presupuesto, no una medición) y en Drive se acumulan hasta llenar la cuota. Solo
    toca archivos con el patrón exacto `punto-NNNNNNNN.pt` y su huella; nunca borra el más reciente.
    """
    if conservar < 1:
        raise ValueError("Hay que conservar al menos el último punto")
    borrados = _completos(directorio)[:-conservar]
    for ruta in borrados:
        # La huella se borra primero: un corte entre ambos deja un punto sin huella, que `cargar` rechaza.
        _ruta_huella(ruta).unlink()
        ruta.unlink()
    return borrados
