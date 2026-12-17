"""Puntos de control atómicos con huella SHA-256 al lado, en el mismo patrón que el exportador GGUF.

La carga verifica la huella antes de deserializar y usa `weights_only=True`: un archivo manipulado
o a medio escribir se rechaza sin ejecutar nada de su contenido.
"""

import hashlib
import os
import re
import shutil
import tempfile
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


def _leer_huella(ruta: Path) -> str:
    """Huella registrada junto a `ruta`. Una firma con bytes que no son ASCII es una copia dañada, no un
    fallo del programa: devuelve "" (que nunca iguala un SHA-256) para que `ultimo` caiga al punto anterior."""
    try:
        return _ruta_huella(ruta).read_text(encoding="ascii").strip()
    except UnicodeDecodeError:
        return ""


def nombre(paso: int) -> str:
    return f"punto-{paso:08d}.pt"


def _publicar(temporal: Path, ruta: Path, huella: str) -> None:
    with temporal.open("rb") as f:
        os.fsync(f.fileno())
    firma = _ruta_huella(temporal)
    with firma.open("w", encoding="ascii") as f:
        f.write(huella + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporal, ruta)
    os.replace(firma, _ruta_huella(ruta))
    fd = os.open(ruta.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verificar_copia(origen: Path, destino: Path) -> bool:
    """Contrasta ambas copias con la huella registrada en el origen."""
    try:
        esperada = _leer_huella(origen)
        return _huella(origen) == esperada and (destino == origen or _huella(destino) == esperada)
    except FileNotFoundError:
        return False


def guardar(ruta: Path, contenido: dict, *, espejo: Path | None = None) -> str:
    """La firma se publica al final para que un corte no deje visible un punto corrupto."""
    mismo_directorio = espejo is not None and espejo.resolve() == ruta.parent.resolve()
    if mismo_directorio:
        raise ValueError("El espejo debe apuntar a un directorio diferente")
    with tempfile.TemporaryDirectory(dir=ruta.parent) as tmp:
        temporal = Path(tmp) / ruta.name
        torch.save({"version": VERSION, **contenido}, temporal)
        huella = _huella(temporal)
        _publicar(temporal, ruta, huella)
    if espejo is not None:
        _copiar_verificado(ruta, espejo, huella)
    return huella


def _copiar_verificado(origen: Path, directorio: Path, huella: str) -> Path:
    directorio.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directorio) as tmp:
        temporal = Path(tmp) / origen.name
        shutil.copyfile(origen, temporal)
        if _huella(temporal) != huella:
            raise ValueError(f"La copia no reproduce la huella SHA-256: {origen.name}")
        _publicar(temporal, directorio / origen.name, huella)
    return directorio / origen.name


def traer(origen: Path, directorio: Path) -> Path:
    """Copia un punto válido de otro directorio (el espejo de Drive) con el mismo protocolo que `guardar`."""
    if not verificar_copia(origen, origen):
        raise ValueError(f"El punto de origen no coincide con su huella SHA-256: {origen.name}")
    return _copiar_verificado(origen, directorio, _leer_huella(origen))


def cargar(ruta: Path) -> dict:
    try:
        esperada = _leer_huella(ruta)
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
    """Busca el punto más reciente que todavía coincide con su huella."""
    for ruta in reversed(_completos(directorio)):
        if verificar_copia(ruta, ruta):
            return ruta
    return None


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
