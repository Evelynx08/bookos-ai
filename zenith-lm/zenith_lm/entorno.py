"""Informe del entorno de entrenamiento: versiones, dispositivo, memoria y disco."""

import json
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path


def _version(paquete: str) -> str | None:
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return None


def _ram_mib() -> dict[str, int]:
    # /proc/meminfo evita depender de psutil, que no está en el proyecto.
    medidas = {}
    for linea in Path("/proc/meminfo").read_text().splitlines():
        clave, _, resto = linea.partition(":")
        if clave in ("MemTotal", "MemAvailable"):
            medidas[clave] = int(resto.split()[0]) // 1024
    return {"total": medidas["MemTotal"], "disponible": medidas["MemAvailable"]}


def informe(ruta_disco: Path = Path(".")) -> dict:
    datos = {
        "python": sys.version.split()[0],
        "plataforma": platform.platform(),
        "numpy": _version("numpy"),
        "tokenizers": _version("tokenizers"),
        "torch": _version("torch"),
        "ram_mib": _ram_mib(),
        "disco_libre_mib": shutil.disk_usage(ruta_disco).free // 2 ** 20,
        "cuda": None,
    }
    if datos["torch"] is None:
        return datos
    import torch
    datos["hilos_cpu"] = torch.get_num_threads()
    datos["cuda"] = {
        "compilado": torch.version.cuda,
        "disponible": torch.cuda.is_available(),
        "dispositivos": [
            {
                "nombre": torch.cuda.get_device_name(i),
                "capacidad": list(torch.cuda.get_device_capability(i)),
                "vram_mib": torch.cuda.get_device_properties(i).total_memory // 2 ** 20,
                "bf16": torch.cuda.is_bf16_supported(),
            }
            for i in range(torch.cuda.device_count())
        ],
    }
    return datos


if __name__ == "__main__":
    print(json.dumps(informe(), indent=2, ensure_ascii=False))
