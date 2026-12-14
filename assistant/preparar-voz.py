#!/usr/bin/env python3
"""Prepara el motor local de OpenWhispr para Zenith, sin paquetes globales."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path


VERSION = "1.13.8"
MODELO = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODELO}.tar.bz2"
SHA256 = "c6bf5e0df765f9d5b43bc9e0536d4b4b3e7d40bdf5ecf13e45f134c51c05ae3a"
ARCHIVOS = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt", "README.md")


def main() -> None:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--archivo-modelo", type=Path, help="Archivo oficial ya descargado; se verifica igualmente su SHA-256")
    args = argumentos.parse_args()
    base = Path.home() / ".local/share/bookos-assistant"
    runtime = base / "runtime-voz" / VERSION
    modelo = base / "modelos/nemotron-3.5"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)

    with tempfile.TemporaryDirectory(prefix=".preparar-voz-", dir=base) as carpeta:
        temporal = Path(carpeta)
        if not runtime.exists():
            subprocess.run([
                sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                "--target", str(temporal / "runtime"), "-r",
                str(Path(__file__).parent / "requirements-streaming.txt"),
            ], check=True)
            runtime.parent.mkdir(exist_ok=True)
            (temporal / "runtime").replace(runtime)
        subprocess.run([
            sys.executable, "-c",
            "import sys; sys.path.insert(0,sys.argv[1]); import sherpa_onnx; "
            "assert sherpa_onnx.__version__ == sys.argv[2], 'Versión inesperada del motor de voz'",
            str(runtime), VERSION,
        ], check=True)

        procedencia = modelo / "procedencia.json"
        if not modelo.exists():
            archivo = args.archivo_modelo
            if archivo is None:
                archivo = temporal / "modelo.tar.bz2"
                print("Descargando el modelo continuo local (475 MB comprimidos)…", flush=True)
                with urllib.request.urlopen(URL, timeout=60) as respuesta, archivo.open("wb") as salida:
                    shutil.copyfileobj(respuesta, salida, length=1024 * 1024)
            with archivo.open("rb") as entrada:
                huella = hashlib.file_digest(entrada, "sha256").hexdigest()
            if huella != SHA256:
                raise RuntimeError("El modelo no coincide con la SHA-256 oficial; no se activa.")
            with tarfile.open(archivo, "r:bz2") as paquete:
                miembros = [paquete.getmember(f"{MODELO}/{nombre}") for nombre in ARCHIVOS]
                paquete.extractall(temporal, members=miembros, filter="data")
            modelo.parent.mkdir(exist_ok=True)
            (temporal / MODELO).replace(modelo)
            procedencia.write_text(json.dumps({"url": URL, "sha256": SHA256, "sherpa_onnx": VERSION}, indent=2) + "\n")
        if json.loads(procedencia.read_text())["sha256"] != SHA256:
            raise RuntimeError("El modelo existente tiene otra procedencia; no se sustituye.")
        for nombre in ARCHIVOS:
            if not (modelo / nombre).is_file():
                raise RuntimeError(f"El modelo instalado está incompleto: falta {nombre}")

        configuracion = Path.home() / ".config/bookos-assistant/voz.env"
        configuracion.parent.mkdir(parents=True, exist_ok=True)
        entorno = {
            "BOOKOS_MOTOR_VOZ": "nemotron",
            "BOOKOS_MODELO_VOZ": str(modelo),
            "BOOKOS_RUNTIME_VOZ": str(runtime),
        }
        provisional = temporal / "voz.env"
        provisional.write_text("".join(
            f"{clave}={json.dumps(valor, ensure_ascii=False)}\n"
            for clave, valor in entorno.items()
        ))
        os.chmod(provisional, 0o600)
        os.replace(provisional, configuracion)
    print("Motor y modelo preparados. Configuración:", configuracion, flush=True)
    print("Reinicia bookos-assistant.service para utilizar el reconocimiento continuo.", flush=True)


if __name__ == "__main__":
    main()
