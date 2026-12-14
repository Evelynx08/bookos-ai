#!/usr/bin/env python3
"""Comprueba el verificador real con las muestras públicas del modelo de sherpa."""

import argparse
import json
import time
import wave
from pathlib import Path

from bookos_assistant.identidad import MODELO, SHA256, UMBRAL_ESCUCHA, VerificadorVoz


def leer_pcm(ruta: Path) -> bytes:
    with wave.open(str(ruta), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
            raise ValueError(f"La muestra {ruta.name} debe ser mono PCM de 16 bits a 16 kHz.")
        return audio.readframes(audio.getnframes())


def main() -> int:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--modelo", required=True, type=Path, help="Modelo TiTaNet oficial; se comprueba su SHA-256")
    argumentos.add_argument("--muestras", required=True, type=Path, help="Carpeta con los WAV públicos de la versión speaker-recongition-models")
    argumentos.add_argument("--salida", type=Path, help="Informe JSON opcional")
    args = argumentos.parse_args()
    verificador = VerificadorVoz([], args.modelo)
    muestras = [verificador.extraer(leer_pcm(args.muestras / f"fangjun-sr-{i}.wav")) for i in (1, 2, 3)]
    VerificadorVoz.comprobar_registro(muestras)
    verificador = VerificadorVoz(muestras, args.modelo)
    resultados = []
    nombres = (
        "fangjun-test-sr-1.wav", "fangjun-test-sr-2.wav",
        "leijun-test-sr-1.wav", "leijun-test-sr-2.wav", "leijun-test-sr-3.wav",
        "liudehua-test-sr-1.wav", "liudehua-test-sr-2.wav",
    )
    for nombre in nombres:
        pcm = leer_pcm(args.muestras / nombre)
        inicio = time.monotonic()
        aceptada = verificador.verificar(pcm)
        resultados.append({
            "archivo": nombre, "aceptada": aceptada, "esperada": nombre.startswith("fangjun-"),
            "verificacion_segundos": round(time.monotonic() - inicio, 4),
        })
    informe = {"modelo": MODELO, "sha256": SHA256, "umbral": UMBRAL_ESCUCHA, "resultados": resultados}
    texto = json.dumps(informe, ensure_ascii=False, indent=2) + "\n"
    print(texto, end="")
    if args.salida is not None:
        args.salida.write_text(texto)
    return 0 if all(r["aceptada"] == r["esperada"] for r in resultados) else 1


if __name__ == "__main__":
    raise SystemExit(main())
