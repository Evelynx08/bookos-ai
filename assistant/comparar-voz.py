#!/usr/bin/env python3
"""Compara Whisper y Nemotron con tu voz en las frases de la escucha de fondo.

Decide si Nemotron puede sustituir a Whisper también ahí, lo que quitaría
~280 MB de RAM a Zenith. Graba cada frase 4 s con PipeWire, la pasa por los
dos motores tal como lo hace Zenith y comprueba si se reconoce la llamada y la
orden. El audio va a una carpeta temporal privada y se borra al terminar: no
se guarda nada tuyo, solo se imprime el resumen.

    systemctl --user stop bookos-assistant   # libera el micrófono y la CPU
    python3 comparar-voz.py
    systemctl --user start bookos-assistant
"""

from __future__ import annotations

import subprocess
import tempfile
import time
import wave
from pathlib import Path

from bookos_assistant.actions import interpretar
from bookos_assistant.continuo import ReconocimientoContinuo
from bookos_assistant.identidad import Identidad, extraer_orden
from bookos_assistant.stt import ErrorTranscripcion, preparar_reconocimiento, transcribir

PETICIONES = [
    "sube el volumen", "baja el brillo", "abre Firefox", "activa el no molestar",
    "recuérdame en diez minutos sacar la ropa", "apaga el wifi", "pon el modo avión",
    "abre la calculadora", "silencia el portátil", "abre la web de Apple",
]
SEGUNDOS = 4


def grabar(destino: Path) -> None:
    subprocess.run(
        ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", str(destino)],
        timeout=SEGUNDOS, check=False,
    )


def nemotron(audio: Path) -> str:
    with wave.open(str(audio), "rb") as wav:
        pcm = wav.readframes(wav.getnframes())
    reconocedor = ReconocimientoContinuo()
    # Bloques de 40 ms, como llegan de PipeWire durante la escucha.
    for inicio in range(0, len(pcm), 1280):
        reconocedor.recibir(pcm[inicio:inicio + 1280])
    return reconocedor.finalizar()


def main() -> None:
    nombre = Identidad.cargar().nombre
    print(f"Preparando los motores… (nombre: {nombre})")
    preparar_reconocimiento()
    resultados = {"whisper": [0, 0, 0.0], "nemotron": [0, 0, 0.0]}
    with tempfile.TemporaryDirectory(prefix="zenith-voz-") as carpeta:
        for i, peticion in enumerate(PETICIONES, 1):
            frase = f"Oye {nombre}, {peticion}"
            input(f"\n[{i}/{len(PETICIONES)}] Pulsa Intro y di: «{frase}»")
            audio = Path(carpeta, f"{i}.wav")
            grabar(audio)
            esperada = interpretar(peticion)
            for motor, funcion in (("whisper", lambda a: transcribir(a, nombre_asistente=nombre)), ("nemotron", nemotron)):
                inicio = time.monotonic()
                try:
                    texto = funcion(audio)
                except Exception as error:  # se cuenta como fallo y se sigue con la siguiente frase
                    texto = f"<{error}>"
                segundos = time.monotonic() - inicio
                orden = extraer_orden(texto, nombre)
                llamada = orden is not None
                accion = llamada and interpretar(orden) == esperada
                r = resultados[motor]
                r[0] += llamada
                r[1] += accion
                r[2] += segundos
                print(f"  {motor:8} {segundos:4.2f}s llamada={'sí' if llamada else 'NO'} "
                      f"orden={'bien' if accion else 'MAL'}  «{texto}»")
    print("\nResumen")
    for motor, (llamadas, acciones, tiempo) in resultados.items():
        print(f"  {motor:8} llamada {llamadas}/{len(PETICIONES)} · orden correcta {acciones}/{len(PETICIONES)} · "
              f"media {tiempo / len(PETICIONES):.2f} s")


if __name__ == "__main__":
    try:
        main()
    except ErrorTranscripcion as error:
        raise SystemExit(f"No se pudieron preparar los motores: {error}")
