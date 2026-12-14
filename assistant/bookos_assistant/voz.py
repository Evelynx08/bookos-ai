"""Detección de voz sobre PCM nuevo; no interpreta un bloque repetido como voz nueva."""

from __future__ import annotations

import array
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class NivelAudio:
    instante: float
    rms: int
    voz: bool


class DetectorVoz:
    def __init__(self, modelo=None) -> None:
        import numpy as np

        if modelo is None:
            from faster_whisper.vad import get_vad_model

            modelo = get_vad_model()
        self.np = np
        self.modelo = modelo
        self.ventana = bytearray()

    def analizar(self, pcm: bytes, instante: float) -> NivelAudio:
        np = self.np
        nuevas = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        rms = int(np.sqrt(np.mean(nuevas * nuevas)))
        self.ventana.extend(pcm)
        del self.ventana[:-32768]
        muestras = np.frombuffer(self.ventana, dtype="<i2").astype(np.float32) / 32768.0
        muestras = np.pad(muestras, (0, -len(muestras) % 512))
        probabilidades = self.modelo(muestras).reshape(-1)
        recientes = max(1, math.ceil(len(nuevas) / 512))
        return NivelAudio(instante, rms, bool(np.any(probabilidades[-recientes:] >= 0.5)))


class DetectorEnergia:
    """Alternativa para reconocedores externos que no tengan instalado Silero."""

    def analizar(self, pcm: bytes, instante: float) -> NivelAudio:
        muestras = array.array("h", pcm)
        rms = int(math.sqrt(sum(m * m for m in muestras) / len(muestras)))
        return NivelAudio(instante, rms, rms >= 700)


def crear_detector():
    try:
        return DetectorVoz()
    except (ImportError, RuntimeError) as error:
        print(f"zenith: VAD neuronal no disponible; se usa detección por energía: {error}", flush=True)
        return DetectorEnergia()
