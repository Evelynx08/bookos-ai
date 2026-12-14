"""Motor local de reconocimiento continuo usado también por OpenWhispr."""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from pathlib import Path


class ErrorContinuo(RuntimeError):
    pass


_modelo = None
_carpeta_modelo: Path | None = None
_carga = threading.Lock()
_inferencia = threading.Lock()


def preparar():
    carpeta = Path(os.environ.get(
        "BOOKOS_MODELO_VOZ",
        str(Path.home() / ".local/share/bookos-assistant/modelos/nemotron-3.5"),
    ))
    global _modelo, _carpeta_modelo
    try:
        with _carga:
            if _modelo is None or _carpeta_modelo != carpeta:
                runtime = Path(os.environ.get(
                    "BOOKOS_RUNTIME_VOZ",
                    str(Path.home() / ".local/share/bookos-assistant/runtime-voz/1.13.8"),
                ))
                if runtime.is_dir() and str(runtime) not in sys.path:
                    sys.path.insert(0, str(runtime))
                import sherpa_onnx

                inicio = time.monotonic()
                _modelo = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=str(carpeta / "tokens.txt"),
                    encoder=str(carpeta / "encoder.int8.onnx"),
                    decoder=str(carpeta / "decoder.int8.onnx"),
                    joiner=str(carpeta / "joiner.int8.onnx"),
                    num_threads=4,
                    # El encoder exportado declara 128 bandas; la API de
                    # sherpa parte de 80 para otras familias de modelos.
                    feature_dim=128,
                    provider="cpu",
                    enable_endpoint_detection=False,
                )
                _carpeta_modelo = carpeta
                print(f"zenith: Nemotron preparado en {time.monotonic() - inicio:.3f} s", flush=True)
            return _modelo
    except Exception as error:
        raise ErrorContinuo(f"No se pudo preparar Nemotron local: {error}") from error


class ReconocimientoContinuo:
    def __init__(self) -> None:
        self._audio: queue.Queue[bytes | None] = queue.Queue()
        self._textos: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._cancelado = threading.Event()
        self._terminado = threading.Event()
        self._error: Exception | None = None
        self._texto = ""
        self.muestras = 0
        self.tiempo_inferencia = 0.0
        self.primer_texto: float | None = None
        self._hilo = threading.Thread(
            target=self._reconocer, daemon=True, name="zenith-reconocimiento-continuo"
        )
        self._hilo.start()

    def recibir(self, pcm: bytes) -> None:
        if not self._terminado.is_set() and not self._cancelado.is_set():
            self._audio.put_nowait(pcm)

    def provisional(self) -> str | None:
        if self._cancelado.is_set() or self._error is not None:
            return None
        ultimo = None
        while not self._textos.empty():
            ultimo = self._textos.get_nowait()
        return ultimo

    def cancelar(self) -> None:
        self._cancelado.set()
        self._audio.put_nowait(None)

    def finalizar(self) -> str:
        inicio = time.monotonic()
        self._audio.put_nowait(None)
        if not self._terminado.wait(timeout=12):
            self.cancelar()
            raise ErrorContinuo("El reconocedor continuo no terminó en doce segundos.")
        if self._cancelado.is_set():
            raise ErrorContinuo("Reconocimiento cancelado.")
        if self._error is not None:
            raise ErrorContinuo(f"Falló el reconocimiento continuo: {self._error}") from self._error
        print(
            f"zenith: reconocimiento continuo: audio={self.muestras / 16000:.2f} s; "
            f"inferencia={self.tiempo_inferencia:.3f} s; cierre={time.monotonic() - inicio:.3f} s",
            flush=True,
        )
        return self._texto

    def _reconocer(self) -> None:
        try:
            import numpy as np

            modelo = preparar()
            with _inferencia:
                flujo = modelo.create_stream()
                flujo.set_option("language", "es-ES")

            def decodificar() -> None:
                inicio = time.monotonic()
                with _inferencia:
                    while not self._cancelado.is_set() and modelo.is_ready(flujo):
                        modelo.decode_stream(flujo)
                    texto = modelo.get_result(flujo).strip()
                self.tiempo_inferencia += time.monotonic() - inicio
                if texto != self._texto:
                    self._texto = texto
                    if texto and self.primer_texto is None:
                        self.primer_texto = time.monotonic()
                    self._textos.put_nowait(texto)

            while not self._cancelado.is_set():
                pcm = self._audio.get()
                if pcm is None:
                    break
                muestras = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                with _inferencia:
                    flujo.accept_waveform(16000, muestras)
                self.muestras += len(muestras)
                decodificar()
            if self._cancelado.is_set():
                return
            with _inferencia:
                # Esta exportación usa bloques de 560 ms. OpenWhispr envía
                # 600 ms de ceros para decodificar también las últimas palabras.
                flujo.accept_waveform(16000, np.zeros(9600, dtype=np.float32))
                flujo.input_finished()
            decodificar()
        except Exception as error:
            self._error = error
        finally:
            self._terminado.set()
