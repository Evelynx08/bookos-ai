from __future__ import annotations

import ctypes
import os
import queue
import shlex
import subprocess
import tempfile
import threading
import time
import traceback
import wave
from pathlib import Path

from .voz import NivelAudio, crear_detector
from .continuo import ErrorContinuo, ReconocimientoContinuo, preparar as preparar_continuo


class ErrorTranscripcion(RuntimeError):
    pass


_whisper = None
_whisper_nombre: str | None = None
_bloqueo_whisper = threading.Lock()
_libc = ctypes.CDLL("libc.so.6")


def _devolver_memoria() -> None:
    """Devuelve al sistema lo que glibc se quedó libre tras cargar o inferir.

    Con Nemotron, Whisper small, TitaNet y Silero cargados el proceso medía
    1737 MiB y, tras esto, 1420 MiB; después de cada transcripción volvía a
    1549 y bajaba de nuevo a 1420. Cuesta unos 6,5 ms. Los pesos no se tocan:
    es memoria temporal de la carga y de la inferencia que glibc no soltaba.
    """
    _libc.malloc_trim(0)


def _usar_continuo() -> bool:
    if os.environ.get("BOOKOS_STT_COMMAND"):
        return False
    motor = os.environ.get("BOOKOS_MOTOR_VOZ", "whisper")
    if motor not in ("whisper", "nemotron"):
        raise ErrorTranscripcion(f"Motor de voz desconocido: {motor}")
    return motor == "nemotron"


class Grabador:
    def __init__(self, destino: Path | None = None, *, al_bloque=None, reconocimiento: bool = True) -> None:
        self._carpeta = (
            tempfile.TemporaryDirectory(prefix="zenith-audio-") if destino is None else None
        )
        self.destino = destino if destino is not None else Path(self._carpeta.name) / "voz.wav"
        self.proceso: subprocess.Popen[bytes] | None = None
        self._lector: threading.Thread | None = None
        self._pcm = bytearray()
        self._niveles: queue.SimpleQueue[NivelAudio] = queue.SimpleQueue()
        self._error_lectura: Exception | None = None
        self._errores = None
        self.continuo: ReconocimientoContinuo | None = None
        self._cancelado = threading.Event()
        self.al_bloque = al_bloque
        self.reconocimiento = reconocimiento

    def iniciar(self) -> None:
        if self.proceso is not None:
            return
        continuo = self.al_bloque is None and self.reconocimiento and _usar_continuo()
        try:
            self._errores = tempfile.TemporaryFile()
            self.proceso = subprocess.Popen(
                [
                    "pw-record",
                    "--rate=16000",
                    "--channels=1",
                    "--format=s16",
                    "--raw",
                    "--latency=40ms",
                    "--media-category=Capture",
                    "--media-role=Communication",
                    "-",
                ],
                stdout=subprocess.PIPE,
                stderr=self._errores,
                bufsize=0,
            )
        except OSError as error:
            if self._errores is not None:
                self._errores.close()
            raise ErrorTranscripcion(f"No se pudo abrir el micrófono: {error}") from error
        if continuo:
            self.continuo = ReconocimientoContinuo()
        self._lector = threading.Thread(
            target=self._leer_audio, args=(self.proceso,), daemon=True, name="zenith-audio"
        )
        self._lector.start()

    def limpiar(self) -> None:
        if self.continuo is not None:
            self.continuo.cancelar()
        if self._carpeta is not None:
            self._carpeta.cleanup()

    def _leer_audio(self, proceso: subprocess.Popen[bytes]) -> None:
        try:
            detector = crear_detector()
            assert proceso.stdout is not None
            pendiente = b""
            with proceso.stdout as entrada:
                while datos := entrada.read(3200):
                    instante = time.monotonic()
                    datos = pendiente + datos
                    completos = len(datos) - len(datos) % 2
                    pendiente = datos[completos:]
                    if completos:
                        pcm = datos[:completos]
                        nivel = detector.analizar(pcm, instante)
                        if self.al_bloque is not None:
                            # La espera conserva solo la frase acotada por el
                            # detector, no horas de audio ni una cola de niveles.
                            self.al_bloque(pcm, nivel)
                        else:
                            self._pcm.extend(pcm)
                            if self.continuo is not None:
                                self.continuo.recibir(pcm)
                            self._niveles.put(nivel)
        except Exception as error:
            # Al salir del `with` se cierra la tubería y pw-record muere con
            # código 1: sin esta traza solo quedaba ese código, no la causa.
            traceback.print_exception(error)
            self._error_lectura = error

    def niveles(self) -> list[NivelAudio]:
        if (
            self._error_lectura is None
            and self.proceso is not None
            and (codigo := self.proceso.poll()) is not None
        ):
            self._error_lectura = self._fallo_captura(codigo)
        if self._error_lectura is not None:
            raise ErrorTranscripcion(
                f"No se pudo leer el audio: {self._error_lectura}"
            ) from self._error_lectura
        nuevos = []
        while not self._niveles.empty():
            nuevos.append(self._niveles.get_nowait())
        return nuevos

    def _fallo_captura(self, codigo: int) -> ErrorTranscripcion:
        self._errores.seek(0)
        detalle = self._errores.read().decode(errors="replace").strip()
        return ErrorTranscripcion(
            detalle or f"La captura del micrófono terminó inesperadamente (código {codigo})."
        )

    def _parar(self, proceso: subprocess.Popen[bytes]) -> None:
        codigo = proceso.poll()
        if codigo is None:
            proceso.terminate()
        elif self._error_lectura is None:
            self._error_lectura = self._fallo_captura(codigo)
        # El código tras terminate() no se mira: el pw-record instalado sale con
        # 1 también al recibir SIGTERM o SIGINT (medido), y cada toma parada por
        # nosotros acababa en «terminó inesperadamente (código 1)».
        try:
            proceso.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proceso.kill()
            proceso.wait()
        if self._lector is not None:
            self._lector.join(timeout=2)
            if self._lector.is_alive():
                raise ErrorTranscripcion("No se pudo cerrar la lectura del micrófono.")

    def detener(self) -> Path:
        if self.proceso is None:
            raise ErrorTranscripcion("El micrófono no estaba grabando.")
        proceso = self.proceso
        self.proceso = None
        try:
            self._parar(proceso)
            if self._error_lectura is not None:
                raise ErrorTranscripcion(
                    f"No se pudo leer el audio: {self._error_lectura}"
                ) from self._error_lectura
            if len(self._pcm) < 3200:
                self._errores.seek(0)
                detalle = self._errores.read().decode(errors="replace").strip()
                raise ErrorTranscripcion(detalle or "No se ha recibido audio del micrófono.")
            with wave.open(str(self.destino), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(self._pcm)
        finally:
            self._errores.close()
        return self.destino

    def cancelar(self) -> None:
        self._cancelado.set()
        if self.continuo is not None:
            self.continuo.cancelar()
        if self.proceso is None:
            return
        proceso = self.proceso
        self.proceso = None

        def cerrar() -> None:
            try:
                self._parar(proceso)
            except ErrorTranscripcion as error:
                print(f"zenith: error al cancelar la captura: {error}", flush=True)
            finally:
                self._errores.close()
                self.limpiar()

        threading.Thread(target=cerrar, daemon=True, name="zenith-cierre-audio").start()

    def provisional(self) -> str | None:
        return self.continuo.provisional() if self.continuo is not None else None

    def reconocer(self, audio: Path) -> str:
        if self._cancelado.is_set():
            raise ErrorTranscripcion("Reconocimiento cancelado.")
        if self.continuo is not None:
            try:
                texto = self.continuo.finalizar()
            except ErrorContinuo as error:
                if self._cancelado.is_set():
                    raise ErrorTranscripcion("Reconocimiento cancelado.") from error
                print(f"zenith: {error}; se usa Whisper local de respaldo", flush=True)
            else:
                if texto:
                    return texto
                print("zenith: Nemotron no devolvió texto; se usa Whisper local de respaldo", flush=True)
        return transcribir(audio)


def microfono_silenciado() -> bool:
    try:
        estado = subprocess.run(
            ["wpctl", "get-volume", "@DEFAULT_AUDIO_SOURCE@"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "[MUTED]" in estado.stdout


def activar_microfono() -> None:
    try:
        subprocess.run(
            ["wpctl", "set-mute", "@DEFAULT_AUDIO_SOURCE@", "0"],
            check=True,
            capture_output=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ErrorTranscripcion(
            "No se pudo activar el micrófono predeterminado desde PipeWire."
        ) from error


def _por_comando(audio: Path, plantilla: str) -> str:
    orden = [parte.replace("{audio}", str(audio)) for parte in shlex.split(plantilla)]
    try:
        resultado = subprocess.run(
            orden,
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ErrorTranscripcion(f"Falló el reconocedor configurado: {error}") from error
    texto = resultado.stdout.strip()
    if not texto:
        raise ErrorTranscripcion("El reconocedor no devolvió texto.")
    return texto


def _cargar_modelo():
    from faster_whisper import WhisperModel

    modelo = os.environ.get("BOOKOS_WHISPER_MODEL", "small")
    global _whisper, _whisper_nombre
    if _whisper is None or _whisper_nombre != modelo:
        _whisper = WhisperModel(
            modelo, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True
        )
        _whisper_nombre = modelo
    return _whisper


def preparar_reconocimiento() -> None:
    if os.environ.get("BOOKOS_STT_COMMAND"):
        return
    inicio = time.monotonic()
    try:
        continuo = _usar_continuo()
        if continuo:
            try:
                preparar_continuo()
            except ErrorContinuo as error:
                print(f"zenith: {error}; se prepara Whisper de respaldo", flush=True)
        # En las frases sintéticas cortas Nemotron devolvió vacío también con
        # el ejecutable oficial. Precargar el respaldo evita sumar su carga al fallo.
        with _bloqueo_whisper:
            _cargar_modelo()
        crear_detector()
        _devolver_memoria()
    except Exception as error:
        raise ErrorTranscripcion(f"No se pudo precargar el modelo de voz local: {error}") from error
    print(f"zenith: modelo de voz preparado en {time.monotonic() - inicio:.3f} s", flush=True)


def transcribir(audio: Path, *, nombre_asistente: str | None = None) -> str:
    comando = os.environ.get("BOOKOS_STT_COMMAND")
    if comando:
        return _por_comando(audio, comando)
    try:
        import numpy as np
    except ImportError as error:
        raise ErrorTranscripcion(
            "Falta faster-whisper. Instálalo o define BOOKOS_STT_COMMAND con un "
            "comando que escriba la transcripción en stdout."
        ) from error

    inicio = time.monotonic()
    try:
        # Las muestras ya decodificadas, no la ruta: con una ruta faster-whisper
        # 1.2.1 abre el WAV con PyAV pasando `metadata_errors`, que PyAV 19 ya
        # no acepta. pw-record graba justo lo que Whisper quiere (s16, 16 kHz,
        # mono), así que basta escalar como hace su `decode_audio`.
        with wave.open(str(audio), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ErrorTranscripcion("El audio debe ser PCM mono de 16 bits a 16 kHz.")
            pcm = wav.readframes(wav.getnframes())
        muestras = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        with _bloqueo_whisper:
            modelo = _cargar_modelo()
            # Seis temperaturas tardaron 3,98 s frente a 1,05 s sin recuperar
            # la orden sintética; una salida dudosa debe pedir repetición.
            segmentos, _ = modelo.transcribe(
                muestras, language="es", beam_size=5, vad_filter=True,
                temperature=0.0, without_timestamps=True,
                # «BookOS» no es una palabra que Whisper conozca: sin pista salía «Wukos»,
                # «mucos»… y con ella 3 de 5 frases sintéticas quedaron como «BookOS».
                hotwords=" ".join(filter(None, (nombre_asistente, "BookOS"))),
            )
            segmentos = list(segmentos)
            _devolver_memoria()
        texto = " ".join(segmento.text.strip() for segmento in segmentos).strip()
    except Exception as error:
        raise ErrorTranscripcion(f"No se pudo transcribir el audio: {error}") from error
    if not texto:
        raise ErrorTranscripcion("No he oído ninguna frase.")
    peso = sum(max(1, len(segmento.tokens)) for segmento in segmentos)
    confianza = sum(
        segmento.avg_logprob * max(1, len(segmento.tokens)) for segmento in segmentos
    ) / peso
    print(
        f"zenith: transcripción={time.monotonic() - inicio:.3f} s; "
        f"audio={len(muestras) / 16000:.2f} s; confianza={confianza:.3f}",
        flush=True,
    )
    if confianza < -1.0:
        raise ErrorTranscripcion("No he entendido la orden con suficiente confianza. Repítela.")
    return texto
