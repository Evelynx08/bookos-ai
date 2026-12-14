"""Escucha local acotada: una llamada y una voz verificadas antes de actuar."""

from __future__ import annotations

import os
import queue
import threading
import time
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from .identidad import UMBRAL_ESCUCHA, ErrorIdentidad, Identidad, VerificadorVoz, extraer_orden
from .stt import ErrorTranscripcion, Grabador, microfono_silenciado, transcribir
from .voz import NivelAudio

# Solo se verifica el trozo de la llamada: el perfil se registró diciendo «Oye
# Zenith», y una petición son palabras distintas que puntúan mucho menos. 1,8 s
# cubre los 0,3 s de preámbulo y una llamada dicha sin prisa.
LLAMADA_BYTES = int(1.8 * 32000)


def sesion_bloqueada() -> bool:
    """Si la sesión BookOS tiene el candado puesto.

    bookos-comp deja «unlocked» en BOOKOS_SESSION_LOCK_FILE al desbloquear y lo
    borra al bloquear. Zenith no hereda esa variable, así que busca la carpeta de
    la sesión más reciente. Fuera de BookOS no hay carpeta y nunca se pausa.
    Bloqueada no hay nadie delante: la escucha solo gastaba CPU con la tele y
    otras voces (20 419 de 21 134 frases en 14 días eran de otra persona).
    """
    if fichero := os.environ.get("BOOKOS_SESSION_LOCK_FILE"):
        return not Path(fichero).is_file()
    sesiones = sorted(
        Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")).glob("bookos-session.*/"),
        key=lambda carpeta: carpeta.stat().st_mtime,
    )
    return bool(sesiones) and not (sesiones[-1] / "unlocked").is_file()


class Segmentador:
    def __init__(self) -> None:
        self.previo = bytearray()
        self.frase = bytearray()
        self.ultima_voz: float | None = None
        self.segundos_voz = 0.0
        self.descartando = False

    def recibir(self, pcm: bytes, nivel: NivelAudio) -> bytes | None:
        if self.ultima_voz is None and not nivel.voz:
            self.previo.extend(pcm)
            del self.previo[:-9600]
            return None
        if nivel.voz:
            if self.ultima_voz is None:
                self.frase.extend(self.previo)
                self.previo.clear()
            self.ultima_voz = nivel.instante
            self.segundos_voz += len(pcm) / 32000
        if not self.descartando:
            self.frase.extend(pcm)
            if len(self.frase) > 12 * 32000:
                # Una conversación larga no se corta en trozos que puedan
                # convertirse en órdenes por una llamada a mitad de frase.
                self.frase.clear()
                self.descartando = True
        if self.ultima_voz is not None and nivel.instante - self.ultima_voz >= 0.7:
            frase = bytes(self.frase) if self.segundos_voz >= 0.4 and not self.descartando else None
            self.__init__()
            return frase
        return None


def transcribir_pcm(pcm: bytes, *, nombre_asistente: str | None = None) -> str:
    with TemporaryDirectory(prefix="asistente-llamada-") as directorio:
        audio = Path(directorio) / "frase.wav"
        with wave.open(str(audio), "wb") as salida:
            salida.setnchannels(1)
            salida.setsampwidth(2)
            salida.setframerate(16000)
            salida.writeframes(pcm)
        return transcribir(audio, nombre_asistente=nombre_asistente)


class EscuchaActivacion:
    def __init__(self, identidad: Identidad, verificador: VerificadorVoz) -> None:
        self.identidad = identidad
        self.verificador = verificador
        self.resultados: queue.SimpleQueue[tuple[int, str, str]] = queue.SimpleQueue()
        self.fragmentos: queue.Queue[tuple[int, bytes]] = queue.Queue(maxsize=1)
        self.habilitada = threading.Event()
        self.fin = threading.Event()
        self.generacion = 0
        self.hilo = threading.Thread(target=self._escuchar, daemon=True, name="asistente-activacion")
        self.hilo.start()

    def pausar(self) -> None:
        self.habilitada.clear()
        self.generacion += 1

    def reanudar(self) -> None:
        if not self.habilitada.is_set() and not self.fin.is_set():
            self.generacion += 1
            self.habilitada.set()

    def detener(self) -> None:
        self.pausar()
        self.fin.set()

    def pendientes(self) -> list[tuple[str, str]]:
        resultados = []
        while not self.resultados.empty():
            generacion, tipo, texto = self.resultados.get_nowait()
            if generacion == self.generacion and self.habilitada.is_set():
                resultados.append((tipo, texto))
        return resultados

    def _escuchar(self) -> None:
        grabador = None
        generacion = -1
        espera_hasta = 0.0
        proxima_comprobacion = 0.0
        silenciado = True
        orden_pendiente = False
        try:
            while not self.fin.wait(0.05):
                ahora = time.monotonic()
                if ahora >= proxima_comprobacion:
                    silenciado = microfono_silenciado() or sesion_bloqueada()
                    proxima_comprobacion = ahora + 1.0
                if not self.habilitada.is_set() or silenciado or generacion != self.generacion:
                    if grabador is not None:
                        grabador.cancelar()
                        grabador = None
                    if espera_hasta and silenciado:
                        self.resultados.put((generacion, "expirada", ""))
                    espera_hasta = 0.0
                    orden_pendiente = False
                    generacion = self.generacion
                    while not self.fragmentos.empty():
                        self.fragmentos.get_nowait()
                    if not self.habilitada.is_set() or silenciado:
                        continue
                if orden_pendiente:
                    continue
                if grabador is None:
                    segmentador = Segmentador()
                    turno = generacion

                    def recibir(pcm, nivel, segmento=segmentador, version=turno):
                        if not self.habilitada.is_set() or version != self.generacion:
                            return
                        frase = segmento.recibir(pcm, nivel)
                        if frase is not None:
                            try:
                                self.fragmentos.put_nowait((version, frase))
                            except queue.Full:
                                # Si la inferencia va por detrás, se descarta
                                # audio: una orden antigua nunca debe esperar cola.
                                pass

                    grabador = Grabador(al_bloque=recibir)
                    grabador.iniciar()
                grabador.niveles()
                if espera_hasta and segmentador.ultima_voz is not None and not segmentador.descartando:
                    # Los seis segundos son para empezar a hablar. Una petición
                    # iniciada a tiempo puede durar más que esa espera inicial.
                    espera_hasta = max(espera_hasta, segmentador.ultima_voz + 1.0)
                if espera_hasta and ahora > espera_hasta:
                    self.resultados.put((generacion, "expirada", ""))
                    espera_hasta = 0.0
                try:
                    version, pcm = self.fragmentos.get_nowait()
                except queue.Empty:
                    continue
                if version != generacion:
                    continue
                # Una línea por frase, sin audio ni palabras: sin ella no había
                # forma de saber en qué paso se perdía una petición.
                duracion = f"{len(pcm) / 32000:.1f} s"
                try:
                    if espera_hasta:
                        # Tras una llamada verificada la petición no se vuelve a
                        # verificar, como Siri y Voice Match: la llamada ya dijo
                        # quién habla.
                        duracion += ", tras la llamada"
                    else:
                        # La similitud es un número, no audio: hace falta para
                        # calibrar el umbral con la voz y el micrófono reales.
                        similitud = self.verificador.similitud(pcm[:LLAMADA_BYTES])
                        duracion += f", similitud {similitud:.2f}"
                        if similitud < UMBRAL_ESCUCHA:
                            print(f"zenith: escucha: frase de {duracion}: otra voz", flush=True)
                            continue
                    texto = transcribir_pcm(pcm, nombre_asistente=self.identidad.nombre)
                except (ErrorIdentidad, ErrorTranscripcion) as error:
                    # Habla ajena, ruido o texto dudoso son entradas esperadas
                    # durante la espera; no se ejecutan ni se muestran como órdenes.
                    print(f"zenith: escucha: frase de {duracion}: descartada ({type(error).__name__})", flush=True)
                    continue
                orden = extraer_orden(texto, self.identidad.nombre)
                if orden is None and not espera_hasta:
                    print(f"zenith: escucha: frase de {duracion}: sin llamada", flush=True)
                    continue
                if orden is None:
                    orden = texto
                if version != self.generacion or not self.habilitada.is_set() or microfono_silenciado():
                    print(f"zenith: escucha: frase de {duracion}: llegó con la escucha pausada", flush=True)
                    continue
                tipo = "petición" if orden else "llamada"
                print(f"zenith: escucha: frase de {duracion}: {tipo}", flush=True)
                if orden:
                    self.resultados.put((version, "orden", orden))
                    # El hilo de Qt pausa al recibirla. No se aceptan otras
                    # frases mientras esa entrega todavía está encolada.
                    orden_pendiente = True
                    espera_hasta = 0.0
                else:
                    espera_hasta = time.monotonic() + 6.0
                    self.resultados.put((version, "llamada", ""))
        except Exception as error:
            self.resultados.put((self.generacion, "error", f"Se ha detenido la activación por voz: {error}"))
        finally:
            if grabador is not None:
                grabador.cancelar()
