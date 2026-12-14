"""Nombre, registro de voz y escucha, publicados en D-Bus para la página de Ajustes.

El asistente es el dueño del perfil y de la máquina de estados: Ajustes solo
pinta el JSON que recibe y pide transiciones. Así el micrófono, el modelo de voz
y Whisper siguen en este proceso, sin cargarlos otra vez en la interfaz.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import wave
from dataclasses import dataclass, field
from functools import wraps

from PySide6.QtCore import ClassInfo, QObject, QThreadPool, QTimer, Signal, Slot
from PySide6.QtDBus import QDBusConnection, QDBusServiceWatcher

from .identidad import (
    ErrorIdentidad, Identidad, VerificadorVoz, extraer_orden, identidad_preparada, preparar_identidad,
    validar_nombre,
)
from .isla import RUIDO, VOZ_LLENA, _Trabajo
from .stt import ErrorTranscripcion, Grabador, activar_microfono, microfono_silenciado, transcribir

SERVICIO = "org.bookos.Assistant"
RUTA = "/org/bookos/Assistant"

TOMAS = 3
# «Oye Zenith» dura algo menos de un segundo: con menos voz, era un golpe o un
# ruido y no la llamada.
VOZ_MINIMA = 0.5
SIN_VOZ_MAX = 6.0
SILENCIO_FIN = 0.9
TOMA_MAX = 8.0


def frases(nombre: str) -> list[str]:
    # La propia llamada y no frases largas: el perfil compara las mismas
    # palabras que oirá al escuchar (verificación dependiente del texto).
    return [f"Oye {nombre}", f"Okey {nombre}", f"Oye {nombre}"]


@dataclass
class Registro:
    nombre: str
    # preparar → preparando → lista ⇄ grabando → comprobando → lista … → revision
    fase: str
    tomas: list[list[float] | None] = field(default_factory=lambda: [None] * TOMAS)
    toma: int = 0
    nivel: float = 0.0
    error: str = ""
    # Lo que entendió el reconocedor cuando no oyó el nombre: es la pista para
    # saber si hay que hablar más claro o elegir otra escritura.
    oido: str = ""


def _respuesta(metodo):
    """Cada método devuelve el estado nuevo, o el motivo si no se pudo hacer."""
    @wraps(metodo)
    def envoltura(self, *argumentos):
        try:
            metodo(self, *argumentos)
        except (ErrorIdentidad, ErrorTranscripcion, OSError, ValueError) as error:
            return json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False)
        return self.estado_json()
    return envoltura


@ClassInfo({"D-Bus Interface": SERVICIO})
class Configuracion(QObject):
    StateChanged = Signal(str)

    def __init__(self, zenith) -> None:
        super().__init__()
        self.zenith = zenith
        self.registro: Registro | None = None
        self.verificador: VerificadorVoz | None = None
        self.grabador: Grabador | None = None
        self.bus: QDBusConnection | None = None
        self.vigilante: QDBusServiceWatcher | None = None
        self.pendientes = set()
        # Cancelar invalida lo que aún esté comprobándose o descargándose.
        self.generacion = 0
        self.silenciado = False
        self.inicio = 0.0
        self.ultimo_bloque: float | None = None
        self.ultima_voz: float | None = None
        self.segundos_voz = 0.0
        self.reloj = QTimer(self, interval=100)
        self.reloj.timeout.connect(self._vigilar_grabacion)
        # Una vez por segundo: lanza `wpctl` (9 ms medidos) y solo mientras dure
        # el registro; con la página en reposo manda el sondeo de GetState.
        self.reloj_microfono = QTimer(self, interval=1000)
        self.reloj_microfono.timeout.connect(self._vigilar_microfono)

    def publicar(self, bus: QDBusConnection) -> bool:
        self.bus = bus
        # El objeto antes que el nombre: una activación por D-Bus entrega la
        # llamada en cuanto el nombre existe.
        opciones = QDBusConnection.RegisterOption.ExportAllSlots | QDBusConnection.RegisterOption.ExportAllSignals
        return bus.registerObject(RUTA, SERVICIO, self, opciones) and bus.registerService(SERVICIO)

    # ── Estado ────────────────────────────────────────────────────────────

    def _escucha(self) -> str:
        z = self.zenith
        if not z.identidad.activacion:
            return "apagada"
        if z.error_escucha:
            return "error"
        if self.registro is not None:
            return "pausada"
        if z.activacion is None:
            return "preparando"
        if self.silenciado:
            return "silenciada"
        return "activa" if z.activacion.habilitada.is_set() else "pausada"

    def estado(self) -> dict:
        z = self.zenith
        r = self.registro
        return {
            "ok": True,
            "nombre": z.identidad.nombre,
            "primera_vez": z.primera_vez,
            "perfil": len(z.identidad.muestras) == TOMAS,
            "activacion": z.identidad.activacion,
            "escucha": self._escucha(),
            "error_perfil": z.error_identidad,
            "error_escucha": z.error_escucha,
            "microfono_silenciado": self.silenciado,
            "registro": None if r is None else {
                "fase": r.fase,
                "nombre": r.nombre,
                "frases": frases(r.nombre),
                "toma": r.toma,
                "tomas": [t is not None for t in r.tomas],
                "nivel": r.nivel,
                "error": r.error,
                "oido": r.oido,
            },
        }

    def estado_json(self) -> str:
        return json.dumps(self.estado(), ensure_ascii=False)

    def notificar(self) -> None:
        self.StateChanged.emit(self.estado_json())

    def _exigir_registro(self, *fases: str) -> Registro:
        if self.registro is None or self.registro.fase not in fases:
            raise ErrorIdentidad("Esa acción no está disponible en este paso del registro.")
        return self.registro

    # ── Métodos de D-Bus ──────────────────────────────────────────────────

    @Slot(result=str)
    def GetState(self) -> str:
        self.silenciado = microfono_silenciado()
        return self.estado_json()

    @Slot(str, result=str)
    @_respuesta
    def SetName(self, nombre: str) -> None:
        if self.registro is not None:
            raise ErrorIdentidad("Termina o cancela el registro antes de cambiar el nombre.")
        self._guardar_nombre(validar_nombre(nombre))

    @Slot(bool, result=str)
    @_respuesta
    def SetListening(self, activar: bool) -> None:
        z = self.zenith
        if self.registro is not None:
            raise ErrorIdentidad("Termina o cancela el registro antes de cambiar la escucha.")
        if activar and z.error_identidad:
            raise ErrorIdentidad("Vuelve a registrar tu voz antes de activar la escucha.")
        identidad = Identidad(z.identidad.nombre, activar, z.identidad.muestras)
        identidad.guardar()
        z._aplicar_identidad(identidad)
        self.silenciado = microfono_silenciado()

    @Slot(str, str, result=str)
    @_respuesta
    def StartEnrollment(self, nombre: str, cliente: str) -> None:
        # Si ya hay uno en curso, la página que vuelve lo retoma donde estaba.
        if self.registro is not None:
            return
        nombre = validar_nombre(nombre)
        self.registro = Registro(nombre, "preparar")
        try:
            # La llamada en la isla y la escucha no pueden coger la frase que se
            # está leyendo: dicha en voz alta, la ejecutarían como una orden.
            self.zenith.cerrar()
            self._guardar_nombre(nombre)
        except (ErrorIdentidad, OSError, ValueError):
            self.registro = None
            self.zenith._reanudar_activacion()
            raise
        self.silenciado = microfono_silenciado()
        self.reloj_microfono.start()
        if self.bus is not None and cliente:
            # Si Ajustes se cierra o se cae, el micrófono no se queda abierto
            # ni la escucha en pausa para siempre.
            self.vigilante = QDBusServiceWatcher(
                cliente, self.bus, QDBusServiceWatcher.WatchModeFlag.WatchForUnregistration, self,
            )
            self.vigilante.serviceUnregistered.connect(lambda _: self._cancelar())
        if identidad_preparada():
            self._cargar_verificador(descargar=False)

    @Slot(result=str)
    @_respuesta
    def PrepareModel(self) -> None:
        self._exigir_registro("preparar")
        self._cargar_verificador(descargar=True)

    @Slot(result=str)
    @_respuesta
    def RecordTake(self) -> None:
        r = self._exigir_registro("lista")
        self.silenciado = microfono_silenciado()
        if self.silenciado:
            raise ErrorIdentidad("El micrófono está silenciado. Actívalo para registrar tu voz.")
        grabador = Grabador(reconocimiento=False)
        try:
            grabador.iniciar()
        except ErrorTranscripcion:
            grabador.limpiar()
            raise
        self.grabador = grabador
        self.inicio = time.monotonic()
        self.ultimo_bloque = self.ultima_voz = None
        self.segundos_voz = 0.0
        r.fase, r.error, r.oido, r.nivel = "grabando", "", "", 0.0
        self.reloj.start()

    @Slot(result=str)
    @_respuesta
    def FinishTake(self) -> None:
        self._exigir_registro("grabando")
        self._terminar_grabacion()

    @Slot(result=str)
    @_respuesta
    def CancelTake(self) -> None:
        r = self._exigir_registro("grabando", "comprobando")
        self.generacion += 1
        self._soltar_grabador()
        r.fase, r.error, r.oido, r.nivel = "lista", "", "", 0.0

    @Slot(int, result=str)
    @_respuesta
    def RepeatTake(self, toma: int) -> None:
        r = self._exigir_registro("lista", "revision")
        if not 0 <= toma < TOMAS:
            raise ValueError("Esa toma no existe.")
        r.tomas[toma] = None
        r.toma = toma
        r.fase, r.error, r.oido = "lista", "", ""

    @Slot(result=str)
    @_respuesta
    def SaveEnrollment(self) -> None:
        r = self._exigir_registro("revision")
        # Volver a registrar no apaga una escucha que ya estaba encendida. La
        # primera vez sale apagada: solo el interruptor la enciende.
        identidad = Identidad(r.nombre, self.zenith.identidad.activacion, list(r.tomas))
        identidad.guardar()
        self._terminar_sesion()
        self.zenith._aplicar_identidad(identidad)

    @Slot(result=str)
    def CancelEnrollment(self) -> str:
        self._cancelar()
        return self.estado_json()

    @Slot(result=str)
    @_respuesta
    def UnmuteMicrophone(self) -> None:
        activar_microfono()
        self.silenciado = microfono_silenciado()
        if self.registro is not None:
            self.registro.error = ""

    # ── Registro ──────────────────────────────────────────────────────────

    def _guardar_nombre(self, nombre: str) -> None:
        z = self.zenith
        if nombre == z.identidad.nombre and not z.primera_vez:
            return
        identidad = Identidad(nombre, z.identidad.activacion, z.identidad.muestras)
        identidad.guardar()
        z._aplicar_identidad(identidad)

    def _cargar_verificador(self, *, descargar: bool) -> None:
        self.registro.fase, self.registro.error = "preparando", ""

        def cargar() -> VerificadorVoz:
            if descargar:
                try:
                    preparar_identidad()
                except (OSError, subprocess.SubprocessError) as error:
                    # El detalle técnico, al journal; a la página, qué hacer.
                    print(f"zenith: no se pudo preparar el modelo de voz: {error}", flush=True)
                    raise ErrorIdentidad(
                        "No se pudo descargar el modelo. Comprueba la conexión a Internet y vuelve a intentarlo."
                    ) from error
            return VerificadorVoz([])

        def preparado(verificador: VerificadorVoz) -> None:
            self.verificador = verificador
            self.registro.fase = "lista"

        def fallo(mensaje: str) -> None:
            self.registro.fase, self.registro.error = "preparar", mensaje

        self._trabajar(cargar, preparado, fallo)

    def _vigilar_grabacion(self) -> None:
        r = self.registro
        try:
            niveles = self.grabador.niveles()
        except ErrorTranscripcion as error:
            self._toma_fallida(str(error))
            return
        for nivel in niveles:
            # El tiempo real entre bloques y no el tamaño pedido: `read(3200)`
            # sobre la tubería devuelve también trozos de 896 bytes. Contar 0,1 s
            # por bloque daba 2,9 s por cada 1,9 s reales.
            if nivel.voz:
                if self.ultimo_bloque is not None:
                    self.segundos_voz += nivel.instante - self.ultimo_bloque
                self.ultima_voz = nivel.instante
            self.ultimo_bloque = nivel.instante
        ahora = time.monotonic()
        if self.ultima_voz is None and ahora - self.inicio > SIN_VOZ_MAX:
            self._toma_fallida("No te he oído. Comprueba el micrófono en Sonido y vuelve a probar.")
            return
        # El silencio solo cierra la toma después de la voz mínima: un ruido al
        # pulsar «Grabar» la cortaba antes de empezar a hablar.
        if ahora - self.inicio >= TOMA_MAX or (
            self.segundos_voz >= VOZ_MINIMA and ahora - self.ultima_voz >= SILENCIO_FIN
        ):
            self._terminar_grabacion()
            self.notificar()
            return
        if niveles:
            # La misma curva que la onda de la isla.
            nivel = min(1.0, max(0.0, (niveles[-1].rms - RUIDO) / VOZ_LLENA)) ** 0.5
            nivel = max(nivel, r.nivel * 0.6)
            if abs(nivel - r.nivel) >= 0.03:
                r.nivel = nivel
                self.notificar()

    def _vigilar_microfono(self) -> None:
        silenciado = microfono_silenciado()
        if silenciado == self.silenciado:
            return
        self.silenciado = silenciado
        if silenciado and self.registro is not None and self.registro.fase == "grabando":
            # Seguir grabando silencio acabaría en un «no te he oído» engañoso.
            self._soltar_grabador()
            self.registro.fase, self.registro.nivel = "lista", 0.0
        self.notificar()

    def _toma_fallida(self, mensaje: str) -> None:
        self._soltar_grabador()
        r = self.registro
        r.fase, r.error, r.oido, r.nivel = "lista", mensaje, "", 0.0
        self.notificar()

    def _terminar_grabacion(self) -> None:
        r = self.registro
        self.reloj.stop()
        grabador, self.grabador = self.grabador, None
        r.fase, r.nivel = "comprobando", 0.0
        segundos_voz = self.segundos_voz
        # Sin audio ni texto: solo lo necesario para ajustar los plazos.
        print(f"zenith: toma {r.toma + 1}: {time.monotonic() - self.inicio:.1f} s, voz {segundos_voz:.1f} s", flush=True)
        previas = [t for t in r.tomas if t is not None]
        nombre = r.nombre
        verificador = self.verificador

        def comprobar() -> tuple[list[float], str | None]:
            try:
                audio = grabador.detener()
                if segundos_voz < VOZ_MINIMA:
                    raise ErrorIdentidad("La grabación es demasiado corta. Di la llamada completa.")
                with wave.open(str(audio), "rb") as entrada:
                    pcm = entrada.readframes(entrada.getnframes())
                vector = verificador.extraer(pcm)
                VerificadorVoz.comprobar_registro([*previas, vector])
                reconocido = transcribir(audio, nombre_asistente=nombre)
                return vector, None if extraer_orden(reconocido, nombre) is not None else reconocido
            finally:
                grabador.limpiar()

        def comprobada(resultado: tuple[list[float], str | None]) -> None:
            vector, no_entendido = resultado
            if no_entendido is not None:
                self._rechazar(
                    "No he oído mi nombre al principio de la frase. Repítela despacio. "
                    "Si sigue sin entenderlo, prueba otra escritura del nombre.",
                    no_entendido,
                )
                return
            r.tomas[r.toma] = vector
            r.error, r.oido = "", ""
            libre = next((i for i, t in enumerate(r.tomas) if t is None), None)
            if libre is None:
                r.fase = "revision"
            else:
                r.fase, r.toma = "lista", libre

        self._trabajar(comprobar, comprobada, self._rechazar)

    def _rechazar(self, mensaje: str, oido: str = "") -> None:
        r = self.registro
        r.fase, r.error, r.oido = "lista", mensaje, oido

    def _soltar_grabador(self) -> None:
        self.reloj.stop()
        if self.grabador is not None:
            self.grabador.cancelar()
            self.grabador = None

    def _terminar_sesion(self) -> None:
        self.generacion += 1
        self._soltar_grabador()
        self.reloj_microfono.stop()
        self.registro = None
        self.verificador = None
        if self.vigilante is not None:
            self.vigilante.deleteLater()
            self.vigilante = None

    def _cancelar(self) -> None:
        if self.registro is None:
            return
        self._terminar_sesion()
        self.zenith._reanudar_activacion()
        self.notificar()

    def detener(self) -> None:
        if self.registro is not None:
            self._terminar_sesion()

    def _trabajar(self, funcion, recibir, fallar) -> None:
        generacion = self.generacion
        trabajo = _Trabajo(funcion)
        # Retenidas hasta entregarse: ver `Zenith._en_segundo_plano`.
        senales = trabajo.senales
        self.pendientes.add(senales)

        def entregar(al_llegar, valor) -> None:
            self.pendientes.discard(senales)
            if generacion == self.generacion:
                al_llegar(valor)
                self.notificar()

        senales.terminado.connect(lambda resultado: entregar(recibir, resultado))
        senales.fallo.connect(lambda mensaje: entregar(fallar, mensaje))
        QThreadPool.globalInstance().start(trabajo)
