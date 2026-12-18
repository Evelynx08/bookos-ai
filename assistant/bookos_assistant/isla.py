"""Zenith sin ventana: publica su estado en la isla del escritorio.

El escritorio dibuja la píldora, la tarjeta de respuesta, la burbuja
minimizada y el brillo de borde (bookos-desktop, `Clase::Asistente`). Aquí solo
se decide en qué fase está y qué texto lleva, y se atienden los botones de la
isla, que vuelven por la señal `ActivityAction`.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time

from PySide6.QtCore import QObject, QProcess, QRunnable, QSettings, QThreadPool, QTimer, Signal, Slot
from PySide6.QtDBus import QDBusConnection, QDBusInterface, QDBusPendingCallWatcher

from . import piloto
from .actions import Resultado, ejecutar
from .activacion import EscuchaActivacion
from .identidad import ErrorIdentidad, Identidad, VerificadorVoz, extraer_orden, ruta_configuracion
from .stt import (
    ErrorTranscripcion,
    Grabador,
    activar_microfono,
    microfono_silenciado,
    preparar_reconocimiento,
)

APP_ID = "com.bookos.assistant"
SERVICIO = "org.bookos.Desktop"
RUTA = "/org/bookos/Desktop"

# Silero distingue voz del ruido; solo los bloques recién capturados renuevan
# el plazo. Los 700 ms permiten pausas cortas; falta validarlos con voz natural.
SILENCIO_FIN = 0.7
SIN_VOZ_MAX = 6.0
FRASE_MAX = 20.0
# Estos umbrales solo animan la onda: Silero decide si hay voz. Son valores
# visuales por defecto, no una calibración del micrófono de esta máquina.
RUIDO = 500
VOZ_LLENA = 4000
# Lo que se queda «hecho» a la vista antes de irse.
HECHO_VISIBLE_MS = 2500
# Si el agente tarda más que esto, se aparta a la burbuja para no tapar la
# barra mientras encadena varios pasos.
MINIMIZAR_TRAS_MS = 4000


class _Senales(QObject):
    terminado = Signal(object)
    fallo = Signal(str)


class _Trabajo(QRunnable):
    def __init__(self, funcion) -> None:
        super().__init__()
        self.funcion = funcion
        self.senales = _Senales()

    @Slot()
    def run(self) -> None:
        try:
            self.senales.terminado.emit(self.funcion())
        except Exception as error:
            self.senales.fallo.emit(str(error))


class Zenith(QObject):
    identidad: Identidad | None = None
    verificador: VerificadorVoz | None = None
    activacion: EscuchaActivacion | None = None
    configuracion = None
    error_escucha = ""

    def __init__(self) -> None:
        super().__init__()
        # El nombre antiguo de la organización: cambiarlo perdería la elección
        # guardada entre respuesta por texto o por voz.
        self.salida_voz = QSettings("BookOS", "Asistente").value("salida", "texto") == "voz"
        self.bus = QDBusConnection.sessionBus()
        self.escritorio = QDBusInterface(SERVICIO, RUTA, SERVICIO, self.bus)
        # El «1» es el prefijo que pone la macro SLOT() de C++; PySide no lo
        # añade. Sin él `connect` devuelve False y ningún botón de la isla
        # llegaba: la ✕ no cancelaba. Sin remitente, porque al arrancar con la
        # sesión el escritorio aún puede no tener su nombre en el bus.
        if not self.bus.connect(
            "", RUTA, SERVICIO, "ActivityAction", self, "1_accion(QString,QString,QString)"
        ):
            print("zenith: no se pudo escuchar los botones de la isla", flush=True)
        self.grabador: Grabador | None = None
        self.reconociendo: Grabador | None = None
        self.fase: str | None = None
        # Lo último publicado: el nivel de voz se reenvía con el mismo texto.
        self.estado: dict = {}
        self.nivel = 0.0
        # Cada escucha o cancelación abre un turno nuevo. Lo que vuelve del hilo
        # de un turno viejo se tira: sin esto, cancelar mientras pensaba no
        # servía y la respuesta volvía a abrir la isla segundos después.
        self.turno = 0
        self.pendientes: set[_Senales] = set()
        # A qué fase vuelve la burbuja al abrirla.
        self.fase_anterior = "pensando"
        self.oido = ""
        # Pulsar para hablar: con la tecla abajo no se corta en los silencios;
        # la frase acaba al soltarla.
        self.manos = False
        self.inicio = 0.0
        self.ultima_voz: float | None = None
        self.fin_voz = 0.0
        self.inicio_accion = 0.0
        self.vad = QTimer(self, interval=100)
        self.vad.timeout.connect(self._escuchar)
        self.cierre = QTimer(self, singleShot=True)
        self.cierre.timeout.connect(self.cerrar)
        self.apartar = QTimer(self, singleShot=True, interval=MINIMIZAR_TRAS_MS)
        self.apartar.timeout.connect(self.minimizar)
        from .configuracion import Configuracion

        self.configuracion = Configuracion(self)
        self.hablando: subprocess.Popen | None = None
        self.apagando = False
        self.esperando_orden = False
        self.primera_vez = not ruta_configuracion().exists()
        self.error_identidad = ""
        try:
            self.identidad = Identidad.cargar()
        except ErrorIdentidad as error:
            self.identidad = Identidad()
            self.error_identidad = str(error)
        self.vigilar_activacion = QTimer(self, interval=100)
        self.vigilar_activacion.timeout.connect(self._recibir_activacion)
        self.vigilar_activacion.start()
        error_identidad = self.error_identidad
        self._aplicar_identidad(self.identidad)
        self.error_identidad = error_identidad
        def precargar() -> None:
            try:
                preparar_reconocimiento()
            except ErrorTranscripcion as error:
                print(f"zenith: {error}", flush=True)
        threading.Thread(target=precargar, daemon=True, name="zenith-precarga-voz").start()

    def configurar(self) -> None:
        """El registro vive en Ajustes; el atajo y --configurar solo llevan allí."""
        self.cerrar()
        if not QProcess.startDetached("bookos-settings", ["--page", "asistente"]):
            self._error("No se pudo abrir Ajustes", "Abre Ajustes → Asistente de voz para configurarme.")

    def _notificar_configuracion(self) -> None:
        if self.configuracion is not None:
            self.configuracion.notificar()

    def _aplicar_identidad(self, identidad: Identidad) -> None:
        if self.activacion is not None:
            self.activacion.detener()
            self.activacion = None
        self.identidad = identidad
        self.verificador = None
        self.primera_vez = False if ruta_configuracion().exists() else self.primera_vez
        self.error_identidad = ""
        self.error_escucha = ""
        if identidad.muestras:
            # Cargar e inferir también se hace fuera del hilo de interfaz. La
            # escucha no se habilita hasta que el perfil esté preparado.
            def preparado(verificador):
                if identidad is self.identidad:
                    self._perfil_preparado(verificador)

            def fallido(mensaje):
                if identidad is not self.identidad:
                    return
                if identidad.activacion:
                    self._escucha_fallida(mensaje)
                else:
                    print(f"zenith: no se pudo cargar el perfil de voz: {mensaje}", flush=True)

            self._en_segundo_plano(lambda: VerificadorVoz(identidad.muestras), preparado, por_turno=False, al_fallar=fallido)
        self._notificar_configuracion()

    def _perfil_preparado(self, verificador: VerificadorVoz) -> None:
        if self.apagando:
            return
        self.verificador = verificador
        if self.identidad.activacion:
            self.activacion = EscuchaActivacion(self.identidad, verificador)
            self._reanudar_activacion()
        self._notificar_configuracion()

    def _escucha_fallida(self, mensaje: str) -> None:
        # Se guarda además de mostrarla en la isla: la isla se cierra sola y el
        # interruptor de Ajustes seguiría diciendo que está escuchando.
        self.error_escucha = mensaje
        self._error("Activación por voz detenida", mensaje)
        self._notificar_configuracion()

    def _pausar_activacion(self) -> None:
        if self.activacion is not None:
            self.activacion.pausar()
        self.esperando_orden = False

    def _reanudar_activacion(self) -> None:
        if (self.activacion is not None and not self.apagando and self.grabador is None
                and self.reconociendo is None and self.hablando is None
                and self.fase not in ("pensando", "minimizado")
                and (self.configuracion is None or self.configuracion.registro is None)):
            self.activacion.reanudar()

    def _recibir_activacion(self) -> None:
        if self.hablando is not None and self.hablando.poll() is not None:
            self.hablando = None
            self._reanudar_activacion()
        if self.activacion is None:
            return
        for tipo, texto in self.activacion.pendientes():
            if tipo == "orden":
                if microfono_silenciado():
                    self.cerrar()
                    break
                self._pausar_activacion()
                self.turno += 1
                self.cierre.stop()
                self.fin_voz = time.monotonic()
                self._transcrito(texto)
                break
            if tipo == "llamada":
                self.turno += 1
                self.cierre.stop()
                self.esperando_orden = True
                self._publicar("escuchando", "Te escucho", "Dime qué necesitas")
            elif tipo == "expirada" and self.esperando_orden:
                print("zenith: escucha: pasaron 6 s sin petición tras la llamada", flush=True)
                self.cerrar()
            elif tipo == "error":
                self.activacion.detener()
                self.activacion = None
                self._escucha_fallida(texto)

    # ── Isla ──────────────────────────────────────────────────────────────

    def _publicar(self, fase: str, titulo: str = "", subtitulo: str = "") -> None:
        self.fase = fase
        self.estado = {
            "activo": True,
            "fase": fase,
            "titulo": titulo,
            "subtitulo": subtitulo,
            "nivel": self.nivel,
        }
        self._enviar()

    def _enviar(self) -> None:
        self._llamar_escritorio("PublishActivity", [APP_ID, "asistente", json.dumps(self.estado)])

    def _llamar_escritorio(self, metodo: str, argumentos: list) -> None:
        pendiente = self.escritorio.asyncCallWithArgumentList(metodo, argumentos)
        vigilancia = QDBusPendingCallWatcher(pendiente, self)
        def terminar() -> None:
            if vigilancia.isError():
                print(f"zenith: el escritorio no aceptó {metodo}: {vigilancia.error().message()}", flush=True)
            vigilancia.deleteLater()
        vigilancia.finished.connect(terminar)
        if vigilancia.isFinished():
            terminar()

    def cerrar(self) -> None:
        self._pausar_activacion()
        self.turno += 1
        self.nivel = 0.0
        self.manos = False
        self.vad.stop()
        self.cierre.stop()
        self.apartar.stop()
        if self.grabador is not None:
            self.grabador.cancelar()
            self.grabador = None
        if self.reconociendo is not None:
            self.reconociendo.cancelar()
            self.reconociendo = None
        self.fase = None
        self._llamar_escritorio("CloseActivity", [APP_ID])
        self._reanudar_activacion()

    def detener(self) -> None:
        self.apagando = True
        self.vigilar_activacion.stop()
        self.cerrar()
        if self.activacion is not None:
            self.activacion.detener()
        if self.configuracion is not None:
            self.configuracion.detener()
        if self.hablando is not None:
            self.hablando.terminate()

    def minimizar(self) -> None:
        if self.fase in ("escuchando", "pensando"):
            self.fase_anterior = self.fase
            self._publicar("minimizado", self.oido)

    @Slot(str, str, str)
    def _accion(self, app_id: str, accion: str, _valor: str) -> None:
        if app_id != APP_ID:
            return
        print(f"zenith: la isla pidió «{accion}»", flush=True)
        if accion in ("cancel", "dismiss"):
            self.cerrar()
        elif accion == "retry":
            self.escuchar()
        elif accion == "expand":
            self.apartar.stop()
            self._publicar(self.fase_anterior, self.oido)
        elif accion == "finish":
            self._terminar_frase()
        elif accion == "minimize":
            self.apartar.stop()
            self.minimizar()

    # ── Voz ───────────────────────────────────────────────────────────────

    def alternar(self) -> None:
        """Meta+Alt+A: empieza a escuchar o, si ya escucha, corta y entiende."""
        # Durante un registro tampoco: la frase leída se ejecutaría como orden.
        if self.primera_vez or self.error_identidad or (
            self.configuracion is not None and self.configuracion.registro is not None
        ):
            self.configurar()
        elif self.grabador is not None:
            self._terminar_frase()
        elif self.fase == "pensando":
            self.minimizar()
        elif self.fase == "minimizado":
            self._accion(APP_ID, "expand", "")
        else:
            self.escuchar()

    def escuchar(self) -> None:
        self._pausar_activacion()
        self.cierre.stop()
        self.turno += 1
        if self.grabador is not None:
            self.grabador.cancelar()
        if self.reconociendo is not None:
            self.reconociendo.cancelar()
            self.reconociendo = None
        if microfono_silenciado():
            try:
                activar_microfono()
            except ErrorTranscripcion as error:
                self._error("El micrófono está silenciado", str(error))
                return
        self.oido = ""
        self.nivel = 0.0
        self.manos = False
        self.grabador = Grabador()
        try:
            self.grabador.iniciar()
        except ErrorTranscripcion as error:
            self.grabador.limpiar()
            self.grabador = None
            self._error("No puedo usar el micrófono", str(error))
            return
        self.inicio = time.monotonic()
        self.ultima_voz = None
        self._publicar("escuchando")
        self.vad.start()
        if piloto.modo() != "solo-texto":
            from .agente import preparar
            threading.Thread(target=preparar, daemon=True, name="zenith-precarga-agente").start()

    def mantener(self) -> None:
        """La tecla del asistente sigue abajo: escuchar hasta que se suelte."""
        if self.grabador is None:
            return
        self.manos = True
        if self.fase == "escuchando":
            self._publicar("escuchando", self.estado.get("titulo", ""), "Suelta para enviar")

    def soltar(self) -> None:
        if self.manos:
            self._terminar_frase()

    def _escuchar(self) -> None:
        ahora = time.monotonic()
        if self.grabador is None:
            return
        try:
            niveles = self.grabador.niveles()
        except ErrorTranscripcion as error:
            self.vad.stop()
            self.grabador.cancelar()
            self.grabador = None
            self._error("No puedo leer el micrófono", str(error))
            return
        for nivel in niveles:
            if nivel.voz:
                self.ultima_voz = nivel.instante
        provisional = self.grabador.provisional()
        if provisional is not None:
            self.oido = provisional
            self.estado["titulo"] = provisional
            self._enviar()
        if self.manos:
            # Solo el tope duro, por si se queda una tecla trabada: un minuto
            # es más de lo que dura cualquier petición dicha de un tirón.
            if ahora - self.inicio >= 60.0:
                self._terminar_frase()
            else:
                self._mover_onda(niveles[-1].rms if niveles else 0)
            return
        if self.ultima_voz is None:
            if ahora - self.inicio > SIN_VOZ_MAX:
                self.vad.stop()
                if self.grabador is not None:
                    self.grabador.cancelar()
                    self.grabador = None
                self._error("No te he oído", "Comprueba el micrófono en Sonido y vuelve a probar.")
            else:
                self._mover_onda(niveles[-1].rms if niveles else 0)
            return
        if ahora - self.ultima_voz >= SILENCIO_FIN or ahora - self.inicio >= FRASE_MAX:
            self._terminar_frase()
        else:
            self._mover_onda(niveles[-1].rms if niveles else 0)

    def _mover_onda(self, rms: int) -> None:
        # Raíz para que una voz normal llene la onda y no solo los gritos; la
        # caída al 60 % por tick la deja bajar en unas décimas, no de golpe.
        nivel = min(1.0, max(0.0, (rms - RUIDO) / VOZ_LLENA)) ** 0.5
        nivel = max(nivel, self.nivel * 0.6)
        # Si no, la caída se quedaba colgada en ~0,07, donde cada paso ya no
        # supera el umbral de abajo, y la onda nunca volvía a plana.
        if nivel < 0.05:
            nivel = 0.0
        # Sin este umbral, el silencio con ruido mandaba diez mensajes por
        # segundo que repintaban la isla para dejarla igual.
        if abs(nivel - self.nivel) < 0.03:
            return
        self.nivel = nivel
        if self.estado:
            self.estado["nivel"] = nivel
            self._enviar()

    def _terminar_frase(self) -> None:
        self.vad.stop()
        self.nivel = 0.0
        self.manos = False
        grabador, self.grabador = self.grabador, None
        if grabador is None:
            return
        self.fin_voz = self.ultima_voz or time.monotonic()
        print(f"zenith: fin de voz detectado en {time.monotonic() - self.fin_voz:.3f} s", flush=True)
        self.reconociendo = grabador
        if grabador.continuo is not None:
            self._publicar("pensando", self.oido, "Confirmando…")
        else:
            self._publicar("pensando", "", "Transcribiendo…")
        def reconocer() -> str:
            inicio = time.monotonic()
            try:
                audio = grabador.detener()
                print(f"zenith: cierre de captura={time.monotonic() - inicio:.3f} s", flush=True)
                # Sin verificar la voz: pulsar el atajo ya dice que estás
                # delante, y el perfil es de la llamada, no de órdenes sueltas.
                return grabador.reconocer(audio)
            finally:
                grabador.limpiar()
        self._en_segundo_plano(reconocer, self._transcrito)

    def preguntar(self, texto: str) -> None:
        """Una orden escrita en el buscador del escritorio.

        Hace lo mismo que una dicha tras la palabra de activación
        (`_recibir_activacion`), pero sin `extraer_orden`: escrita no lleva
        el nombre delante y no hay que buscarlo.
        """
        texto = texto.strip()
        if not texto:
            return
        # Con el micro abierto o pensando, la escrita pisaría a la dicha.
        if self.grabador is not None or self.reconociendo is not None or self.fase == "pensando":
            print("zenith: orden escrita descartada, ya hay una en curso", flush=True)
            return
        self._pausar_activacion()
        self.turno += 1
        self.cierre.stop()
        self.fin_voz = time.monotonic()
        self.oido = texto
        print(f"zenith: orden escrita ({len(texto.split())} palabras)", flush=True)
        self._publicar("pensando", texto, "Pensando…")
        self.apartar.start()
        self.inicio_accion = time.monotonic()
        self._consultar(texto)

    def _consultar(self, texto: str) -> None:
        turno = self.turno
        self._en_segundo_plano(lambda: ejecutar(texto, vigente=lambda: turno == self.turno), self._resultado)

    @Slot(object)
    def _transcrito(self, texto: object) -> None:
        self.reconociendo = None
        self.oido = str(texto)
        if self.identidad is not None:
            orden = extraer_orden(self.oido, self.identidad.nombre)
            if orden is not None:
                self.oido = orden
                if not orden:
                    self.escuchar()
                    return
        print(f"zenith: orden recibida ({len(self.oido.split())} palabras)", flush=True)
        self._publicar("pensando", self.oido, "Pensando…")
        self.apartar.start()
        self.inicio_accion = time.monotonic()
        texto = self.oido
        self._consultar(texto)

    @Slot(object)
    def _resultado(self, resultado: object) -> None:
        assert isinstance(resultado, Resultado)
        ahora = time.monotonic()
        print(f"zenith: acción={ahora - self.inicio_accion:.3f} s; desde fin de voz={ahora - self.fin_voz:.3f} s", flush=True)
        self.apartar.stop()
        if resultado.ejecutado and len(resultado.mensaje) <= 48:
            self._publicar("hecho", resultado.mensaje)
            self.cierre.start(HECHO_VISIBLE_MS)
        else:
            # Si no hizo nada, lo que entendió: así se ve si Whisper oyó mal
            # o si el que falló fue el modelo.
            if resultado.ejecutado:
                titulo = "Listo"
            elif self.oido:
                titulo = f"«{self.oido if len(self.oido) <= 60 else self.oido[:59] + '…'}»"
            else:
                titulo = "Necesito más información"
            self._publicar("respuesta", titulo, resultado.mensaje)
        # Una respuesta del modelo puede repetir la pregunta en los argumentos de espeak.
        if self.salida_voz and piloto.modo() not in ("1", "solo-texto"):
            try:
                self.hablando = subprocess.Popen(
                    ["espeak-ng", "-v", "es", resultado.mensaje],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError as error:
                print(f"zenith: no se pudo leer la respuesta en voz alta: {error}", flush=True)
        self._reanudar_activacion()

    def _error(self, titulo: str, detalle: str) -> None:
        self.reconociendo = None
        self.apartar.stop()
        self._publicar("error", titulo, detalle)
        self._reanudar_activacion()

    def _en_segundo_plano(self, funcion, al_terminar, *, por_turno: bool = True, al_fallar=None) -> None:
        trabajo = _Trabajo(funcion)
        turno = self.turno
        # El pool destruye el QRunnable, y con él sus señales, nada más acabar
        # `run()`, antes de que el hilo principal procese el evento encolado.
        # Medido: de 50 trabajos que fallan al instante llegaban 4–12 avisos; el
        # resto se perdía o acababa en SEGV (core del 2026-10-29 en
        # notify_helper). Se retienen aquí hasta entregarse.
        senales = trabajo.senales
        self.pendientes.add(senales)

        def entregar(al_llegar, valor) -> None:
            self.pendientes.discard(senales)
            if not por_turno or turno == self.turno:
                al_llegar(valor)

        senales.terminado.connect(lambda r: entregar(al_terminar, r))
        senales.fallo.connect(
            lambda m: entregar(al_fallar or (lambda d: self._error("No se pudo completar", d)), m)
        )
        QThreadPool.globalInstance().start(trabajo)
