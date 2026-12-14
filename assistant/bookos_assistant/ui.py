from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from PySide6.QtCore import (
    QByteArray,
    QEvent,
    QObject,
    QPoint,
    QRunnable,
    QSettings,
    QSize,
    Qt,
    QThreadPool,
    Signal,
    Slot,
)
from PySide6.QtGui import QIcon, QMouseEvent, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtDBus import QDBusConnection, QDBusInterface, QDBusMessage
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .actions import Resultado, ejecutar
from .stt import (
    ErrorTranscripcion,
    Grabador,
    activar_microfono,
    microfono_silenciado,
    transcribir,
)


FALLBACK = {
    "bg": "#f2f2f7",
    "card": "#ffffff",
    "sbg": "rgba(0,0,0,0.06)",
    "tx": "#000000",
    "tx2": "#8e8e93",
    "div": "rgba(0,0,0,0.08)",
    "brd": "rgba(0,0,0,0.10)",
    "hov": "rgba(0,0,0,0.04)",
    "act": "rgba(0,0,0,0.08)",
    "blue": "#007aff",
    "on-accent": "#ffffff",
}


OSCURO = {
    "bg": "#000000", "card": "#1c1c1e", "sbg": "rgba(255,255,255,0.08)",
    "tx": "#ffffff", "div": "rgba(255,255,255,0.08)", "brd": "rgba(255,255,255,0.06)",
    "hov": "rgba(255,255,255,0.06)", "act": "rgba(255,255,255,0.10)", "blue": "#0a84ff",
}


def paleta_de_aspecto(aspecto: dict) -> dict[str, str]:
    """La paleta a partir de `GetAppearance` del escritorio.

    El escritorio ya resuelve el tema y decide si hay paleta dinámica (no la hay
    con alto contraste ni con el color dinámico apagado). Sin ella, el acento
    del sistema sustituye al azul de respaldo: es el color que el usuario eligió.
    """
    base = {**FALLBACK, **(OSCURO if aspecto["tema"] == "oscuro" else {})}
    if aspecto.get("paleta"):
        return {**base, **aspecto["paleta"]}
    return {**base, "blue": aspecto["acento"]}


def _escritorio() -> QDBusInterface:
    escritorio = QDBusInterface("org.bookos.Desktop", "/org/bookos/Desktop", "org.bookos.Desktop", QDBusConnection.sessionBus())
    escritorio.setTimeout(500)
    return escritorio


def cargar_paleta() -> dict[str, str]:
    escritorio = _escritorio()
    if escritorio.isValid():
        respuesta = escritorio.call("GetAppearance")
        if respuesta.type() == QDBusMessage.MessageType.ReplyMessage and respuesta.arguments():
            return paleta_de_aspecto(json.loads(respuesta.arguments()[0]))
    # Un escritorio anterior a `GetAppearance` (0.2.2), o ninguno: se lee la
    # paleta del fichero con el tema de Qt, como antes.
    oscuro = QApplication.instance().styleHints().colorScheme() == Qt.ColorScheme.Dark
    base = {**FALLBACK, **(OSCURO if oscuro else {})}
    ruta = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "bookos/palette.json"
    try:
        return {**base, **json.loads(ruta.read_text())["dark" if oscuro else "light"]}
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return base


def icono(nombre: str, color: str, tamano: int) -> QIcon:
    ruta = Path(__file__).with_name("assets") / f"{nombre}.svg"
    svg = ruta.read_text().replace("currentColor", color)
    pixmap = QPixmap(tamano, tamano)
    pixmap.fill(Qt.GlobalColor.transparent)
    pintor = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode())).render(pintor)
    pintor.end()
    return QIcon(pixmap)


class SenalesTrabajo(QObject):
    terminado = Signal(object)
    fallo = Signal(str)


class Trabajo(QRunnable):
    def __init__(self, funcion) -> None:
        super().__init__()
        self.funcion = funcion
        self.senales = SenalesTrabajo()

    @Slot()
    def run(self) -> None:
        try:
            self.senales.terminado.emit(self.funcion())
        except Exception as error:
            self.senales.fallo.emit(str(error))


class Ventana(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.paleta = cargar_paleta()
        # Antes la paleta solo se releía al activar la ventana: con Zenith
        # abierto y el fondo cambiando, se quedaba con los colores viejos.
        QDBusConnection.sessionBus().connect(
            "", "/org/bookos/Desktop", "org.bookos.Desktop", "AppearanceChanged", self, "1_aspecto_cambiado(QString)"
        )
        # Se queda con el nombre antiguo: cambiarlo haría perder la elección
        # guardada entre texto y voz.
        self.ajustes = QSettings("BookOS", "Asistente")
        self.grabador: Grabador | None = None
        self.arrastre: QPoint | None = None
        self.salida_voz = self.ajustes.value("salida", "texto") == "voz"
        self.setWindowTitle("Zenith")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(520, 430)
        self._construir()
        self._aplicar_estilo()

    def _construir(self) -> None:
        raiz = QWidget(objectName="raiz")
        self.setCentralWidget(raiz)
        exterior = QVBoxLayout(raiz)
        exterior.setContentsMargins(1, 1, 1, 1)
        exterior.setSpacing(0)

        titulo = QHBoxLayout()
        titulo.setContentsMargins(24, 14, 14, 8)
        marca = QLabel("Zenith", objectName="titulo")
        cerrar = QPushButton(objectName="cerrar")
        cerrar.setIcon(icono("x-mark", self.paleta["tx2"], 18))
        cerrar.setIconSize(QSize(18, 18))
        cerrar.setAccessibleName("Cerrar")
        cerrar.setFixedSize(30, 30)
        cerrar.clicked.connect(self.close)
        titulo.addWidget(marca)
        titulo.addStretch()
        titulo.addWidget(cerrar)
        exterior.addLayout(titulo)

        contenido = QVBoxLayout()
        contenido.setContentsMargins(24, 8, 24, 24)
        contenido.setSpacing(16)
        exterior.addLayout(contenido)

        self.estado = QLabel("Pulsa el micrófono y habla", objectName="estado")
        self.estado.setAlignment(Qt.AlignmentFlag.AlignCenter)
        contenido.addWidget(self.estado)

        self.boton_micro = QPushButton(objectName="micro")
        self._icono_microfono()
        self.boton_micro.setAccessibleName("Empezar o detener la escucha")
        self.boton_micro.setFixedSize(72, 72)
        self.boton_micro.clicked.connect(self.alternar_escucha)
        fila_micro = QHBoxLayout()
        fila_micro.addStretch()
        fila_micro.addWidget(self.boton_micro)
        fila_micro.addStretch()
        contenido.addLayout(fila_micro)

        tarjeta = QFrame(objectName="tarjeta")
        tarjeta_layout = QVBoxLayout(tarjeta)
        tarjeta_layout.setContentsMargins(20, 14, 20, 14)
        tarjeta_layout.setSpacing(10)
        etiqueta = QLabel("También puedes escribir", objectName="etiqueta")
        self.entrada = QLineEdit()
        self.entrada.setPlaceholderText("Abre Firefox y ve a la instancia genérica de Cendrassos")
        self.entrada.returnPressed.connect(self.ejecutar_texto)
        tarjeta_layout.addWidget(etiqueta)
        tarjeta_layout.addWidget(self.entrada)
        contenido.addWidget(tarjeta)

        fila_salida = QHBoxLayout()
        fila_salida.addWidget(QLabel("Respuesta", objectName="filaTitulo"))
        fila_salida.addStretch()
        grupo = QButtonGroup(self)
        grupo.setExclusive(True)
        texto = QPushButton("Texto", objectName="selector")
        voz = QPushButton("Voz", objectName="selector")
        texto.setCheckable(True)
        voz.setCheckable(True)
        texto.setChecked(not self.salida_voz)
        voz.setChecked(self.salida_voz)
        grupo.addButton(texto)
        grupo.addButton(voz)
        voz.toggled.connect(self._cambiar_salida)
        fila_salida.addWidget(texto)
        fila_salida.addWidget(voz)
        contenido.addLayout(fila_salida)

        self.respuesta = QLabel("", objectName="respuesta")
        self.respuesta.setWordWrap(True)
        self.respuesta.setMinimumHeight(42)
        contenido.addWidget(self.respuesta)

    def _aplicar_estilo(self) -> None:
        p = self.paleta
        self.setStyleSheet(
            f"""
            QWidget#raiz {{ background: {p['bg']}; color: {p['tx']}; border: 1px solid {p['brd']}; border-radius: 20px; }}
            QLabel#titulo {{ font-size: 28px; font-weight: 700; border: none; }}
            QLabel#estado {{ color: {p['tx2']}; font-size: 14px; border: none; }}
            QLabel#etiqueta {{ color: {p['tx2']}; font-size: 12px; font-weight: 500; border: none; }}
            QLabel#filaTitulo {{ font-size: 14px; font-weight: 500; border: none; }}
            QLabel#respuesta {{ color: {p['tx2']}; font-size: 13px; border: none; }}
            QFrame#tarjeta {{ background: {p['card']}; border: 1px solid {p['brd']}; border-radius: 25px; }}
            QLineEdit {{ min-height: 40px; padding: 0 14px; background: {p['sbg']}; color: {p['tx']}; border: 1px solid {p['brd']}; border-radius: 14px; font-size: 14px; }}
            QLineEdit:focus {{ border: 1px solid {p['blue']}; }}
            QPushButton#micro {{ background: {p['blue']}; color: {p['on-accent']}; border: none; border-radius: 36px; font-size: 24px; }}
            QPushButton#micro:pressed {{ background: {p['act']}; }}
            QPushButton#cerrar {{ background: transparent; color: {p['tx2']}; border: none; border-radius: 8px; font-size: 22px; }}
            QPushButton#cerrar:hover {{ background: {p['hov']}; color: {p['tx']}; }}
            QPushButton#selector {{ min-height: 30px; padding: 0 12px; background: {p['hov']}; color: {p['tx']}; border: none; border-radius: 12px; font-size: 13px; font-weight: 600; }}
            QPushButton#selector:checked {{ background: {p['blue']}; color: {p['on-accent']}; }}
            """
        )

    @Slot(bool)
    def _cambiar_salida(self, voz: bool) -> None:
        self.salida_voz = voz
        self.ajustes.setValue("salida", "voz" if voz else "texto")

    @Slot()
    def alternar_escucha(self) -> None:
        if self.grabador is not None:
            self._detener_escucha()
            return
        if microfono_silenciado():
            respuesta = QMessageBox.question(
                self,
                "Activar micrófono",
                "El micrófono predeterminado está silenciado. ¿Quieres activarlo para hablar con Zenith?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if respuesta != QMessageBox.StandardButton.Yes:
                self.estado.setText("El micrófono sigue silenciado")
                return
            try:
                activar_microfono()
            except ErrorTranscripcion as error:
                self._fallo(str(error))
                return
        ruta = Path(tempfile.gettempdir()) / f"bookos-assistant-{os.getuid()}.wav"
        self.grabador = Grabador(ruta)
        try:
            self.grabador.iniciar()
        except ErrorTranscripcion as error:
            self.grabador = None
            self._fallo(str(error))
            return
        self.estado.setText("Escuchando… pulsa otra vez para terminar")
        self.boton_micro.setIcon(icono("stop", self.paleta["on-accent"], 28))

    def _detener_escucha(self) -> None:
        grabador = self.grabador
        self.grabador = None
        if grabador is None:
            return
        try:
            audio = grabador.detener()
        except ErrorTranscripcion as error:
            self._fallo(str(error))
            return
        self.estado.setText("Transcribiendo…")
        self._icono_microfono()
        self.boton_micro.setEnabled(False)
        trabajo = Trabajo(lambda: transcribir(audio))
        trabajo.senales.terminado.connect(self._transcrito)
        trabajo.senales.fallo.connect(self._fallo)
        QThreadPool.globalInstance().start(trabajo)

    @Slot(object)
    def _transcrito(self, texto: object) -> None:
        self.boton_micro.setEnabled(True)
        self.entrada.setText(str(texto))
        self.ejecutar_texto()

    @Slot()
    def ejecutar_texto(self) -> None:
        texto = self.entrada.text().strip()
        if not texto:
            return
        self.estado.setText("Ejecutando…")
        self.entrada.setEnabled(False)
        trabajo = Trabajo(lambda: ejecutar(texto))
        trabajo.senales.terminado.connect(self._resultado)
        trabajo.senales.fallo.connect(self._fallo)
        QThreadPool.globalInstance().start(trabajo)

    @Slot(object)
    def _resultado(self, resultado: object) -> None:
        assert isinstance(resultado, Resultado)
        self.entrada.setEnabled(True)
        self.estado.setText("Listo" if resultado.ejecutado else "Necesito más información")
        self.respuesta.setText(resultado.mensaje)
        if self.salida_voz:
            subprocess.Popen(
                ["espeak-ng", "-v", "es", resultado.mensaje],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    @Slot(str)
    def _fallo(self, mensaje: str) -> None:
        self.entrada.setEnabled(True)
        self.boton_micro.setEnabled(True)
        self._icono_microfono()
        self.estado.setText("No se pudo completar")
        self.respuesta.setText(mensaje)

    def activar(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()
        if self.grabador is None:
            self.alternar_escucha()
        else:
            self._detener_escucha()

    def _icono_microfono(self) -> None:
        self.boton_micro.setIcon(icono("microphone", self.paleta["on-accent"], 30))
        self.boton_micro.setIconSize(QSize(30, 30))

    def closeEvent(self, event) -> None:
        if self.grabador is not None:
            self.grabador.cancelar()
        super().closeEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < 52:
            self.arrastre = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.arrastre is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self.arrastre)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self.arrastre = None

    def _repintar(self, paleta: dict[str, str]) -> None:
        if paleta != self.paleta:
            self.paleta = paleta
            self._aplicar_estilo()
            self._icono_microfono()

    @Slot(str)
    def _aspecto_cambiado(self, aspecto: str) -> None:
        self._repintar(paleta_de_aspecto(json.loads(aspecto)))

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.WindowActivate:
            self._repintar(cargar_paleta())
        return super().event(event)
