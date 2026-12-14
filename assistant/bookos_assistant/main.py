from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtDBus import QDBusConnection
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

# Las conversaciones siguen en la isla y la configuración en Ajustes, que habla
# con `org.bookos.Assistant`. Este proceso no abre ninguna ventana.
from .isla import Zenith


SOCKET = str(
    Path(os.environ.get("XDG_RUNTIME_DIR", tempfile.gettempdir()))
    / f"bookos-assistant-{os.getuid()}.sock"
)


def avisar_instancia(orden: bytes) -> bool:
    socket = QLocalSocket()
    socket.connectToServer(SOCKET)
    if not socket.waitForConnected(250):
        return False
    socket.write(orden + b"\n")
    socket.flush()
    socket.waitForBytesWritten(250)
    socket.disconnectFromServer()
    return True


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("bookos-assistant")
    app.setDesktopFileName("bookos-assistant")
    app.setQuitOnLastWindowClosed(False)
    # Órdenes que solo tienen sentido con Zenith ya en marcha. El compositor
    # manda --mantener 400 ms después de --toggle: si Zenith aún estaba
    # arrancando, ese segundo proceso le habría quitado el socket.
    for solo_aviso in (b"minimize", b"mantener", b"soltar"):
        if f"--{solo_aviso.decode()}" in sys.argv:
            avisar_instancia(solo_aviso)
            return 0
    orden = b"toggle"
    # El servicio solo quiere que haya uno vivo. Si ya lo hay, mandarle
    # «toggle» abría o cerraba la isla con cada `systemctl --user start`. Una
    # orden vacía la ignora `recibir`.
    if "--background" in sys.argv:
        orden = b""
    if "--configurar" in sys.argv:
        orden = b"configurar"
    # El buscador del escritorio: «Zenith · busca un archivo…». Lo escrito
    # va tras la orden, en la misma línea; un salto de línea dentro la
    # partiría, así que se cambia por un espacio.
    pregunta = None
    if "--preguntar" in sys.argv:
        i = sys.argv.index("--preguntar")
        pregunta = " ".join(sys.argv[i + 1:]).replace("\n", " ").strip()
        orden = b"preguntar " + pregunta.encode()
    if avisar_instancia(orden):
        return 0

    QLocalServer.removeServer(SOCKET)
    servidor = QLocalServer()
    if not servidor.listen(SOCKET):
        print(f"no se pudo crear el canal local: {servidor.errorString()}", file=sys.stderr)
        return 1

    zenith = Zenith()
    # Sin el bus el atajo sigue funcionando; solo falta la página de Ajustes.
    if not zenith.configuracion.publicar(QDBusConnection.sessionBus()):
        print("zenith: no se pudo publicar org.bookos.Assistant", flush=True)

    def recibir() -> None:
        conexion = servidor.nextPendingConnection()
        if conexion is None:
            return
        if conexion.waitForReadyRead(100):
            recibida = conexion.readAll().data().strip()
            if recibida == b"toggle":
                zenith.alternar()
            elif recibida == b"minimize":
                zenith.minimizar()
            elif recibida == b"mantener":
                zenith.mantener()
            elif recibida == b"soltar":
                zenith.soltar()
            elif recibida == b"configurar":
                zenith.configurar()
            elif recibida.startswith(b"preguntar "):
                zenith.preguntar(recibida[len(b"preguntar "):].decode(errors="replace"))
        conexion.disconnectFromServer()

    servidor.newConnection.connect(recibir)
    if "--configurar" in sys.argv:
        QTimer.singleShot(0, zenith.configurar)
    elif pregunta is not None:
        QTimer.singleShot(0, lambda: zenith.preguntar(pregunta))
    elif "--background" not in sys.argv:
        QTimer.singleShot(0, zenith.alternar)
    try:
        return app.exec()
    finally:
        # Que no quede una píldora huérfana si el servicio se para.
        zenith.detener()


if __name__ == "__main__":
    raise SystemExit(main())
