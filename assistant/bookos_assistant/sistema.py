"""Acciones de Zenith sobre el sistema: brillo, volumen, radios, energía, No molestar y recordatorios.

Cada una usa la interfaz que el propio escritorio ya expone, en vez de tocar
ficheros o hablar con un componente de otro entorno: en una sesión BookOS no
hay PowerDevil ni el No molestar de Plasma (comprobado en esta máquina).
Todo se lanza con argumentos, nunca con shell.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Resultado:
    mensaje: str
    ejecutado: bool


RAIZ_BACKLIGHT = Path("/sys/class/backlight")

# Con la pantalla a 0 no se distingue de apagada, y no hay manera de ver el
# panel para volver a subirla. Por voz no se baja de aquí.
BRILLO_MINIMO = 5


def _ejecutar(orden: list[str]) -> subprocess.CompletedProcess[str] | str:
    """El resultado, o el motivo del fallo ya escrito para el usuario."""
    try:
        return subprocess.run(
            orden, check=True, capture_output=True, text=True, timeout=5
        )
    except subprocess.CalledProcessError as error:
        return error.stderr.strip() or f"{orden[0]} terminó con código {error.returncode}"
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)


def _retroiluminacion() -> tuple[str, int, int] | None:
    for dispositivo in sorted(RAIZ_BACKLIGHT.glob("*")):
        try:
            actual = int((dispositivo / "brightness").read_text())
            maximo = int((dispositivo / "max_brightness").read_text())
        except (OSError, ValueError):
            continue
        if maximo > 0:
            return dispositivo.name, actual, maximo
    return None


def ajustar_brillo(modo: str, cantidad: int) -> Resultado:
    """`modo` es «abs» (un porcentaje) o «rel» (puntos a sumar, con signo)."""
    panel = _retroiluminacion()
    if panel is None:
        return Resultado("Esta pantalla no tiene brillo ajustable.", False)
    nombre, actual, maximo = panel
    porcentaje = cantidad if modo == "abs" else round(actual * 100 / maximo) + cantidad
    porcentaje = max(BRILLO_MINIMO, min(100, porcentaje))
    crudo = round(maximo * porcentaje / 100)

    # El fichero de sysfs es de root; logind deja escribir a la sesión activa.
    resultado = _ejecutar(
        [
            "busctl", "--system", "call", "org.freedesktop.login1",
            "/org/freedesktop/login1/session/auto",
            "org.freedesktop.login1.Session", "SetBrightness",
            "ssu", "backlight", nombre, str(crudo),
        ]
    )
    if isinstance(resultado, str):
        return Resultado(f"No pude cambiar el brillo: {resultado}", False)
    return Resultado(f"Brillo al {porcentaje} %.", True)


def no_molestar(activar: bool) -> Resultado:
    resultado = _ejecutar(
        [
            "busctl", "--user", "call", "org.bookos.Desktop", "/org/bookos/Desktop",
            "org.bookos.Desktop", "SetDoNotDisturb", "b", "true" if activar else "false",
        ]
    )
    if isinstance(resultado, str):
        return Resultado(f"No pude cambiar No molestar: {resultado}", False)
    # El método devuelve el estado en el que quedó, que es la verdad aunque
    # el compositor haya rechazado el cambio.
    quedo = resultado.stdout.split()[-1] == "true"
    return Resultado(f"No molestar {'activado' if quedo else 'desactivado'}.", quedo == activar)


def _duracion(segundos: int) -> str:
    for unidad, tamano in (("hora", 3600), ("minuto", 60)):
        if segundos >= tamano and segundos % tamano == 0:
            n = segundos // tamano
            return f"{n} {unidad}{'s' if n != 1 else ''}"
    return f"{segundos} segundo{'s' if segundos != 1 else ''}"


def recordatorio(segundos: int, texto: str) -> Resultado:
    # Un temporizador transitorio del usuario: sin demonio propio ni fichero de
    # estado. A cambio no sobrevive a cerrar la sesión ni a reiniciar.
    # El «--» evita que un recordatorio que empiece por «-» sea una opción.
    resultado = _ejecutar(
        [
            "systemd-run", "--user", f"--on-active={segundos}s",
            f"--unit=zenith-recordatorio-{time.time_ns()}",
            "--description=Recordatorio de Zenith", "--",
            "notify-send", "-a", "Zenith", "--", "Recordatorio", texto,
        ]
    )
    if isinstance(resultado, str):
        return Resultado(f"No pude crear el recordatorio: {resultado}", False)
    return Resultado(f"Te lo recordaré en {_duracion(segundos)}: {texto}", True)


# Por encima del 100 % PipeWire amplifica y satura; por voz no se pasa de ahí.
SALIDA = "@DEFAULT_AUDIO_SINK@"


def _volumen_actual() -> tuple[int, bool] | str:
    resultado = _ejecutar(["wpctl", "get-volume", SALIDA])
    if isinstance(resultado, str):
        return resultado
    # «Volume: 0.45» o «Volume: 0.45 [MUTED]»
    partes = resultado.stdout.split()
    return round(float(partes[1]) * 100), "[MUTED]" in partes


def ajustar_volumen(modo: str, cantidad: int) -> Resultado:
    """`modo` es «abs» (un porcentaje) o «rel» (puntos a sumar, con signo)."""
    if modo == "abs":
        valor = f"{max(0, min(100, cantidad))}%"
    else:
        valor = f"{abs(cantidad)}%{'+' if cantidad >= 0 else '-'}"
    resultado = _ejecutar(["wpctl", "set-volume", "-l", "1.0", SALIDA, valor])
    if isinstance(resultado, str):
        return Resultado(f"No pude cambiar el volumen: {resultado}", False)
    # Subir el volumen de una salida silenciada no se oiría: se quita el silencio.
    _ejecutar(["wpctl", "set-mute", SALIDA, "0"])
    actual = _volumen_actual()
    if isinstance(actual, str):
        return Resultado("Volumen cambiado.", True)
    return Resultado(f"Volumen al {actual[0]} %.", True)


def silenciar(activar: bool) -> Resultado:
    resultado = _ejecutar(["wpctl", "set-mute", SALIDA, "1" if activar else "0"])
    if isinstance(resultado, str):
        return Resultado(f"No pude cambiar el silencio: {resultado}", False)
    return Resultado("Sonido silenciado." if activar else "Sonido activado.", True)


PERFILES = {"ahorro": "power-saver", "equilibrado": "balanced", "rendimiento": "performance"}


def perfil_energia(perfil: str) -> Resultado:
    nombre = PERFILES.get(perfil)
    if nombre is None:
        return Resultado(f"No conozco el perfil «{perfil}». Hay ahorro, equilibrado y rendimiento.", False)
    resultado = _ejecutar(["powerprofilesctl", "set", nombre])
    if isinstance(resultado, str):
        return Resultado(f"No pude cambiar el perfil de energía: {resultado}", False)
    return Resultado(f"Perfil de energía: {perfil}.", True)


def radio(dispositivo: str, activar: bool) -> Resultado:
    """wifi, bluetooth o avion. El modo avión es apagar las dos radios a la vez."""
    estado = "on" if activar else "off"
    if dispositivo == "wifi":
        ordenes = [["nmcli", "radio", "wifi", estado]]
    elif dispositivo == "bluetooth":
        ordenes = [["bluetoothctl", "power", estado]]
    elif dispositivo == "avion":
        # Activar el modo avión apaga las radios; quitarlo las enciende.
        estado = "off" if activar else "on"
        ordenes = [["nmcli", "radio", "all", estado], ["bluetoothctl", "power", estado]]
    else:
        return Resultado(f"No sé controlar «{dispositivo}».", False)
    for orden in ordenes:
        resultado = _ejecutar(orden)
        if isinstance(resultado, str):
            return Resultado(f"No pude cambiar {dispositivo}: {resultado}", False)
    nombre = {"wifi": "Wifi", "bluetooth": "Bluetooth", "avion": "Modo avión"}[dispositivo]
    return Resultado(f"{nombre} {'activado' if activar else 'desactivado'}.", True)


ESCRITORIO = ["busctl", "--user", "call", "org.bookos.Desktop", "/org/bookos/Desktop", "org.bookos.Desktop"]
# Se avisa en vez de mostrar el error crudo del bus: el método existe desde
# bookos-comp 0.2.3 y el compositor en marcha puede ser anterior.
ESCRITORIO_ANTIGUO = "El escritorio en marcha es anterior a esta función: cierra sesión y vuelve a entrar."


def apariencia(clave: str, valor: object) -> Resultado:
    """tema (claro/oscuro/automatico), alto_contraste, efectos (completos/reducidos) o luz_nocturna (si/no)."""
    resultado = _ejecutar([*ESCRITORIO, "SetAppearance", "s", json.dumps({clave: valor})])
    if isinstance(resultado, str):
        return Resultado(ESCRITORIO_ANTIGUO if "Unknown method" in resultado else f"No pude cambiarlo: {resultado}", False)
    # «bs true ""» o «bs false "motivo"»
    if " true " not in f" {resultado.stdout} ":
        return Resultado(f"El escritorio no lo aceptó: {resultado.stdout.split(' ', 2)[-1].strip()}", False)
    textos = {
        ("tema", "oscuro"): "Modo oscuro activado.", ("tema", "claro"): "Modo claro activado.",
        ("tema", "automatico"): "Tema automático: claro de día, oscuro de noche.",
        ("alto_contraste", True): "Alto contraste activado.", ("alto_contraste", False): "Alto contraste desactivado.",
        ("efectos", "reducidos"): "Animaciones reducidas.", ("efectos", "completos"): "Animaciones completas.",
        ("luz_nocturna", "si"): "Luz nocturna activada.", ("luz_nocturna", "no"): "Luz nocturna desactivada.",
    }
    return Resultado(textos.get((clave, valor), "Hecho."), True)


def energia_escritorio(metodo: str) -> Resultado:
    """Lock o Suspend del compositor: suspender así deja el candado puesto al despertar."""
    resultado = _ejecutar([*ESCRITORIO, metodo])
    if isinstance(resultado, str):
        return Resultado(ESCRITORIO_ANTIGUO if "Unknown method" in resultado else f"No pude hacerlo: {resultado}", False)
    if resultado.stdout.split()[-1] != "true":
        return Resultado("El escritorio no lo aceptó.", False)
    return Resultado("Bloqueado." if metodo == "Lock" else "Suspendiendo…", True)


def captura() -> Resultado:
    # A 3 s, cuando la isla de Zenith ya se ha recogido: hecha al momento salía
    # «Pensando…» en la captura. El portal la guarda en Imágenes/Capturas.
    resultado = _ejecutar([
        "systemd-run", "--user", "--on-active=3s", f"--unit=zenith-captura-{time.time_ns()}",
        "--description=Captura pedida a Zenith", "--",
        "gdbus", "call", "--session", "--dest", "org.freedesktop.portal.Desktop",
        "--object-path", "/org/freedesktop/portal/desktop",
        "--method", "org.freedesktop.portal.Screenshot.Screenshot", "", "{'interactive': <false>}",
    ])
    if isinstance(resultado, str):
        return Resultado(f"No pude programar la captura: {resultado}", False)
    return Resultado("Captura en 3 s; irá a Imágenes › Capturas.", True)


def _reproductores() -> list[str]:
    resultado = _ejecutar(["busctl", "--user", "list", "--no-legend", "--acquired"])
    if isinstance(resultado, str):
        return []
    return [linea.split()[0] for linea in resultado.stdout.splitlines()
            if linea.split() and linea.split()[0].startswith("org.mpris.MediaPlayer2.")]


def _propiedad(reproductor: str, nombre: str) -> object:
    resultado = _ejecutar(["busctl", "--user", "-j", "get-property", reproductor, "/org/mpris/MediaPlayer2",
                           "org.mpris.MediaPlayer2.Player", nombre])
    return None if isinstance(resultado, str) else json.loads(resultado.stdout).get("data")


def _reproductor_activo() -> str | None:
    """El que está sonando; si ninguno, el que esté en pausa; si no, el primero."""
    reproductores = _reproductores()
    for estado in ("Playing", "Paused"):
        for reproductor in reproductores:
            if _propiedad(reproductor, "PlaybackStatus") == estado:
                return reproductor
    return reproductores[0] if reproductores else None


def musica(accion: str) -> Resultado:
    """PlayPause, Play, Pause, Next o Previous sobre MPRIS: vale con cualquier reproductor."""
    reproductor = _reproductor_activo()
    if reproductor is None:
        return Resultado("No hay ningún reproductor abierto.", False)
    resultado = _ejecutar(["busctl", "--user", "call", reproductor, "/org/mpris/MediaPlayer2",
                           "org.mpris.MediaPlayer2.Player", accion])
    if isinstance(resultado, str):
        return Resultado(f"El reproductor no respondió: {resultado}", False)
    textos = {"Pause": "En pausa.", "Play": "Reproduciendo.", "PlayPause": "Hecho.",
              "Next": "Siguiente.", "Previous": "Anterior."}
    return Resultado(textos[accion], True)
