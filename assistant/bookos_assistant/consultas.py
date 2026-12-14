"""Preguntas que Zenith contesta leyendo el propio equipo: hora, batería, versión…

Todo es local y sin red. Lo que depende de una consulta a internet (versión
nueva de BookOS, catálogo de la tienda) sale de la caché que guardan Ajustes y
la Tienda cuando el usuario las abre; se dice de cuándo es el dato.
Cada función devuelve el texto ya redactado para la isla.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .sistema import Resultado, _ejecutar, _propiedad, _reproductor_activo, _retroiluminacion, _volumen_actual

DIAS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
MESES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre")
PERFILES = {"power-saver": "ahorro", "balanced": "equilibrado", "performance": "rendimiento"}


def _respuesta(texto: str) -> Resultado:
    # «ejecutado» es que salió bien: la isla lo muestra como hecho, no como «no te entendí».
    return Resultado(texto, True)


def hora() -> Resultado:
    ahora = datetime.now()
    return _respuesta(f"Son las {ahora:%H:%M}.")


def fecha() -> Resultado:
    ahora = datetime.now()
    return _respuesta(f"Hoy es {DIAS[ahora.weekday()]}, {ahora.day} de {MESES[ahora.month - 1]} de {ahora.year}.")


def anio() -> Resultado:
    return _respuesta(f"Estamos en {datetime.now().year}.")


def _duracion(horas: float) -> str:
    total = round(horas * 60)
    h, m = divmod(total, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def bateria() -> Resultado:
    for bateria in sorted(Path("/sys/class/power_supply").glob("BAT*")):
        leer = lambda nombre: (bateria / nombre).read_text().strip()  # noqa: E731
        try:
            nivel, estado = int(leer("capacity")), leer("status")
        except (OSError, ValueError):
            continue
        texto = f"Tienes la batería al {nivel} %"
        try:
            carga, maxima, corriente = (int(leer(n)) for n in ("charge_now", "charge_full", "current_now"))
        except (OSError, ValueError):
            carga = maxima = corriente = 0
        # La corriente instantánea salta con la carga de trabajo: la estimación es orientativa.
        if estado == "Discharging" and corriente > 0:
            texto += f"; quedan unas {_duracion(carga / corriente)} a este ritmo."
        elif estado == "Charging" and corriente > 0:
            texto += f", cargando; llena en unas {_duracion((maxima - carga) / corriente)}."
        elif estado in ("Full", "Not charging"):
            texto += ", enchufado."
        else:
            texto += "."
        return _respuesta(texto)
    return Resultado("Este equipo no tiene batería que pueda leer.", False)


def _release() -> dict[str, str]:
    # Ajustes guarda aquí lo último que supo de bookos.es si no puede escribir /etc.
    for ruta in (Path.home() / ".config/bookos-release-cache", Path("/etc/bookos-release")):
        try:
            lineas = ruta.read_text().splitlines()
        except OSError:
            continue
        datos = dict(linea.split("=", 1) for linea in lineas if "=" in linea)
        datos["_fecha"] = datetime.fromtimestamp(ruta.stat().st_mtime).strftime("%d/%m")
        return datos
    return {}


def version() -> Resultado:
    datos = _release()
    instalada = datos.get("INSTALLED", "").strip()
    ultima = datos.get("VERSION", "").strip()
    canal = datos.get("CHANNEL", "").strip()
    if instalada:
        texto = f"Tienes instalado {instalada}"
    else:
        texto = "BookOS no tiene registrada la versión instalada"
    if ultima:
        texto += f"; la última en el canal {canal or 'estable'} es la {ultima} (consultado el {datos['_fecha']})"
    return _respuesta(texto + ".")


def _version_instalada(paquete: str) -> str | None:
    if shutil.which("rpm") is None:
        return None
    resultado = _ejecutar(["rpm", "-q", "--qf", "%{VERSION}", paquete])
    return None if isinstance(resultado, str) else resultado.stdout.strip()


def _mas_nueva(a: str, b: str) -> bool:
    partes = lambda v: [int(x) if x.isdigit() else 0 for x in v.split(".")]  # noqa: E731
    return partes(a) > partes(b)


def actualizaciones() -> Resultado:
    catalogo = Path.home() / ".cache/bookos-store/catalog.json"
    try:
        # Como lo lee la Tienda (apps_de en bookos-store): la lista va en «apps».
        apps = json.loads(catalogo.read_text()).get("apps", [])
    except (OSError, ValueError, AttributeError):
        return Resultado("No tengo el catálogo de la Tienda: ábrela una vez para que lo descargue.", False)
    pendientes = []
    for app in apps:
        disponible = str(app.get("available") or "")
        instalada = _version_instalada(str(app.get("pkg", "")))
        if instalada and disponible and _mas_nueva(disponible, instalada):
            pendientes.append(app.get("label") or app.get("pkg"))
    cuando = datetime.fromtimestamp(catalogo.stat().st_mtime).strftime("%d/%m a las %H:%M")
    if pendientes:
        texto = f"Hay {len(pendientes)} actualización{'es' if len(pendientes) > 1 else ''} en la Tienda: {', '.join(pendientes)}"
    else:
        texto = "Tus apps de la Tienda están al día"
    datos = _release()
    instalada, ultima = datos.get("INSTALLED", "").strip(), datos.get("VERSION", "").strip()
    if ultima and instalada and ultima not in instalada:
        texto += f". Y hay BookOS {ultima} en Ajustes"
    return _respuesta(f"{texto} (catálogo del {cuando}).")


def espacio() -> Resultado:
    total, _, libre = shutil.disk_usage(Path.home())
    return _respuesta(f"Te quedan {libre / 1e9:.0f} GB libres de {total / 1e9:.0f} GB.")


def memoria() -> Resultado:
    datos = dict(linea.split(":", 1) for linea in Path("/proc/meminfo").read_text().splitlines())
    kib = lambda clave: int(datos[clave].split()[0])  # noqa: E731
    total, disponible = kib("MemTotal"), kib("MemAvailable")
    return _respuesta(f"Estás usando {(total - disponible) / 1048576:.1f} GB de {total / 1048576:.0f} GB de memoria.")


def wifi() -> Resultado:
    resultado = _ejecutar(["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"])
    if isinstance(resultado, str):
        return Resultado(f"No puedo leer el wifi: {resultado}", False)
    for linea in resultado.stdout.splitlines():
        activa, _, nombre = linea.partition(":")
        if activa in ("sí", "yes") and nombre:
            return _respuesta(f"Estás conectado a «{nombre}».")
    return _respuesta("No estás conectado a ningún wifi.")


def bluetooth() -> Resultado:
    resultado = _ejecutar(["bluetoothctl", "devices", "Connected"])
    if isinstance(resultado, str):
        return Resultado(f"No puedo leer el bluetooth: {resultado}", False)
    nombres = [linea.split(" ", 2)[2] for linea in resultado.stdout.splitlines() if linea.count(" ") >= 2]
    if not nombres:
        return _respuesta("No hay nada conectado por bluetooth.")
    return _respuesta(f"Tienes conectado: {', '.join(nombres)}.")


def volumen() -> Resultado:
    actual = _volumen_actual()
    if isinstance(actual, str):
        return Resultado(f"No puedo leer el volumen: {actual}", False)
    nivel, silenciado = actual
    return _respuesta(f"El volumen está al {nivel} %{', silenciado' if silenciado else ''}.")


def brillo() -> Resultado:
    panel = _retroiluminacion()
    if panel is None:
        return Resultado("Esta pantalla no tiene brillo ajustable.", False)
    _, actual, maximo = panel
    return _respuesta(f"El brillo está al {round(actual * 100 / maximo)} %.")


def energia() -> Resultado:
    resultado = _ejecutar(["powerprofilesctl", "get"])
    if isinstance(resultado, str):
        return Resultado(f"No puedo leer el perfil de energía: {resultado}", False)
    perfil = resultado.stdout.strip()
    return _respuesta(f"Estás en el perfil {PERFILES.get(perfil, perfil)}.")


def encendido() -> Resultado:
    segundos = time.clock_gettime(time.CLOCK_BOOTTIME)
    dias, resto = divmod(int(segundos), 86400)
    previo = f"{dias} día{'s' if dias > 1 else ''} y " if dias else ""
    return _respuesta(f"Llevas encendido {previo}{_duracion(resto / 3600)}.")


def equipo() -> Resultado:
    return _respuesta(f"Este equipo se llama «{os.uname().nodename}» y usa el núcleo Linux {os.uname().release}.")


def sonando() -> Resultado:
    reproductor = _reproductor_activo()
    if reproductor is None:
        return _respuesta("No está sonando nada.")
    datos = _propiedad(reproductor, "Metadata") or {}
    # busctl -j da cada valor como {"type": …, "data": …}.
    leer = lambda clave: (datos.get(clave) or {}).get("data")  # noqa: E731
    titulo, artistas = leer("xesam:title"), leer("xesam:artist") or []
    if not titulo:
        return _respuesta("Hay un reproductor abierto, pero no dice qué suena.")
    estado = "" if _propiedad(reproductor, "PlaybackStatus") == "Playing" else " (en pausa)"
    return _respuesta(f"«{titulo}»{' de ' + ', '.join(artistas) if artistas else ''}{estado}.")


CONSULTAS = {
    "hora": hora, "fecha": fecha, "anio": anio, "bateria": bateria, "version": version,
    "actualizaciones": actualizaciones, "espacio": espacio, "memoria": memoria, "wifi": wifi,
    "bluetooth": bluetooth, "volumen": volumen, "brillo": brillo, "energia": energia,
    "encendido": encendido, "equipo": equipo, "sonando": sonando,
}
