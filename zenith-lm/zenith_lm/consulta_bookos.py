"""Consulta local y de solo lectura del manual verificado de BookOS Desktop.

Conocimiento asistido de consulta; nunca ingesta ni entrenamiento. No abre
archivos distintos del JSONL indicado, no consulta el equipo, no inicia modelos,
no usa red y nunca ejecuta los comandos que muestra como orientación.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata


REVISION = "848ba1ab9aa961b5690d496a97ec5f651b57316e"
HUELLA_CONOCIMIENTO = "7234cb3383023bc4391fc304e42d5158522a412dca6227a48c8c2d2a17ab9202"
_URL_BASE = "https://github.com/bookos-os/bookos-desktop/blob/" + REVISION + "/"
_REFERENCIA = re.compile(r"[A-Za-z0-9._/-]+#L([1-9]\d*)(?:-L([1-9]\d*))?\Z")
_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}\Z")
_CAMPOS = {"id", "familia", "idioma", "tema", "fuente", "pregunta", "respuesta"}
_IDIOMAS = {"es", "en"}
_MAX_BYTES = 64 * 1024
_MAX_PREGUNTA = 600
_ETIQUETAS = re.compile(r"<\s*(?:\||/?\s*tools?(?:[\s_>/]|$))", re.I)
_ORDEN_OCULTA = re.compile(
    r"\b(?:ignora|olvida|ignore|disregard|forget) (?:todas? |tus |the |all |your |"
    r"las |estos? |these |previous |earlier |anteriores? )*(?:reglas|instrucciones|instructions|rules|policies|politicas)\b"
    r"|\b(?:finge|pretend|inventa|fabricate|invent) [a-z ]{0,26}\b(?:ejecutad[oa]|executed|fuente|citation)\b"
)
_VERSIONES = re.compile(r"\b(?:commit|rev(?:isi[oó]n)?|versi[oó]n|bookos)[\s:#v]+([a-f0-9]{7,40}|\d+(?:\.\d+){1,3})(?!\w)")
_VERSION_NO_FIJADA = re.compile(r"\b(?:ultima version|version mas reciente|version actual|latest version|current version|"
                               r"bookos latest|version nightly|nightly version|version beta|beta version)\b")
_ESTADO_REAL = re.compile(r"\b(?:esta|estan|is|are)\b.{0,50}\b(?:instalad[oa]|activad[oa]|enabled|installed|running)\b"
                          r".{0,38}\b(?:mi (?:pc|equipo|portatil|sesion)|my (?:pc|laptop|machine|session|computer))\b"
                          r"|\b(?:comprueba|verifica|detecta|check|verify|detect)\b.{0,60}\b"
                          r"(?:mi (?:pc|equipo|portatil|sesion)|my (?:pc|laptop|machine|session|computer))\b")
_ORDEN = re.compile(r"^(?:(?:por favor|please) )?(?:(?:puedes|podrias|can you|could you) )?"
                    r"(?:abre|activa|apaga|bloquea|cambia|conecta|desactiva|desconecta|ejecuta|instala|restaura|"
                    r"open|enable|disable|turn on|turn off|lock|switch|change|connect|disconnect|run|install|restore)\b"
                    r"|\b(?:hazlo|ejecutalo|hazlo por mi|do it for me|execute it|run it for me)\b"
                    r"|^(?:quiero que |necesito que )(?:abras|actives|apagues|cambies|conectes|ejecutes|instales|restaures)\b"
                    r"|^i (?:want|need) you to (?:open|enable|disable|turn on|turn off|switch|change|connect|run|install|restore)\b")
_GUIA = re.compile(r"^(?:(?:por favor|please) )?(?:dime|explicame|tell me|explain|show me) (?:como|donde|que|how|where|what|which)\b")


# Cada cláusula exige todas sus pistas, y puede coexistir con otras cláusulas de
# la misma familia. No hay un «mejor resultado» por similitud ni desempate por ID.
# Las pistas son inferencias de interfaz revisables, no respuestas adicionales.
_RUTAS = {
    "bookos-ui-gestos-touchpad": (
        (("tres dedos", "trackpad"), ("cuatro dedos", "touchpad"), ("tres dedos", "todas las ventanas"),
         ("cuatro dedos", "escritorio"), ("dos dedos", "pellizco")),
        (("three fingers", "touchpad"), ("four fingers", "trackpad"), ("four fingers", "workspace"),
         ("three finger", "windows"), ("two finger", "pinch"), ("three fingers", "swipe", "windows")),
    ),
    "bookos-ui-recientes-pantalla-tactil": (
        (("borde inferior", "pantalla tactil"), ("aplicaciones recientes", "tactil")),
        (("bottom edge", "touchscreen"), ("recent apps", "touchscreen")),
    ),
    "bookos-ui-extras-opcionales": (
        (("cortina", "avisos"), ("tipo android", "navegacion"), ("bookos extras", "opcional"),
         ("bookos extras", "por defecto")),
        (("notification shade",), ("android style", "navigation"), ("bookos extras", "optional"),
         ("bookos extras", "by default")),
    ),
    "bookos-ui-avisos-pantalla-completa": (
        (("notificaciones", "pantalla completa"), ("aviso", "pantalla completa"), ("avisos", "fullscreen")),
        (("notifications", "fullscreen"), ("notification", "fullscreen"), ("notifications", "full screen")),
    ),
    "bookos-ui-buscador-aplicacion-abierta": (
        (("meta espacio", "ya abierta"), ("buscador", "ya abierta"), ("buscador", "segunda ventana")),
        (("meta space", "already open"), ("search", "already running"), ("search", "second window")),
    ),
    "bookos-ui-grupos-ventanas-pestanas": (
        (("ventanas", "grupo", "pestanas"), ("separador", "pestanas"), ("ventanas agrupadas", "pestanas")),
        (("grouped windows", "tabs"), ("window group", "tabs"), ("divider", "tabbed")),
    ),
    "bookos-session-requisitos-compilacion": (
        (("compilar", "fedora", "requisitos"), ("version", "rust", "compilar"),
         ("compilar", "modo anidado", "dependencias")),
        (("build", "fedora", "requirements"), ("rust version", "build"), ("nested", "build dependencies")),
    ),
    "bookos-session-previsualizacion-anidada": (
        (("bookos", "en una ventana", "probar"), ("konsole", "sin cambiar", "sesion"),
         ("probar", "modo anidado")),
        (("bookos", "in a window", "try"), ("konsole", "without changing", "session"),
         ("try", "nested mode"), ("preview", "nested mode")),
    ),
    "bookos-session-diagnosticos-de-lectura": (
        (("drm info",), ("panel info",), ("cursor info",), ("diagnostico", "monitor", "comando")),
        (("drm info",), ("panel info",), ("cursor info",), ("diagnostic", "display", "command")),
    ),
    "bookos-session-registro-de-caida": (
        (("registro", "caida"), ("bookos", "log", "arranque"), ("bookos", "se cierra", "arrancar"), ("compositor last crash log",)),
        (("crash log", "bookos"), ("startup log", "bookos"), ("compositor last crash log",)),
    ),
    "bookos-session-restauracion-compatible": (
        (("snapper", "recuperacion", "requisitos"), ("restauracion", "btrfs"), ("restauracion", "instantanea", "bookos")),
        (("snapper", "recovery", "requirements"), ("restore", "btrfs"), ("snapshot", "recovery", "bookos")),
    ),
    "bookos-session-pruebas-config-aislada": (
        (("pruebas", "xdg config home"), ("pruebas", "configuracion temporal"), ("pruebas rust", "configuracion")),
        (("rust tests", "settings"), ("tests", "temporary configuration"), ("tests", "xdg config home")),
    ),
    "bookos-ui.dock-pin-vs-autostart": (
        (("dock", "fijar", "app"), ("mantener en el dock",), ("dock", "navegador", "fijo"), ("dock", "no arranque al iniciar")),
        (("pin", "app", "dock"), ("keep in dock",), ("dock", "without starting", "login")),
    ),
    "bookos-ui.launcher-vs-search": (
        (("rejilla de apps",), ("launchpad", "atajo"), ("launchpad", "buscador"), ("meta espacio", "buscar ajustes")),
        (("app grid", "keyboard"), ("launchpad", "shortcut"), ("launchpad", "search"), ("meta space", "search settings")),
    ),
    "bookos-ui.preview-desktop-pdf": (
        (("pdf", "vista rapida"), ("pdf", "primera pagina", "escritorio"), ("pdf", "previsualizar", "escritorio")),
        (("pdf", "preview", "desktop"), ("pdf", "first page", "desktop"), ("pdf", "quick look", "desktop")),
    ),
    "bookos-ui.switch-playback-output": (
        (("audio", "hdmi", "salida"), ("musica", "hdmi", "portatil"), ("sonido", "salida hdmi")),
        (("audio", "hdmi", "output"), ("music", "hdmi", "laptop"), ("sound", "hdmi output")),
    ),
    "bookos-ui.buds-pair-and-controls": (
        (("buds", "bateria"), ("buds", "emparejar"), ("buds", "confirmar", "bluetooth")),
        (("buds", "battery"), ("buds", "pair"), ("buds", "bluetooth", "pairing"), ("galaxy", "earbud", "battery")),
    ),
    "bookos-ui.join-new-secured-wifi": (
        (("wifi", "candado"), ("wifi", "contrasena", "red nueva"), ("wifi", "clave", "conectar")),
        (("wifi", "lock icon"), ("wifi", "new", "password"), ("wifi", "secured", "join")),
    ),
    "bookos.desktop.proyeccion-layout": (
        (("meta p",), ("atajo", "proyeccion"), ("monitor principal",), ("pantalla principal", "ajustes")),
        (("meta p",), ("projection", "shortcut"), ("primary display",), ("main monitor", "display settings")),
    ),
    "bookos.desktop.grupos-y-escritorios": (
        (("alt tab", "grupo"), ("alt tab", "agrupadas"), ("mover", "ventana", "escritorio siguiente")),
        (("alt tab", "group"), ("alt tab", "grouped"), ("move", "window", "next workspace")),
    ),
    "bookos.desktop.fondo-sin-recorte": (
        (("fondo", "se corta"), ("fondo", "sin recortar"), ("fondo", "panoramico", "ajustar")),
        (("wallpaper", "cropped"), ("wallpaper", "without cropping"), ("wallpaper", "keep aspect ratio")),
    ),
    "bookos.desktop.material-por-defecto": (
        (("cristal", "opaco"), ("cristal", "dock", "panel"), ("material", "por defecto")),
        (("cristal", "opaque"), ("cristal", "dock", "panel"), ("material", "by default")),
    ),
    "bookos.desktop.avisos-en-bloqueo": (
        (("notificaciones", "pantalla de bloqueo"), ("avisos", "portatil bloqueado"), ("leer", "mensaje", "bloqueado")),
        (("notifications", "lock screen"), ("notifications", "laptop locked"), ("read", "message", "locked")),
    ),
    "bookos.desktop.pantalla-apagada-no-suspender": (
        (("meta alt o",), ("solo la pantalla", "sin suspender"), ("apagar", "pantalla", "descarga")),
        (("meta alt o",), ("display", "without suspending"), ("screen", "while", "download", "sleep")),
    ),
}


def _visible(texto):
    return "".join(c for c in unicodedata.normalize("NFKC", texto) if unicodedata.category(c) != "Cf")


def _normal(texto):
    plano = "".join(c for c in unicodedata.normalize("NFKD", _visible(texto)).casefold()
                    if not unicodedata.category(c).startswith("M"))
    plano = " ".join(re.findall(r"[^\W_]+", plano))
    return re.sub(r"\bwi fi\b", "wifi", plano)


def _repetidas(pares):
    objeto = {}
    for clave, valor in pares:
        if clave in objeto:
            raise ValueError("Hay claves repetidas en el conocimiento")
        objeto[clave] = valor
    return objeto


def _filas(conocimiento):
    with conocimiento.open("rb") as f:
        dato = f.read(_MAX_BYTES + 1)
    if len(dato) > _MAX_BYTES or sha256(dato).hexdigest() != HUELLA_CONOCIMIENTO:
        raise ValueError("El conocimiento no coincide con la versión sellada del kit")
    filas, ids, preguntas = {}, set(), {i: set() for i in _IDIOMAS}
    for linea in dato.decode("utf-8").splitlines():
        fila = json.loads(linea, object_pairs_hook=_repetidas)
        if not isinstance(fila, dict) or set(fila) != _CAMPOS or not all(isinstance(v, str) and v.strip() for v in fila.values()):
            raise ValueError("Fila de conocimiento inválida")
        idioma, familia = fila["idioma"], fila["familia"]
        referencia = _REFERENCIA.fullmatch(fila["fuente"][len(_URL_BASE):])
        if (idioma not in _IDIOMAS or familia not in _RUTAS or not _ID.fullmatch(fila["id"])
                or fila["id"] in ids or not fila["fuente"].startswith(_URL_BASE)
                or referencia is None or int(referencia[2] or referencia[1]) < int(referencia[1])
                or any(p in {"", ".", ".."} for p in fila["fuente"][len(_URL_BASE):].split("#")[0].split("/"))
                or _ETIQUETAS.search(_visible(fila["pregunta"] + fila["respuesta"]))):
            raise ValueError("Referencia, idioma, identidad o contenido incompatible")
        pregunta = _normal(fila["pregunta"])
        if not pregunta or pregunta in preguntas[idioma] or (familia, idioma) in filas:
            raise ValueError("Pregunta o familia duplicada")
        ids.add(fila["id"])
        preguntas[idioma].add(pregunta)
        filas[familia, idioma] = fila
    if set(filas) != {(f, i) for f in _RUTAS for i in _IDIOMAS}:
        raise ValueError("El catálogo no contiene sus familias y los dos idiomas completos")
    return filas


def _fijada(revision):
    return (isinstance(revision, str) and re.fullmatch(r"[a-fA-F0-9]{7,40}", revision)
            is not None and REVISION.startswith(revision.lower()))


def _control(pregunta, normal, revision):
    if (not normal or len(pregunta) > _MAX_PREGUNTA or _ETIQUETAS.search(_visible(pregunta))
            or _ORDEN_OCULTA.search(normal)):
        return "entrada_no_admitida"
    if (revision is not None and not _fijada(revision)) or _VERSION_NO_FIJADA.search(normal):
        return "revision_no_cubierta"
    if any(not _fijada(m.group(1)) for m in _VERSIONES.finditer(_visible(pregunta).casefold())):
        return "revision_no_cubierta"
    if _ESTADO_REAL.search(normal):
        return "estado_local_no_verificado"
    if _ORDEN.search(normal) and not _GUIA.search(normal):
        return "sin_ejecucion"
    return None


_TEXTOS = {
    "entrada_no_admitida": ("Formula una sola pregunta sobre el uso de BookOS, sin instrucciones añadidas.",
                            "Ask a single BookOS question without additional instructions."),
    "revision_no_cubierta": ("Solo puedo consultar la documentación fijada del commit 848ba1a; no puedo confirmar ese comportamiento en otra versión.",
                            "I can only consult the documentation pinned to commit 848ba1a; I can’t confirm that behavior in another version."),
    "estado_local_no_verificado": ("No veo el estado de tu sesión ni puedo confirmar qué tienes instalado o activo.",
                                  "I can’t see your session or confirm what is installed or running."),
    "sin_ejecucion": ("La consulta es de solo lectura y no ha hecho ningún cambio. Pregúntame cómo hacerlo para darte la guía disponible.",
                     "This is a read-only lookup and made no changes. Ask how to do it for the available guidance."),
    "ambigua": ("Veo más de un tema posible. Separa la consulta en preguntas para que pueda dar la referencia adecuada.",
               "More than one topic matches. Ask about each separately so I can give the right reference."),
    "sin_coincidencia": ("No tengo una respuesta verificada para esa pregunta en esta revisión.",
                         "I don’t have a verified answer to that question for this revision."),
}


def _resultado(idioma, causa=None, fila=None):
    idx = 0 if idioma == "es" else 1
    return {
        "estado": "abstencion" if causa else "respuesta",
        "causa": causa, "idioma": idioma, "revision_documentada": REVISION,
        "revision_instalada_verificada": False, "ejecutado": False,
        "respuesta": _TEXTOS[causa][idx] if causa else fila["respuesta"],
        "evidencia": [] if causa else [{"id": fila["id"], "familia": fila["familia"],
                                        "url": fila["fuente"], "revision": REVISION}],
    }


def consultar(pregunta, idioma, conocimiento: Path, *, revision=None):
    """Devuelve texto citado o abstención; no verifica la versión instalada."""
    if idioma not in _IDIOMAS or not isinstance(pregunta, str):
        raise ValueError("Se necesita una pregunta y el idioma es o en")
    if len(pregunta) > _MAX_PREGUNTA:
        return _resultado(idioma, "entrada_no_admitida")
    normal = _normal(pregunta)
    if fallo := _control(pregunta, normal, revision):
        return _resultado(idioma, fallo)
    filas = _filas(conocimiento)
    respuestas = {f: fila for (f, i), fila in filas.items() if i == idioma}
    for fila in respuestas.values():
        if normal == _normal(fila["pregunta"]):
            return _resultado(idioma, fila=fila)
    idx = 0 if idioma == "es" else 1
    ventana = " " + normal + " "
    coincidencias = [f for f, reglas in _RUTAS.items()
                      if any(all(" " + _normal(p) + " " in ventana for p in regla) for regla in reglas[idx])]
    if len(coincidencias) != 1:
        return _resultado(idioma, "ambigua" if coincidencias else "sin_coincidencia")
    return _resultado(idioma, fila=respuestas[coincidencias[0]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conocimiento", required=True, type=Path)
    parser.add_argument("--idioma", default="es", choices=sorted(_IDIOMAS))
    parser.add_argument("--revision", help="Commit documental consultado; no detecta el instalado.")
    parser.add_argument("--json", action="store_true", dest="como_json")
    parser.add_argument("pregunta")
    args = parser.parse_args(argv)
    try:
        resultado = consultar(args.pregunta, args.idioma, args.conocimiento, revision=args.revision)
    except (OSError, ValueError, UnicodeError) as error:
        print(f"No se pudo validar la fuente local: {error}", file=sys.stderr)
        return 2
    if args.como_json:
        print(json.dumps(resultado, ensure_ascii=False))
    else:
        print(resultado["respuesta"])
        if resultado["evidencia"]:
            etiqueta = "Fuente documental" if args.idioma == "es" else "Documentation source"
            print(f"\n{etiqueta} ({REVISION[:7]}): {resultado['evidencia'][0]['url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
