from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

from . import consultas, piloto, sistema
from .sistema import Resultado


CENDRASSOS_INSTANCIAS = (
    "https://icendrassos.figueres.social/sol%C2%B7licituds-instancies/"
)

# Whisper transcribe «Zenith» como lo oye: «cenit», «zenit», «senit».
NOMBRES = ("zenith", "cenit")

NUMEROS = {
    "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
    "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "quince": 15, "veinte": 20,
    "veinticinco": 25, "treinta": 30, "cuarenta": 40, "cincuenta": 50,
    "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90, "cien": 100,
}
# «un»/«una» quedan fuera: en «baja el brillo un 20 %» son artículo, no cantidad.
NUMERO = re.compile(r"\b(" + "|".join(n for n in NUMEROS if n not in ("un", "una")) + r")\b")
UNIDADES = {"segundo": 1, "minuto": 60, "hora": 3600}
# Lo que sobra al principio de un recordatorio una vez quitada la orden y la
# hora: «recuérdame que llame a…», «crea un recordatorio para comprar…».
LIGADURAS = {"crea", "crear", "pon", "ponme", "haz", "hazme", "un", "una", "que", "de", "para", "a", "me"}


def _plano(texto: str) -> str:
    # Una letra por letra: los índices valen también sobre el texto original,
    # que es de donde se saca lo que hay que recordar, con sus tildes.
    return texto.lower().translate(str.maketrans("áéíóúüñ·", "aeiouun-"))


def _normalizar(texto: str) -> str:
    return " ".join(_plano(texto).split())


def _sin_vocativo(texto: str) -> str:
    """Quita «Zenith,» del principio para que «Cenit, baja el brillo» valga."""
    palabras = texto.split(maxsplit=1)
    if not palabras:
        return texto
    primera = _plano(palabras[0].strip(",.:;¡!¿?"))
    if any(SequenceMatcher(None, primera, nombre).ratio() >= 0.7 for nombre in NOMBRES):
        return palabras[1] if len(palabras) > 1 else ""
    return texto


def _url_explicita(texto: str) -> str | None:
    coincidencia = re.search(r"https?://[^\s]+", texto, re.IGNORECASE)
    if coincidencia:
        return coincidencia.group(0).rstrip(".,;)")
    return None


def _menciona_cendrassos(texto: str) -> bool:
    return any(
        SequenceMatcher(None, palabra, "cendrassos").ratio() >= 0.62
        for palabra in texto.split()
    )


def _recordatorio(texto: str) -> tuple[str, object] | None:
    plano = _plano(texto)
    orden = re.search(r"\b(?:recuerdame|recordatorio|avisame)\b", plano)
    if orden is None or OTRA_ORDEN.search(plano):
        return None

    relativo = re.search(
        r"\b(?:en|dentro de|de)\s+(media|\d+|" + "|".join(NUMEROS) + r")\s+(segundo|minuto|min|hora)s?\b"
        r"(?:\s+y\s+(cuarto|media))?",
        plano,
    )
    if relativo:
        cantidad, unidad, fraccion = relativo.groups()
        unidad = "minuto" if unidad == "min" else unidad
        if cantidad == "media":
            segundos = UNIDADES[unidad] // 2
        else:
            segundos = int(NUMEROS.get(cantidad, cantidad)) * UNIDADES[unidad]
        if fraccion:
            segundos += UNIDADES[unidad] // (4 if fraccion == "cuarto" else 2)
        cuando = relativo
    else:
        absoluto = re.search(r"\ba las (\d{1,2})(?::(\d{2}))?\b", plano)
        if absoluto is None:
            return "mensaje", "¿Para cuándo? Dime «en 10 minutos» o «a las 17:30»."
        hora, minuto = int(absoluto[1]), int(absoluto[2] or 0)
        if hora > 23 or minuto > 59:
            return "mensaje", "Esa hora no es válida."
        ahora = datetime.now()
        objetivo = ahora.replace(hour=hora, minute=minuto, second=0, microsecond=0)
        if objetivo <= ahora:
            objetivo += timedelta(days=1)
        segundos = int((objetivo - ahora).total_seconds())
        cuando = absoluto

    resto = texto
    for inicio, fin in sorted((orden.span(), cuando.span()), reverse=True):
        resto = resto[:inicio] + " " + resto[fin:]
    palabras = resto.split()
    while palabras and _plano(palabras[0].strip(".,;:")) in LIGADURAS:
        palabras.pop(0)
    cuerpo = " ".join(palabras).strip(" .,;:") or "Recordatorio"
    return "recordatorio", (max(1, segundos), cuerpo)


def _no_molestar(texto: str) -> tuple[str, object] | None:
    plano = _plano(texto)
    if DOBLE.search(plano) or not re.search(r"\bno molest", plano):
        return None
    quitar = re.search(r"\b(?:quita|quitar|desactiva|desactivar|apaga|apagar|deja de)\b|\bsal de\b", plano)
    return "no_molestar", quitar is None


# «al 70», «a 20», «hasta el 40»: el nivel final, aunque haya verbo de
# dirección. Sin esto «sube el brillo al 70» subía 70 puntos (del 30 % al
# 100 %) y «baja el volumen al 20» bajaba 20; existía ya en ab220e1.
OBJETIVO = re.compile(r"\b(?:al|a|hasta(?: el)?)\s+(?:(\d{1,3})\b|" + NUMERO.pattern + ")")


def _objetivo(plano: str) -> int | None:
    nivel = OBJETIVO.search(plano)
    if nivel is None:
        return None
    return int(nivel[1]) if nivel[1] else NUMEROS[nivel[2]]


def _cantidad(plano: str) -> int | None:
    cifra = re.search(r"\b(\d{1,3})\b", plano)
    if cifra:
        return int(cifra[1])
    palabra = NUMERO.search(plano)
    return NUMEROS[palabra[1]] if palabra else None


# Las reglas siguientes ceden al modelo cualquier frase con «y»: «baja el
# volumen y apaga el wifi» son dos órdenes, y una regla solo haría la primera.
# También «i» y «and»: con solo «y», «Activa la wifi i el Bluetooth» encendía
# el wifi y se olvidaba del Bluetooth (ZenithBench, ciclo 0, en CA y EN). Y una
# coma seguida de otro verbo: «pon el brillo al 20, recuérdame…».
VERBOS_ORDEN = (r"(?:sube|subir|subele|baja|bajar|bajale|pon|ponme|activa|activar|quita|quitar|apaga|apagar"
                r"|enciende|encender|cambia|abre|abreme|recuerdame|avisame|silencia|busca|buscame)\b")
# El texto de un recordatorio y el nombre de un archivo pueden llevar «y»
# («que compre pan y leche»), así que esas reglas no ceden ante cualquier «y»,
# solo cuando la sigue otro verbo de orden. «silencia y recuérdame en 5
# minutos que vuelva» se quedaba en un recordatorio con texto «silencia y que
# vuelva» y sin silenciar.
OTRA_ORDEN = re.compile(r"(?:\b(?:y|i|and)\b|,)\s+(?:(?:luego|despues|tambien)\s+)?" + VERBOS_ORDEN)
DOBLE = re.compile(r"\b(?:y|i|and)\b|" + OTRA_ORDEN.pattern)
# Con solo «brillo», una orden de brillo que Whisper escribió de otra forma
# acababa en el modelo, que a veces contesta que no puede. Las variantes que
# confunde al oír y «la luz de la pantalla» se resuelven aquí, al momento.
BRILLO = re.compile(r"\b(?:brillos?|brilo|brio|brilla|brillantes?)\b|\bluz\b.*\bpantalla\b|\bpantalla\b.*\bluz\b")


def _brillo(texto: str) -> tuple[str, object] | None:
    plano = _plano(texto)
    if DOBLE.search(plano) or not BRILLO.search(plano):
        return None
    if re.search(r"\b(?:maximo|tope)\b", plano):
        return "brillo", ("abs", 100)
    if re.search(r"\bminimo\b", plano):
        return "brillo", ("abs", 0)
    if re.search(r"\bmitad\b", plano):
        return "brillo", ("abs", 50)
    if (nivel := _objetivo(plano)) is not None:
        return "brillo", ("abs", min(nivel, 100))
    cantidad = _cantidad(plano)
    if re.search(r"\b(?:sube|subir|aumenta|aumentar|incrementa|mas)\b", plano):
        return "brillo", ("rel", cantidad or 10)
    if re.search(r"\b(?:baja|bajar|reduce|reducir|disminuye|menos|oscurece)\b", plano):
        return "brillo", ("rel", -(cantidad or 10))
    if cantidad is not None:
        return "brillo", ("abs", min(cantidad, 100))
    return None


VOLUMEN = re.compile(r"\b(?:volumen|sonido|audio|musica)\b")


def _volumen(texto: str) -> tuple[str, object] | None:
    plano = _normalizar(texto)
    if DOBLE.search(plano) or "notificacion" in plano:
        return None
    if re.search(r"\b(?:desmutea|quita (?:el )?(?:silencio|mute)|(?:activa|pon|enciende|devuelve(?:me)?) (?:otra vez )?el (?:sonido|audio))\b"
                 r"|\bvuelve a poner el sonido\b|\bdeja de estar en silencio\b", plano):
        return "silencio", False
    if re.search(r"\b(?:silencia|silencio|mutea|mute)\b|\b(?:quita|apaga) el (?:sonido|audio)\b", plano):
        return "silencio", True
    if not VOLUMEN.search(plano):
        return None
    if re.search(r"\b(?:maximo|tope)\b|\bque se pueda\b", plano):
        return "volumen", ("abs", 100)
    if re.search(r"\bminimo\b", plano):
        return "volumen", ("abs", 0)
    if re.search(r"\bmitad\b", plano):
        return "volumen", ("abs", 50)
    if (nivel := _objetivo(plano)) is not None:
        return "volumen", ("abs", min(nivel, 100))
    cantidad = _cantidad(plano)
    if re.search(r"\b(?:sube|subir|subele|aumenta|aumentar|mas alt[oa]|mas fuerte)\b", plano):
        return "volumen", ("rel", cantidad or 10)
    if re.search(r"\b(?:baja|bajar|bajale|reduce|reducir|mas baj[oa]|menos)\b", plano):
        return "volumen", ("rel", -(cantidad or 10))
    if cantidad is not None:
        return "volumen", ("abs", min(cantidad, 100))
    return None


RADIOS = (
    ("avion", re.compile(r"\bavion\b")),
    ("wifi", re.compile(r"\b(?:wifi|wi-fi|guifi)\b")),
    ("bluetooth", re.compile(r"\b(?:bluetooth|blutu|bluetu)\b")),
)


def _radio(texto: str) -> tuple[str, object] | None:
    plano = _normalizar(texto)
    if DOBLE.search(plano):
        return None
    dispositivo = next((nombre for nombre, patron in RADIOS if patron.search(plano)), None)
    if dispositivo is None:
        return None
    if re.search(r"\b(?:apaga|apagar|desactiva|desactivar|desconecta|quita|quitar)\b|\bsal de\b", plano):
        return "radio", (dispositivo, False)
    if re.search(r"\b(?:enciende|encender|activa|activar|conecta|conectar|pon|ponme)\b", plano) or plano.startswith("modo avion"):
        return "radio", (dispositivo, True)
    return None


def _energia(texto: str) -> tuple[str, object] | None:
    plano = _normalizar(texto)
    if DOBLE.search(plano):
        return None
    if re.search(r"\b(?:quita|desactiva|sal de)\b.*\bahorro\b", plano) or re.search(r"\b(?:equilibrado|modo normal)\b", plano):
        return "energia", "equilibrado"
    if re.search(r"\bahorro\b|\bahorra (?:bateria|energia)\b", plano):
        return "energia", "ahorro"
    if re.search(r"\b(?:modo|perfil|maximo|alto) rendimiento\b", plano):
        return "energia", "rendimiento"
    return None


# «busca el archivo X», «encuéntrame la carpeta que se llama X», «dónde está el documento X».
ARCHIVO = re.compile(
    r"\b(?:busca(?:me)?|encuentra(?:me)?|localiza|donde (?:esta|tengo))\s+(?:(?:el|la|un|una|mi|mis)\s+)?"
    r"(?:archivos?|ficheros?|carpetas?|documentos?|directorios?)\s+(?:(?:llamad[oa]s?|que se llaman?|de nombre)\s+)?(.+)$"
)


def _archivo(texto: str) -> tuple[str, object] | None:
    plano = _plano(texto)
    coincidencia = ARCHIVO.search(plano)
    if coincidencia is None or OTRA_ORDEN.search(plano):
        return None
    # Los índices valen sobre el texto original (_plano es letra por letra), así
    # el nombre conserva mayúsculas y tildes: «BookOS-HIG», no «bookos-hig».
    nombre = texto[coincidencia.start(1):].strip(" .,;:¿?¡!\"'«»")
    return ("archivo", nombre) if nombre else None


# Las webs propias no se dejan al modelo: Zenith 1.7B abría bookos.com, y la
# oficial es bookos.es (la que enlaza Bookos-web en todas sus páginas).
SITIOS = {
    "bookos": "https://bookos.es/",
    "cendrassos": "https://cendrassos.net/",
    "youtube": "https://www.youtube.com/",
    "gmail": "https://mail.google.com/",
    "drive": "https://drive.google.com/",
}


# «abre X en Y» / «con Y». Y son una o dos palabras al final («bloc de notas» son tres
# pero «notas» basta). Lo demás es lo que se abre.
EN_APP = re.compile(r"^(?:abre|abreme|abrir|pon|ponme|ensename)\s+(.+?)\s+(?:en|con)\s+(?:(?:el|la|los|las)\s+)?((?:bloc de )?[\w.+-]+(?:\s[\w.+-]+)?)$")
# Solo terminaciones de web habituales: «HIG-IA.md» y «escena.py» también parecen
# dominios (Moldavia, Paraguay) y son archivos.
DOMINIO = re.compile(r"^[\w-]+(?:\.[\w-]+)*\.(?:com|es|org|net|io|dev|gov|gob|edu|app|eu|info|tv|cat|me|uk|de|fr|it)(?:/\S*)?$")
# Así escriben Whisper y Nemotron «BookOS» cuando lo oyen. «muchos» queda fuera
# aunque también salió: es una palabra corriente.
VARIANTES_BOOKOS = re.compile(r"\b(?:book ?os|bu(?:c|k|ck)os|wu(?:c|k)os|vu(?:c|k)os|bo(?:c|k)os|mucos)\b")
PREFIJO_WEB = re.compile(r"^(?:la\s+)?(?:web|pagina(?:\s+web)?)\s+(?:de\s+(?:la\s+|el\s+)?)?")
PREFIJO_ARCHIVO = re.compile(r"^(?:el|la|mi)?\s*(?:archivo|fichero|documento|carpeta)\s+(?:llamad[oa]\s+)?")


def _en_app(texto: str, sitios: dict[str, str]) -> tuple[str, object] | None:
    plano = _plano(texto).strip(" .,;:!?¡¿")
    coincidencia = EN_APP.match(plano)
    if coincidencia is None:
        return None
    app = " ".join(coincidencia[2].split())
    if not (app in _alias() or app in _lanzadores()):
        # «abre la web en un rato», «pon la música en alto»: no hay app, no es esta regla.
        return None
    destino = texto[coincidencia.start(1):coincidencia.end(1)].strip(" \"'«»")
    plano_destino = coincidencia[1]
    if url := _url_explicita(destino):
        return "abrir_en", (("url", url), app)
    es_web = PREFIJO_WEB.match(plano_destino)
    sitio = VARIANTES_BOOKOS.sub("bookos", plano_destino[es_web.end():] if es_web else plano_destino)
    if sitio in sitios:
        return "abrir_en", (("url", sitios[sitio]), app)
    if DOMINIO.match(sitio):
        return "abrir_en", (("url", f"https://{sitio}"), app)
    if es_web:
        # Una web que no está en la tabla: decidir su dirección es cosa del modelo.
        return None
    archivo = PREFIJO_ARCHIVO.match(plano_destino)
    nombre = destino[archivo.end():] if archivo else destino
    return "abrir_en", (("archivo", nombre), app)


# Preguntas sobre el equipo. Van antes que las órdenes, pero una frase con verbo
# de acción no es pregunta: «pon el volumen al 30» actúa, «¿a cuánto está el volumen?» no.
ACCION = re.compile(r"\b" + VERBOS_ORDEN)
PREGUNTAS = (
    ("hora", r"\b(?:que|dime la) hora\b"),
    ("anio", r"\b(?:que|en que) ano\b"),
    ("fecha", r"\bque (?:dia|fecha)\b|\ba que (?:dia )?estamos\b|\bdime la fecha\b"),
    ("bateria", r"\bbateria\b"),
    ("actualizaciones", r"\bactualizacion(?:es)?\b"),
    ("version", r"\bversion\b"),
    ("espacio", r"\b(?:espacio|disco)\b"),
    ("memoria", r"\b(?:memoria|ram)\b"),
    ("bluetooth", r"\b(?:bluetooth|blutu)\b"),
    ("wifi", r"\b(?:wifi|red|internet)\b"),
    ("volumen", r"\b(?:volumen|sonido)\b"),
    ("brillo", r"\bbrillo\b"),
    ("energia", r"\bperfil\b|\bmodo de energia\b"),
    ("encendido", r"\bencendid[oa]\b"),
    ("sonando", r"\b(?:suena|sonando|escuchando)\b|\bque cancion\b"),
    ("equipo", r"\b(?:como se llama|nombre de)\b.*\b(?:equipo|ordenador|portatil)\b|\bque (?:nucleo|kernel)\b"),
)
# Sin una de estas, «batería» o «wifi» sueltos son órdenes a medias, no preguntas.
INTERROGATIVO = re.compile(r"\b(?:que|cuanto|cuanta|cuantas|cuantos|como|cual|cuales|dime|hay|tengo|tienes|queda|quedan"
                           r"|nivel|estoy|esta|llevo|lleva|a cuanto)\b|\?")


def _consulta(texto: str) -> tuple[str, object] | None:
    plano = _normalizar(texto)
    if ACCION.search(plano) or not INTERROGATIVO.search(plano + ("?" if "?" in texto else "")):
        return None
    # «ahorro de batería» es el perfil de energía, no una pregunta por la batería.
    if "ahorr" in plano:
        return None
    for nombre, patron in PREGUNTAS:
        if re.search(patron, plano):
            return "consulta", nombre
    return None


QUITAR = re.compile(r"\b(?:quita|quitar|desactiva|desactivar|apaga|apagar|sal de)\b")


def _escritorio(texto: str) -> tuple[str, object] | None:
    """Tema, accesibilidad, bloqueo, suspensión y captura."""
    plano = _normalizar(texto)
    if DOBLE.search(plano):
        return None
    tema = re.search(r"\b(?:modo|tema|colores?)\s+(?:a\s+)?(oscuro|negro|noche|claro|dia|automatico|auto)\b", plano)
    if tema:
        valor = {"oscuro": "oscuro", "negro": "oscuro", "noche": "oscuro", "claro": "claro", "dia": "claro"}.get(tema[1], "automatico")
        return "apariencia", ("tema", valor)
    if re.search(r"\bluz nocturna\b|\bfiltro de luz azul\b", plano):
        return "apariencia", ("luz_nocturna", "no" if QUITAR.search(plano) else "si")
    if re.search(r"\balto contraste\b", plano):
        return "apariencia", ("alto_contraste", not QUITAR.search(plano))
    if re.search(r"\b(?:animaciones|efectos)\b", plano):
        if re.search(r"\b(?:reduce|reducir|reducidas?|menos|quita|quitar|desactiva|sin)\b", plano):
            return "apariencia", ("efectos", "reducidos")
        if re.search(r"\b(?:completas?|todas|activa|vuelve|pon)\b", plano):
            return "apariencia", ("efectos", "completos")
    if re.search(r"^bloquea(?:lo|r)?$|\bbloquea(?:r)?\b.*\b(?:pantalla|portatil|ordenador|equipo|sesion)\b", plano):
        return "energia_escritorio", "Lock"
    if re.search(r"^(?:suspende(?:lo)?|a dormir)$|\b(?:suspende|suspender|duerme|pon a dormir)\b.*\b(?:portatil|ordenador|equipo)\b", plano):
        return "energia_escritorio", "Suspend"
    if re.search(r"\bcaptura(?: de pantalla)?\b|\bpantallazo\b", plano) and not re.search(r"\babre\b", plano):
        return "captura", None
    return None


def _musica(texto: str) -> tuple[str, object] | None:
    plano = _normalizar(texto)
    if DOBLE.search(plano):
        return None
    if re.search(r"\b(?:siguiente|pasa(?:la)?|salta(?:te)?)\b.*\b(?:cancion|tema|pista)\b|^siguiente$", plano):
        return "musica", "Next"
    if re.search(r"\b(?:anterior)\b.*\b(?:cancion|tema|pista)\b|\bcancion anterior\b|^anterior$", plano):
        return "musica", "Previous"
    if re.search(r"^(?:pausa|para|pausala|parala)$|\b(?:pausa|para|deten|pausala|parala)\b.*\b(?:musica|cancion|reproduccion|video)\b", plano):
        return "musica", "Pause"
    if re.search(r"^(?:reanuda|continua|sigue|play)$|\b(?:reanuda|continua|sigue con|vuelve a poner)\b.*\b(?:musica|cancion|reproduccion|video)\b", plano):
        return "musica", "Play"
    return None


def interpretar(texto: str) -> tuple[str, object] | None:
    texto = _sin_vocativo(texto)
    normalizado = _normalizar(texto)
    if en_app := _en_app(texto, SITIOS):
        return en_app
    if consulta := _consulta(texto):
        return consulta
    for regla in (_escritorio, _musica):
        if accion := regla(texto):
            return accion
    url = _url_explicita(texto)
    if url:
        return "url", url

    for regla in (_archivo, _recordatorio, _no_molestar, _brillo, _volumen, _radio, _energia):
        accion = regla(texto)
        if accion:
            return accion

    if _menciona_cendrassos(normalizado) and any(
        palabra in normalizado
        for palabra in ("instancia", "instancies", "solicitud", "solicituds")
    ):
        return "url", CENDRASSOS_INSTANCIAS

    normalizado = VARIANTES_BOOKOS.sub("bookos", normalizado)
    if any(verbo in normalizado for verbo in ("abre", "abrir", "entra", "ve a", "llevame")):
        for nombre, destino in SITIOS.items():
            # Suelto: «abre bookos-explorer» es una aplicación, no la web.
            if re.search(rf"\b{nombre}\b(?![-.\w])", normalizado):
                return "url", destino

    patron = re.search(
        r"\b(?:abre|abrir|inicia|iniciar|ejecuta|ejecutar)\s+"
        r"(?:(?:el|la|los|las|un|una)\s+)?(?:aplicacion\s+)?"
        r"(?:navegador\s+)?([\w.+-]+)",
        normalizado,
    )
    if patron:
        nombre = patron.group(1).rstrip(".")
        # Solo lo que se puede lanzar de verdad. «abre la web de apple» sacaba la
        # aplicación «web», «abre twitter» una que no existe y «abre github.com» un
        # dominio: con la regla delante, el modelo nunca veía esas órdenes. Un id
        # inverso (org.mozilla.firefox) sí es un lanzador; un dominio no.
        inverso = re.match(r"(?:org|com|io|net|dev)\.", nombre)
        if DOBLE.search(normalizado) or not (inverso or nombre in _alias() or nombre in _lanzadores()):
            return None
        return "aplicacion", nombre
    return None


def _abrir_url(url: str, navegador: str | None = None) -> Resultado:
    analizada = urlparse(url)
    if analizada.scheme not in {"http", "https"} or not analizada.netloc:
        return Resultado("La dirección web no es válida.", False)
    navegador = navegador or _navegador()
    ejecutable = shutil.which(navegador)
    if ejecutable is None:
        return Resultado(f"No encuentro el navegador «{navegador}».", False)
    subprocess.Popen(
        [ejecutable, "--new-tab", url],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return Resultado(f"He abierto {analizada.netloc}.", True)


def _carpetas_lanzadores() -> list[Path]:
    return [
        Path.home() / ".local/share/applications",
        Path("/usr/local/share/applications"),
        Path("/usr/share/applications"),
    ]


def _ejecutable_de(escritorio: str) -> str | None:
    """El programa del primer Exec= de un .desktop, sin %u ni argumentos.

    Ruta absoluta cuando el .desktop la da: el servicio de Zenith no tiene
    ~/.local/bin en el PATH, y ahí vive el lanzador de Aether.
    """
    for carpeta in _carpetas_lanzadores():
        fichero = carpeta / escritorio
        if not fichero.is_file():
            continue
        for linea in fichero.read_text(errors="replace").splitlines():
            if linea.startswith("Exec="):
                partes = [p for p in shlex.split(linea[5:]) if p != "env" and "=" not in p]
                return partes[0] if partes else None
        return None
    return None


def _navegador() -> str:
    """BOOKOS_ASSISTANT_BROWSER, o el navegador predeterminado del sistema (Aether en BookOS).

    Se lee mimeapps.list, que es lo que consulta xdg-mime, en vez de lanzar
    xdg-mime: esto corre en cada orden y un proceso por orden sobraba.
    """
    if elegido := os.environ.get("BOOKOS_ASSISTANT_BROWSER"):
        return elegido
    configuracion = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    for lista in (configuracion / "mimeapps.list", Path("/usr/share/applications/mimeapps.list")):
        try:
            lineas = lista.read_text(errors="replace").splitlines()
        except OSError:
            continue
        seccion = ""
        for linea in lineas:
            if linea.startswith("["):
                seccion = linea.strip()
            elif seccion == "[Default Applications]" and linea.startswith("x-scheme-handler/https="):
                escritorio = linea.split("=", 1)[1].split(";")[0].strip()
                if escritorio and (ejecutable := _ejecutable_de(escritorio)):
                    return ejecutable
    return "firefox"


def _lanzadores() -> dict[str, str]:
    encontrados: dict[str, str] = {}
    for ruta in _carpetas_lanzadores():
        if not ruta.is_dir():
            continue
        for escritorio in ruta.glob("*.desktop"):
            nombre = escritorio.stem.lower()
            encontrados.setdefault(nombre, escritorio.stem)
            try:
                for linea in escritorio.read_text(errors="replace").splitlines():
                    if linea.startswith("Name="):
                        encontrados.setdefault(_normalizar(linea[5:]), escritorio.stem)
                        break
            except OSError:
                continue
    return encontrados


def _alias() -> dict[str, str]:
    return {
        "navegador": _navegador(),
        "aether": _ejecutable_de("bookos-browser.desktop") or "bookos-browser",
        "firefox": "firefox",
        "terminal": os.environ.get("BOOKOS_TERMINAL", "konsole"),
        "konsole": "konsole",
        "archivos": "bookos-explorer",
        "explorador": "bookos-explorer",
        "ajustes": "bookos-settings",
        "notas": "bookos-notepad",
        "bloc de notas": "bookos-notepad",
    }


def _abrir_aplicacion(nombre: str) -> Resultado:
    orden = _alias().get(nombre)
    if orden:
        partes = shlex.split(orden)
        ejecutable = shutil.which(partes[0])
        if ejecutable:
            subprocess.Popen(
                [ejecutable, *partes[1:]],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return Resultado(f"He abierto {nombre}.", True)

    lanzador = _lanzadores().get(nombre)
    gtk_launch = shutil.which("gtk-launch")
    if lanzador and gtk_launch:
        subprocess.Popen(
            [gtk_launch, lanzador],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return Resultado(f"He abierto {nombre}.", True)
    return Resultado(f"No encuentro una aplicación llamada «{nombre}».", False)


def _es_oculta(ruta: Path, casa: Path) -> bool:
    return any(parte.startswith(".") for parte in ruta.relative_to(casa).parts)


def _encontrar(nombre: str) -> tuple[Path | None, int, str | None]:
    """El mejor archivo o carpeta de la carpeta personal, cuántos más hay, o el motivo del fallo.

    Usa el índice local de plocate: nada sale del equipo. Respondió en 6 ms; a
    cambio, su índice se rehace una vez al día y un archivo de hoy puede no
    aparecer todavía. Las carpetas ocultas (cachés, perfiles del navegador) se
    descartan: allí salían copias y restos que nadie busca por nombre.
    """
    plocate = shutil.which("plocate") or shutil.which("locate")
    if plocate is None:
        return None, 0, "No puedo buscar archivos: falta plocate en el sistema."
    casa = Path.home()
    try:
        salida = subprocess.run(
            [plocate, "-i", "-b", "-l", "2000", "--", nombre],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        return None, 0, f"No pude buscar el archivo: {error}"
    candidatos = [
        ruta for ruta in map(Path, salida.splitlines())
        if ruta.is_relative_to(casa) and ruta != casa and not _es_oculta(ruta, casa) and ruta.exists()
    ]
    if not candidatos:
        return None, 0, (f"No encuentro «{nombre}» en tu carpeta personal. "
                         "Si lo has creado hoy, puede que aún no esté en el índice.")
    buscado = _normalizar(nombre)
    # Primero el nombre exacto, después el que empieza igual, y a igualdad la ruta más corta.
    mejor = min(candidatos, key=lambda ruta: (
        _normalizar(ruta.name) != buscado and _normalizar(ruta.stem) != buscado,
        not _normalizar(ruta.name).startswith(buscado),
        len(ruta.parts),
    ))
    return mejor, len(candidatos) - 1, None


def buscar_archivo(nombre: str) -> Resultado:
    """Lo encuentra y lo abre en el Explorador: con un archivo, su carpeta con él seleccionado."""
    mejor, otros, error = _encontrar(nombre)
    if mejor is None:
        return Resultado(error, False)
    explorador = shutil.which("bookos-explorer")
    if explorador is None:
        return Resultado(f"Está en {mejor}, pero no encuentro el Explorador.", False)
    subprocess.Popen([explorador, str(mejor)], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return Resultado(f"He abierto «{mejor.name}» en el Explorador"
                     + (f"; hay {otros} coincidencia{'s' if otros > 1 else ''} más." if otros else "."), True)


def _orden_de(app: str) -> list[str] | None:
    """Cómo lanzar una aplicación con un argumento detrás: su alias o su .desktop con gtk-launch."""
    if orden := _alias().get(app):
        partes = shlex.split(orden)
        ejecutable = shutil.which(partes[0])
        return [ejecutable, *partes[1:]] if ejecutable else None
    lanzador = _lanzadores().get(app)
    gtk_launch = shutil.which("gtk-launch")
    return [gtk_launch, lanzador] if lanzador and gtk_launch else None


def abrir_en(destino: tuple[str, str], app: str) -> Resultado:
    """«abre youtube en firefox», «abre HIG-IA.md en el bloc de notas»."""
    tipo, valor = destino
    orden = _orden_de(app)
    if orden is None:
        return Resultado(f"No encuentro una aplicación llamada «{app}».", False)
    if tipo == "url":
        argumento = valor
    else:
        ruta, _, error = _encontrar(valor)
        if ruta is None:
            return Resultado(error, False)
        argumento = str(ruta)
    subprocess.Popen([*orden, argumento], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    nombre = urlparse(argumento).netloc if tipo == "url" else Path(argumento).name
    return Resultado(f"He abierto {nombre} en {app}.", True)


def _agente_externo(texto: str) -> Resultado | None:
    plantilla = os.environ.get("BOOKOS_AGENT_COMMAND")
    if not plantilla:
        return None
    orden = [parte.replace("{texto}", texto) for parte in shlex.split(plantilla)]
    try:
        proceso = subprocess.run(
            orden,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        respuesta = json.loads(proceso.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        return Resultado(f"El agente configurado ha fallado: {error}", False)
    tipo = respuesta.get("tipo")
    valor = respuesta.get("valor")
    if tipo == "url" and isinstance(valor, str):
        return _abrir_url(valor)
    if tipo == "aplicacion" and isinstance(valor, str):
        return _abrir_aplicacion(_normalizar(valor))
    mensaje = respuesta.get("mensaje")
    if isinstance(mensaje, str) and mensaje:
        return Resultado(mensaje, False)
    return Resultado("El agente devolvió una acción que BookOS no admite.", False)


def _respuesta_piloto(texto: str, vigente) -> Resultado:
    return Resultado(piloto.responder(texto, vigente) or "No puedo verificarlo. / I can’t verify that.", False)


def ejecutar(texto: str, *, simular: bool = False, vigente=lambda: True) -> Resultado:
    """La simulación solo clasifica reglas locales; nunca despacha ni delega."""
    modo = piloto.modo()
    # Bench/ensayo sin efectos: ni siquiera clasificar una orden como acción.
    # No recurrir al agente de herramientas cuando el candidato se abstiene.
    if not simular and modo == "solo-texto":
        return _respuesta_piloto(texto, vigente)
    accion = interpretar(texto)
    if simular:
        if accion is None:
            return Resultado("Simulación: ninguna regla local coincide; no se consultó al modelo.", False)
        tipo, valor = accion
        if tipo == "mensaje":
            return Resultado(f"Simulación: {valor}", False)
        return Resultado(f"Simulación: {tipo} {valor!r}. No se ejecutó ninguna acción.", False)
    if accion is None:
        if modo == "1":
            return _respuesta_piloto(texto, vigente)
        externa = _agente_externo(texto)
        if externa is not None:
            return externa
        # Aquí y no arriba: agente importa este módulo.
        from . import agente

        con_modelo = agente.ejecutar(texto)
        if con_modelo is not None:
            return con_modelo
        return Resultado(
            "Todavía no sé hacer eso. Puedo decirte la hora, la batería o la versión de BookOS, "
            "abrir aplicaciones, páginas web y buscar archivos, "
            "cambiar el brillo y el volumen, el wifi, el bluetooth, el modo avión, "
            "el perfil de energía, activar No molestar y crear recordatorios.",
            False,
        )
    tipo, valor = accion
    if tipo == "url":
        return _abrir_url(valor)
    if tipo == "brillo":
        return sistema.ajustar_brillo(*valor)
    if tipo == "no_molestar":
        return sistema.no_molestar(valor)
    if tipo == "recordatorio":
        return sistema.recordatorio(*valor)
    if tipo == "apariencia":
        return sistema.apariencia(*valor)
    if tipo == "energia_escritorio":
        return sistema.energia_escritorio(valor)
    if tipo == "captura":
        return sistema.captura()
    if tipo == "musica":
        return sistema.musica(valor)
    if tipo == "consulta":
        return consultas.CONSULTAS[valor]()
    if tipo == "archivo":
        return buscar_archivo(valor)
    if tipo == "abrir_en":
        return abrir_en(*valor)
    if tipo == "volumen":
        return sistema.ajustar_volumen(*valor)
    if tipo == "silencio":
        return sistema.silenciar(valor)
    if tipo == "radio":
        return sistema.radio(*valor)
    if tipo == "energia":
        return sistema.perfil_energia(valor)
    if tipo == "mensaje":
        return Resultado(valor, False)
    return _abrir_aplicacion(valor)
