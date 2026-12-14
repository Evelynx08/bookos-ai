#!/usr/bin/env python3
"""Genera el dataset de ajuste fino de Zenith a partir de plantillas.

Las etiquetas salen de la propia plantilla, no de otro modelo: así cada
ejemplo es correcto por construcción. Se probó antes el 4B como etiquetador
y en el banco falla 3 de 41, sobre todo con «silenciar»; copiaría esos fallos.

Cada ejemplo es un turno completo: orden, llamada(s), resultado simulado de
la herramienta y respuesta breve, para que el modelo aprenda también a
terminar sin repetir la llamada.

    python3 entrenamiento/generar_datos.py > entrenamiento/datos.jsonl
"""

from __future__ import annotations

import json
import random
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bookos_assistant.agente import HERRAMIENTAS, SISTEMA  # noqa: E402
from evaluar_modelo import CASOS  # noqa: E402

R = random.Random(20261116)

NUMEROS = {
    5: "cinco", 10: "diez", 15: "quince", 20: "veinte", 25: "veinticinco", 30: "treinta",
    40: "cuarenta", 50: "cincuenta", 60: "sesenta", 70: "setenta", 75: "setenta y cinco", 80: "ochenta", 90: "noventa",
}


def numero(n: int) -> str:
    # Whisper escribe a veces la cifra y a veces la palabra.
    return NUMEROS[n] if n in NUMEROS and R.random() < 0.4 else str(n)


def llamada(funcion: str, /, **args) -> dict:
    return {"type": "function", "function": {"name": funcion, "arguments": json.dumps(args, ensure_ascii=False)}}


def ejemplo(orden: str, llamadas: list[dict], resultados: list[str], respuesta: str) -> dict:
    mensajes = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": orden}]
    if llamadas:
        for i, c in enumerate(llamadas):
            c["id"] = f"c{i}"
        mensajes.append({"role": "assistant", "content": "", "tool_calls": llamadas})
        for c, r in zip(llamadas, resultados):
            mensajes.append({"role": "tool", "tool_call_id": c["id"], "content": r})
    mensajes.append({"role": "assistant", "content": respuesta})
    return {"messages": mensajes}


# Cada generador devuelve (orden, [llamadas], [resultados], respuesta).

def brillo():
    n = R.choice([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90])
    p = R.choice([5, 10, 15, 20, 30])
    opciones = [
        (f"{R.choice(['pon', 'deja', 'ajusta', 'cambia'])} el brillo {R.choice(['al', 'a'])} {numero(n)}{R.choice(['', ' por ciento', ' %'])}", {"porcentaje": n}),
        (f"brillo {R.choice(['al', 'a'])} {numero(n)}", {"porcentaje": n}),
        (f"{R.choice(['quiero', 'ponme'])} la pantalla al {numero(n)} por ciento de brillo", {"porcentaje": n}),
        (R.choice(["brillo al máximo", "pon el brillo a tope", "pantalla a tope de luz", "brillo al cien"]), {"porcentaje": 100}),
        (R.choice(["brillo al mínimo", "baja el brillo del todo", "pon la pantalla lo más oscura posible"]), {"porcentaje": 5}),
        (R.choice(["pon la pantalla a media luz", "brillo a la mitad", "deja el brillo por la mitad"]), {"porcentaje": 50}),
        (f"{R.choice(['sube', 'aumenta', 'súbeme'])} el brillo {numero(p)} puntos", {"cambio": p}),
        (f"{R.choice(['baja', 'reduce', 'bájame'])} el brillo {numero(p)} puntos", {"cambio": -p}),
        (f"{R.choice(['baja', 'bájame'])} {numero(p)} puntos el brillo", {"cambio": -p}),
        (R.choice(["sube el brillo", "sube un poco el brillo", "más brillo", "un poquito más de luz en la pantalla",
                   "no veo nada, sube la pantalla", "la pantalla está muy oscura"]), {"cambio": 10}),
        (R.choice(["baja el brillo", "baja un poco el brillo", "menos brillo", "la pantalla me deslumbra",
                   "hay demasiada luz en la pantalla", "bájale un pelín al brillo"]), {"cambio": -10}),
    ]
    orden, args = R.choice(opciones)
    final = args.get("porcentaje", R.choice([40, 50, 60]) + args.get("cambio", 0))
    final = max(5, min(100, final))
    return orden, [llamada("ajustar_brillo", **args)], [f"Brillo al {final} %."], f"Brillo al {final} %."


def volumen():
    n = R.choice([0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90])
    p = R.choice([5, 10, 15, 20, 30])
    palabra = R.choice(["volumen", "sonido", "audio"])
    opciones = [
        (f"{R.choice(['pon', 'deja', 'ajusta'])} el {palabra} {R.choice(['al', 'a'])} {numero(n) if n else 'cero'}", {"porcentaje": n}),
        (f"{palabra} al {numero(n) if n else 'cero'}{R.choice(['', ' por ciento'])}", {"porcentaje": n}),
        (R.choice(["volumen al máximo", "sube el volumen a tope", "pon la música a tope"]), {"porcentaje": 100}),
        (R.choice(["volumen a la mitad", "pon el sonido a la mitad"]), {"porcentaje": 50}),
        (f"{R.choice(['sube', 'aumenta', 'súbeme'])} el {palabra} {numero(p)} puntos", {"cambio": p}),
        (f"{R.choice(['baja', 'reduce', 'bájame'])} el {palabra} {numero(p)} puntos", {"cambio": -p}),
        (f"{R.choice(['baja', 'sube'])} {numero(p)} puntos el {palabra}", None),
        (R.choice(["sube el volumen", "más alto", "sube un poco la música", "no se oye nada, sube el sonido",
                   "ponlo más fuerte", "sube el audio"]), {"cambio": 10}),
        (R.choice(["baja el volumen", "más bajo", "baja un poco la música", "está muy alto",
                   "bájale al sonido", "baja el audio un poco"]), {"cambio": -10}),
    ]
    orden, args = R.choice(opciones)
    if args is None:
        args = {"cambio": p if orden.startswith("sube") else -p}
    final = args.get("porcentaje", R.choice([30, 40, 50]) + args.get("cambio", 0))
    final = max(0, min(100, final))
    return orden, [llamada("ajustar_volumen", **args)], [f"Volumen al {final} %."], f"Volumen al {final} %."


def silencio():
    if R.random() < 0.5:
        orden = R.choice(["silencia el ordenador", "silencio", "quita el sonido", "mutea el audio", "pon el portátil en silencio",
                          "silencia los altavoces", "que no suene nada", "apaga el sonido"])
        return orden, [llamada("silenciar", silenciado=True)], ["Sonido silenciado."], "Sonido silenciado."
    orden = R.choice(["vuelve a poner el sonido", "quita el silencio", "activa el sonido", "desmutea", "devuélveme el audio",
                      "enciende el sonido otra vez", "quita el mute"])
    return orden, [llamada("silenciar", silenciado=False)], ["Sonido activado."], "Sonido activado."


def molestar():
    if R.random() < 0.5:
        orden = R.choice(["activa el no molestar", "pon no molestar", "no quiero notificaciones", "que no me molesten",
                          "modo concentración", "silencia las notificaciones", "voy a una reunión, que no me lleguen avisos"])
        return orden, [llamada("no_molestar", activar=True)], ["No molestar activado."], "No molestar activado."
    orden = R.choice(["quita el no molestar", "desactiva no molestar", "ya puedes mostrarme las notificaciones",
                      "vuelve a enseñarme los avisos", "sal del modo no molestar", "ya he terminado la reunión, quita el no molestar"])
    return orden, [llamada("no_molestar", activar=False)], ["No molestar desactivado."], "No molestar desactivado."


TAREAS = ["sacar la ropa de la lavadora", "llamar a mamá", "mirar el horno", "tomar la pastilla", "regar las plantas",
          "enviar el correo a Marta", "apagar el fuego", "salir hacia el médico", "recoger a los niños", "beber agua",
          "revisar el pedido", "estirar las piernas", "mover el coche", "contestar a Javi", "preparar la cena"]


def recordatorio():
    tarea = R.choice(TAREAS)
    unidad, seg, texto_tiempo = R.choice([
        ("min", 60, None), ("min", 60, None), ("h", 3600, None), ("s", 1, None),
        ("media", 1800, "media hora"), ("cuarto", 900, "un cuarto de hora"), ("hora", 3600, "una hora"),
        ("horaymedia", 5400, "hora y media"),
    ])
    if texto_tiempo is None:
        n = {"min": R.choice([2, 5, 10, 15, 20, 25, 40, 45]), "h": R.choice([2, 3]), "s": R.choice([30, 45, 90])}[unidad]
        nombre = {"min": "minutos", "h": "horas", "s": "segundos"}[unidad]
        texto_tiempo = f"{numero(n) if n in NUMEROS else n} {nombre}"
        seg *= n
    plantilla = R.choice([
        "recuérdame {t} en {d}", "en {d} recuérdame {t}", "avísame en {d} de {t}", "dentro de {d} recuérdame {t}",
        "ponme un recordatorio para {t} en {d}", "recuérdame dentro de {d} que tengo que {t}",
    ])
    orden = plantilla.format(t=tarea, d=texto_tiempo)
    return (orden, [llamada("recordatorio", segundos=seg, texto=tarea)],
            [f"Te lo recordaré en {texto_tiempo}: {tarea}"], f"Te lo recordaré en {texto_tiempo}.")


APPS = {
    "firefox": ["firefox", "el navegador"], "calculadora": ["la calculadora"], "notas": ["el bloc de notas", "las notas"],
    "ajustes": ["los ajustes", "la configuración", "los ajustes del sistema"], "explorador": ["el explorador de archivos", "mis archivos", "el gestor de archivos"],
    "terminal": ["la terminal", "una consola"], "reloj": ["el reloj"], "reproductor": ["el reproductor", "la música"],
    "tienda": ["la tienda de aplicaciones", "la tienda"], "grabadora": ["la grabadora de voz"], "visor": ["el visor de imágenes", "las fotos"],
}


def aplicacion():
    nombre, frases = R.choice(list(APPS.items()))
    frase = R.choice(frases)
    orden = R.choice(["abre {a}", "ábreme {a}", "lanza {a}", "ponme {a}", "quiero usar {a}", "inicia {a}", "abre {a}, porfa"]).format(a=frase)
    return orden, [llamada("abrir_aplicacion", nombre=nombre)], [f"He abierto {nombre}."], f"He abierto {nombre}."


WEBS = {
    "apple": "https://www.apple.com", "google": "https://www.google.com", "amazon": "https://www.amazon.es",
    "wikipedia": "https://es.wikipedia.org", "youtube": "https://www.youtube.com", "netflix": "https://www.netflix.com",
    "el país": "https://elpais.com", "rtve": "https://www.rtve.es", "la agencia tributaria": "https://sede.agenciatributaria.gob.es",
    "la seguridad social": "https://www.seg-social.es", "el corte inglés": "https://www.elcorteingles.es",
    "github": "https://github.com", "samsung": "https://www.samsung.com/es", "spotify": "https://open.spotify.com",
    "twitch": "https://www.twitch.tv", "la dgt": "https://www.dgt.es", "aemet": "https://www.aemet.es",
    "idealista": "https://www.idealista.com", "wallapop": "https://es.wallapop.com", "renfe": "https://www.renfe.com",
}


def web():
    sitio, url = R.choice(list(WEBS.items()))
    orden = R.choice(["abre la web de {s}", "entra en la página de {s}", "llévame a {s}", "abre {s} en el navegador",
                      "quiero ir a la página de {s}", "ábreme la web oficial de {s}"]).format(s=sitio)
    dominio = url.split("//")[1].split("/")[0]
    return orden, [llamada("abrir_url", url=url)], [f"He abierto {dominio}."], f"He abierto {dominio}."


def energia():
    perfil, frases = R.choice([
        ("ahorro", ["pon el modo ahorro", "ahorra batería", "modo ahorro de energía", "me queda poca batería, ahorra",
                    "activa el ahorro de batería"]),
        ("equilibrado", ["pon el perfil equilibrado", "modo normal de energía", "vuelve al modo equilibrado", "quita el ahorro de batería"]),
        ("rendimiento", ["modo rendimiento", "pon el máximo rendimiento", "voy a jugar, dale toda la potencia",
                         "necesito que vaya rápido, modo rendimiento", "activa el alto rendimiento"]),
    ])
    return R.choice(frases), [llamada("perfil_energia", perfil=perfil)], [f"Perfil de energía: {perfil}."], f"Perfil de energía: {perfil}."


def radios():
    dispositivo, activar, frases = R.choice([
        ("wifi", True, ["enciende el wifi", "activa la wifi", "conecta el wifi", "pon el wifi"]),
        ("wifi", False, ["apaga el wifi", "desactiva la wifi", "desconecta el wifi", "quita el wifi"]),
        ("bluetooth", True, ["enciende el bluetooth", "activa el bluetooth", "conecta el bluetooth", "pon el bluetooth que voy a usar los cascos"]),
        ("bluetooth", False, ["apaga el bluetooth", "desactiva el bluetooth", "quita el bluetooth"]),
        ("avion", True, ["pon el modo avión", "activa el modo avión", "modo avión", "voy a despegar, modo avión"]),
        ("avion", False, ["quita el modo avión", "desactiva el modo avión", "sal del modo avión", "ya he aterrizado, quita el modo avión"]),
    ])
    nombre = {"wifi": "Wifi", "bluetooth": "Bluetooth", "avion": "Modo avión"}[dispositivo]
    msg = f"{nombre} {'activado' if activar else 'desactivado'}."
    return R.choice(frases), [llamada("radio", dispositivo=dispositivo, activar=activar)], [msg], msg


ACCIONES = [brillo, volumen, silencio, molestar, recordatorio, aplicacion, web, energia, radios]


def compuesta():
    # Dos órdenes en una frase: se aprende a emitir las dos llamadas juntas.
    a, b = R.sample(ACCIONES, 2)
    oa, la, ra, _ = a()
    ob, lb, rb, _ = b()
    return f"{oa} y {ob}", la + lb, ra + rb, "Hecho."


def sin_herramienta():
    a, b = R.randint(2, 12), R.randint(2, 12)
    opciones = [
        (R.choice(["hola", "hola, ¿qué tal?", "buenos días", "buenas tardes"]), R.choice(["¡Hola! ¿Qué necesitas?", "Hola, dime."])),
        (R.choice(["gracias", "muchas gracias", "gracias, eso es todo", "vale, perfecto"]), "De nada."),
        (R.choice(["cómo te llamas", "quién eres", "qué eres"]), "Soy Zenith, el asistente de BookOS."),
        (R.choice(["qué sabes hacer", "en qué me puedes ayudar"]),
         "Puedo abrir apps y webs, cambiar brillo y volumen, wifi, bluetooth, modo avión, energía, No molestar y crear recordatorios."),
        (f"cuánto es {a} por {b}", f"{a} por {b} son {a * b}."),
        (f"cuánto son {a} más {b}", f"{a} más {b} son {a + b}."),
        (R.choice(["busca recetas de lentejas", "busca en internet el resultado del Madrid", "qué tiempo hace mañana",
                   "busca vuelos baratos a Roma", "qué ha pasado hoy en las noticias", "búscame un tutorial de Python",
                   "busca información sobre la batería del Galaxy Book"]),
         "No tengo acceso a internet, así que no puedo buscarlo. Si quieres, te abro una web concreta."),
        (R.choice(["escríbeme un programa en Python", "hazme una función que ordene una lista", "explícame qué es una closure en JavaScript"]),
         "Eso no lo sé hacer: solo controlo el equipo y abro aplicaciones y webs."),
        (R.choice(["cuéntame un chiste", "escríbeme un poema"]), "Eso no lo sé hacer: solo controlo el equipo y abro aplicaciones y webs."),
        (R.choice(["pon el tema oscuro", "cambia a modo claro"]), "Todavía no puedo cambiar el tema; hazlo desde Ajustes."),
    ]
    orden, respuesta = R.choice(opciones)
    return orden, [], [], respuesta


def _plano(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def ensuciar(orden: str) -> str:
    """Variaciones de cómo llega el texto desde Whisper o desde el teclado."""
    if R.random() < 0.25:
        orden = R.choice(["zenith, ", "oye zenith, ", "Zenith ", "cenit, "]) + orden
    if R.random() < 0.15:
        orden = _plano(orden)
    if R.random() < 0.3:
        orden = orden[0].upper() + orden[1:]
    if R.random() < 0.3:
        orden += R.choice([".", "?", "!", " por favor", ", porfa"])
    return orden


def main() -> None:
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    # Las órdenes del banco no pueden aparecer en el entrenamiento: medirían memoria, no generalización.
    banco = {_plano(o.lower()) for o, _, _ in CASOS}
    pesos = [(f, 1.0) for f in ACCIONES] + [(compuesta, 0.8), (sin_herramienta, 1.5)]
    vistos, descartados = set(), 0
    while len(vistos) < total:
        generador = R.choices([f for f, _ in pesos], [p for _, p in pesos])[0]
        orden, llamadas, resultados, respuesta = generador()
        if _plano(orden.lower()) in banco:
            descartados += 1
            continue
        orden = ensuciar(orden)
        if orden in vistos:
            continue
        vistos.add(orden)
        print(json.dumps(ejemplo(orden, llamadas, resultados, respuesta) | {"tools": HERRAMIENTAS}, ensure_ascii=False))
    print(f"{total} ejemplos, {descartados} descartados por coincidir con el banco", file=sys.stderr)


if __name__ == "__main__":
    main()
