"""Bucle de agente de Zenith contra un servidor local compatible con OpenAI.

Solo entra cuando las reglas de `actions.interpretar` no reconocen la orden.
Sin servidor, `ejecutar` devuelve None y todo sigue como antes: el modelo es
opcional. Pensado para Aster (bookos-aster) o cualquier servidor compatible con OpenAI:

    BOOKOS_LLM_URL     por defecto http://127.0.0.1:1235/v1
    BOOKOS_LLM_MODEL   por defecto, el primero que liste /models
"""

from __future__ import annotations

import json
import os
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from . import actions, sistema
from .sistema import Resultado

MAX_PASOS = 8

SISTEMA = (
    "Eres Zenith, el asistente de BookOS. Respondes en castellano y muy breve. "
    "Haces las cosas con las herramientas; no las describas ni las inventes. "
    "No tienes acceso a internet: no puedes buscar ni leer páginas. Solo abres "
    "en el navegador la web oficial que el usuario nombra, si conoces su dirección. "
    "Los archivos y carpetas del equipo sí los buscas, con buscar_archivo."
)


def _herramienta(funcion: str, descripcion: str, /, **propiedades: dict) -> dict:
    # Solo posicionales: una herramienta puede tener un parámetro llamado «nombre».
    return {
        "type": "function",
        "function": {
            "name": funcion,
            "description": descripcion,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {campo: valor for campo, valor in v.items() if campo != "opcional"}
                    for k, v in propiedades.items()
                },
                "required": [k for k, v in propiedades.items() if not v.get("opcional")],
            },
        },
    }


TEXTO = {"type": "string"}
HERRAMIENTAS = [
    _herramienta("ajustar_brillo", "Cambia el brillo de la pantalla: un porcentaje exacto o un cambio en puntos (negativo para bajar).",
                 porcentaje={"type": "integer", "opcional": True}, cambio={"type": "integer", "opcional": True}),
    _herramienta("ajustar_volumen", "Cambia el volumen: un porcentaje exacto o un cambio en puntos (negativo para bajar).",
                 porcentaje={"type": "integer", "opcional": True}, cambio={"type": "integer", "opcional": True}),
    _herramienta("silenciar", "Quita el sonido (silenciado=true) o lo devuelve (silenciado=false).",
                 silenciado={"type": "boolean"}),
    _herramienta("no_molestar", "Activa o desactiva No molestar.", activar={"type": "boolean"}),
    _herramienta("perfil_energia", "Cambia el perfil de energía.",
                 perfil={"type": "string", "enum": list(sistema.PERFILES)}),
    _herramienta("radio", "Enciende o apaga el wifi, el bluetooth o el modo avión.",
                 dispositivo={"type": "string", "enum": ["wifi", "bluetooth", "avion"]}, activar={"type": "boolean"}),
    _herramienta("recordatorio", "Crea un recordatorio que avisa pasados unos segundos.",
                 segundos={"type": "integer"}, texto=TEXTO),
    _herramienta("abrir_aplicacion", "Abre una aplicación instalada por su nombre.", nombre=TEXTO),
    _herramienta("buscar_archivo", "Busca un archivo o carpeta del equipo por su nombre y lo abre en el Explorador.",
                 nombre=TEXTO),
    _herramienta("abrir_url", "Abre una dirección web completa (https://…) en el navegador del usuario.", url=TEXTO),
]


def _ejecutar_herramienta(nombre: str, args: dict) -> tuple[str, bool]:
    """El texto para el modelo y si fue una acción que cambió algo."""
    try:
        if nombre == "ajustar_brillo":
            if args.get("porcentaje") is not None:
                r = sistema.ajustar_brillo("abs", int(args["porcentaje"]))
            else:
                r = sistema.ajustar_brillo("rel", int(args["cambio"]))
        elif nombre == "ajustar_volumen":
            if args.get("porcentaje") is not None:
                r = sistema.ajustar_volumen("abs", int(args["porcentaje"]))
            else:
                r = sistema.ajustar_volumen("rel", int(args["cambio"]))
        elif nombre == "silenciar":
            r = sistema.silenciar(bool(args["silenciado"]))
        elif nombre == "perfil_energia":
            r = sistema.perfil_energia(str(args["perfil"]))
        elif nombre == "radio":
            r = sistema.radio(str(args["dispositivo"]), bool(args["activar"]))
        elif nombre == "no_molestar":
            r = sistema.no_molestar(bool(args["activar"]))
        elif nombre == "recordatorio":
            r = sistema.recordatorio(max(1, int(args["segundos"])), str(args["texto"]))
        elif nombre == "abrir_aplicacion":
            r = actions._abrir_aplicacion(actions._normalizar(str(args["nombre"])))
        elif nombre == "buscar_archivo":
            r = actions.buscar_archivo(str(args["nombre"]))
        elif nombre == "abrir_url":
            r = actions._abrir_url(str(args["url"]))
        else:
            return f"No existe la herramienta {nombre}.", False
    except (KeyError, TypeError, ValueError) as error:
        return f"Argumentos no válidos para {nombre}: {error!r}", False
    return r.mensaje, r.ejecutado


def _pedir(url: str, cuerpo: dict | None = None) -> dict:
    peticion = Request(
        url,
        data=None if cuerpo is None else json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(peticion, timeout=180) as respuesta:
        return json.load(respuesta)


def _modelo(base: str) -> str | None:
    if os.environ.get("BOOKOS_LLM_MODEL"):
        return os.environ["BOOKOS_LLM_MODEL"]
    try:
        modelos = _pedir(f"{base}/models")["data"]
    except (OSError, URLError, ValueError, KeyError):
        return None
    return modelos[0]["id"] if modelos else None


def preparar() -> None:
    if os.environ.get("BOOKOS_LLM_PRELOAD", "1") == "0":
        return
    base = os.environ.get("BOOKOS_LLM_URL", "http://127.0.0.1:1235/v1").rstrip("/")
    if base not in {"http://127.0.0.1:1235/v1", "http://localhost:1235/v1"}:
        return
    inicio = time.monotonic()
    try:
        _pedir(f"{base.removesuffix('/v1')}/api/load", {})
    except (OSError, URLError, ValueError) as error:
        print(f"zenith: no se pudo preparar Aster: {error}", flush=True)
        return
    print(f"zenith: Aster preparado en {time.monotonic() - inicio:.3f} s", flush=True)


def ejecutar(texto: str) -> Resultado | None:
    base = os.environ.get("BOOKOS_LLM_URL", "http://127.0.0.1:1235/v1").rstrip("/")
    modelo = _modelo(base)
    if modelo is None:
        return None

    mensajes: list[dict] = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": texto}]
    actuo = False
    for paso in range(MAX_PASOS):
        try:
            inicio = time.monotonic()
            respuesta = _pedir(
                f"{base}/chat/completions",
                {"model": modelo, "messages": mensajes, "tools": HERRAMIENTAS, "temperature": 0.2},
            )
            mensaje = respuesta["choices"][0]["message"]
            print(f"zenith: agente, paso {paso + 1}={time.monotonic() - inicio:.3f} s", flush=True)
        except (OSError, URLError, ValueError, KeyError, IndexError) as error:
            return Resultado(f"El modelo local ha fallado: {error}", False)
        mensajes.append(mensaje)

        llamadas = mensaje.get("tool_calls")
        if not llamadas:
            return Resultado((mensaje.get("content") or "").strip() or "Hecho.", actuo)
        salidas, todas_hechas = [], True
        for llamada in llamadas:
            funcion = llamada["function"]
            try:
                args = json.loads(funcion.get("arguments") or "{}")
            except json.JSONDecodeError:
                salida, hecho = "Los argumentos no son JSON válido.", False
            else:
                salida, hecho = _ejecutar_herramienta(funcion["name"], args)
            actuo = actuo or hecho
            todas_hechas = todas_hechas and hecho
            salidas.append(salida)
            mensajes.append({"role": "tool", "tool_call_id": llamada.get("id", ""), "content": salida})
        # Si todo salió bien, el mensaje de cada acción ya es la respuesta («Brillo al 40 %.»).
        # Pedirle al modelo que la redacte era una segunda petición entera: medido con
        # Zenith 1.7B en Aster, 0,3–1,4 s más por orden para acabar diciendo «Hecho.».
        # Solo se vuelve al modelo cuando algo falló y hay que explicarlo o corregirlo.
        if todas_hechas:
            return Resultado(" ".join(salidas), True)
    return Resultado("Me quedé sin pasos antes de terminar.", actuo)
