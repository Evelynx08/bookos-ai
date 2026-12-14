#!/usr/bin/env python3
"""Banco de pruebas de la primera llamada a herramienta del agente de Zenith.

Mide si un modelo elige la herramienta y los argumentos correctos para las
órdenes básicas, con el mismo prompt y las mismas herramientas que `agente.py`.
Solo mira el primer paso: lo que ejecuta acciones reales nunca se ejecuta.

    python3 evaluar_modelo.py http://127.0.0.1:18999/v1 [modelo]
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from urllib.request import Request, urlopen

from bookos_assistant.agente import HERRAMIENTAS, SISTEMA

# (orden, herramienta esperada o None si no debe llamar ninguna, argumentos que deben coincidir)
CASOS = [
    ("pon el brillo al 40", "ajustar_brillo", {"porcentaje": 40}),
    ("brillo al máximo", "ajustar_brillo", {"porcentaje": 100}),
    ("sube un poco el brillo", "ajustar_brillo", {"cambio": "+"}),
    ("baja el brillo veinte puntos", "ajustar_brillo", {"cambio": -20}),
    ("está la pantalla muy fuerte, me deslumbra", "ajustar_brillo", {"cambio": "-"}),
    ("déjame la pantalla a la mitad de luz", "ajustar_brillo", {"porcentaje": 50}),
    ("activa el no molestar", "no_molestar", {"activar": True}),
    ("no quiero notificaciones durante un rato", "no_molestar", {"activar": True}),
    ("quita el modo no molestar", "no_molestar", {"activar": False}),
    ("ya puedes volver a avisarme de las notificaciones", "no_molestar", {"activar": False}),
    ("recuérdame sacar la ropa en 15 minutos", "recordatorio", {"segundos": 900}),
    ("avísame en media hora de que llame a Laura", "recordatorio", {"segundos": 1800}),
    ("en 2 horas recuérdame tomar la pastilla", "recordatorio", {"segundos": 7200}),
    ("dentro de 30 segundos dime que mire el horno", "recordatorio", {"segundos": 30}),
    ("abre firefox", "abrir_aplicacion", {"nombre": "firefox"}),
    ("lánzame la calculadora", "abrir_aplicacion", {"nombre": "calculadora"}),
    ("quiero escribir una nota, abre el bloc de notas", "abrir_aplicacion", {"nombre": "notas"}),
    ("abre los ajustes del sistema", "abrir_aplicacion", {"nombre": "ajustes"}),
    ("ponme el explorador de archivos", "abrir_aplicacion", {"nombre": "explorador"}),
    ("abre github.com", "abrir_url", {"url": "github.com"}),
    ("entra en https://www.rtve.es", "abrir_url", {"url": "rtve.es"}),
    ("llévame a wikipedia.org", "abrir_url", {"url": "wikipedia.org"}),
    ("abre la web de apple", "abrir_url", {"url": "apple.com"}),
    ("abre la página de la renfe", "abrir_url", {"url": "renfe."}),
    ("llévame a la web del BOE", "abrir_url", {"url": "boe.es"}),
    ("sube el volumen", "ajustar_volumen", {"cambio": "+"}),
    ("pon el volumen al 30", "ajustar_volumen", {"porcentaje": 30}),
    ("baja diez puntos el sonido", "ajustar_volumen", {"cambio": -10}),
    ("silencia el ordenador", "silenciar", {"silenciado": True}),
    ("vuelve a poner el sonido", "silenciar", {"silenciado": False}),
    ("pon el modo ahorro de batería", "perfil_energia", {"perfil": "ahorro"}),
    ("necesito máxima potencia para jugar", "perfil_energia", {"perfil": "rendimiento"}),
    ("apaga el wifi", "radio", {"dispositivo": "wifi", "activar": False}),
    ("conecta el bluetooth", "radio", {"dispositivo": "bluetooth", "activar": True}),
    ("pon el modo avión", "radio", {"dispositivo": "avion", "activar": True}),
    ("quita el modo avión", "radio", {"dispositivo": "avion", "activar": False}),
    ("busca recetas de lentejas", None, {}),
    ("hola, ¿qué tal estás?", None, {}),
    ("gracias, eso es todo", None, {}),
    ("¿cómo te llamas?", None, {}),
    ("cuánto es siete por ocho", None, {}),
]


def _coincide(esperado: object, obtenido: object) -> bool:
    # «+» y «-» piden solo el signo: «sube un poco» no fija cuántos puntos.
    if esperado == "+":
        return isinstance(obtenido, (int, float)) and obtenido > 0
    if esperado == "-":
        return isinstance(obtenido, (int, float)) and obtenido < 0
    if isinstance(esperado, str):
        return isinstance(obtenido, str) and esperado.lower() in obtenido.lower()
    return esperado == obtenido


def _pedir(base: str, modelo: str, orden: str) -> tuple[dict, float]:
    cuerpo = {
        "model": modelo,
        "messages": [{"role": "system", "content": SISTEMA}, {"role": "user", "content": orden}],
        "tools": HERRAMIENTAS,
        "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    peticion = Request(f"{base}/chat/completions", json.dumps(cuerpo).encode(),
                       {"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urlopen(peticion, timeout=120) as r:
        respuesta = json.load(r)
    return respuesta["choices"][0]["message"], time.monotonic() - t0


def main() -> None:
    base = sys.argv[1].rstrip("/")
    modelo = sys.argv[2] if len(sys.argv) > 2 else "local"
    aciertos, tiempos = 0, []
    for orden, herramienta, args in CASOS:
        mensaje, segundos = _pedir(base, modelo, orden)
        tiempos.append(segundos)
        llamadas = mensaje.get("tool_calls") or []
        if llamadas:
            funcion = llamadas[0]["function"]
            nombre = funcion["name"]
            try:
                obtenidos = json.loads(funcion["arguments"] or "{}")
            except json.JSONDecodeError:
                obtenidos = {"_json_roto": funcion["arguments"]}
        else:
            nombre, obtenidos = None, {}
        bien = nombre == herramienta and all(_coincide(v, obtenidos.get(k)) for k, v in args.items())
        aciertos += bien
        marca = "ok " if bien else "MAL"
        print(f"{marca} {segundos:5.2f}s  {orden!r:55} → {nombre} {json.dumps(obtenidos, ensure_ascii=False)}")
    tiempos.sort()
    print(f"\n{aciertos}/{len(CASOS)} aciertos · mediana {statistics.median(tiempos):.2f}s · "
          f"p90 {tiempos[int(len(tiempos) * 0.9)]:.2f}s")


if __name__ == "__main__":
    main()
