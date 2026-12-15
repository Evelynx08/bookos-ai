"""Cuenta los tokens de los historiales de compactación con el llama-server que lanza Aster, sin generar texto."""

import argparse
import json
import resource
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.error import URLError

from reproducir_aster import (
    CONTEXTO, HECHOS, MODELO, PRESUPUESTO_COMPACTACION, exigir_ok, historial_compactacion, plantilla, tokenizar,
)
from zenith_bench.evidencias import huella_archivo, huella_codigo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motor", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    args = parser.parse_args()
    with socket.socket() as reserva:
        reserva.bind(("127.0.0.1", 0))
        puerto = reserva.getsockname()[1]
    motor = f"http://127.0.0.1:{puerto}"
    # Mismas opciones de plantilla y contexto que Aster en motor.rs; CPU porque solo se tokeniza.
    comando = [args.motor.resolve(), "--model", args.gguf.resolve(), "--host", "127.0.0.1", "--port", str(puerto),
               "--alias", MODELO, "--ctx-size", str(CONTEXTO), "--parallel", "1", "--device", "none",
               "--n-gpu-layers", "0", "--jinja", "--reasoning-format", "deepseek", "--offline", "--no-webui"]
    cuerpo = {"model": MODELO, "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 96}
    with subprocess.Popen(comando, stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr) as proceso:
        try:
            for _ in range(600):
                if proceso.poll() is not None:
                    raise RuntimeError("llama-server terminó antes de escuchar")
                try:
                    exigir_ok(motor, "/health")
                    break
                except (URLError, RuntimeError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("llama-server no cargó el modelo")
            muestras = {}
            for nombre, variante, denso in (("explicita", "explicita", False), ("automatica", "automatica", False),
                                            ("estres_explicita", "explicita", True),
                                            ("estres_automatica", "automatica", True)):
                mensajes = historial_compactacion(variante, denso)
                antiguos = [m["content"] for m in mensajes[1:-3]]
                muestras[nombre] = {
                    "tokens_historial": len(tokenizar(motor, plantilla(motor, {**cuerpo, "messages": mensajes}),
                                                      agregar=True)),
                    "turnos_antiguos": len(antiguos) // 2,
                    "tokens_max_mensaje_antiguo": max(len(tokenizar(motor, t, interpretar=False)) for t in antiguos),
                    "mensajes_antiguos_distintos": len(set(antiguos[::2])),
                    "datos_unicos": None if denso else len(HECHOS),
                }
        finally:
            proceso.terminate()
            proceso.wait(timeout=30)
    print(json.dumps({
        "fecha": datetime.now().astimezone().isoformat(), "huella_codigo": huella_codigo(),
        "motor_sha256": huella_archivo(args.motor), "gguf_sha256": huella_archivo(args.gguf),
        "umbral_tokens": PRESUPUESTO_COMPACTACION, "contexto": CONTEXTO,
        "pico_rss_hijos_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "metodo": "Mensajes de historial_compactacion, /apply-template y /tokenize del llama-server de Aster en CPU. "
                  "Sin generación.",
        "muestras": muestras,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
