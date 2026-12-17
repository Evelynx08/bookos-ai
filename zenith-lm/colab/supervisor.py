"""Supervisor del preentrenamiento en Colab: proceso independiente del kernel del cuaderno.

    python supervisor.py --config C.json --estado DIR_EN_DRIVE --max-min 480

Por qué existe: el cuaderno solo lanza esto y puede cerrarse. El supervisor
  - arranca el entrenador y lo reanuda del último punto si muere con un error (hasta 2 veces);
  - impone un tope de tiempo y obedece una orden de parada escrita en Drive (`CONTROL.txt`), parando
    con SIGTERM para que el entrenador guarde y espeje antes de salir;
  - deja un latido (`latido.json`) y copias de las métricas en Drive, legibles sin abrir Colab;
  - libera la GPU al terminar, sea cual sea la razón: una GPU asignada e inactiva sigue gastando unidades.

`CONTROL.txt` admite `parar` o `max_min=N` (cambia el tope de tiempo en caliente).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SEGUNDOS_COPIA = 600
ESPERA_GUARDADO = 900  # un punto de 1,5 GB más su espejo en Drive tarda ~1 min; el margen cubre una Drive lenta
REINTENTOS = 2


def liberar_gpu() -> bool:
    """Misma petición que `google.colab.runtime.unassign()`, sin el `eval_js` final, que necesita pestaña."""
    direccion = os.environ.get("TBE_RUNTIME_ADDR")
    if not direccion:
        print("TBE_RUNTIME_ADDR no existe: la GPU NO se ha liberado", flush=True)
        return False
    urllib.request.urlopen(urllib.request.Request(f"http://{direccion}/unassign", method="POST"), timeout=30)
    return True


def ultima_metrica(salida: Path) -> dict | None:
    ruta = salida / "metricas.jsonl"
    if not ruta.is_file():
        return None
    with ruta.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 65536))
        lineas = f.read().decode("utf-8", "ignore").splitlines()
    for linea in reversed(lineas):
        try:
            registro = json.loads(linea)
        except json.JSONDecodeError:
            continue
        if "perdida" in registro:
            return registro
    return None


def leer_control(ruta: Path) -> dict:
    orden = {"parar": False, "max_min": None}
    if ruta.is_file():
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            linea = linea.strip()
            if linea == "parar":
                orden["parar"] = True
            elif linea.startswith("max_min="):
                orden["max_min"] = float(linea.removeprefix("max_min="))
    return orden


def hay_punto(*directorios: Path) -> bool:
    from zenith_lm import punto_control
    return any(punto_control.ultimo(d) for d in directorios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--estado", type=Path, required=True, help="Carpeta de Drive para latido, métricas e informe")
    parser.add_argument("--max-min", type=float, required=True)
    parser.add_argument("--cada-minutos", type=float, default=15)
    parser.add_argument("--latido-s", type=float, default=60)
    parser.add_argument("--no-liberar", action="store_true", help="Solo para pruebas locales")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    salida, espejo = Path(cfg["salida"]), Path(cfg["espejo"])
    salida.mkdir(parents=True, exist_ok=True)
    args.estado.mkdir(parents=True, exist_ok=True)
    control = args.estado / "CONTROL.txt"
    registro = salida / "entrenamiento.log"
    inicio = time.monotonic()
    tope = args.max_min
    razon, intentos, parada = None, 0, False

    def copiar():
        for origen in (salida / "metricas.jsonl", registro, args.config):
            if origen.is_file():
                shutil.copyfile(origen, args.estado / origen.name)

    def latido(estado: str, **extra):
        metrica = ultima_metrica(salida) or {}
        datos = {"estado": estado, "hora_unix": int(time.time()), "transcurrido_min": round((time.monotonic() - inicio) / 60, 1),
                 "tope_min": tope, "paso": metrica.get("paso"), "perdida": metrica.get("perdida"),
                 "tokens_s": metrica.get("tokens_s"), "vram_pico_mib": metrica.get("vram_pico_mib"),
                 "norma_gradiente": metrica.get("norma_gradiente"), "saltados_total": metrica.get("saltados_total"), **extra}
        (args.estado / "latido.json").write_text(json.dumps(datos, indent=2), encoding="utf-8")

    try:
        while razon is None:
            orden = [sys.executable, "-m", "zenith_lm.entrenamiento", "--config", str(args.config),
                     "--cada-minutos", str(args.cada_minutos)]
            if hay_punto(salida, espejo):
                orden.append("--reanudar")
            with registro.open("ab") as log:
                proceso = subprocess.Popen(orden, stdout=log, stderr=subprocess.STDOUT)
            ultima_copia = 0.0
            while True:
                try:
                    proceso.wait(timeout=args.latido_s)
                    break
                except subprocess.TimeoutExpired:
                    pass
                ajuste = leer_control(control)
                if ajuste["max_min"] is not None:
                    tope = ajuste["max_min"]
                transcurrido = (time.monotonic() - inicio) / 60
                if ajuste["parar"] or transcurrido >= tope:
                    parada = True
                    razon = "parada_ordenada" if ajuste["parar"] else "tope_de_tiempo"
                    proceso.terminate()
                    try:
                        proceso.wait(timeout=ESPERA_GUARDADO)
                    except subprocess.TimeoutExpired:
                        proceso.kill()
                    break
                latido("entrenando")
                if time.monotonic() - ultima_copia > SEGUNDOS_COPIA:
                    copiar()
                    ultima_copia = time.monotonic()
            if parada:
                break
            if proceso.returncode == 0:
                razon = "completado"
            elif intentos < REINTENTOS:
                intentos += 1
                latido("reintentando", codigo=proceso.returncode, intento=intentos)
            else:
                razon = "error"
        copiar()
        latido("terminado", razon=razon, codigo=proceso.returncode)
    except BaseException as error:
        latido("fallo_del_supervisor", error=repr(error))
        raise
    finally:
        # Siempre: una GPU parada que sigue asignada gasta unidades sin entrenar nada.
        if not args.no_liberar:
            liberar_gpu()


if __name__ == "__main__":
    main()
