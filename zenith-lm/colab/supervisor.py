"""Supervisor del preentrenamiento en Colab: proceso independiente del kernel del cuaderno.

    python supervisor.py --config C.json --estado DIR_EN_DRIVE --max-min 480

Por qué existe: el cuaderno solo lanza esto y puede cerrarse. El supervisor
  - arranca el entrenador y lo reanuda del último punto si muere con un error (hasta 2 veces);
  - impone un tope de tiempo y obedece una orden de parada escrita en Drive (`CONTROL.txt`), parando
    con SIGTERM para que el entrenador guarde y espeje antes de salir;
  - deja un latido (`latido.json`) y copias de las métricas en Drive, legibles sin abrir Colab;
  - libera la GPU al terminar, sea cual sea la razón: una GPU asignada e inactiva sigue gastando unidades.

`CONTROL.txt` admite `parar` o `max_min=N` (solo reduce el tope de tiempo en caliente).
Es el tiempo de este supervisor, no un límite acumulado de unidades de Colab entre VMs.
"""

import argparse
import json
import math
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


def _positivo(valor) -> float:
    numero = float(valor)
    if not math.isfinite(numero) or numero <= 0:
        raise ValueError("Se requiere un número positivo y finito")
    return numero


def _positivo_cli(valor: str) -> float:
    try:
        return _positivo(valor)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _acortar_tope(actual: float, solicitado: float | None) -> float:
    # Una edición remota nunca amplía el presupuesto de arranque de este proceso.
    return min(actual, solicitado) if solicitado is not None else actual


def _espera_latido(intervalo: float, ahora: float, inicio: float, tope_min: float) -> float:
    return min(intervalo, max(0.0, inicio + 60 * tope_min - ahora))


def leer_control(ruta: Path) -> dict:
    orden = {"parar": False, "max_min": None}
    if ruta.is_file():
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            linea = linea.strip()
            if linea == "parar":
                orden["parar"] = True
            elif linea.startswith("max_min="):
                try:
                    solicitado = _positivo(linea.removeprefix("max_min="))
                except ValueError:
                    # Un archivo incompleto o NaN nunca relaja el límite vigente.
                    print("CONTROL.txt: max_min inválido ignorado", flush=True)
                else:
                    previo = orden["max_min"]
                    orden["max_min"] = (solicitado if previo is None else min(previo, solicitado))
    return orden


def hay_punto(*directorios: Path) -> bool:
    from zenith_lm import punto_control
    return any(punto_control.ultimo(d) for d in directorios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--estado", type=Path, required=True, help="Carpeta de Drive para latido, métricas e informe")
    parser.add_argument("--max-min", type=_positivo_cli, required=True)
    parser.add_argument("--cada-minutos", type=_positivo_cli, default=15)
    parser.add_argument("--latido-s", type=_positivo_cli, default=60)
    parser.add_argument("--no-liberar", action="store_true", help="Solo para pruebas locales")
    args = parser.parse_args()
    try:
        supervisar(args)
    finally:
        # Incluye fallos tempranos de configuración, no solo el bucle de entrenamiento.
        if not args.no_liberar:
            try:
                liberar_gpu()
            except Exception as error:
                print(f"No se pudo confirmar la liberación de la GPU: {error}", flush=True)


def supervisar(args):
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    salida, espejo = Path(cfg["salida"]), Path(cfg["espejo"])
    salida.mkdir(parents=True, exist_ok=True)
    args.estado.mkdir(parents=True, exist_ok=True)
    control = args.estado / "CONTROL.txt"
    registro = salida / "entrenamiento.log"
    inicio = time.monotonic()
    tope = args.max_min
    razon, intentos, parada = None, 0, False
    proceso = None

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
                    proceso.wait(timeout=_espera_latido(args.latido_s, time.monotonic(), inicio, tope))
                    break
                except subprocess.TimeoutExpired:
                    pass
                ajuste = leer_control(control)
                tope = _acortar_tope(tope, ajuste["max_min"])
                transcurrido = (time.monotonic() - inicio) / 60
                if ajuste["parar"] or transcurrido >= tope:
                    parada = True
                    razon = "parada_ordenada" if ajuste["parar"] else "tope_de_tiempo"
                    proceso.terminate()
                    try:
                        proceso.wait(timeout=ESPERA_GUARDADO)
                    except subprocess.TimeoutExpired:
                        proceso.kill()
                        proceso.wait()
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
        if proceso is not None and proceso.poll() is None:
            proceso.terminate()
            try:
                proceso.wait(timeout=ESPERA_GUARDADO)
            except subprocess.TimeoutExpired:
                proceso.kill()
                proceso.wait()
        latido("fallo_del_supervisor", error=repr(error))
        raise


if __name__ == "__main__":
    main()
