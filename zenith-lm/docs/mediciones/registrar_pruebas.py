"""Ejecuta cada suite en su propio proceso y conserva resultados y vigilancia."""

import argparse
import json
import os
import resource
import subprocess
import sys
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from zenith_bench.evidencias import RAIZ, huella_archivo, huella_codigo
from zenith_bench.vigilancia import control_positivo, vigilar

ZENITH = RAIZ / "zenith-lm"
SUITES = {"asistente": RAIZ / "assistant/tests", "zenith": ZENITH / "tests"}


def ejecutar_suite(nombre, salida):
    inicio = datetime.now().astimezone()
    permitidos = [sys.executable] if nombre == "asistente" else []
    motor = os.environ.get("ZENITH_INFERENCE_LLAMA_SERVER") or os.environ.get("ASTER_LLAMA_SERVER")
    if motor and nombre == "zenith":
        permitidos.append(motor)
    control = control_positivo()
    with vigilar(permitidos) as eventos:
        suite = unittest.defaultTestLoader.discover(str(SUITES[nombre]))
        resultado = unittest.TextTestRunner(verbosity=2).run(suite)
    fin = datetime.now().astimezone()
    datos = {
        "inicio": inicio.isoformat(), "fin": fin.isoformat(), "segundos": (fin - inicio).total_seconds(),
        "python": sys.version.split()[0], "pico_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "total": resultado.testsRun, "fallos": len(resultado.failures), "errores": len(resultado.errors),
        "omitidas": len(resultado.skipped), "fallos_esperados": len(resultado.expectedFailures),
        "exitos_inesperados": len(resultado.unexpectedSuccesses),
        "paridad_http": bool(nombre == "zenith" and motor and resultado.wasSuccessful() and not resultado.skipped),
        "motor_sha256": huella_archivo(Path(motor)) if nombre == "zenith" and motor else None,
        "control_positivo": control, "vigilancia": eventos, "huella_codigo": huella_codigo(),
    }
    salida.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(not resultado.wasSuccessful() or any(not evento["permitido"] for evento in eventos))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salida", type=Path)
    parser.add_argument("--suite", choices=SUITES)
    args = parser.parse_args()
    if args.suite:
        return ejecutar_suite(args.suite, args.salida)
    args.salida.mkdir(parents=True, exist_ok=True)
    resumen = {}
    for nombre in SUITES:
        log = args.salida / f"pruebas-{nombre}.log"
        informe = args.salida / f"pruebas-{nombre}.json"
        entorno = {**os.environ, "PYTHONPATH": f"{ZENITH}:{RAIZ / 'assistant'}",
                   "PYTHONDONTWRITEBYTECODE": "1"}
        if nombre == "asistente":
            entorno.pop("ZENITH_INFERENCE_LLAMA_SERVER", None)
            entorno.pop("ASTER_LLAMA_SERVER", None)
        with log.open("x", encoding="utf-8") as salida, TemporaryDirectory(prefix="qa-", dir=ZENITH) as temporal:
            entorno["TMPDIR"] = temporal
            proceso = subprocess.run([sys.executable, __file__, str(informe), "--suite", nombre],
                                     env=entorno, stdout=salida, stderr=subprocess.STDOUT)
        resumen[nombre] = {"salida": proceso.returncode, "sha256_log": huella_archivo(log),
                           "sha256_informe": huella_archivo(informe) if informe.is_file() else None}
    datos = {"fecha": datetime.now().astimezone().isoformat(), "huella_codigo": huella_codigo(), "suites": resumen}
    (args.salida / "pruebas.json").write_text(json.dumps(datos, indent=2) + "\n", encoding="utf-8")
    return int(any(suite["salida"] for suite in resumen.values()))


if __name__ == "__main__":
    sys.exit(main())
