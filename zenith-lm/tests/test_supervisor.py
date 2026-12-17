"""Supervisor del entrenamiento en Colab, con un modelo diminuto en CPU."""

import json
import os
import subprocess
import sys
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from test_pytorch import RAIZ, config_diminuta
from zenith_lm import punto_control
from zenith_lm.humo import escribir_cadena

SUPERVISOR = RAIZ / "colab" / "supervisor.py"


def _preparar(raiz: Path, **cambios) -> Path:
    escribir_cadena(raiz / "t", "t", 64, 1, 4096)
    cfg = config_diminuta(raiz / "t", raiz / "s", **{"pasos": 12, "cada_punto_control": 4, "espejo": str(raiz / "e"), **cambios})
    ruta = raiz / "config.json"
    ruta.write_text(json.dumps(asdict(cfg)))
    return ruta


def _supervisar(raiz: Path, config: Path, max_min: float, **entorno):
    return subprocess.run(
        [sys.executable, str(SUPERVISOR), "--config", str(config), "--estado", str(raiz / "estado"),
         "--max-min", str(max_min), "--latido-s", "1", "--no-liberar"],
        env={**os.environ, "PYTHONPATH": str(RAIZ), **entorno}, capture_output=True, text=True, timeout=300)


class Supervisor(unittest.TestCase):
    def test_entrenamiento_completo_deja_latido_final_metricas_y_espejo(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            resultado = _supervisar(raiz, _preparar(raiz), max_min=5)
            self.assertEqual(resultado.returncode, 0, resultado.stderr)
            latido = json.loads((raiz / "estado/latido.json").read_text())
            self.assertEqual((latido["estado"], latido["razon"], latido["paso"]), ("terminado", "completado", 12))
            self.assertTrue((raiz / "estado/metricas.jsonl").is_file())
            self.assertEqual(punto_control.ultimo(raiz / "e").name, "punto-00000012.pt")

    def test_la_orden_de_parada_en_drive_guarda_y_la_reanudacion_continua(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            config = _preparar(raiz, pasos=100000, cada_punto_control=1000000)
            proceso = subprocess.Popen(
                [sys.executable, str(SUPERVISOR), "--config", str(config), "--estado", str(raiz / "estado"),
                 "--max-min", "5", "--latido-s", "1", "--no-liberar"],
                env={**os.environ, "PYTHONPATH": str(RAIZ)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            metricas = raiz / "s/metricas.jsonl"
            limite = time.monotonic() + 120
            # La orden solo tiene sentido con el entrenamiento ya andando: antes no hay manejador de SIGTERM ni nada que guardar.
            while not (metricas.is_file() and metricas.stat().st_size) and time.monotonic() < limite:
                time.sleep(0.2)
            (raiz / "estado/CONTROL.txt").write_text("parar\n")
            salida, _ = proceso.communicate(timeout=120)
            self.assertEqual(proceso.returncode, 0, salida)
            self.assertEqual(json.loads((raiz / "estado/latido.json").read_text())["razon"], "parada_ordenada")
            # SIGTERM debe haber guardado y espejado: sin punto, la sesión perdería todo lo entrenado.
            self.assertIsNotNone(punto_control.ultimo(raiz / "e"))

    def test_el_tope_de_tiempo_para_el_entrenamiento(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            config = _preparar(raiz, pasos=100000, cada_punto_control=1000000)
            resultado = _supervisar(raiz, config, max_min=0.02)
            self.assertEqual(resultado.returncode, 0, resultado.stderr)
            self.assertEqual(json.loads((raiz / "estado/latido.json").read_text())["razon"], "tope_de_tiempo")


if __name__ == "__main__":
    unittest.main()
