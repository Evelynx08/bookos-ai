import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from zenith_lm.entrenamiento import ConfigEntrenamiento


class Colab(unittest.TestCase):
    def test_celdas_compilables_e_inertes_y_cli_disponible(self):
        raiz = Path(__file__).resolve().parents[1]
        ruta = raiz / "colab/zenith_colab.ipynb"
        cuaderno = json.loads(ruta.read_text(encoding="utf-8"))
        self.assertEqual(cuaderno["nbformat"], 4)
        contexto = {}
        with patch.object(subprocess, "run") as ejecutar, patch.object(subprocess, "check_output") as consultar:
            for i, celda in enumerate(cuaderno["cells"]):
                if celda["cell_type"] == "code":
                    self.assertIsNone(celda["execution_count"])
                    self.assertEqual(celda["outputs"], [])
                    exec(compile("".join(celda["source"]), f"{ruta}#celda-{i}", "exec"), contexto)
            ejecutar.assert_not_called()
            consultar.assert_not_called()
        self.assertFalse(contexto["EJECUTAR"])
        cfg = ConfigEntrenamiento.desde_json(raiz / "configs/colab-t4-125m.json")
        self.assertEqual(cfg.conservar_puntos, 3)
        self.assertFalse(Path(cfg.salida).is_relative_to("/content/drive"))
        ayuda = subprocess.check_output([sys.executable, "-m", "zenith_lm.entrenamiento", "--help"], text=True)
        for bandera in ("--config", "--hasta", "--reanudar", "--exportar-gguf"):
            self.assertIn(bandera, ayuda)
        informe = json.loads(subprocess.check_output([sys.executable, "-m", "zenith_lm.entorno"]))
        self.assertEqual(informe["python"], ".".join(map(str, sys.version_info[:3])))
