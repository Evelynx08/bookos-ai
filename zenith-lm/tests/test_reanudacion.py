"""A4-3/A4-4 en CPU: fin de sesión, SIGTERM real, guardado por tiempo, cortes a mitad de publicación,
huellas ilegibles y espejo. Complementa `PuntosDeControl` de `test_pytorch.py`."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from test_pytorch import RAIZ, config_diminuta
from zenith_lm import punto_control
from zenith_lm.entrenamiento import Entrenador
from zenith_lm.humo import escribir_cadena


class Corte(BaseException):
    """Simula un SIGKILL: no es `Exception`, así que ningún `except` del código lo traga."""


def _preparar(raiz: Path, **cambios):
    escribir_cadena(raiz / "t", "t", 64, 1, 4096)
    cfg = config_diminuta(raiz / "t", raiz / "s", **{"pasos": 12, "cada_punto_control": 6, **cambios})
    (raiz / "config.json").write_text(json.dumps(asdict(cfg)))
    return cfg


class FinDeSesion(unittest.TestCase):
    def test_el_fichero_se_consume_y_no_bloquea_la_reanudacion_siguiente(self):
        # PC -> Colab -> PC: si `FIN_SESION` sobrevive, el siguiente `--reanudar` sale sin dar ni un paso.
        with TemporaryDirectory() as d:
            cfg = _preparar(Path(d))
            primero = Entrenador(cfg)
            (primero.salida / "FIN_SESION").touch()
            primero.entrenar()
            self.assertEqual(primero.estado.paso, 0)
            self.assertFalse((primero.salida / "FIN_SESION").exists())
            segundo = Entrenador(cfg)
            segundo.entrenar(2)
            self.assertEqual(segundo.estado.paso, 2)

    def test_el_fin_de_sesion_a_mitad_deja_un_punto_desde_el_que_se_continua(self):
        with TemporaryDirectory() as d:
            cfg = _preparar(Path(d))
            e = Entrenador(cfg)
            paso = e.paso

            def solicitar_fin():
                registro = paso()
                if e.estado.paso == 3:
                    (e.salida / "FIN_SESION").touch()
                return registro

            with patch.object(e, "paso", side_effect=solicitar_fin):
                e.entrenar()
            self.assertEqual(e.estado.paso, 3)
            reanudado = Entrenador(cfg)
            reanudado.restaurar(punto_control.ultimo(e.salida))
            reanudado.entrenar()
            self.assertEqual(reanudado.estado.paso, 12)


class SigtermReal(unittest.TestCase):
    def test_sigterm_a_un_subproceso_deja_un_punto_valido_en_menos_de_30_s_y_se_reanuda(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            # Horizonte enorme y un único guardado previsto: el único punto que puede haber es el de SIGTERM.
            cfg = _preparar(raiz, pasos=1_000_000, cada_punto_control=1_000_000)
            (raiz / "config.json").write_text(json.dumps(asdict(cfg)))
            entorno = {**os.environ, "PYTHONPATH": str(RAIZ), "PYTHONDONTWRITEBYTECODE": "1"}
            metricas = Path(cfg.salida) / "metricas.jsonl"
            proceso = subprocess.Popen([sys.executable, "-m", "zenith_lm.entrenamiento", "--config",
                                        str(raiz / "config.json")], env=entorno, cwd=raiz,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                limite = time.monotonic() + 60
                while time.monotonic() < limite and not (metricas.exists() and len(metricas.read_text().splitlines()) >= 3):
                    self.assertIsNone(proceso.poll(), proceso.stderr.read() if proceso.poll() is not None else "")
                    time.sleep(0.05)
                inicio = time.monotonic()
                proceso.send_signal(signal.SIGTERM)
                salida, error = proceso.communicate(timeout=30)
            finally:
                if proceso.poll() is None:
                    proceso.kill()
            self.assertLess(time.monotonic() - inicio, 30)
            self.assertEqual(proceso.returncode, 0, error)
            ruta = punto_control.ultimo(Path(cfg.salida))
            self.assertIsNotNone(ruta)
            registros = [json.loads(l) for l in metricas.read_text().splitlines()]
            ultimo_paso = max(r["paso"] for r in registros if "tokens_procesados" in r)
            self.assertEqual(punto_control.cargar(ruta)["estado"]["paso"], ultimo_paso)
            self.assertEqual(json.loads(salida.strip().splitlines()[-1])["paso"], ultimo_paso)
            reanudado = Entrenador(cfg)
            reanudado.restaurar(ruta, nuevo_horizonte=False)
            reanudado.entrenar(ultimo_paso + 2)
            self.assertEqual(reanudado.estado.paso, ultimo_paso + 2)


class GuardadoPorTiempo(unittest.TestCase):
    def test_cada_minutos_guarda_aunque_no_toque_por_pasos(self):
        with TemporaryDirectory() as d:
            cfg = replace(_preparar(Path(d)), cada_punto_control=1000, cada_minutos=1e-9)
            e = Entrenador(cfg)
            e.entrenar(3)
            self.assertEqual([p.name for p in punto_control._completos(e.salida)],
                             [punto_control.nombre(n) for n in (1, 2, 3)])

    def test_sin_cada_minutos_solo_guarda_por_pasos_y_al_final(self):
        with TemporaryDirectory() as d:
            cfg = replace(_preparar(Path(d)), cada_punto_control=1000)
            e = Entrenador(cfg)
            e.entrenar(3)
            self.assertEqual([p.name for p in punto_control._completos(e.salida)], [punto_control.nombre(3)])


class CortesYCopiasCorruptas(unittest.TestCase):
    def test_corte_entre_el_renombrado_de_pesos_y_el_de_la_huella_se_reanuda_igual_que_el_continuo(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = _preparar(raiz)
            continuo = Entrenador(cfg)
            continuo.entrenar()

            interrumpido = Entrenador(replace(cfg, salida=str(raiz / "interrumpido")))
            interrumpido.entrenar(6)
            interrumpido.paso()
            llamadas = []
            real = os.replace

            def replace_con_corte(origen, destino):
                llamadas.append(Path(destino).name)
                if len(llamadas) == 2:
                    raise Corte
                return real(origen, destino)

            with patch.object(punto_control.os, "replace", replace_con_corte), self.assertRaises(Corte):
                interrumpido.guardar()
            self.assertEqual(len(llamadas), 2)
            self.assertTrue((interrumpido.salida / punto_control.nombre(7)).exists(), "el corte debe dejar pesos sin huella")
            ultimo = punto_control.ultimo(interrumpido.salida)
            self.assertEqual(ultimo.name, punto_control.nombre(6))

            reanudado = Entrenador(interrumpido.cfg)
            reanudado.restaurar(ultimo)
            reanudado.entrenar()
            self.assertEqual(reanudado.estado, continuo.estado)
            for nombre, peso in continuo.modelo.pesos().items():
                torch.testing.assert_close(peso, reanudado.modelo.peso(nombre), rtol=0, atol=1e-5)

    def test_una_huella_con_bytes_no_ascii_se_trata_como_copia_corrupta(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            rutas = [raiz / punto_control.nombre(paso) for paso in (1, 2)]
            for ruta in rutas:
                punto_control.guardar(ruta, {"valor": 7})
            punto_control._ruta_huella(rutas[-1]).write_bytes(b"\xff\xfe\x00basura")
            self.assertFalse(punto_control.verificar_copia(rutas[-1], rutas[-1]))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                punto_control.cargar(rutas[-1])
            self.assertEqual(punto_control.ultimo(raiz), rutas[0])

    def test_una_huella_truncada_o_vacia_no_se_acepta(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            ruta = raiz / punto_control.nombre(1)
            punto_control.guardar(ruta, {"valor": 7})
            for contenido in (b"", b"abc\n"):
                punto_control._ruta_huella(ruta).write_bytes(contenido)
                self.assertFalse(punto_control.verificar_copia(ruta, ruta))
            self.assertIsNone(punto_control.ultimo(raiz))


class Espejo(unittest.TestCase):
    def test_el_espejo_tambien_rota_para_no_llenar_la_cuota_de_drive(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = replace(_preparar(raiz), cada_punto_control=1, conservar_puntos=2, espejo=str(raiz / "espejo"))
            Entrenador(cfg).entrenar(4)
            esperado = [punto_control.nombre(n) for n in (3, 4)]
            self.assertEqual([p.name for p in punto_control._completos(raiz / "s")], esperado)
            self.assertEqual([p.name for p in punto_control._completos(raiz / "espejo")], esperado)

    def _cli(self, raiz: Path, cfg, *extra):
        (raiz / "cli.json").write_text(json.dumps(asdict(cfg)))
        entorno = {**os.environ, "PYTHONPATH": str(RAIZ), "PYTHONDONTWRITEBYTECODE": "1"}
        salida = subprocess.run([sys.executable, "-m", "zenith_lm.entrenamiento", "--config", str(raiz / "cli.json"),
                                 *extra], capture_output=True, text=True, env=entorno, cwd=raiz, check=True)
        return json.loads(salida.stdout.strip().splitlines()[-1])

    def test_reanudar_por_cli_trae_el_punto_valido_mas_reciente_del_espejo(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = replace(_preparar(raiz), espejo=str(raiz / "espejo"))
            continuo = self._cli(raiz, replace(cfg, salida=str(raiz / "continuo"), espejo=None))
            self._cli(raiz, cfg, "--hasta", "6")
            # Sesión nueva: el disco local se perdió. El punto 12 del espejo está corrupto, así que debe
            # ganar el 6 aunque 12 sea más reciente por nombre.
            self._cli(raiz, cfg, "--reanudar", "--hasta", "12")
            shutil.rmtree(raiz / "s")
            corrupto = raiz / "espejo" / punto_control.nombre(12)
            corrupto.write_bytes(b"parcial")
            reanudado = self._cli(raiz, cfg, "--reanudar")
            self.assertEqual(reanudado["paso"], 12)
            self.assertEqual(reanudado["huella_pesos"], continuo["huella_pesos"])
            self.assertEqual(punto_control.ultimo(raiz / "s").name, punto_control.nombre(12))

    def test_reanudar_por_cli_prefiere_el_local_si_va_por_delante_del_espejo(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = replace(_preparar(raiz), espejo=str(raiz / "espejo"))
            self._cli(raiz, cfg, "--hasta", "6")
            sin_espejo = replace(cfg, espejo=None)
            self._cli(raiz, sin_espejo, "--reanudar", "--hasta", "9")
            reanudado = self._cli(raiz, cfg, "--reanudar")
            self.assertEqual(reanudado["paso"], 12)
            self.assertEqual(reanudado["tokens"], self._cli(raiz, replace(cfg, salida=str(raiz / "c"), espejo=None))["tokens"])

    def test_reanudar_desde_el_espejo_cuando_el_local_se_perdio(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = replace(_preparar(raiz), espejo=str(raiz / "espejo"))
            e = Entrenador(cfg)
            e.entrenar(6)
            copia = punto_control.ultimo(raiz / "espejo")
            self.assertEqual(copia.name, punto_control.nombre(6))
            nuevo = Entrenador(replace(cfg, salida=str(raiz / "otra-sesion"), espejo=None))
            nuevo.restaurar(copia)
            self.assertEqual(nuevo.estado, e.estado)


if __name__ == "__main__":
    unittest.main()
