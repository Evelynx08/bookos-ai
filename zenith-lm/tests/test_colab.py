import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

import numpy as np

from zenith_lm.entrenamiento import ConfigEntrenamiento
from zenith_lm.lotes import ConjuntoTokens, escribir_fragmento, escribir_indice

RAIZ = Path(__file__).resolve().parents[1]
CUADERNO = RAIZ / "colab/zenith_colab.ipynb"
CONFIG = RAIZ / "configs/colab-t4-125m.json"


def _celdas_de_codigo():
    cuaderno = json.loads(CUADERNO.read_text(encoding="utf-8"))
    return cuaderno, [(i, c) for i, c in enumerate(cuaderno["cells"]) if c["cell_type"] == "code"]


class Colab(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        entorno = patch.dict(os.environ, {"ZENITH_BASE": str(self.tmp / "base")})
        entorno.start()
        self.addCleanup(entorno.stop)

    def ejecutar_celdas(self):
        """Ejecuta todas las celdas como lo haría Colab con EJECUTAR=False; devuelve (contexto, salida estándar)."""
        _, celdas = _celdas_de_codigo()
        contexto, salida = {}, io.StringIO()
        with (patch.object(subprocess, "run") as ejecutar, patch.object(subprocess, "check_output") as consultar,
              patch.object(subprocess, "Popen") as lanzar, contextlib.redirect_stdout(salida)):
            for i, celda in celdas:
                exec(compile("".join(celda["source"]), f"{CUADERNO}#celda-{i}", "exec"), contexto)
        for simulado in (ejecutar, consultar, lanzar):
            simulado.assert_not_called()
        return contexto, salida.getvalue()

    def datos_sinteticos(self):
        """Entrada con el mismo reparto que espera el cuaderno: `datos/` con índice real y `tokenizer.json`."""
        entrada = self.tmp / "entrada"
        (entrada / "datos").mkdir(parents=True)
        (entrada / "tokenizer.json").write_text("{}", encoding="utf-8")
        tokens = np.arange(40) % 50
        fragmentos = [escribir_fragmento(entrada / "datos", "a", tokens, idioma="es", corpus="c"),
                      escribir_fragmento(entrada / "datos", "b", tokens, mascara=tokens % 2, idioma="ca", corpus="c")]
        escribir_indice(entrada / "datos", fragmentos, vocabulario=50)
        validacion = [escribir_fragmento(entrada / "validacion", "v", tokens, idioma="es", corpus="c")]
        escribir_indice(entrada / "validacion", validacion, vocabulario=50)
        return entrada

    def test_celdas_compilables_e_inertes_y_sin_efectos_en_disco(self):
        cuaderno, celdas = _celdas_de_codigo()
        self.assertEqual(cuaderno["nbformat"], 4)
        for _, celda in celdas:
            self.assertIsNone(celda["execution_count"])
            self.assertEqual(celda["outputs"], [])
        contexto, salida = self.ejecutar_celdas()
        for opcion in ("EJECUTAR", "MONTAR_DRIVE", "ESPEJO_EN_DRIVE", "CAMBIAR_PRECISION", "NUEVO_HORIZONTE",
                       "EXPORTAR_GGUF"):
            self.assertIs(contexto[opcion], False, opcion)
        self.assertEqual(contexto["REANUDAR"], "auto")
        self.assertFalse((self.tmp / "base").exists(), "con EJECUTAR=False no se crea nada en disco")
        plan = json.loads(salida)
        base = str(self.tmp / "base")
        self.assertTrue(all(plan[k].startswith(base) for k in ("entrada", "codigo", "datos_locales", "salida")))
        self.assertIsNone(plan["espejo"])
        self.assertFalse(plan["montar_drive"])

    def test_sin_rutas_ni_cuda_fijos_y_con_banderas_explicitas(self):
        _, celdas = _celdas_de_codigo()
        codigo = "".join("".join(c["source"]) for _, c in celdas)
        # Con `readonly=True` el espejo no podría escribir; `timeout=` de `subprocess.run` mataría sin guardar.
        for prohibido in ("readonly", "subprocess.run(orden", "cu132", "CUDA Version", "(13, 2)", "/content/"):
            self.assertNotIn(prohibido, codigo)
        for esperado in ("proceso.terminate()", "--cada-minutos", "--cambiar-precision", "--nuevo-horizonte"):
            self.assertIn(esperado, codigo)
        # Medido en Colab (Python 3.13 de sistema): no trae `ensurepip`, así que `with_pip=True` falla.
        self.assertNotIn("with_pip=True", codigo)
        self.assertIn('"--python", str(PYTHON)', codigo)
        texto = CONFIG.read_text(encoding="utf-8")
        self.assertNotIn("/content", texto)
        cfg = json.loads(texto)
        self.assertEqual(cfg["precision"], "auto")
        self.assertTrue(cfg["datos"].startswith("{ZENITH_DATOS}/") and cfg["tokenizador"].startswith("{ZENITH_DATOS}/"))
        self.assertEqual(cfg["conservar_puntos"], 3)

    def test_config_renderizada_la_acepta_el_entrenador(self):
        contexto, _ = self.ejecutar_celdas()
        cfg = contexto["renderizar_config"](json.loads(CONFIG.read_text(encoding="utf-8")), datos=self.tmp / "d",
                                            salida=self.tmp / "s", precision="fp16", micro_lote=4,
                                            espejo=self.tmp / "e")
        valida = ConfigEntrenamiento(**cfg)
        self.assertEqual((valida.precision, valida.dispositivo, valida.micro_lote, valida.acumulacion, valida.espejo),
                         ("fp16", "cuda", 4, 8, str(self.tmp / "e")))
        self.assertEqual((valida.datos, valida.tokenizador), (str(self.tmp / "d/datos"), str(self.tmp / "d/tokenizer.json")))
        self.assertNotIn("{ZENITH_DATOS}", json.dumps(cfg))
        sin_espejo = contexto["renderizar_config"](json.loads(CONFIG.read_text(encoding="utf-8")), datos=self.tmp,
                                                   salida=self.tmp, precision="bf16")
        self.assertNotIn("espejo", sin_espejo)
        self.assertEqual(sin_espejo["micro_lote"], 1)

    def test_configs_por_gpu_son_validas_y_comparten_el_lote_global(self):
        contexto, _ = self.ejecutar_celdas()
        lotes = set()
        for nombre in ("colab-t4-125m.json", "colab-l4-125m.json", "colab-a100-125m.json"):
            crudo = json.loads((RAIZ / "configs" / nombre).read_text(encoding="utf-8"))
            self.assertEqual(crudo["precision"], "auto", nombre)
            valida = ConfigEntrenamiento(**contexto["renderizar_config"](crudo, datos=self.tmp, salida=self.tmp,
                                                                          precision="bf16"))
            # Mismo lote global en las tres: es lo que permite reanudar de una GPU a otra (A4-3).
            lotes.add(valida.muestras_por_paso)
        self.assertEqual(len(lotes), 1)

    def test_precision_automatica_exige_bf16_nativo(self):
        contexto, _ = self.ejecutar_celdas()

        def informe(capacidad, bf16):
            return {"cuda": {"dispositivos": [{"capacidad": capacidad, "bf16": bf16}]}}
        elegir = contexto["elegir_precision"]
        self.assertEqual(elegir(informe([8, 9], True), "auto"), "bf16")
        # Una T4 declara bf16 por emulación (`is_bf16_supported()` es True) y aun así no debe elegirlo.
        self.assertEqual(elegir(informe([7, 5], True), "auto"), "fp16")
        self.assertEqual(elegir(informe([7, 5], False), "auto"), "fp16")
        self.assertEqual(elegir(informe([8, 9], True), "fp16"), "fp16")
        with self.assertRaises(ValueError):
            elegir(informe([7, 5], True), "bf16")
        with self.assertRaises(RuntimeError):
            elegir({"cuda": {"dispositivos": []}}, "auto")

    def test_preparar_entrada_copia_verificando_y_es_idempotente(self):
        contexto, _ = self.ejecutar_celdas()
        entrada, datos = self.datos_sinteticos(), self.tmp / "locales"
        rutas = contexto["rutas_con_marca"](json.loads(CONFIG.read_text(encoding="utf-8")))
        self.assertEqual(rutas, [Path("datos"), Path("validacion"), Path("tokenizer.json")])
        preparar = contexto["preparar_entrada"]
        self.assertEqual(preparar(rutas, entrada, datos), 7)  # datos: a.tok, b.tok, b.msk, indice.json; validacion: v.tok, indice.json; tokenizer.json
        ConjuntoTokens(datos / "datos", contexto=4, semilla=0)  # verifica SHA-256 de cada fragmento
        self.assertEqual(preparar(rutas, entrada, datos), 0)
        self.assertEqual([p.name for p in (datos / "datos").iterdir() if p.name.startswith(".")], [])
        # Una copia dañada de una sesión anterior se vuelve a copiar en vez de darse por buena.
        (datos / "datos/a.tok").write_bytes(b"danado")
        self.assertEqual(preparar(rutas, entrada, datos), 1)
        ConjuntoTokens(datos / "datos", contexto=4, semilla=0)

    def test_preparar_entrada_rechaza_origen_corrupto_sin_publicar_indice(self):
        contexto, _ = self.ejecutar_celdas()
        entrada, datos = self.datos_sinteticos(), self.tmp / "locales"
        rutas = [Path("datos")]
        with (entrada / "datos/b.tok").open("r+b") as f:
            f.write(b"\xff\xff")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            contexto["preparar_entrada"](rutas, entrada, datos)
        # `indice.json` se copia el último: su ausencia marca que la preparación no terminó.
        self.assertFalse((datos / "datos/indice.json").exists())
        self.assertFalse((datos / "datos/b.tok").exists())
        with self.assertRaises(FileNotFoundError):
            contexto["preparar_entrada"]([Path("no-existe")], entrada, datos)

    def test_paquete_zip_sustituye_a_la_entrada_y_sin_zip_no_cambia_nada(self):
        contexto, _ = self.ejecutar_celdas()
        entrada = self.datos_sinteticos()
        self.assertEqual(contexto["abrir_paquete"](entrada, self.tmp / "abierto"), entrada)
        self.assertFalse((self.tmp / "abierto").exists())
        shutil.make_archive(str(self.tmp / "zenith-entrada"), "zip", entrada)
        shutil.move(self.tmp / "zenith-entrada.zip", entrada / "zenith-entrada.zip")
        abierto = contexto["abrir_paquete"](entrada, self.tmp / "abierto")
        self.assertEqual(abierto, self.tmp / "abierto")
        ConjuntoTokens(abierto / "datos", contexto=4, semilla=0)

    def test_config_nombre_elige_el_archivo_de_configs(self):
        contexto, _ = self.ejecutar_celdas()
        self.assertEqual(contexto["CONFIG"].parent.name, "configs")
        self.assertEqual(contexto["CONFIG"].name, contexto["CONFIG_NOMBRE"])
        self.assertTrue((RAIZ / "configs" / contexto["CONFIG_NOMBRE"]).is_file())

    def test_preparar_entrada_comprueba_el_espacio_libre(self):
        contexto, _ = self.ejecutar_celdas()
        entrada, datos = self.datos_sinteticos(), self.tmp / "locales"
        uso = namedtuple("uso", "total used free")
        with patch.object(shutil, "disk_usage", return_value=uso(10, 10, 0)):
            with self.assertRaisesRegex(RuntimeError, "libres"):
                contexto["preparar_entrada"]([Path("datos")], entrada, datos)
        self.assertFalse((datos / "datos").exists())

    def test_orden_de_entrenamiento_solo_pasa_las_banderas_pedidas(self):
        contexto, _ = self.ejecutar_celdas()
        orden = contexto["orden_entrenamiento"]
        base = orden(self.tmp / "c.json", True)
        for bandera in ("--reanudar", "--cambiar-precision", "--nuevo-horizonte"):
            self.assertNotEqual(bandera in base, bandera != "--reanudar", bandera)
        self.assertNotIn("--reanudar", orden(self.tmp / "c.json", False))
        contexto.update(CAMBIAR_PRECISION=True, NUEVO_HORIZONTE=True)
        reanudando = orden(self.tmp / "c.json", True)
        self.assertTrue({"--reanudar", "--cambiar-precision", "--nuevo-horizonte"} <= set(reanudando))
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            nuevo = orden(self.tmp / "c.json", False)
        self.assertFalse({"--cambiar-precision", "--nuevo-horizonte"} & set(nuevo))
        self.assertIn("Aviso", salida.getvalue())

    def test_reanudacion_automatica_elige_entre_salida_y_espejo(self):
        contexto, _ = self.ejecutar_celdas()
        contexto.update(PYTHON=Path(sys.executable), ENTORNO={**os.environ, "PYTHONPATH": str(RAIZ)})
        hay = contexto["hay_punto_valido"]
        salida, espejo = self.tmp / "salida", self.tmp / "espejo"
        salida.mkdir()
        self.assertFalse(hay([salida, espejo]))  # ni siquiera existe el espejo
        punto = espejo / "punto-00000003.pt"
        espejo.mkdir()
        punto.write_bytes(b"contenido")
        self.assertFalse(hay([salida, espejo]), "sin huella el punto está incompleto")
        import hashlib
        punto.with_name(punto.name + ".sha256").write_text(hashlib.sha256(b"contenido").hexdigest() + "\n")
        self.assertTrue(hay([salida, espejo]))
        self.assertFalse(hay([salida]))
        punto.write_bytes(b"corrupto")
        self.assertFalse(hay([salida, espejo]))

    def test_cli_y_entorno_disponibles(self):
        ayuda = subprocess.check_output([sys.executable, "-m", "zenith_lm.entrenamiento", "--help"], text=True)
        for bandera in ("--config", "--hasta", "--reanudar", "--exportar-gguf", "--cada-minutos",
                        "--cambiar-precision", "--nuevo-horizonte"):
            self.assertIn(bandera, ayuda)
        informe = json.loads(subprocess.check_output([sys.executable, "-m", "zenith_lm.entorno"]))
        self.assertEqual(informe["python"], ".".join(map(str, sys.version_info[:3])))
