"""Paridad con NumPy, gradientes, aprendizaje, puntos de control y exportación del modelo PyTorch."""

import json
import math
import os
import pickle
import struct
import subprocess
import sys
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import test_exportacion
from zenith_lm import entorno, modelo as modelo_pt, punto_control, referencia
from zenith_lm.configuracion import PRESETS, ConfigZenith, presupuesto_entrenamiento, tabla_entrenamiento
from zenith_lm.entrenamiento import (ConfigEntrenamiento, Entrenador, ErrorNumerico, clasificar_salto,
                                      huella_pesos)
from zenith_lm.humo import escribir_cadena
from zenith_lm.lotes import IGNORAR, ConjuntoTokens, MezclaTokens, escribir_fragmento, escribir_indice
from zenith_lm.modelo import ZenithModelo
from zenith_lm.tokenizador import entrenar as entrenar_bpe

RAIZ = Path(__file__).resolve().parents[1]
IDS = [33, 72, 81, 157, 303, 58, 240, 26, 370]
CONFIGURACIONES = {
    "gqa_2_grupos": ConfigZenith(24, 3, 4, 2, 8, 48, 384, 32, theta=1000),
    "mha": ConfigZenith(16, 2, 2, 2, 8, 32, 384, 32, theta=500),
    "gqa_4_grupos": ConfigZenith(32, 2, 8, 2, 12, 40, 384, 32, theta=10000, epsilon=1e-5),
}
TORCH_DTYPE = {np.float64: torch.float64, np.float32: torch.float32}


def modelo_con_pesos_de_numpy(cfg, dtype, semilla=47, **kwargs):
    pesos = referencia.inicializar(cfg, semilla, dtype=dtype)
    m = ZenithModelo(cfg, dtype=TORCH_DTYPE[dtype], **kwargs)
    m.cargar_pesos(pesos)
    return m, pesos


def config_diminuta(datos, salida, **cambios):
    base = dict(modelo={"dim": 32, "capas": 2, "cabezas": 4, "cabezas_kv": 2, "dim_cabeza": 8, "ffn": 64,
                        "vocabulario": 64, "contexto": 32, "theta": 1000.0},
                datos=str(datos), salida=str(salida), micro_lote=4, acumulacion=2, pasos=300,
                lr=3e-3, calentamiento=10, cada_punto_control=100, semilla=7)
    return ConfigEntrenamiento(**{**base, **cambios})


class Paridad(unittest.TestCase):
    def test_nombres_formas_y_parametros_de_los_presets_sin_reservar_memoria(self):
        cfg = CONFIGURACIONES["gqa_2_grupos"]
        m = ZenithModelo(cfg)
        self.assertEqual({n: tuple(p.shape) for n, p in m.pesos().items()}, cfg.formas())
        self.assertEqual(list(m.pesos()), list(cfg.formas()))
        for nombre, esperados in (("125m", 125081664), ("400m", 394335232)):
            with self.subTest(nombre=nombre):
                meta = ZenithModelo(PRESETS[nombre], dispositivo="meta")
                self.assertEqual(sum(p.numel() for p in meta.parameters()), esperados)

    def test_logits_coinciden_con_numpy_en_tres_configuraciones(self):
        for nombre, cfg in CONFIGURACIONES.items():
            for dtype, tolerancia in ((np.float64, 1e-10), (np.float32, 1e-5)):
                with self.subTest(config=nombre, dtype=dtype.__name__):
                    m, pesos = modelo_con_pesos_de_numpy(cfg, dtype)
                    esperado, _ = referencia.logits(cfg, pesos, IDS)
                    with torch.no_grad():
                        obtenido = m(torch.tensor([IDS])).numpy()[0]
                    self.assertGreater(float(esperado.std()), 0.5)
                    np.testing.assert_allclose(obtenido, esperado, atol=tolerancia, rtol=0)

    def test_invertir_gqa_o_rope_rompe_la_paridad(self):
        cfg = CONFIGURACIONES["gqa_2_grupos"]
        m, pesos = modelo_con_pesos_de_numpy(cfg, np.float64)
        esperado, _ = referencia.logits(cfg, pesos, IDS)
        entrada = torch.tensor([IDS])

        def en_bloques(self, repeticiones, dim):
            return torch.cat([self] * repeticiones, dim=dim)

        def pares_adyacentes(x, coseno, seno):
            a, b = x[..., 0::2], x[..., 1::2]
            c = torch.cat((coseno, coseno), -1)[..., ::2]
            s = torch.cat((seno, seno), -1)[..., ::2]
            return torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)

        with torch.no_grad():
            for nombre, mutacion in (
                ("orden de grupos GQA", patch.object(torch.Tensor, "repeat_interleave", en_bloques)),
                ("pares de RoPE", patch.object(modelo_pt, "rotar", pares_adyacentes)),
            ):
                with self.subTest(mutacion=nombre), mutacion:
                    mutado = m(entrada).numpy()[0]
                    self.assertGreater(float(np.max(np.abs(mutado - esperado))), 1e-2)
            np.testing.assert_allclose(m(entrada).numpy()[0], esperado, atol=1e-10, rtol=0)

    def test_causalidad(self):
        cfg = CONFIGURACIONES["gqa_2_grupos"]
        m, _ = modelo_con_pesos_de_numpy(cfg, np.float64)
        alterados = IDS[:5] + [92] + IDS[6:]
        with torch.no_grad():
            a, b = m(torch.tensor([IDS])), m(torch.tensor([alterados]))
        torch.testing.assert_close(a[:, :5], b[:, :5], atol=1e-12, rtol=0)
        self.assertGreater(float((a[:, 5] - b[:, 5]).abs().max()), 0.1)


class Gradientes(unittest.TestCase):
    def setUp(self):
        self.cfg = CONFIGURACIONES["gqa_2_grupos"]
        self.ids = torch.tensor([IDS, IDS[::-1]])
        self.etiquetas = torch.roll(self.ids, -1, dims=1)
        self.etiquetas[:, -1] = IGNORAR

    def _gradientes(self, m, ids=None, etiquetas=None):
        m.zero_grad(set_to_none=True)
        suma, validos = m.suma_perdida(self.ids if ids is None else ids,
                                       self.etiquetas if etiquetas is None else etiquetas, trozo=5)
        (suma / validos).backward()
        return {n: p.grad.clone() for n, p in m.pesos().items()}

    def test_gradientes_finitos_y_no_nulos_en_todos_los_tensores(self):
        m, _ = modelo_con_pesos_de_numpy(self.cfg, np.float32)
        for nombre, g in self._gradientes(m).items():
            with self.subTest(tensor=nombre):
                self.assertTrue(torch.isfinite(g).all())
                self.assertGreater(float(g.abs().max()), 0)

    def test_diferencias_finitas_en_fp64(self):
        m, _ = modelo_con_pesos_de_numpy(self.cfg, np.float64)
        with torch.no_grad():
            suma, validos = m.suma_perdida(self.ids, self.etiquetas, trozo=5)
            mascara = self.etiquetas != IGNORAR
            logits = m(self.ids)[mascara]
            elegidos = logits.gather(1, self.etiquetas[mascara][:, None]).squeeze(1)
            esperado = (logits.logsumexp(dim=-1) - elegidos).sum()
            self.assertEqual(suma.dtype, torch.float64)
            self.assertEqual(int(validos), int(mascara.sum()))
            torch.testing.assert_close(suma, esperado, atol=1e-12, rtol=0)
        analiticos = self._gradientes(m)
        azar = np.random.default_rng(3)

        def perdida():
            with torch.no_grad():
                suma, validos = m.suma_perdida(self.ids, self.etiquetas)
            return float(suma / validos)

        epsilon = 1e-5
        for nombre, p in m.pesos().items():
            for posicion in azar.integers(0, p.numel(), size=3):
                with self.subTest(tensor=nombre, posicion=int(posicion)), torch.no_grad():
                    plano = p.view(-1)
                    original = float(plano[posicion])
                    plano[posicion] = original + epsilon
                    arriba = perdida()
                    plano[posicion] = original - epsilon
                    abajo = perdida()
                    plano[posicion] = original
                    numerico = (arriba - abajo) / (2 * epsilon)
                    analitico = float(analiticos[nombre].view(-1)[posicion])
                    self.assertLessEqual(abs(numerico - analitico),
                                         1e-6 * max(abs(numerico), abs(analitico)) + 1e-8)

    def test_acumular_microlotes_da_el_mismo_gradiente_con_objetivos_desiguales(self):
        m, _ = modelo_con_pesos_de_numpy(self.cfg, np.float64)
        etiquetas = self.etiquetas.clone()
        etiquetas[0, :6] = IGNORAR  # la primera muestra aporta menos objetivos que la segunda
        completo = self._gradientes(m, etiquetas=etiquetas)
        validos = int((etiquetas != IGNORAR).sum())
        m.zero_grad(set_to_none=True)
        for i in range(2):
            suma, _ = m.suma_perdida(self.ids[i:i + 1], etiquetas[i:i + 1])
            (suma / validos).backward()
        for nombre, p in m.pesos().items():
            torch.testing.assert_close(p.grad, completo[nombre], atol=1e-12, rtol=1e-9)

    def test_recomputar_activaciones_no_cambia_el_gradiente(self):
        normal, _ = modelo_con_pesos_de_numpy(self.cfg, np.float64)
        recomputado, _ = modelo_con_pesos_de_numpy(self.cfg, np.float64, recomputar=True)
        a, b = self._gradientes(normal), self._gradientes(recomputado)
        for nombre in a:
            torch.testing.assert_close(a[nombre], b[nombre], atol=1e-12, rtol=1e-9)

    def test_bf16_en_cpu_se_acerca_a_fp32(self):
        m, _ = modelo_con_pesos_de_numpy(self.cfg, np.float32)
        with torch.no_grad():
            suma, validos = m.suma_perdida(self.ids, self.etiquetas)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                suma16, validos16 = m.suma_perdida(self.ids, self.etiquetas)
        self.assertTrue(torch.isfinite(suma16))
        self.assertEqual(suma16.dtype, torch.float32)
        self.assertEqual(int(validos), int(validos16))
        self.assertLess(abs(float(suma - suma16) / int(validos)), 0.05)

    def test_inicializacion_rechaza_tensores_sin_regla(self):
        modelo = ZenithModelo(CONFIGURACIONES["gqa_2_grupos"])
        pesos = {**modelo.pesos(), "dt_bias": torch.nn.Parameter(torch.empty(16))}
        with patch.object(modelo, "pesos", return_value=pesos):
            with self.assertRaisesRegex(ValueError, "dt_bias"):
                modelo.reiniciar(0)

    def test_inicializacion_reproducible_e_independiente_del_generador_global(self):
        cfg = self.cfg
        a, b = ZenithModelo(cfg), ZenithModelo(cfg)
        a.reiniciar(5)
        torch.manual_seed(999)
        b.reiniciar(5)
        for (n, x), y in zip(a.pesos().items(), b.pesos().values(), strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        self.assertEqual(float(a.peso("blk.0.attn_norm.weight").mean()), 1.0)
        c = ZenithModelo(cfg)
        c.reiniciar(6)
        self.assertGreater(float((a.peso("blk.0.attn_q.weight") - c.peso("blk.0.attn_q.weight")).abs().max()), 0)


class Lotes(unittest.TestCase):
    def test_mezcla_respeta_pesos_idiomas_y_posicion_entera(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            escribir_cadena(raiz / "a", "a", 64, 1, 200, "es")
            escribir_cadena(raiz / "b", "b", 64, 29, 200, "en")
            fuentes = [{"ruta": str(raiz / "a"), "peso": 3, "fuente": "a"},
                       {"ruta": str(raiz / "b"), "peso": 2, "idiomas": ["en"], "fuente": "b"}]
            mezcla = MezclaTokens(fuentes, 8, 7)
            x, y, procedencias = mezcla.lote_con_procedencia(0, 60)
            self.assertEqual(len(mezcla.indices_por_idioma()["en"]), 24)
            for periodo in range(0, 60, 5):
                self.assertEqual(procedencias[periodo:periodo + 5].count(("a", "es")), 3)
                self.assertEqual(procedencias[periodo:periodo + 5].count(("b", "en")), 2)
            otra = MezclaTokens(fuentes, 8, 7)
            x2, y2, p2 = otra.lote_con_procedencia(23, 37)
            np.testing.assert_array_equal(x[23:], x2)
            np.testing.assert_array_equal(y[23:], y2)
            self.assertEqual(procedencias[23:], p2)
            self.assertEqual(mezcla.huella_muestras(), otra.huella_muestras())
            with self.assertRaisesRegex(ValueError, "ventana"):
                ConjuntoTokens(raiz / "b", 8, 7, idiomas=("es",))

    def test_ventanas_mascara_posicion_entera_y_huellas(self):
        with TemporaryDirectory() as d:
            directorio = Path(d)
            tokens = np.arange(100) % 50
            mascara = (np.arange(100) % 2).astype(bool)
            entradas = [escribir_fragmento(directorio, "a", tokens, mascara, idioma="es"),
                        escribir_fragmento(directorio, "b", tokens[:41], idioma="en")]
            escribir_indice(directorio, entradas, 64)
            conjunto = ConjuntoTokens(directorio, 10, semilla=1)
            self.assertEqual(conjunto.n_muestras, 9 + 4)
            x, y = conjunto.ventana(0)
            np.testing.assert_array_equal(x, tokens[:10])
            esperado = tokens[1:11].copy()
            esperado[~mascara[1:11]] = IGNORAR
            np.testing.assert_array_equal(y, esperado)
            # Sin máscara todos los objetivos cuentan; la ventana 9 es la primera del fragmento b.
            np.testing.assert_array_equal(conjunto.ventana(9)[1], tokens[1:11])
            # Reanudar solo necesita el entero: un lote desde la posición p no depende del historial.
            completo = conjunto.lote(0, 30)
            for inicio in (0, 7, 13, 26):
                parcial = conjunto.lote(inicio, 4)
                np.testing.assert_array_equal(parcial[0], completo[0][inicio:inicio + 4])
                np.testing.assert_array_equal(parcial[1], completo[1][inicio:inicio + 4])
            # Cada época es una permutación completa.
            vistas = {int(conjunto.permutacion(0)[i]) for i in range(conjunto.n_muestras)}
            self.assertEqual(vistas, set(range(conjunto.n_muestras)))
            self.assertEqual(sorted(conjunto.indices_por_idioma()), ["en", "es"])
            self.assertEqual(ConjuntoTokens(directorio, 10, 1).huella, conjunto.huella)
            self.assertNotEqual(ConjuntoTokens(directorio, 10, 2).huella, conjunto.huella)

    def test_rechaza_fragmentos_alterados_y_ids_fuera_de_vocabulario(self):
        with TemporaryDirectory() as d:
            directorio = Path(d)
            entrada = escribir_fragmento(directorio, "a", np.arange(40) % 30)
            escribir_indice(directorio, [entrada], 20)
            with self.assertRaisesRegex(ValueError, "vocabulario"):
                ConjuntoTokens(directorio, 8, 0).ventana(2)
            escribir_indice(directorio, [entrada], 64)
            datos = bytearray((directorio / "a.tok").read_bytes())
            datos[0] ^= 1
            (directorio / "a.tok").write_bytes(bytes(datos))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ConjuntoTokens(directorio, 8, 0)
            with self.assertRaises(ValueError):
                escribir_fragmento(directorio, "grande", np.array([70000]))


class Entrenamiento(unittest.TestCase):
    def test_aprende_una_regla_y_la_generaliza_a_secuencias_no_vistas(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            escribir_cadena(raiz / "train", "t", 64, inicio=1, longitud=4096, idioma="es")
            escribir_cadena(raiz / "val", "v", 64, inicio=29, longitud=1024, idioma="es")
            cfg = config_diminuta(raiz / "train", raiz / "salida", datos_validacion=str(raiz / "val"))
            entrenador = Entrenador(cfg)
            validacion = ConjuntoTokens(raiz / "val", 32, 7)
            ventanas_train = [entrenador.conjunto.ventana(i) for i in range(entrenador.conjunto.n_muestras)]
            ventanas_val = [validacion.ventana(i) for i in range(validacion.n_muestras)]
            self.assertTrue({tuple(x) for x, _ in ventanas_train}.isdisjoint(tuple(x) for x, _ in ventanas_val))
            pares_train = {(a, b) for x, y in ventanas_train for a, b in zip(x, y, strict=True)}
            pares_val = {(a, b) for x, y in ventanas_val for a, b in zip(x, y, strict=True)}
            self.assertEqual(len(pares_train), 60)
            self.assertEqual(pares_train, pares_val)
            self.assertLess(sum(p.numel() for p in entrenador.modelo.parameters()), 1_000_000)
            inicio = time.perf_counter()
            primera = entrenador.paso()
            self.assertAlmostEqual(primera["perdida"], math.log(64), delta=0.5)
            entrenador.entrenar()
            self.assertLess(time.perf_counter() - inicio, 60)
            registros = [json.loads(l) for l in (raiz / "salida/metricas.jsonl").read_text().splitlines()]
            ultimo = [r for r in registros if "perdida" in r][-1]
            self.assertLess(ultimo["perdida"], 0.05)
            self.assertLess(entrenador.evaluar(validacion)["es"]["perdida"], 0.05)
            completa = entrenador.evaluar(validacion, max_por_idioma=validacion.n_muestras)
            self.assertEqual(completa["es"]["tokens"], validacion.n_muestras * validacion.contexto)
            self.assertLess(completa["es"]["perdida"], 0.05)
            self.assertEqual(entrenador.estado.saltados, 0)
            # Cada métrica pedida está en el registro.
            for clave in ("perplexity", "lr", "norma_gradiente", "tokens_s", "segundos_paso", "ram_mib"):
                self.assertIsNotNone(ultimo[clave], clave)

    def test_los_parametros_se_actualizan_y_el_estado_de_adamw_pesa_8_bytes_por_parametro(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            escribir_cadena(raiz / "t", "t", 64, 1, 2048)
            entrenador = Entrenador(config_diminuta(raiz / "t", raiz / "s"))
            antes = {n: p.detach().clone() for n, p in entrenador.modelo.pesos().items()}
            entrenador.paso()
            for nombre, p in entrenador.modelo.pesos().items():
                with self.subTest(tensor=nombre):
                    self.assertGreater(float((p - antes[nombre]).abs().max()), 0)
            bytes_adam = sum(e["exp_avg"].numel() * 4 + e["exp_avg_sq"].numel() * 4
                             for e in entrenador.optimizador.state.values())
            self.assertEqual(bytes_adam, 8 * entrenador.config_modelo.parametros())

    def test_el_calendario_calienta_y_decae_al_minimo(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            escribir_cadena(raiz / "t", "t", 64, 1, 2048)
            e = Entrenador(config_diminuta(raiz / "t", raiz / "s", pasos=100, calentamiento=10, lr=1e-3))
            self.assertAlmostEqual(e.lr(0), 1e-4)
            self.assertAlmostEqual(e.lr(9), 1e-3)
            self.assertAlmostEqual(e.lr(100), 1e-4)
            self.assertTrue(all(e.lr(i) >= e.lr(i + 1) for i in range(10, 100)))

    def test_acumular_o_no_da_la_misma_perdida_y_norma_en_el_primer_paso(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            escribir_cadena(raiz / "t", "t", 64, 1, 2048)
            resultados = []
            for micro, acumulacion in ((8, 1), (2, 4)):
                e = Entrenador(config_diminuta(raiz / "t", raiz / f"s{micro}", micro_lote=micro,
                                               acumulacion=acumulacion))
                resultados.append(e.paso())
            self.assertAlmostEqual(resultados[0]["perdida"], resultados[1]["perdida"], places=5)
            self.assertAlmostEqual(resultados[0]["norma_gradiente"], resultados[1]["norma_gradiente"], places=4)

    def test_un_nan_salta_el_paso_sin_tocar_pesos_y_tres_seguidos_abortan(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            escribir_cadena(raiz / "t", "t", 64, 1, 2048)
            e = Entrenador(config_diminuta(raiz / "t", raiz / "s", acumulacion=1))
            original = e.modelo.suma_perdida
            envenenar = {"activo": False}

            def suma_perdida(*args, **kwargs):
                suma, validos = original(*args, **kwargs)
                return (suma * float("nan") if envenenar["activo"] else suma), validos

            e.modelo.suma_perdida = suma_perdida
            e.paso()
            antes = huella_pesos(e.modelo)
            envenenar["activo"] = True
            registro = e.paso()
            self.assertTrue(registro["saltado"])
            self.assertEqual(huella_pesos(e.modelo), antes)
            self.assertEqual((e.estado.saltados, e.estado.consecutivos), (1, 1))
            envenenar["activo"] = False
            self.assertFalse(e.paso()["saltado"])
            self.assertEqual(e.estado.consecutivos, 0)
            envenenar["activo"] = True
            e.paso()
            e.paso()
            with self.assertRaises(ErrorNumerico):
                e.paso()

    def test_un_desbordamiento_fp16_se_salta_sin_acercar_al_aborto_pero_un_nan_real_si(self):
        # fp16 solo se admite en CUDA, así que se prueba la regla pura que usa el bucle.
        self.assertIsNone(clasificar_salto(True, True, 65536.0))
        self.assertEqual(clasificar_salto(True, False, 65536.0), "desbordamiento_fp16")
        # Sin escalador o con la escala agotada no hay nada que reducir: es un fallo real.
        self.assertEqual(clasificar_salto(True, False, None), "no_finito")
        self.assertEqual(clasificar_salto(True, False, 1.0), "no_finito")
        # El escalador no toca la pérdida: si no es finita, el fallo es del modelo.
        self.assertEqual(clasificar_salto(False, True, 65536.0), "no_finito")
        self.assertEqual(clasificar_salto(False, False, 65536.0), "no_finito")

    def test_un_lote_sin_objetivos_no_cuenta_como_fallo_numerico(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            entrada = escribir_fragmento(raiz / "t", "t", np.arange(2048) % 61, mascara=np.zeros(2048))
            escribir_indice(raiz / "t", [entrada], 64)
            e = Entrenador(config_diminuta(raiz / "t", raiz / "s", acumulacion=1))
            for _ in range(5):
                self.assertTrue(e.paso()["saltado"])
            self.assertEqual(e.estado.consecutivos, 0)


class PuntosDeControl(unittest.TestCase):
    def _preparar(self, raiz, **cambios):
        escribir_cadena(raiz / "t", "t", 64, 1, 4096)
        cfg = config_diminuta(raiz / "t", raiz / "s", pasos=12, cada_punto_control=6, **cambios)
        (raiz / "config.json").write_text(json.dumps(asdict(cfg)))
        return cfg

    def _ejecutar(self, raiz, config, *extra):
        entorno_proceso = {**os.environ, "PYTHONPATH": str(RAIZ), "PYTHONDONTWRITEBYTECODE": "1"}
        salida = subprocess.run([sys.executable, "-m", "zenith_lm.entrenamiento", "--config", str(config), *extra],
                                capture_output=True, text=True, env=entorno_proceso, cwd=raiz, check=True)
        return json.loads(salida.stdout.strip().splitlines()[-1])

    def test_reanudar_en_otro_proceso_es_identico_bit_a_bit(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            self._preparar(raiz)
            continuo = self._ejecutar(raiz, raiz / "config.json")
            # Segunda carpeta de salida: mismos datos, misma configuración.
            config_b = json.loads((raiz / "config.json").read_text())
            config_b["salida"] = str(raiz / "s2")
            (raiz / "config-b.json").write_text(json.dumps(config_b))
            primera_mitad = self._ejecutar(raiz, raiz / "config-b.json", "--hasta", "6")
            self.assertEqual(primera_mitad["paso"], 6)
            reanudado = self._ejecutar(raiz, raiz / "config-b.json", "--reanudar")
            self.assertEqual((continuo["paso"], reanudado["paso"]), (12, 12))
            self.assertEqual(continuo["huella_pesos"], reanudado["huella_pesos"])
            self.assertEqual(continuo["tokens"], reanudado["tokens"])
            for paso in (6, 12):
                a = punto_control.cargar(raiz / "s" / punto_control.nombre(paso))
                b = punto_control.cargar(raiz / "s2" / punto_control.nombre(paso))
                self.assertEqual(a["huella_pesos"], b["huella_pesos"])
                self.assertEqual(a["estado"], b["estado"])
                self.assertEqual(a["optimizador"]["param_groups"], b["optimizador"]["param_groups"])
                for estado_a, estado_b in zip(a["optimizador"]["state"].values(),
                                              b["optimizador"]["state"].values(), strict=True):
                    for clave in ("exp_avg", "exp_avg_sq", "step"):
                        torch.testing.assert_close(estado_a[clave], estado_b[clave], atol=0, rtol=0)
                        self.assertEqual(estado_a[clave].numpy().tobytes(), estado_b[clave].numpy().tobytes())
            corte = punto_control.cargar(raiz / "s2" / punto_control.nombre(6))
            torch.testing.assert_close(corte["rng"]["cpu"], b["rng"]["cpu"], atol=0, rtol=0)

    def test_reanuda_con_otro_microlote_y_mismas_muestras(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = self._preparar(raiz, micro_lote=4, acumulacion=2)
            continuo = Entrenador(cfg)
            continuo.entrenar()
            parcial = Entrenador(replace(cfg, salida=str(raiz / "interrumpido")))
            parcial.entrenar(6)
            reanudado = Entrenador(replace(parcial.cfg, micro_lote=2, lote_global=8))
            reanudado.restaurar(parcial.salida / punto_control.nombre(6))
            reanudado.entrenar()
            self.assertEqual(continuo.estado, reanudado.estado)
            for nombre, peso in continuo.modelo.pesos().items():
                torch.testing.assert_close(peso, reanudado.modelo.peso(nombre), rtol=0, atol=1e-5)
            self.assertIn("cambio_microlote", (reanudado.salida / "metricas.jsonl").read_text())

    def test_fin_de_sesion_guarda_el_ultimo_paso_completo(self):
        with TemporaryDirectory() as d:
            e = Entrenador(self._preparar(Path(d)))
            paso = e.paso

            def solicitar_fin():
                registro = paso()
                (e.salida / "FIN_SESION").touch()
                return registro

            with patch.object(e, "paso", side_effect=solicitar_fin):
                e.entrenar()
            self.assertEqual(e.estado.paso, 1)
            ruta = punto_control.ultimo(e.salida)
            self.assertEqual(punto_control.cargar(ruta)["estado"]["paso"], 1)

    def test_rechaza_precision_distinta_salvo_autorizacion(self):
        with TemporaryDirectory() as d:
            cfg = self._preparar(Path(d))
            original = Entrenador(cfg)
            original.entrenar(1)
            destino = Entrenador(replace(cfg, precision="bf16"))
            ruta = original.salida / punto_control.nombre(1)
            with self.assertRaisesRegex(ValueError, "--cambiar-precision"):
                destino.restaurar(ruta)
            destino.restaurar(ruta, cambiar_precision=True)
            self.assertEqual(destino.estado, original.estado)
            self.assertIn("cambio_precision", (destino.salida / "metricas.jsonl").read_text())

    def test_rechaza_puntos_manipulados_incompletos_o_de_otra_configuracion(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = self._preparar(raiz)
            e = Entrenador(cfg)
            e.entrenar(2)
            ruta = e.guardar()
            Entrenador(cfg).restaurar(ruta)
            for cambios in ({"lr": 1e-3}, {"semilla": 8}, {"micro_lote": 2}, {"trozo_perdida": 16}):
                with self.subTest(cambios=cambios), self.assertRaisesRegex(ValueError, "configuración"):
                    Entrenador(replace(cfg, **cambios)).restaurar(ruta)
            Entrenador(replace(cfg, cada_punto_control=10, conservar_puntos=3)).restaurar(ruta)
            datos = bytearray(ruta.read_bytes())
            datos[len(datos) // 2] ^= 0xFF
            ruta.write_bytes(bytes(datos))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                punto_control.cargar(ruta)
            ruta.with_name(ruta.name + ".sha256").unlink()
            with self.assertRaisesRegex(ValueError, "incompleto"):
                punto_control.cargar(ruta)
            self.assertIsNone(punto_control.ultimo(raiz / "s"))
            incompatible = raiz / "metadatos-antiguos.pt"
            punto_control.guardar(incompatible, {"versiones": {"torch": torch.torch_version.TorchVersion("2.15")}})
            with self.assertRaisesRegex(pickle.UnpicklingError, "TorchVersion"):
                punto_control.cargar(incompatible)

    def test_espejo_verificado_ignora_el_punto_corrupto_mas_reciente(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            espejo = raiz / "espejo"
            rutas = [raiz / punto_control.nombre(paso) for paso in (1, 2)]
            for ruta in rutas:
                punto_control.guardar(ruta, {"valor": 7}, espejo=espejo)
                self.assertTrue(punto_control.verificar_copia(ruta, espejo / ruta.name))
            corrupto = espejo / rutas[-1].name
            corrupto.write_bytes(b"parcial")
            self.assertFalse(punto_control.verificar_copia(rutas[-1], corrupto))
            self.assertEqual(punto_control.ultimo(espejo), espejo / rutas[0].name)

    def test_cambiar_el_horizonte_exige_bandera_y_queda_registrado(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = self._preparar(raiz)
            e = Entrenador(cfg)
            e.entrenar(2)
            ruta = e.guardar()
            ampliado = replace(cfg, pasos=500)
            with self.assertRaisesRegex(ValueError, "horizonte"):
                Entrenador(ampliado).restaurar(ruta)
            otro = Entrenador(ampliado)
            otro.restaurar(ruta, nuevo_horizonte=True)
            # Fuera del calentamiento (10 pasos) la tasa depende del horizonte: lo que la bandera deja a la vista.
            self.assertNotEqual(otro.lr(11), e.lr(11))
            eventos = [json.loads(l) for l in (raiz / "s" / "metricas.jsonl").read_text().splitlines()
                       if '"nuevo_horizonte"' in l]
            self.assertEqual([(v["paso"], v["pasos_anterior"], v["pasos_nuevo"]) for v in eventos], [(2, 12, 500)])

    def test_rotacion_conserva_solo_los_ultimos_puntos_y_nunca_el_incompleto(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = replace(self._preparar(raiz), cada_punto_control=1, conservar_puntos=2)
            Entrenador(cfg).entrenar(4)
            salida = raiz / "s"
            self.assertEqual(sorted(p.name for p in salida.glob("punto-*.pt")),
                             [punto_control.nombre(3), punto_control.nombre(4)])
            self.assertEqual(sorted(p.name for p in salida.glob("punto-*.sha256")),
                             [punto_control.nombre(3) + ".sha256", punto_control.nombre(4) + ".sha256"])
            self.assertEqual(punto_control.ultimo(salida), salida / punto_control.nombre(4))
            with self.assertRaisesRegex(ValueError, "al menos"):
                punto_control.rotar(salida, 0)

    def test_restaura_posicion_estado_y_pesos(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            cfg = self._preparar(raiz)
            e = Entrenador(cfg)
            e.entrenar(5)
            ruta = e.guardar()
            otro = Entrenador(cfg)
            otro.restaurar(ruta)
            self.assertEqual(asdict(otro.estado), asdict(e.estado))
            self.assertEqual(otro.estado.muestras, 5 * 8)
            self.assertEqual(huella_pesos(otro.modelo), huella_pesos(e.modelo))
            self.assertEqual(punto_control.ultimo(raiz / "s"), ruta)
            contenido = punto_control.cargar(ruta)
            self.assertEqual(contenido["dispositivo"], "cpu")
            self.assertIs(type(contenido["versiones"]["torch"]), str)
            self.assertEqual(contenido["versiones"]["torch"], str(torch.__version__))


class Exportacion(unittest.TestCase):
    def _entrenar_diminuto(self, raiz):
        ruta = raiz / "tokenizer.json"
        tok = entrenar_bpe(test_exportacion.TEXTOS * 4, ruta, 384)
        ids = np.concatenate([tok.encode(t).ids for t in test_exportacion.TEXTOS * 8])
        escribir_indice(raiz / "datos", [escribir_fragmento(raiz / "datos", "t", ids)], tok.get_vocab_size())
        cfg_modelo = ConfigZenith(64, 3, 4, 2, 16, 128, tok.get_vocab_size(), 256, theta=1000.0)
        cfg = ConfigEntrenamiento(modelo=asdict(cfg_modelo), datos=str(raiz / "datos"), salida=str(raiz / "s"),
                                  tokenizador=str(ruta), contexto=16, micro_lote=2, pasos=3, lr=1e-2,
                                  calentamiento=1)
        e = Entrenador(cfg)
        # Pesos con la escala de la referencia para que los logits distingan errores de orden o de RoPE.
        e.modelo.cargar_pesos(referencia.inicializar(cfg_modelo, 47))
        e.entrenar()
        return ruta, tok, cfg_modelo, e

    def test_pesos_entrenados_exportan_y_coinciden_con_la_referencia_numpy(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            _, tok, cfg_modelo, e = self._entrenar_diminuto(raiz)
            pesos = e.modelo.pesos_numpy()
            ids = tok.encode(test_exportacion.TEXTOS[0]).ids
            esperado, _ = referencia.logits(cfg_modelo, pesos, ids)
            with torch.no_grad():
                obtenido = e.modelo(torch.tensor([ids])).numpy()[0]
            np.testing.assert_allclose(obtenido, esperado, atol=1e-4, rtol=0)
            destino = raiz / "diminuto.gguf"
            e.exportar_gguf(destino)
            with destino.open("rb") as f:
                magia, version, tensores, _ = struct.unpack("<4sIQQ", f.read(24))
            self.assertEqual((magia, version, tensores), (b"GGUF", 3, len(cfg_modelo.formas())))
            # Un punto restaurado exporta exactamente los mismos pesos.
            otro = Entrenador(e.cfg)
            otro.restaurar(punto_control.ultimo(raiz / "s"))
            np.testing.assert_array_equal(otro.modelo.pesos_numpy()["blk.1.ffn_up.weight"], pesos["blk.1.ffn_up.weight"])

    @unittest.skipUnless(test_exportacion.LLAMA_SERVER, "Define ZENITH_INFERENCE_LLAMA_SERVER para comparar con llama-server")
    def test_gguf_entrenado_coincide_con_llama_server(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            _, _, cfg_modelo, e = self._entrenar_diminuto(raiz)
            pesos = e.modelo.pesos_numpy()

            def preparar(directorio):
                ruta = directorio / "tokenizer.json"
                tok = entrenar_bpe(test_exportacion.TEXTOS * 4, ruta, 384)
                return ruta, tok, cfg_modelo, pesos

            caso = test_exportacion.MotorReal("test_paridad_gguf_con_el_motor_de_aster")
            with patch.object(test_exportacion, "preparar_modelo", preparar):
                caso.test_paridad_gguf_con_el_motor_de_aster()


class Entorno(unittest.TestCase):
    def test_informe_de_entorno(self):
        informe = entorno.informe()
        self.assertEqual(informe["torch"], torch.__version__)
        self.assertIn("disponible", informe["cuda"])
        self.assertGreater(informe["ram_mib"]["total"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "Este equipo no tiene GPU NVIDIA; la prueba CUDA se ejecuta en el sobremesa o en Colab")
    def test_humo_cuda(self):
        cfg = CONFIGURACIONES["gqa_2_grupos"]
        m, pesos = modelo_con_pesos_de_numpy(cfg, np.float32)
        esperado, _ = referencia.logits(cfg, pesos, IDS)
        m.cuda()
        with torch.no_grad():
            np.testing.assert_allclose(m(torch.tensor([IDS], device="cuda")).cpu().numpy()[0], esperado, atol=1e-4, rtol=0)


class Presupuesto(unittest.TestCase):
    def test_tabla_de_la_documentacion_y_formulas(self):
        doc = (RAIZ / "docs/04-entrenamiento-y-datos.md").read_text(encoding="utf-8")
        self.assertIn(tabla_entrenamiento(), doc)
        cfg = PRESETS["125m"]
        sin = presupuesto_entrenamiento(cfg, 2048)
        self.assertEqual(sin["pesos_f32"] + sin["gradientes_f32"] + sin["adamw_f32"], 16 * cfg.parametros())
        con = presupuesto_entrenamiento(cfg, 2048, recomputar=True)
        self.assertLess(con["activaciones_f32"], sin["activaciones_f32"] / 10)
        doble = presupuesto_entrenamiento(cfg, 2048, micro_lote=2)
        self.assertEqual(doble["activaciones_f32"], 2 * sin["activaciones_f32"])
