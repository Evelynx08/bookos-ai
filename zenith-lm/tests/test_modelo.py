import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from zenith_lm.configuracion import (
    MIB, PRESETS, QWEN3_1_7B, ConfigZenith, tabla_computo, tabla_memoria,
)
from zenith_lm.referencia import inicializar, logits


class Configuracion(unittest.TestCase):
    def test_dimensiones_y_conteos(self):
        for nombre, esperados in (("125m", 125081664), ("400m", 394335232)):
            self.assertEqual(PRESETS[nombre].parametros(), esperados)
        self.assertEqual(QWEN3_1_7B.parametros(), 1720574976)
        self.assertEqual(len(QWEN3_1_7B.formas()), 310)
        for cambios in ({"cabezas_kv": 2}, {"dim_cabeza": 15}, {"ffn": 0}, {"theta": np.nan}):
            with self.subTest(cambios=cambios), self.assertRaises(ValueError):
                replace(PRESETS["125m"], **cambios)

    def test_caches_y_presupuesto(self):
        cfg = PRESETS["125m"]
        self.assertEqual(cfg.memoria(2048)["kv_f16"], 45 * MIB)
        self.assertEqual(cfg.memoria(32768)["kv_f16"], 720 * MIB)
        corta, larga = cfg.memoria(2048, 22), cfg.memoria(32768, 22)
        self.assertEqual(corta["estado_gdn_f32"], 3497472)
        self.assertEqual(corta["estado_gdn_f32"], larga["estado_gdn_f32"])
        self.assertEqual((corta["kv_f16"], larga["kv_f16"]), (12 * MIB, 192 * MIB))
        self.assertEqual(cfg.memoria(2048)["adamw_f32_sin_activaciones"], 16 * cfg.parametros())

    def test_tablas_de_documentacion(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        self.assertIn(tabla_memoria(), (docs / "03-zenith-lm.md").read_text(encoding="utf-8"))
        self.assertIn(tabla_computo(), (docs / "04-entrenamiento-y-datos.md").read_text(encoding="utf-8"))


class Oraculo(unittest.TestCase):
    def test_causalidad_y_cache_por_bloques_y_por_token(self):
        cfg = ConfigZenith(24, 3, 4, 2, 8, 48, 384, 32, theta=1000)
        ids = [33, 72, 81, 157, 303, 58, 240, 26, 370]
        for dtype, tolerancia in ((np.float64, 1e-10), (np.float32, 1e-5)):
            with self.subTest(dtype=dtype):
                pesos = inicializar(cfg, 47, dtype=dtype)
                self.assertEqual(sum(p.size for p in pesos.values()), cfg.parametros())
                secuencia, cache = logits(cfg, pesos, ids)
                self.assertEqual(secuencia.dtype, dtype)
                self.assertGreater(float(secuencia.std()), 0.5)
                for trozos in ([[i] for i in ids], [ids[:3], ids[3:7], ids[7:]]):
                    incremental, estado, pos = [], None, 0
                    for trozo in trozos:
                        salida, estado = logits(cfg, pesos, trozo, estado, pos)
                        incremental.extend(salida)
                        pos += len(trozo)
                    np.testing.assert_allclose(secuencia, incremental, atol=tolerancia, rtol=0)
                    for a, b in zip(cache.capas, estado.capas, strict=True):
                        self.assertEqual(a[0].shape, (len(ids), cfg.cabezas_kv, cfg.dim_cabeza))
                        np.testing.assert_allclose(a, b, atol=tolerancia, rtol=0)

                alterada, _ = logits(cfg, pesos, ids[:5] + [92] + ids[6:])
                np.testing.assert_array_equal(alterada[:5], secuencia[:5])
                self.assertGreater(float(np.max(np.abs(alterada[5] - secuencia[5]))), 0.1)
                desplazada, _ = logits(cfg, pesos, ids, desde=13)
                np.testing.assert_allclose(desplazada, secuencia, atol=tolerancia, rtol=0)

    def test_rechaza_ids_y_cache_fuera_de_la_secuencia(self):
        cfg = ConfigZenith(16, 1, 2, 1, 8, 32, 300, 3)
        pesos = inicializar(cfg, 4)
        _, cache = logits(cfg, pesos, [34, 36])
        for ids, estado, desde in (([], None, 0), ([-1], None, 0), ([300], None, 0),
                                   ([34.0], None, 0), ([32], cache, 1), ([32, 33], cache, 2)):
            with self.subTest(ids=ids, desde=desde), self.assertRaises(ValueError):
                logits(cfg, pesos, ids, estado, desde)
