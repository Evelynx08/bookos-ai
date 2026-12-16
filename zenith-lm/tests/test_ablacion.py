"""Controles de la fase 1 sobre núcleos pequeños en CPU."""

import math
import unittest

import torch
import torch.nn.functional as F

from zenith_lm.ablacion import atencion_ventana, gdn_recurrente, gdn_wy


def entradas_gdn(semilla, dtype):
    rng = torch.Generator().manual_seed(semilla)
    q, k = (F.normalize(torch.randn(2, 3, 11, 5, generator=rng, dtype=dtype), dim=-1) for _ in range(2))
    v = torch.randn(2, 3, 11, 7, generator=rng, dtype=dtype)
    estado = torch.randn(2, 3, 5, 7, generator=rng, dtype=dtype)
    log_alpha, beta = (torch.rand(2, 3, 11, generator=rng, dtype=dtype) for _ in range(2))
    return q, k, v, -log_alpha, beta, estado


class Ablacion(unittest.TestCase):
    def test_wy_reproduce_salidas_y_estado_recurrentes_en_tres_semillas(self):
        for semilla in (3, 17, 47):
            for dtype, tolerancia in ((torch.float64, 1e-12), (torch.float32, 2e-6)):
                datos = entradas_gdn(semilla, dtype)
                datos[3][..., 1] = -1000
                datos[3][..., 2] = 0
                datos[4][..., 3] = 0
                datos[4][..., 4] = 1
                esperado = gdn_recurrente(*datos)
                for bloque in (1, 3, 7, 11, 16):
                    with self.subTest(semilla=semilla, dtype=dtype, bloque=bloque):
                        torch.testing.assert_close(gdn_wy(*datos, bloque=bloque), esperado, atol=tolerancia, rtol=0)

    def test_wy_reproduce_gradientes_de_proyecciones_puertas_y_estado(self):
        for semilla in (3, 17, 47):
            with self.subTest(semilla=semilla):
                datos = entradas_gdn(semilla, torch.float64)
                datos[3][..., 1] = -1000
                datos[4][..., 3] = 0
                datos[4][..., 4] = 1
                datos = tuple(t.requires_grad_() for t in datos)
                esperados, estado = gdn_recurrente(*datos)
                gradientes = torch.autograd.grad(esperados.square().sum() + estado.square().sum(), datos)
                obtenidos, estado = gdn_wy(*datos, bloque=4)
                otros = torch.autograd.grad(obtenidos.square().sum() + estado.square().sum(), datos)
                torch.testing.assert_close(otros, gradientes, atol=1e-11, rtol=0)

    def test_contrato_gdn_y_estado_bf16_en_fp32(self):
        datos = entradas_gdn(17, torch.float64)
        for operacion in (gdn_recurrente, lambda *xs: gdn_wy(*xs, bloque=4)):
            with self.assertRaisesRegex(ValueError, "normalizadas"):
                operacion(datos[0], datos[1] * 2, *datos[2:])
            for puertas in ((datos[3].abs() + 1, datos[4]), (datos[3], datos[4] + 1)):
                with self.assertRaisesRegex(ValueError, "beta"):
                    operacion(*datos[:3], *puertas, datos[-1])
            bf16 = tuple(t.to(torch.bfloat16) for t in datos)
            resultado = operacion(*bf16)
            self.assertTrue(all(t.dtype == torch.float32 for t in resultado))
            # Con estas entradas BF16 la desviación máxima medida frente a FP64 fue 0,0061.
            torch.testing.assert_close(resultado, operacion(*datos), atol=0.008, rtol=0, check_dtype=False)

    def test_prefill_wy_continua_en_modo_recurrente_y_respeta_causalidad(self):
        *secuencias, estado = entradas_gdn(47, torch.float64)
        esperado, final = gdn_wy(*secuencias, estado, bloque=7)
        eje = (-2, -2, -2, -1, -1)
        prefijo, intermedio = gdn_wy(*(t.narrow(dim, 0, 5) for t, dim in zip(secuencias, eje, strict=True)),
                                     estado, bloque=7)
        sufijo, continuado = gdn_recurrente(*(t.narrow(dim, 5, 6) for t, dim in zip(secuencias, eje, strict=True)),
                                           intermedio)
        torch.testing.assert_close(prefijo, esperado[..., :5, :], atol=1e-12, rtol=0)
        torch.testing.assert_close(sufijo, esperado[..., 5:, :], atol=1e-12, rtol=0)
        torch.testing.assert_close(continuado, final, atol=1e-12, rtol=0)

    def test_swa_coincide_con_la_ventana_literal_y_el_sufijo_con_cache(self):
        q, k, v, *_ = entradas_gdn(17, torch.float64)
        for ventana in (1, 4, q.shape[-2], q.shape[-2] + 2):
            with self.subTest(ventana=ventana):
                salidas = []
                for t in range(q.shape[-2]):
                    tramo = slice(max(0, t - ventana + 1), t + 1)
                    logits = q[..., t:t + 1, :] @ k[..., tramo, :].transpose(-1, -2) / math.sqrt(q.shape[-1])
                    salidas.append(logits.softmax(-1) @ v[..., tramo, :])
                esperado = torch.cat(salidas, dim=-2)
                obtenido = atencion_ventana(q, k, v, ventana)
                torch.testing.assert_close(obtenido, esperado, atol=1e-12, rtol=0)
                inicio = max(0, 6 - ventana + 1)
                sufijo = atencion_ventana(q[..., 6:, :], k[..., inicio:, :], v[..., inicio:, :], ventana)
                torch.testing.assert_close(sufijo, esperado[..., 6:, :], atol=1e-12, rtol=0)
        global_ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.testing.assert_close(atencion_ventana(q, k, v, q.shape[-2]), global_, atol=1e-12, rtol=0)
