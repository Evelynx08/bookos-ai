"""Brazos del Ciclo 2.2 (A2-2): NoPE-global, SWA, Canon, C1 y C5 frente a un oráculo NumPy FP64.

El oráculo recorre posiciones y cabezas con bucles explícitos y no comparte código con `modelo.py`.
No hay prueba de prefill+decode con caché: el modelo PyTorch no tiene ruta de decodificación (solo
entrena), y `referencia.py` rechaza las variantes. Queda pendiente hasta que exista ese runtime.
"""

import json
import unittest
from dataclasses import asdict, replace
from math import sqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from zenith_lm import referencia
from zenith_lm.configuracion import ConfigZenith, presupuesto_entrenamiento
from zenith_lm.diseno import BRAZOS, GEOMETRIAS, ajustar_candidato, recuento
from zenith_lm.exportar_gguf import exportar
from zenith_lm.modelo import ZenithModelo, _canon, _conv_causal

BASE = dict(dim=24, capas=4, cabezas=4, cabezas_kv=2, dim_cabeza=8, ffn=40, vocabulario=64, contexto=16,
            theta=1000.0)
# Con T=9 y ventana 3 las capas locales descartan claves, y con periodo 2 las capas 1 y 3 son globales.
VARIANTES = {
    "nope_global": dict(periodo_global=2, nope_global=True),
    "swa": dict(periodo_global=2, ventana=3),
    "swa_ventana_1_sin_capas_globales": dict(periodo_global=5, ventana=1),
    "canon_abcd": dict(canon="ABCD"),
    "canon_ac": dict(canon="AC", nucleo_conv=3),
    "c1": dict(periodo_global=2, ventana=3, nope_global=True, canon="ABCD"),
    # Periodo 4 en 8 capas, como los brazos de `diseno.BRAZOS`: las capas 3 y 7 son globales.
    "c1_periodo_4": dict(capas=8, periodo_global=4, ventana=3, nope_global=True, canon="ABCD"),
    "c5": dict(atencion_cada=2),
    "c5_canon_k3": dict(atencion_cada=3, canon="ABCD", nucleo_conv=3),
}
IDS = [5, 17, 3, 60, 22, 41, 8, 8, 30]


def config(**cambios) -> ConfigZenith:
    return ConfigZenith(**{**BASE, **cambios})


def pesos_aleatorios(cfg: ConfigZenith, semilla: int = 3) -> dict[str, np.ndarray]:
    """Normas distintas de 1 y convoluciones con peso apreciable: si una rama quedara desconectada,
    el oráculo lo vería porque el efecto de cada sitio es mucho mayor que la tolerancia."""
    rng = np.random.default_rng(semilla)
    pesos = referencia.inicializar(cfg, semilla, dtype=np.float64)
    for nombre, w in pesos.items():
        if w.ndim == 1:
            w[:] = 1 + 0.2 * rng.standard_normal(w.shape)
    return pesos


def modelo_con(cfg, pesos, dtype=torch.float64):
    m = ZenithModelo(cfg, dtype=dtype)
    m.cargar_pesos(pesos)
    return m


# --- Oráculo NumPy FP64 ---------------------------------------------------------------------------

def _rms(x, escala, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * escala


def _conv(x, w):
    y = np.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(w.shape[1]):
            if t - j >= 0:
                y[t] += w[:, j] * x[t - j]
    return y


def _rope(x, pos, theta):
    mitad = x.shape[-1] // 2
    ang = pos * theta ** (-np.arange(mitad) * 2 / x.shape[-1])
    a, b = x[..., :mitad], x[..., mitad:]
    return np.concatenate((a * np.cos(ang) - b * np.sin(ang), b * np.cos(ang) + a * np.sin(ang)), -1)


def oraculo(cfg, W, ids):
    x = W["token_embd.weight"][ids]
    T, dh = len(ids), cfg.dim_cabeza
    for capa in range(cfg.capas):
        def p(n):
            return W[f"blk.{capa}.{n}.weight"]
        h = _rms(x, p("attn_norm"), cfg.epsilon)
        if "A" in cfg.canon:
            h = h + _conv(h, p("canon_a"))
        if cfg.capa_conv(capa):
            b, c, xx = np.split(h @ p("shortconv_in").T, 3, axis=-1)
            x = x + (c * _conv(b * xx, p("shortconv_conv"))) @ p("shortconv_out").T
        else:
            qkv = np.concatenate((h @ p("attn_q").T, h @ p("attn_k").T, h @ p("attn_v").T), -1)
            if "B" in cfg.canon:
                qkv = qkv + _conv(qkv, p("canon_b"))
            q, k, v = np.split(qkv, [cfg.cabezas * dh, (cfg.cabezas + cfg.cabezas_kv) * dh], axis=-1)
            q, k, v = q.reshape(T, cfg.cabezas, dh), k.reshape(T, cfg.cabezas_kv, dh), v.reshape(T, cfg.cabezas_kv, dh)
            q, k = _rms(q, p("attn_q_norm"), cfg.epsilon), _rms(k, p("attn_k_norm"), cfg.epsilon)
            if not (cfg.nope_global and cfg.capa_global(capa)):
                q = np.stack([_rope(q[t], t, cfg.theta) for t in range(T)])
                k = np.stack([_rope(k[t], t, cfg.theta) for t in range(T)])
            salida = np.zeros((T, cfg.cabezas, dh))
            for t in range(T):
                for cab in range(cfg.cabezas):
                    kv = cab // (cfg.cabezas // cfg.cabezas_kv)
                    visibles = [s for s in range(t + 1) if not cfg.capa_local(capa) or t - s < cfg.ventana]
                    puntos = np.array([q[t, cab] @ k[s, kv] / sqrt(dh) for s in visibles])
                    peso = np.exp(puntos - puntos.max())
                    peso /= peso.sum()
                    salida[t, cab] = sum(w * v[s, kv] for w, s in zip(peso, visibles))
            x = x + salida.reshape(T, -1) @ p("attn_output").T
        h = _rms(x, p("ffn_norm"), cfg.epsilon)
        if "C" in cfg.canon:
            h = h + _conv(h, p("canon_c"))
        puerta = h @ p("ffn_gate").T
        if "D" in cfg.canon:
            puerta = puerta + _conv(puerta, p("canon_d"))
        x = x + (puerta / (1 + np.exp(-puerta)) * (h @ p("ffn_up").T)) @ p("ffn_down").T
    return _rms(x, W["output_norm.weight"], cfg.epsilon) @ W["token_embd.weight"].T


class OraculoNumpy(unittest.TestCase):
    def test_logits_fp64_de_cada_brazo_coinciden_con_el_oraculo(self):
        for nombre, cambios in VARIANTES.items():
            with self.subTest(brazo=nombre):
                cfg = config(**cambios)
                pesos = pesos_aleatorios(cfg)
                esperado = oraculo(cfg, pesos, IDS)
                with torch.no_grad():
                    obtenido = modelo_con(cfg, pesos)(torch.tensor([IDS])).numpy()[0]
                self.assertGreater(float(esperado.std()), 0.3)
                np.testing.assert_allclose(obtenido, esperado, atol=1e-10, rtol=0)

    def test_el_oraculo_discrimina_cada_factor(self):
        # Si un factor no hiciera nada, el oráculo de C0 coincidiría con el del brazo y la prueba
        # anterior no probaría nada sobre él. Con los mismos pesos, cada factor tiene que mover los logits.
        # Se comparan la ventana, NoPE y Canon con el control con los mismos tensores.
        control = config()
        for nombre in ("nope_global", "swa", "canon_abcd"):
            with self.subTest(brazo=nombre):
                cfg = config(**VARIANTES[nombre])
                pesos = pesos_aleatorios(cfg)
                solo_c0 = {n: pesos[n] for n in control.formas()}
                self.assertGreater(float(np.abs(oraculo(cfg, pesos, IDS) - oraculo(control, solo_c0, IDS)).max()), 1e-3)


class Propiedades(unittest.TestCase):
    def test_con_ventana_mayor_o_igual_que_t_swa_es_igual_a_global(self):
        # Las capas «locales» con W >= T ven todo el prefijo: mismos tensores que C0, mismos logits.
        cfg = config(periodo_global=2, ventana=len(IDS))
        pesos = pesos_aleatorios(cfg)
        with torch.no_grad():
            swa = modelo_con(cfg, pesos)(torch.tensor([IDS]))
            global_ = modelo_con(config(), pesos)(torch.tensor([IDS]))
        np.testing.assert_allclose(swa.numpy(), global_.numpy(), atol=1e-12, rtol=0)

    def test_causalidad_e_invarianza_al_lote(self):
        for nombre, cambios in VARIANTES.items():
            with self.subTest(brazo=nombre):
                cfg = config(**cambios)
                m = modelo_con(cfg, pesos_aleatorios(cfg))
                futuro = [*IDS[:-1], (IDS[-1] + 7) % cfg.vocabulario]
                otro = [(i + 3) % cfg.vocabulario for i in IDS]
                with torch.no_grad():
                    a = m(torch.tensor([IDS, otro]))
                    b = m(torch.tensor([futuro]))
                    sola = m(torch.tensor([IDS]))
                # Cambiar el último token no altera los logits de los anteriores.
                np.testing.assert_allclose(a[0, :-1].numpy(), b[0, :-1].numpy(), atol=1e-12, rtol=0)
                self.assertGreater(float((a[0, -1] - b[0, -1]).abs().max()), 1e-6)
                np.testing.assert_allclose(a[0].numpy(), sola[0].numpy(), atol=1e-12, rtol=0)

    def test_todos_los_tensores_reciben_gradiente_y_recomputar_no_lo_cambia(self):
        for nombre, cambios in VARIANTES.items():
            with self.subTest(brazo=nombre):
                cfg = config(**cambios)
                pesos = pesos_aleatorios(cfg)
                ids = torch.tensor([IDS, IDS[::-1]])
                gradientes = []
                for recomputar in (False, True):
                    m = ZenithModelo(cfg, dtype=torch.float64, recomputar=recomputar)
                    m.cargar_pesos(pesos)
                    m.suma_perdida(ids, ids)[0].backward()
                    gradientes.append({n: p.grad.clone() for n, p in m.pesos().items()})
                for n, g in gradientes[0].items():
                    # Con ventana 1 el softmax tiene una sola clave: Q, K y sus normas no influyen
                    # en la salida y su gradiente es cero salvo ruido de redondeo.
                    if cfg.ventana == 1 and any(s in n for s in ("attn_q", "attn_k")):
                        self.assertLess(float(g.abs().max()), 1e-12, n)
                        continue
                    self.assertGreater(float(g.abs().max()), 0.0, n)
                    np.testing.assert_allclose(gradientes[1][n].numpy(), g.numpy(), atol=1e-12, rtol=0)

    def test_bf16_sin_nan(self):
        for nombre, cambios in VARIANTES.items():
            with self.subTest(brazo=nombre):
                cfg = config(**cambios)
                # Como en el entrenador: pesos FP32 y autocast; el flujo residual sigue en FP32.
                m = ZenithModelo(cfg)
                m.reiniciar(1)
                with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                    self.assertTrue(torch.isfinite(m(torch.tensor([IDS]))).all())


class Convolucion(unittest.TestCase):
    def test_conv_causal_frente_a_bucle_y_gradcheck(self):
        g = torch.Generator().manual_seed(1)
        x = torch.randn(2, 7, 5, dtype=torch.float64, generator=g, requires_grad=True)
        w = torch.randn(5, 4, dtype=torch.float64, generator=g, requires_grad=True)
        esperado = np.stack([_conv(x[i].detach().numpy(), w.detach().numpy()) for i in range(2)])
        np.testing.assert_allclose(_conv_causal(x, w).detach().numpy(), esperado, atol=1e-12, rtol=0)
        self.assertTrue(torch.autograd.gradcheck(_conv_causal, (x, w)))
        self.assertTrue(torch.autograd.gradcheck(_canon, (x, w)))

    def test_canon_conserva_el_tipo_de_la_activacion(self):
        # Sin esto, Canon-B subiría Q, K y V a FP32 antes de SDPA cuando el autocast los deja en BF16.
        x, w = torch.randn(1, 5, 3, dtype=torch.bfloat16), torch.randn(3, 4)
        self.assertEqual(_canon(x, w).dtype, torch.bfloat16)

    def test_canon_con_pesos_cero_es_la_identidad(self):
        x = torch.randn(1, 6, 3, dtype=torch.float64)
        torch.testing.assert_close(_canon(x, torch.zeros(3, 4, dtype=torch.float64)), x, atol=0, rtol=0)

    def test_cola_de_n_menos_1_tokens_reproduce_la_convolucion_completa(self):
        # Decodificar token a token solo necesita los k-1 anteriores: el resultado del sufijo con esa
        # cola de contexto es igual al de la secuencia entera.
        x = torch.randn(1, 12, 4, dtype=torch.float64)
        w = torch.randn(4, 4, dtype=torch.float64)
        completa = _conv_causal(x, w)
        for corte in (1, 5, 11):
            sufijo = _conv_causal(x[:, corte - min(corte, 3):], w)[:, min(corte, 3):]
            torch.testing.assert_close(sufijo, completa[:, corte:], atol=1e-12, rtol=0)


class Configuracion(unittest.TestCase):
    def test_c0_por_defecto_y_viaje_por_json(self):
        self.assertTrue(config().es_c0)
        for nombre, cambios in VARIANTES.items():
            cfg = config(**cambios)
            self.assertFalse(cfg.es_c0, nombre)
            # `ConfigEntrenamiento.modelo` suele ser `asdict(ConfigZenith)` guardado como JSON: los
            # campos nuevos no deben cambiar de valor ni de tipo al pasar por ahí.
            self.assertEqual(ConfigZenith(**json.loads(json.dumps(asdict(cfg)))), cfg, nombre)

    def test_combinaciones_incoherentes_se_rechazan(self):
        for cambios in (dict(ventana=4), dict(periodo_global=2), dict(nope_global=True), dict(canon="AA"),
                        dict(canon="E"), dict(canon=1), dict(ventana=-1), dict(nucleo_conv=0),
                        dict(canon="DA"),
                        # Variantes que calculan lo mismo que C0 pero no serían `es_c0`.
                        dict(periodo_global=1, ventana=3), dict(ventana=16, periodo_global=2),
                        dict(periodo_global=5, nope_global=True), dict(atencion_cada=1),
                        dict(atencion_cada=2, periodo_global=2, ventana=3),
                        # Con 4 capas y periodo 5 ninguna es global: NoPE no actúa y el brazo sería SWA puro,
                        # aunque `ventana > 0` haga pasar la comprobación de coherencia con `periodo_global`.
                        dict(periodo_global=5, ventana=3, nope_global=True)):
            with self.subTest(cambios=cambios), self.assertRaises(ValueError):
                config(**cambios)
        # Borde válido: periodo == capas deja exactamente una capa global (la última).
        cfg = config(periodo_global=4, ventana=3, nope_global=True)
        self.assertEqual([cfg.capa_global(i) for i in range(4)], [False, False, False, True])

    def test_estructura_de_las_capas(self):
        cfg = config(periodo_global=2, ventana=3)
        self.assertEqual([cfg.capa_global(i) for i in range(4)], [False, True, False, True])
        self.assertEqual([cfg.capa_local(i) for i in range(4)], [True, False, True, False])
        self.assertFalse(any(config(periodo_global=2, nope_global=True).capa_local(i) for i in range(4)))
        cfg = config(atencion_cada=3, capas=7)
        self.assertEqual([cfg.capa_conv(i) for i in range(7)], [True, True, False, True, True, False, True])

    def test_variantes_rechazadas_donde_solo_se_modela_c0(self):
        cfg = config(**VARIANTES["c1"])
        with self.assertRaises(ValueError):
            cfg.memoria(16)
        with self.assertRaises(ValueError):
            presupuesto_entrenamiento(cfg, 16)
        with self.assertRaises(ValueError):
            exportar(Path("no-se-escribe.gguf"), cfg, {}, Path("no-se-lee.json"))
        with self.assertRaises(ValueError):
            referencia.logits(cfg, {}, [1, 2])


class Recuentos(unittest.TestCase):
    def test_recuento_independiente_coincide_con_formas_y_con_el_modulo(self):
        for nombre, cambios in {**VARIANTES, **{k: v for k, v in BRAZOS.items()}}.items():
            with self.subTest(brazo=nombre):
                cfg = config(**{**cambios, "ventana": min(cambios.get("ventana", 0), 8)})
                # La independencia real está en el oráculo; aquí se contrasta el recuento con `formas()`.
                self.assertEqual(recuento(cfg).total, cfg.parametros())

    def test_el_modulo_en_meta_tiene_los_parametros_que_dice_el_recuento(self):
        # En `meta` no se reserva memoria, así que sirve para las 125M. Es en parte tautológica:
        # `__init__` crea los parámetros desde `formas()`. Solo detecta claves duplicadas o perdidas en
        # `_clave` y tensores que el módulo añada por su cuenta; la independencia real es de `recuento()`.
        candidatos = {f"{g}/{b}": ajustar_candidato(control, **variante)[0]
                      for g, control in GEOMETRIAS.items() for b, variante in BRAZOS.items()}
        candidatos.update({f"variante/{n}": config(**c) for n, c in VARIANTES.items()})
        self.assertEqual(len(candidatos), len(GEOMETRIAS) * len(BRAZOS) + len(VARIANTES))
        for nombre, cfg in candidatos.items():
            with self.subTest(brazo=nombre):
                modelo = ZenithModelo(cfg, dispositivo="meta")
                self.assertEqual(sum(p.numel() for p in modelo.parameters()), recuento(cfg).total)
                self.assertEqual(recuento(cfg).total, cfg.parametros())

    def test_un_mezclador_convolucional_tiene_la_cifra_esperada(self):
        # d=24, k=4: in_proj 3·24², conv 24·4 y out_proj 24². Dos capas conv y dos de atención.
        cfg = config(atencion_cada=2)
        r = recuento(cfg)
        self.assertEqual((r.capas_conv, r.conv_por_capa), (2, 3 * 576 + 96 + 576))
        # Y la diferencia con C0 es la de cambiar atención por convolución en esas dos capas.
        self.assertEqual(r.total - recuento(config()).total, 2 * (r.conv_por_capa - r.atencion_por_capa))


class Inicializacion(unittest.TestCase):
    def test_cada_tensor_tiene_una_regla_en_todos_los_brazos(self):
        for nombre, cambios in VARIANTES.items():
            with self.subTest(brazo=nombre):
                cfg = config(**cambios)
                a, b = ZenithModelo(cfg), ZenithModelo(cfg)
                a.reiniciar(9)
                b.reiniciar(9)
                for n, p in a.pesos().items():
                    torch.testing.assert_close(p, b.peso(n), atol=0, rtol=0)
                    if n.endswith("_norm.weight"):
                        self.assertTrue((p == 1).all(), n)
                    else:
                        self.assertGreater(float(p.std()), 0.0, n)

    def test_canon_no_lleva_el_escalado_residual_y_la_salida_de_conv_si(self):
        cfg = config(atencion_cada=2, canon="ABCD", capas=4)
        m = ZenithModelo(replace(cfg, dim=96, ffn=192, cabezas=4, dim_cabeza=24, cabezas_kv=2))
        m.reiniciar(2)
        esc = 1 / sqrt(2 * m.cfg.capas)
        self.assertAlmostEqual(float(m.peso("blk.0.canon_a.weight").std()), 0.02, delta=0.004)
        self.assertAlmostEqual(float(m.peso("blk.0.shortconv_out.weight").std()), 0.02 * esc, delta=0.003)
        self.assertAlmostEqual(float(m.peso("blk.0.shortconv_in.weight").std()), 0.02, delta=0.002)

    def test_un_tensor_sin_regla_revienta(self):
        cfg = config(**VARIANTES["c1"])
        m = ZenithModelo(cfg)
        formas = {**cfg.formas(), "blk.0.canon_z.weight": (4, 4)}
        m.register_parameter("blk_0_canon_z", None)
        with patch.object(ConfigZenith, "formas", lambda self: formas), \
                patch.object(ZenithModelo, "pesos", lambda self: {n: torch.zeros(s) for n, s in formas.items()}):
            with self.assertRaises(ValueError):
                m.reiniciar(1)


if __name__ == "__main__":
    unittest.main()
