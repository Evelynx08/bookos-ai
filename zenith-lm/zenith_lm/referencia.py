"""Oráculo NumPy de inferencia causal compatible con el grafo qwen3."""

from dataclasses import dataclass

import numpy as np

from .configuracion import ConfigZenith


def inicializar(cfg: ConfigZenith, semilla: int, dtype=np.float32) -> dict[str, np.ndarray]:
    """Pesos reproducibles para comprobar el grafo y su exportación."""
    rng = np.random.default_rng(semilla)
    pesos = {}
    for nombre, forma in cfg.formas().items():
        if len(forma) == 1:
            pesos[nombre] = np.ones(forma, dtype=dtype)
        else:
            matriz = rng.standard_normal(forma, dtype=dtype)
            matriz /= forma[-1] ** 0.5
            pesos[nombre] = matriz
    return pesos


@dataclass(frozen=True)
class Cache:
    desde: int
    hasta: int
    capas: tuple[tuple[np.ndarray, np.ndarray], ...]


def _rms(x, escala, epsilon):
    return x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon)) * escala


def _rotar(x, coseno, seno):
    # El grafo qwen3 usa pares entre mitades de cabeza (RoPE NeoX).
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * coseno - b * seno, b * coseno + a * seno), axis=-1)


def logits(cfg: ConfigZenith, pesos: dict[str, np.ndarray], ids, cache: Cache | None = None,
           desde: int = 0) -> tuple[np.ndarray, Cache]:
    """Evalúa un prefijo o añade un bloque consecutivo a su caché."""
    cfg.exigir_c0("La referencia NumPy")
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu":
        raise ValueError("Se necesita un vector no vacío de IDs enteros")
    if np.any(ids < 0) or np.any(ids >= cfg.vocabulario):
        raise ValueError("ID fuera del vocabulario")
    hasta = desde + len(ids)
    inicio = cache.desde if cache else desde
    if desde < 0 or hasta - inicio > cfg.contexto or (cache and cache.hasta != desde):
        raise ValueError("Posiciones no consecutivas o fuera del contexto")

    embedding = pesos["token_embd.weight"]
    x = embedding[ids]
    posiciones = np.arange(desde, hasta)
    frecuencias = cfg.theta ** (-np.arange(0, cfg.dim_cabeza, 2) / cfg.dim_cabeza)
    angulos = (posiciones[:, None, None] * frecuencias).astype(x.dtype)
    coseno, seno = np.cos(angulos), np.sin(angulos)
    futuro = np.arange(inicio, hasta)[None, :] > posiciones[:, None]
    grupos = cfg.cabezas // cfg.cabezas_kv
    nuevas = []

    for capa in range(cfg.capas):
        prefijo = f"blk.{capa}."

        def peso(nombre):
            return pesos[f"{prefijo}{nombre}.weight"]

        h = _rms(x, peso("attn_norm"), cfg.epsilon)
        q = (h @ peso("attn_q").T).reshape(len(ids), cfg.cabezas, cfg.dim_cabeza)
        k = (h @ peso("attn_k").T).reshape(len(ids), cfg.cabezas_kv, cfg.dim_cabeza)
        v = (h @ peso("attn_v").T).reshape(k.shape)
        q = _rotar(_rms(q, peso("attn_q_norm"), cfg.epsilon), coseno, seno)
        k = _rotar(_rms(k, peso("attn_k_norm"), cfg.epsilon), coseno, seno)
        if cache:
            anterior_k, anterior_v = cache.capas[capa]
            k = np.concatenate((anterior_k, k))
            v = np.concatenate((anterior_v, v))
        nuevas.append((k, v))

        # Cada grupo comparte K/V sin expandir físicamente la caché.
        q = q.reshape(len(ids), cfg.cabezas_kv, grupos, cfg.dim_cabeza)
        a = np.einsum("thgd,shd->hgts", q, k) / cfg.dim_cabeza ** 0.5
        a = np.where(futuro, -np.inf, a)
        a = np.exp(a - a.max(axis=-1, keepdims=True))
        a /= a.sum(axis=-1, keepdims=True)
        salida = np.einsum("hgts,shd->thgd", a, v).reshape(len(ids), -1)
        x = x + salida @ peso("attn_output").T
        h = _rms(x, peso("ffn_norm"), cfg.epsilon)
        puerta = h @ peso("ffn_gate").T
        silu = puerta * np.exp(-np.logaddexp(0.0, -puerta))
        x = x + (silu * (h @ peso("ffn_up").T)) @ peso("ffn_down").T

    return _rms(x, pesos["output_norm.weight"], cfg.epsilon) @ embedding.T, Cache(inicio, hasta, tuple(nuevas))
