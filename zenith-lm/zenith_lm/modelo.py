"""Transformer qwen3 de Zenith en PyTorch, con los mismos nombres y formas que `cfg.formas()`.

Reproduce matemáticamente `referencia.py` (y por tanto el grafo qwen3 de llama.cpp): GQA con
el grupo `h // grupos` por cabeza, normalización de Q y K antes de RoPE y RoPE NeoX por mitades.
Las normalizaciones y RoPE se calculan siempre al menos en FP32 aunque los productos de matrices
vayan en BF16/FP16; el flujo residual permanece en FP32.
"""

from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .configuracion import ConfigZenith
from .lotes import IGNORAR


def _clave(nombre: str) -> str:
    # nn.Module no admite puntos en los nombres de parámetros.
    return nombre.replace(".", "__")


def _precision_calculo(x: torch.Tensor) -> torch.dtype:
    return torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype


def rms(x: torch.Tensor, escala: torch.Tensor, epsilon: float) -> torch.Tensor:
    t = _precision_calculo(x)
    x = x.to(t)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + epsilon) * escala.to(t)


def tablas_rope(cfg: ConfigZenith, longitud: int, dtype: torch.dtype, dispositivo,
                desde: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Coseno y seno con forma (T, 1, D/2). Los ángulos se forman en FP64 y se bajan al tipo del
    modelo antes de calcular seno y coseno, igual que `referencia.logits`."""
    posiciones = torch.arange(desde, desde + longitud, dtype=torch.float64)
    frecuencias = cfg.theta ** (-torch.arange(0, cfg.dim_cabeza, 2, dtype=torch.float64) / cfg.dim_cabeza)
    angulos = (posiciones[:, None] * frecuencias).to(dtype)[:, None, :]
    return torch.cos(angulos).to(dispositivo), torch.sin(angulos).to(dispositivo)


def rotar(x: torch.Tensor, coseno: torch.Tensor, seno: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * coseno - b * seno, b * coseno + a * seno), dim=-1)


def _suma_ce(oculto: torch.Tensor, embedding: torch.Tensor, etiquetas: torch.Tensor) -> torch.Tensor:
    logits = F.linear(oculto, embedding)
    logits = logits.to(_precision_calculo(logits))
    return F.cross_entropy(logits, etiquetas, ignore_index=IGNORAR, reduction="sum")


class ZenithModelo(nn.Module):
    def __init__(self, cfg: ConfigZenith, dtype: torch.dtype = torch.float32, dispositivo="cpu",
                 recomputar: bool = False):
        super().__init__()
        self.cfg = cfg
        self.recomputar = recomputar
        for nombre, forma in cfg.formas().items():
            self.register_parameter(_clave(nombre), nn.Parameter(torch.empty(forma, dtype=dtype, device=dispositivo)))

    def peso(self, nombre: str) -> nn.Parameter:
        return self._parameters[_clave(nombre)]

    def pesos(self) -> dict[str, nn.Parameter]:
        """Parámetros con los nombres del GGUF, en el orden de `cfg.formas()`."""
        return {nombre: self.peso(nombre) for nombre in self.cfg.formas()}

    @torch.no_grad()
    def reiniciar(self, semilla: int, std: float = 0.02) -> None:
        """Inicialización GPT: N(0, std) y proyecciones residuales escaladas por 1/sqrt(2·capas).

        Se genera siempre en CPU y FP32 con un generador propio, así que el resultado es idéntico en
        CPU, CUDA y Colab y no consume el generador global.
        """
        generador = torch.Generator(device="cpu")
        generador.manual_seed(semilla)
        residual = 1 / sqrt(2 * self.cfg.capas)
        unitarios = {"output_norm"}
        normales = {"token_embd"}
        proyecciones = set()
        for capa in range(self.cfg.capas):
            prefijo = f"blk.{capa}."
            unitarios.update(prefijo + n for n in ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"))
            normales.update(prefijo + n for n in ("attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up"))
            proyecciones.update(prefijo + n for n in ("attn_output", "ffn_down"))
        pesos = self.pesos()
        esperados = {n + ".weight" for n in unitarios | normales | proyecciones}
        if pesos.keys() != esperados:
            raise ValueError(f"Tensores sin regla de inicialización o ausentes: {sorted(pesos.keys() ^ esperados)}")
        for nombre, p in pesos.items():
            tipo = nombre.removesuffix(".weight")
            if tipo in unitarios:
                p.fill_(1.0)
                continue
            w = torch.randn(p.shape, generator=generador, dtype=torch.float32) * std
            if tipo in proyecciones:
                w *= residual
            p.copy_(w)

    @torch.no_grad()
    def cargar_pesos(self, pesos: dict[str, np.ndarray]) -> None:
        if pesos.keys() != self.cfg.formas().keys():
            raise ValueError("Los nombres de tensor no coinciden con la configuración")
        for nombre, p in self.pesos().items():
            if tuple(pesos[nombre].shape) != tuple(p.shape):
                raise ValueError(f"Forma inesperada: {nombre}")
            p.copy_(torch.from_numpy(np.ascontiguousarray(pesos[nombre])))

    def pesos_numpy(self) -> dict[str, np.ndarray]:
        """FP32 contiguo, listo para `exportar_gguf.exportar`."""
        return {n: np.ascontiguousarray(p.detach().to("cpu", torch.float32).numpy())
                for n, p in self.pesos().items()}

    def _bloque(self, x: torch.Tensor, capa: int, coseno: torch.Tensor, seno: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        b, t, _ = x.shape

        def w(nombre):
            return self.peso(f"blk.{capa}.{nombre}.weight")

        h = rms(x, w("attn_norm"), cfg.epsilon)
        q = F.linear(h, w("attn_q")).view(b, t, cfg.cabezas, cfg.dim_cabeza)
        k = F.linear(h, w("attn_k")).view(b, t, cfg.cabezas_kv, cfg.dim_cabeza)
        v = F.linear(h, w("attn_v")).view(b, t, cfg.cabezas_kv, cfg.dim_cabeza)
        q = rotar(rms(q, w("attn_q_norm"), cfg.epsilon), coseno, seno)
        k = rotar(rms(k, w("attn_k_norm"), cfg.epsilon), coseno, seno)
        # Con autocast, Q y K salen de la normalización en FP32 y V sigue en BF16/FP16.
        q, k = q.to(v.dtype), k.to(v.dtype)
        grupos = cfg.cabezas // cfg.cabezas_kv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        # La cabeza j usa la cabeza K/V j // grupos, como el reshape (kv, grupos) de la referencia.
        k, v = k.repeat_interleave(grupos, dim=1), v.repeat_interleave(grupos, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.linear(a.transpose(1, 2).reshape(b, t, -1), w("attn_output"))
        h = rms(x, w("ffn_norm"), cfg.epsilon)
        return x + F.linear(F.silu(F.linear(h, w("ffn_gate"))) * F.linear(h, w("ffn_up")), w("ffn_down"))

    def ocultos(self, ids: torch.Tensor) -> torch.Tensor:
        """Estado final normalizado, (B, T, dim)."""
        cfg = self.cfg
        if ids.ndim != 2 or ids.shape[1] > cfg.contexto or ids.shape[1] == 0:
            raise ValueError("Se necesita un lote (B, T) con 1 <= T <= contexto")
        embedding = self.peso("token_embd.weight")
        x = F.embedding(ids, embedding)
        coseno, seno = tablas_rope(cfg, ids.shape[1], _precision_calculo(x), x.device)
        for capa in range(cfg.capas):
            if self.recomputar and torch.is_grad_enabled():
                x = checkpoint(self._bloque, x, capa, coseno, seno, use_reentrant=False)
            else:
                x = self._bloque(x, capa, coseno, seno)
        return rms(x, self.peso("output_norm.weight"), cfg.epsilon)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.linear(self.ocultos(ids), self.peso("token_embd.weight"))

    def suma_perdida(self, ids: torch.Tensor, etiquetas: torch.Tensor,
                     trozo: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
        """Suma de la entropía cruzada y número de objetivos válidos.

        Devolver la suma (no la media) deja que el entrenador normalice por los tokens de todo el lote
        global: acumular microlotes da el mismo gradiente aunque cada uno tenga distinto número de
        objetivos. Los logits se calculan por trozos y se recomputan en el backward; los de un lote
        completo (B·T·V en FP32) serían el mayor tensor del paso.
        """
        if etiquetas.shape != ids.shape:
            raise ValueError("Las etiquetas deben tener la forma de los IDs")
        oculto = self.ocultos(ids).reshape(-1, self.cfg.dim)
        etiquetas = etiquetas.reshape(-1)
        embedding = self.peso("token_embd.weight")
        suma = oculto.new_zeros((), dtype=_precision_calculo(oculto))
        for h, y in zip(oculto.split(trozo), etiquetas.split(trozo), strict=True):
            if torch.is_grad_enabled():
                suma = suma + checkpoint(_suma_ce, h, embedding, y, use_reentrant=False)
            else:
                suma = suma + _suma_ce(h, embedding, y)
        return suma, (etiquetas != IGNORAR).sum()
