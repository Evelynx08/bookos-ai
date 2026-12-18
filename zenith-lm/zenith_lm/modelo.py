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

from .ablacion import atencion_ventana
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


def _conv_causal(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Convolución causal por canal: y[t, c] = Σ_j w[c, j] · x[t-j, c], con x (B, T, C) y w (C, k).
    El índice j es el retardo, así que w[:, 0] pesa el token actual. Son k productos elementales en
    vez de `conv1d` con grupos: más legible y con k = 4 no se ha medido que `conv1d` gane (CPU solo)."""
    t, k = x.shape[1], w.shape[1]
    relleno = F.pad(x, (0, 0, k - 1, 0))
    return sum(w[:, j] * relleno[:, k - 1 - j:k - 1 - j + t] for j in range(k))


def _canon(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # Los pesos van en FP32 y la activación puede ir en BF16 (salida de un `F.linear` con autocast): el
    # producto promueve a FP32, y sin devolverlo al tipo de entrada Q, K y V llegarían a SDPA en FP32.
    return (x + _conv_causal(x, w)).to(x.dtype)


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
            if self.cfg.capa_conv(capa):
                unitarios.update(prefijo + n for n in ("attn_norm", "ffn_norm"))
                normales.update(prefijo + n for n in ("shortconv_in", "shortconv_conv", "ffn_gate", "ffn_up"))
                proyecciones.update(prefijo + n for n in ("shortconv_out", "ffn_down"))
                sitios = self.cfg.canon.replace("B", "")
            else:
                unitarios.update(prefijo + n for n in ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"))
                normales.update(prefijo + n for n in ("attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up"))
                proyecciones.update(prefijo + n for n in ("attn_output", "ffn_down"))
                sitios = self.cfg.canon
            # Canon es un residual: con N(0, std) queda cerca de la identidad y, al no escribir en el
            # flujo residual por una proyección de salida, no lleva el escalado por profundidad.
            normales.update(f"{prefijo}canon_{s.lower()}" for s in sitios)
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

    def _bloque(self, x: torch.Tensor, capa: int, coseno: torch.Tensor, seno: torch.Tensor,
                cache=None, desde: int = 0) -> torch.Tensor:
        cfg = self.cfg
        b, t, _ = x.shape

        def w(nombre):
            return self.peso(f"blk.{capa}.{nombre}.weight")

        def canon(y, sitio):
            return _canon(y, w(f"canon_{sitio}")) if sitio.upper() in cfg.canon else y

        h = canon(rms(x, w("attn_norm"), cfg.epsilon), "a")
        if cfg.capa_conv(capa):
            b_, c_, x_ = F.linear(h, w("shortconv_in")).chunk(3, dim=-1)
            x = x + F.linear(c_ * _conv_causal(b_ * x_, w("shortconv_conv")), w("shortconv_out"))
        else:
            q, k, v = F.linear(h, w("attn_q")), F.linear(h, w("attn_k")), F.linear(h, w("attn_v"))
            if "B" in cfg.canon:
                # La convolución es por canal, así que concatenar Q, K y V equivale a tres convoluciones.
                dims = (q.shape[-1], k.shape[-1], v.shape[-1])
                q, k, v = _canon(torch.cat((q, k, v), dim=-1), w("canon_b")).split(dims, dim=-1)
            q = q.view(b, t, cfg.cabezas, cfg.dim_cabeza)
            k = k.view(b, t, cfg.cabezas_kv, cfg.dim_cabeza)
            v = v.view(b, t, cfg.cabezas_kv, cfg.dim_cabeza)
            q, k = rms(q, w("attn_q_norm"), cfg.epsilon), rms(k, w("attn_k_norm"), cfg.epsilon)
            if not (cfg.nope_global and cfg.capa_global(capa)):
                q, k = rotar(q, coseno, seno), rotar(k, coseno, seno)
            # Con autocast, Q y K salen de la normalización en FP32 y V sigue en BF16/FP16.
            q, k = q.to(v.dtype), k.to(v.dtype)
            grupos = cfg.cabezas // cfg.cabezas_kv
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if cache is not None:
                # Guardar antes de expandir GQA evita triplicar la memoria en el 125M.
                fin = desde + t
                claves, valores = cache[capa]
                claves[:, :, desde:fin].copy_(k)
                valores[:, :, desde:fin].copy_(v)
                k, v = claves[:, :, :fin], valores[:, :, :fin]
            # La cabeza j usa la cabeza K/V j // grupos, como el reshape (kv, grupos) de la referencia.
            k, v = k.repeat_interleave(grupos, dim=1), v.repeat_interleave(grupos, dim=1)
            if not cfg.capa_local(capa):
                # Después del prefijo solo llega una consulta, la última. Con una
                # máscara triangular de 1 × T solo podría atender al primer token.
                a = F.scaled_dot_product_attention(q, k, v, is_causal=desde == 0)
            else:
                # Máscara densa (T×T): válida para el cribado y para contrastar con la referencia, sin
                # el ahorro de FLOP de una SWA nativa, que necesita un kernel o un runtime con caché circular.
                a = atencion_ventana(q, k, v, cfg.ventana)
            x = x + F.linear(a.transpose(1, 2).reshape(b, t, -1), w("attn_output"))
        h = canon(rms(x, w("ffn_norm"), cfg.epsilon), "c")
        puerta = canon(F.linear(h, w("ffn_gate")), "d")
        return x + F.linear(F.silu(puerta) * F.linear(h, w("ffn_up")), w("ffn_down"))

    def turno_voraz(self, limite: int):
        """Un turno C0 aislado. Recibe el prefijo completo y después un token nuevo por llamada."""
        cfg = self.cfg
        cfg.exigir_c0("Caché de generación")
        if self.training or not 1 <= limite <= cfg.contexto:
            raise ValueError("Se requiere modo de evaluación y un límite dentro del contexto")
        pesos = self.peso("token_embd.weight")
        cache = pesos.new_empty((cfg.capas, 2, 1, cfg.cabezas_kv, limite, cfg.dim_cabeza))
        coseno, seno = tablas_rope(cfg, limite, _precision_calculo(pesos), pesos.device)
        anteriores = []

        @torch.inference_mode()
        def siguiente(ids):
            desde = len(anteriores)
            if not 0 < len(ids) <= limite or (desde and (len(ids) != desde + 1 or ids[:-1] != anteriores)):
                raise ValueError("El turno debe continuar el mismo prefijo sin exceder el límite")
            tramo = slice(desde, len(ids))
            x = F.embedding(torch.tensor([ids[tramo]], device=pesos.device), pesos)
            for capa in range(cfg.capas):
                x = self._bloque(x, capa, coseno[tramo], seno[tramo], cache, desde)
            anteriores.extend(ids[tramo])
            h = rms(x[0, -1], self.peso("output_norm.weight"), cfg.epsilon)
            return int(F.linear(h, pesos).argmax())

        return siguiente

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
