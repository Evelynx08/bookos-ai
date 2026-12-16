"""Referencias densas de GDN y SWA para comprobar la matemática en tamaños pequeños."""

import torch
import torch.nn.functional as F


def _entradas_gdn(q, k, v, log_alpha, beta, estado):
    # La resolución triangular en CPU no admite BF16; el estado no debe perder precisión al reutilizarse.
    tipo = torch.float64 if any(t.dtype == torch.float64 for t in (q, k, v, log_alpha, beta, estado)) else torch.float32
    tolerancia = 0.008 if k.dtype == torch.bfloat16 else 0.001 if k.dtype == torch.float16 else 1e-5
    k = k.to(tipo)
    norma = torch.linalg.vector_norm(k, dim=-1)
    if not torch.allclose(norma, torch.ones_like(norma), atol=tolerancia, rtol=0):
        raise ValueError("GDN requiere claves normalizadas en L2")
    if not torch.all((beta >= 0) & (beta <= 1)) or not torch.all(log_alpha <= 0):
        raise ValueError("GDN requiere beta entre cero y uno y log_alpha no positivo")
    return q.to(tipo), k, v.to(tipo), log_alpha.to(tipo), beta.to(tipo), estado.to(tipo)


def gdn_recurrente(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_alpha: torch.Tensor,
                   beta: torch.Tensor, estado: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`q`, `k` y `v` llevan ejes (..., tiempo, canal). `estado` lleva (..., canal QK, canal V).

    Las puertas escalares llevan ejes (..., tiempo), con log_alpha <= 0 y beta entre 0 y 1.
    Las proyecciones y la normalización de Q/K preceden a esta operación.
    """
    q, k, v, log_alpha, beta, estado = _entradas_gdn(q, k, v, log_alpha, beta, estado)
    with torch.autocast(device_type=q.device.type, enabled=False):
        salidas = []
        for qt, kt, vt, alpha, bt in zip(q.unbind(-2), k.unbind(-2), v.unbind(-2),
                                          log_alpha.exp().unbind(-1), beta.unbind(-1), strict=True):
            estado = alpha[..., None, None] * estado
            anterior = (kt.unsqueeze(-2) @ estado).squeeze(-2)
            escritura = bt[..., None] * (vt - anterior)
            estado = estado + kt.unsqueeze(-1) * escritura.unsqueeze(-2)
            salidas.append((qt.unsqueeze(-2) @ estado).squeeze(-2))
        return torch.stack(salidas, dim=-2), estado


def gdn_wy(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_alpha: torch.Tensor,
           beta: torch.Tensor, estado: torch.Tensor, bloque: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mismo contrato que `gdn_recurrente`, resolviendo las escrituras por bloques triangulares."""
    q, k, v, log_alpha, beta, estado = _entradas_gdn(q, k, v, log_alpha, beta, estado)
    with torch.autocast(device_type=q.device.type, enabled=False):
        salidas = []
        for qb, kb, vb, lb, bb in zip(q.split(bloque, -2), k.split(bloque, -2), v.split(bloque, -2),
                                      log_alpha.split(bloque, -1), beta.split(bloque, -1), strict=True):
            acumulado = lb.cumsum(-1)
            desde_inicio = acumulado.exp().unsqueeze(-1)
            # Restar prefijos en FP32 perdió hasta 3,6e-5 en la salida tras una puerta de −1000.
            # Cada columna suma solo desde su propio origen y evita esa cancelación.
            posteriores = torch.ones((lb.shape[-1], lb.shape[-1]), dtype=torch.bool, device=lb.device).tril(-1)
            entre_tokens = torch.where(posteriores, lb.unsqueeze(-1), 0).cumsum(-2).exp().tril()
            kt = kb.transpose(-1, -2)
            bb = bb.unsqueeze(-1)
            # La diagonal implícita de unos evita incluir la propia escritura en la lectura previa.
            sistema = (bb * entre_tokens * (kb @ kt)).tril(-1)
            escrituras = torch.linalg.solve_triangular(sistema, bb * (vb - desde_inicio * (kb @ estado)),
                                                       upper=False, unitriangular=True)
            salidas.append(desde_inicio * (qb @ estado) + (entre_tokens * (qb @ kt)) @ escrituras)
            estado = (desde_inicio[..., -1:, :] * estado
                      + kt @ (entre_tokens[..., -1, :, None] * escrituras))
        return torch.cat(salidas, dim=-2), estado


def atencion_ventana(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ventana: int) -> torch.Tensor:
    """Atención causal de referencia con hasta `ventana` claves, incluida la actual.

    Los ejes son (..., cabezas, tiempo, canal). El prefijo extra de K/V representa la caché.
    """
    if ventana < 1:
        raise ValueError("La ventana de atención debe ser positiva")
    if not 0 < q.shape[-2] <= k.shape[-2]:
        raise ValueError("Las consultas deben corresponder a un sufijo no vacío de las claves")
    posiciones_k = torch.arange(k.shape[-2], device=k.device)
    posiciones_q = posiciones_k[-q.shape[-2]:]
    distancia = posiciones_q[:, None] - posiciones_k
    return F.scaled_dot_product_attention(q, k, v, attn_mask=(distancia >= 0) & (distancia < ventana))
