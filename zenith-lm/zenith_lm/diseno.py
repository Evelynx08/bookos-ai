"""Diseño iso-parámetro (A2-1): recuento por componente y ajuste de `d_ff`.

El recuento se escribe a partir de la arquitectura, no de `ConfigZenith.formas()`, para que
`tests/test_diseno.py` pueda contrastar las dos rutas. `ajustar_candidato` recorta `d_ff` hasta
devolver el total de una variante implementada en `modelo.py` (Canon, convolución con puertas) al de
C0. Para los mezcladores sin módulo (C2, C3) queda `ajustar_ffn(control, extra_por_capa)`, donde
quien llama declara la cifra por capa y el resultado es una hipótesis hasta que exista el módulo.
"""

from dataclasses import dataclass, replace

from .configuracion import PRESETS, ConfigZenith

# Tolerancias de HANDOFF_CODEX §7.3 y tamaño de paso de d_ff. Con múltiplos de 64 el total se mueve
# entre 1,9 % y 6,2 % por paso en estas geometrías (fuera de la ventana de ±0,5 %); con 8, entre
# 0,23 % y 0,78 %, y la ventana siempre contiene un múltiplo.
TOLERANCIA_TOTAL = 0.005
TOLERANCIA_SIN_EMBEDDING = 0.01
PASO_FFN = 8

# XS y S son las geometrías del Nivel −1 (PLAN_EXPERIMENTAL_OPTIMIZADO §3, contexto 1.024, V=8.192);
# la de 125M con 16 capas es el «equilibrado» de AUDITORIA_MATEMATICA §1. Viven aquí y no en
# `PRESETS` porque `PRESETS` describe modelos que se exportan, no puntos de un cribado.
GEOMETRIAS = {
    "XS": ConfigZenith(192, 8, 3, 1, 64, 512, 8192, contexto=1024),
    "S": ConfigZenith(256, 10, 4, 2, 64, 704, 8192, contexto=1024),
    "125M-30L": PRESETS["125m"],
    "125M-16L": ConfigZenith(768, 16, 12, 4, 64, 2048, 32768),
}


@dataclass(frozen=True)
class Recuento:
    embedding: int
    norma_final: int
    atencion_por_capa: int
    normas_por_capa: int
    ffn_por_capa: int
    capas: int
    # Variantes: capas con convolución con puertas en vez de atención y parámetros Canon totales.
    capas_conv: int = 0
    conv_por_capa: int = 0
    canon: int = 0

    @property
    def sin_embedding(self) -> int:
        mezcla = ((self.capas - self.capas_conv) * self.atencion_por_capa
                  + self.capas_conv * self.conv_por_capa)
        return self.norma_final + mezcla + self.capas * (self.normas_por_capa + self.ffn_por_capa) + self.canon

    @property
    def total(self) -> int:
        return self.embedding + self.sin_embedding


def recuento(cfg: ConfigZenith) -> Recuento:
    """Parámetros por componente: GQA con QK-norm, SwiGLU y embedding atado (sin cabeza), más los
    de las variantes. SWA y NoPE no añaden ninguno: solo cambian la máscara y la rotación."""
    q, kv = cfg.cabezas * cfg.dim_cabeza, cfg.cabezas_kv * cfg.dim_cabeza
    d, k = cfg.dim, cfg.nucleo_conv
    capas_conv = sum(cfg.capa_conv(i) for i in range(cfg.capas))
    # Canon por sitio: A y C sobre d canales, B sobre Q+K+V (solo en capas de atención), D sobre d_ff.
    canales = {"A": d, "B": q + 2 * kv, "C": d, "D": cfg.ffn}
    canon = k * sum(canales[s] * (cfg.capas - (capas_conv if s == "B" else 0)) for s in cfg.canon)
    return Recuento(
        embedding=cfg.vocabulario * cfg.dim,
        norma_final=cfg.dim,
        # Q y K/V de entrada, proyección de salida y las dos normas por cabeza (Q y K).
        atencion_por_capa=cfg.dim * (q + 2 * kv) + q * cfg.dim + 2 * cfg.dim_cabeza,
        normas_por_capa=2 * cfg.dim,
        ffn_por_capa=3 * cfg.dim * cfg.ffn,
        capas=cfg.capas,
        capas_conv=capas_conv,
        # in_proj d→3d, convolución por canal de núcleo k y out_proj d→d.
        conv_por_capa=3 * d * d + d * k + d * d,
        canon=canon,
    )


@dataclass(frozen=True)
class Ajuste:
    ffn: int
    total: int
    sin_embedding: int
    desviacion_total: float
    desviacion_sin_embedding: float


def _resolver(control: ConfigZenith, base: int, pendiente: int, paso: int) -> Ajuste:
    """`d_ff` múltiplo de `paso` para que `base + pendiente·d_ff` se acerque al total de `control`.

    Lanza `ValueError` si el mejor múltiplo se sale de las tolerancias: es mejor no tener fila en la
    tabla que una fila que no es iso-parámetro.
    """
    objetivo = recuento(control)
    mejor = max(paso, round((objetivo.total - base) / pendiente / paso) * paso)
    total = base + pendiente * mejor
    sin_embedding = total - objetivo.embedding
    ajuste = Ajuste(
        ffn=mejor, total=total, sin_embedding=sin_embedding,
        desviacion_total=total / objetivo.total - 1,
        desviacion_sin_embedding=sin_embedding / objetivo.sin_embedding - 1,
    )
    if (abs(ajuste.desviacion_total) > TOLERANCIA_TOTAL
            or abs(ajuste.desviacion_sin_embedding) > TOLERANCIA_SIN_EMBEDDING):
        raise ValueError(f"d_ff={mejor} deja {ajuste.desviacion_total:+.3%} en total y "
                         f"{ajuste.desviacion_sin_embedding:+.3%} sin embeddings")
    return ajuste


def ajustar_ffn(control: ConfigZenith, extra_por_capa: int, paso: int = PASO_FFN) -> Ajuste:
    """Ajuste cuando cada capa suma `extra_por_capa` parámetros (negativos si el mezclador sustituye
    parte de la atención). Sirve para mezcladores que aún no tienen módulo (C2, C3), cuya cifra por
    capa declara quien llama."""
    objetivo = recuento(control)
    c = objetivo.capas
    base = objetivo.total - c * objetivo.ffn_por_capa + c * extra_por_capa
    return _resolver(control, base, 3 * control.dim * c, paso)


def ajustar_candidato(control: ConfigZenith, paso: int = PASO_FFN, **variante) -> tuple[ConfigZenith, Ajuste]:
    """Candidato con los campos de `variante` y el `d_ff` que lo hace iso-parámetro con `control`.
    El recuento sale de `recuento`, no de `formas()`; el test de A2-1 comprueba que coinciden.
    La pendiente se mide en vez de suponerla 3·d·L porque Canon-D crece con `d_ff`."""
    candidato = replace(control, **variante)
    pendiente = recuento(replace(candidato, ffn=2)).total - recuento(replace(candidato, ffn=1)).total
    base = recuento(candidato).total - pendiente * candidato.ffn
    ajuste = _resolver(control, base, pendiente, paso)
    return replace(candidato, ffn=ajuste.ffn), ajuste


# Brazos de A2-2 con los factores que cada uno añade a C0. SWA con W=256 y patrón 3:1 es la hipótesis
# de PLAN_EXPERIMENTAL_OPTIMIZADO a T=1.024; NoPE y Canon-ABCD siguen a RNoPE y a Allen-Zhu según el
# resumen del repo (fuentes primarias sin leer: ver ADR-006).
BRAZOS = {
    "C0+Canon": dict(canon="ABCD"),
    "C0+NoPE-global": dict(periodo_global=4, nope_global=True),
    "C0+SWA": dict(periodo_global=4, ventana=256),
    "C1": dict(periodo_global=4, ventana=256, nope_global=True, canon="ABCD"),
    "C5": dict(atencion_cada=3),
    "C5+Canon": dict(atencion_cada=3, canon="ABCD"),
}


def tabla_candidatos() -> str:
    filas = [
        "| Geometría | Brazo | d_ff | Total | Desv. total | Desv. sin embedding | Cambio de d_ff |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for nombre, control in GEOMETRIAS.items():
        for brazo, variante in BRAZOS.items():
            _, a = ajustar_candidato(control, **variante)
            filas.append(f"| {nombre} | {brazo} | {a.ffn} | {a.total} | {a.desviacion_total:+.3%} "
                         f"| {a.desviacion_sin_embedding:+.3%} | {a.ffn / control.ffn - 1:+.1%} |")
    return "\n".join(filas)


def tabla_geometrias() -> str:
    filas = [
        "| Geometría | d/L/h/kv/d_ff/V | Total | Embedding | Sin embedding | Total por paso de 8 en d_ff |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for nombre, cfg in GEOMETRIAS.items():
        r = recuento(cfg)
        paso = 3 * cfg.dim * cfg.capas * PASO_FFN / r.total
        filas.append(f"| {nombre} | {cfg.dim}/{cfg.capas}/{cfg.cabezas}/{cfg.cabezas_kv}/{cfg.ffn}/"
                     f"{cfg.vocabulario} | {r.total} | {r.embedding} ({r.embedding / r.total:.1%}) "
                     f"| {r.sin_embedding} | {paso:.2%} |")
    return "\n".join(filas)


if __name__ == "__main__":
    print(tabla_geometrias(), tabla_candidatos(), sep="\n\n")
