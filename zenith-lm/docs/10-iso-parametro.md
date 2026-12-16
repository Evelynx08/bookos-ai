# Diseño iso-parámetro (A2-1) y brazos factoriales (A2-2)

`zenith_lm/diseno.py` cuenta parámetros por componente sin pasar por `ConfigZenith.formas()` y ajusta
`d_ff` para que un candidato llegue al mismo total que el control C0. Las tablas de abajo las genera
`python -m zenith_lm.diseno` y `tests/test_diseno.py` comprueba que el documento las contiene.

## Geometrías

XS y S son las del Nivel −1 (contexto 1.024, V=8.192); 125M-16L es el «equilibrado» de la auditoría
matemática 2.1. El recuento coincide al parámetro con el de la auditoría (4.722.880, 9.476.608,
125.081.664, 125.856.512).

| Geometría | d/L/h/kv/d_ff/V | Total | Embedding | Sin embedding | Total por paso de 8 en d_ff |
| --- | --- | ---: | ---: | ---: | ---: |
| XS | 192/8/3/1/512/8192 | 4722880 | 1572864 (33.3%) | 3150016 | 0.78% |
| S | 256/10/4/2/704/8192 | 9476608 | 2097152 (22.1%) | 7379456 | 0.65% |
| 125M-30L | 576/30/9/3/1536/32768 | 125081664 | 18874368 (15.1%) | 106207296 | 0.33% |
| 125M-16L | 768/16/12/4/2048/32768 | 125856512 | 25165824 (20.0%) | 100690688 | 0.23% |

## Por qué `d_ff` múltiplo de 8

La tolerancia es ±0,5 % en el total y ±1 % sin embeddings. La última columna es lo que mueve el total
un paso de 8 en `d_ff`: siempre ≤ 0,78 %, así que la ventana de ±0,5 % (ancho 1 %) contiene al menos
un múltiplo. Con múltiplos de 64 el paso mueve entre 1,9 % y 6,2 % (cálculo del plan de la ronda 1) y
a veces no queda ninguno dentro. `tests/test_diseno.py` recorre extras por capa de −200.000 a
+250.000 en las cuatro geometrías y comprueba que siempre hay solución.

## Brazos (A2-2)

Cada brazo añade un solo factor a C0, con los mismos tensores de C0 más los que declara:

| Brazo | Campos de `ConfigZenith` | Tensores nuevos |
| --- | --- | --- |
| C0+Canon | `canon="ABCD"` | `canon_a/b/c/d` (canales × 4) por capa |
| C0+NoPE-global | `periodo_global=4, nope_global=True` | ninguno |
| C0+SWA | `periodo_global=4, ventana=256` | ninguno |
| C1 | los tres anteriores | los de Canon |
| C5 | `atencion_cada=3` | `shortconv_in/conv/out` en lugar de Q/K/V/O y QK-norm en 2 de cada 3 capas |
| C5+Canon | `atencion_cada=3, canon="ABCD"` | ambos |

Con `periodo_global=4` la capa `i` es global si `(i+1) % 4 == 0` (3 locales : 1 global). En el brazo
solo NoPE no hay capas locales: las no globales son atención completa con RoPE.

Cada fila se verifica en dos pruebas. `tests/test_diseno.py` (sin torch) comprueba que `formas()` y el
recuento independiente coinciden y que el total queda en ±0,5 % y el no-embedding en ±1 % del control.
`tests/test_variantes.py::Recuentos` instancia `ZenithModelo(cfg, dispositivo="meta")` para las 24 filas
y las 9 variantes pequeñas, y comprueba que la suma de `numel` de sus parámetros es el recuento. Esta
segunda es en parte tautológica, porque el módulo crea sus parámetros desde `formas()`: solo detecta
claves duplicadas o perdidas y tensores que el módulo añada por su cuenta. La independencia real está
en `recuento()`.

| Geometría | Brazo | d_ff | Total | Desv. total | Desv. sin embedding | Cambio de d_ff |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| XS | C0+Canon | 504 | 4724672 | +0.038% | +0.057% | -1.6% |
| XS | C0+NoPE-global | 512 | 4722880 | +0.000% | +0.000% | +0.0% |
| XS | C0+SWA | 512 | 4722880 | +0.000% | +0.000% | +0.0% |
| XS | C1 | 504 | 4724672 | +0.038% | +0.057% | -1.6% |
| XS | C5 | 448 | 4726720 | +0.081% | +0.122% | -12.5% |
| XS | C5+Canon | 440 | 4718784 | -0.087% | -0.130% | -14.1% |
| S | C0+Canon | 696 | 9483968 | +0.078% | +0.100% | -1.1% |
| S | C0+NoPE-global | 704 | 9476608 | +0.000% | +0.000% | +0.0% |
| S | C0+SWA | 704 | 9476608 | +0.000% | +0.000% | +0.0% |
| S | C1 | 696 | 9483968 | +0.078% | +0.100% | -1.1% |
| S | C5 | 640 | 9450112 | -0.280% | -0.359% | -9.1% |
| S | C5+Canon | 640 | 9502336 | +0.271% | +0.349% | -9.1% |
| 125M-30L | C0+Canon | 1528 | 125103744 | +0.018% | +0.021% | -0.5% |
| 125M-30L | C0+NoPE-global | 1536 | 125081664 | +0.000% | +0.000% | +0.0% |
| 125M-30L | C0+SWA | 1536 | 125081664 | +0.000% | +0.000% | +0.0% |
| 125M-30L | C1 | 1528 | 125103744 | +0.018% | +0.021% | -0.5% |
| 125M-30L | C5 | 1368 | 125263424 | +0.145% | +0.171% | -10.9% |
| 125M-30L | C5+Canon | 1360 | 125188544 | +0.085% | +0.101% | -11.5% |
| 125M-16L | C0+Canon | 2040 | 125872384 | +0.013% | +0.016% | -0.4% |
| 125M-16L | C0+NoPE-global | 2048 | 125856512 | +0.000% | +0.000% | +0.0% |
| 125M-16L | C0+SWA | 2048 | 125856512 | +0.000% | +0.000% | +0.0% |
| 125M-16L | C1 | 2040 | 125872384 | +0.013% | +0.016% | -0.4% |
| 125M-16L | C5 | 1816 | 125987200 | +0.104% | +0.130% | -11.3% |
| 125M-16L | C5+Canon | 1808 | 125931904 | +0.060% | +0.075% | -11.7% |

Lectura: Canon cuesta entre 0,4 % y 1,6 % de `d_ff`, en línea con el 0,35–0,5 % que daba la auditoría;
SWA y NoPE no tocan el recuento; C5 obliga a bajar `d_ff` entre 9 % y 12,5 % (la auditoría daba −12,5 %
en 16L con 6 capas de atención de 16; aquí hay 5 de 16 y el resultado es −11,3 %).

## Hipótesis sin contrastar con fuente primaria

Los artículos de Canon, RNoPE y LFM2 no se han leído en esta ronda (sin acceso a la búsqueda web); los
brazos se construyen con el resumen que recoge `investigacion/ciclo-2/INVESTIGACION_ARQUITECTURAS.md`:

- **Canon:** convolución causal por canal de núcleo 4 con residual, sin activación ni sesgo, en los
  cuatro sitios del resumen (A tras `attn_norm`, B sobre Q‖K‖V antes de QK-norm y RoPE, C tras
  `ffn_norm`, D sobre la puerta del FFN antes de SiLU). La colocación exacta de B y D y la
  inicialización N(0, 0,02) son decisión mía, no del artículo.
- **C5:** `in_proj` d→3d, producto `B⊙x`, convolución causal por canal, producto con `C` y `out_proj`
  (estilo LFM2, clean-room). Una capa de cada 3 es atención en vez de las 6 de 16 del texto del plan,
  porque un periodo entero no da 6/16.
- **SWA con W=256 a T=1.024:** aporta ahorro de KV y FLOP, no bits por byte; la máscara es densa
  (T×T), así que el ahorro de FLOP solo se mide con un kernel o un runtime con caché circular.

## Qué falta (A2-1 sigue abierto solo para C2 y C3)

- **C2 (GDN) y C3 (Mamba-2):** no tienen módulo en `modelo.py` (paso 9 del handoff). `ajustar_ffn(control,
  extra_por_capa)` sigue disponible, pero cualquier fila sería una hipótesis. Las cifras de la
  auditoría (C2 −22 %, C3 −34 % de `d_ff` en 16L) son suyas y no están reproducidas aquí.
- **FLOP por token** de cada fila (A2-3): no se calcula en este módulo.
- **Prefill+decode con caché:** `ZenithModelo` no tiene ruta de decodificación; la prueba del handoff
  §5 queda pendiente hasta que exista (Canon necesita cola de `k-1` tokens y SWA caché circular).
