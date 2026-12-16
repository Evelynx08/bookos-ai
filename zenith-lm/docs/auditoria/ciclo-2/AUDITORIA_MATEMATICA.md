# Auditoría matemática — Ciclo 2.1

Todo se recalculó con scripts en Python estándar, independientes de los de Antigravity. El recuento de parámetros usa una fórmula propia y no `formas()`. Entorno: CPU, sin GPU. **Nada de CUDA se midió.** Rótulos: **[M]** medido o calculado aquí · **[E]** estimación · **[H]** hipótesis · **NV** no verificado.

## 1. Parámetros y dimensiones [M]

| Modelo | d/L/h/kv/dh/ffn | V | Parámetros (repo = recuento propio) | Embeddings | FLOP entrenamiento/token (ctx 2048) | Relación con 6N |
|---|---|---:|---:|---:|---:|---:|
| `125m` | 576/30/9/3/64/1536 | 32.768 | 125.081.664 | 15,1 % | 9,63e8 | **1,283** |
| `400m` | 1024/32/16/4/64/2816 | 32.768 | 394.335.232 | 8,5 % | 2,77e9 | 1,170 |
| 125M equilibrado | 768/16/12/4/64/2048 | 32.768 | 125.856.512 (+0,62 %) | 20,0 % | 9,06e8 | 1,200 |
| ~11M (192/12/3/1/64/512) | — | 32.768 | 11.016.384 | **57,1 %** | 9,44e7 | **1,428** |
| ~14M (256/8/4/2/64/704) | — | 32.768 | 14.292.224 | **58,7 %** | 1,11e8 | 1,293 |

Los recuentos del repositorio y del script independiente coinciden al parámetro (125.081.664 y 394.335.232). Las dimensiones de `PRESETS` son consistentes con `formas()`.

**Hallazgos**
- **A4-1 (P1) y 6ND.** El FLOP real incluye atención y logits y supera 6N entre un 17 % y un 43 %. Con recomputación de bloques el hardware ejecuta ≈1,66×6N [E]. El plan de Antigravity usa 6N×1,33 sin decir si su «MFU» es de modelo o de hardware. Si es de hardware, las horas están infraestimadas ~25 %.
- **A4-7 (P2) y modelos de ~10M.** Con V=32.768 los embeddings son el 57–59 % de los parámetros y el FLOP/token es 1,4×6N. Un piloto de ~10M con ese vocabulario mide sobre todo embeddings. Las comparaciones deben hacerse por **parámetros no-embedding** y FLOP/token medido.
- **A2-14 (P3).** 30L/576d frente a 16L/768d difieren +0,62 % en parámetros totales, pero −5,2 % en no-embedding y −5,9 % en FLOP/token. La comparación «profundo frente a equilibrado» queda levemente sesgada a favor del segundo en cómputo.

## 2. Memoria de entrenamiento [M]/[E]

`presupuesto_entrenamiento(cfg, 2048, mb=1, recomputar=True)` en FP32: 125M ≈ 2,34 GiB; **400M ≈ 6,55 GiB** (pesos 1.504 + gradientes 1.504 + AdamW 3.008 + activaciones 432 + logits 256 MiB).

- **A4-2 (P1).** Los 6,7 GiB de 400M **no incluyen** la copia bf16 de pesos que cachea autocast (~0,75 GiB) ni el contexto CUDA (~0,3–0,5 GiB) ni la fragmentación. Total [E] ≈ 7,5–8,0 GiB frente a ~7,6 GiB útiles en 8 GiB. El riesgo de OOM es real y la sonda de 400M no debe darse por viable sin medir `vram_reservada_pico_mib`. Criterio: pico reservado ≤ 7,0 GiB en 100 pasos.
- Un checkpoint de 125M pesa ≈1,5 GiB y uno de 400M ≈4,7 GiB (12 B/parámetro) [E]. Esto condiciona el espejo a Drive.

## 3. Presupuestos de horas

- La aritmética de Antigravity **reproduce**: 22,5B tokens a 125M dan 589,8 h frente a 589,4 h del plan; 283,4/364,4/510,1 h son internamente coherentes.
- **El supuesto es la MFU** (25–45 % sobre 30,22 TFLOP/s). No hay medida ni referencia sólida para modelos pequeños en GPU de consumo (solo páginas no fiables con ~10 %). Un 45 % no es defendible en una 4060 con el código actual: eager, `repeat_interleave`, sin `torch.compile` ni kernels fusionados, con RMSNorm, RoPE, SwiGLU y entropía cruzada limitados por ancho de banda.
- Las horas como función de la MFU sostenida [E, escalado exacto de las horas @35 %]:

| MFU | 8 % | 12 % | 20 % | 35 % (plan) | 45 % |
|---|---:|---:|---:|---:|---:|
| Mínimo (h) | 1.594 | 1.063 | 638 | 364 | 283 |
| Equilibrado (h) | 4.533 | 3.022 | 1.813 | 1.036 | 806 |

Hipótesis [H] a validar en calibración: 125M en la 4060 con la pila actual rinde 2.000–6.000 tok/s. **Ninguna cifra de horas debe citarse como plan** hasta tener tokens/s sostenidos (≥600 s, 3 repeticiones). El pico anunciado («242 AI TOPS») no es BF16 denso: 242 = 2×121, muy probablemente FP8 disperso [E].

## 4. Candidatos C0–C6

| ID | Gr. | Hallazgo y evidencia | Corrección | Resolución |
|---|---|---|---|---|
| A2-1 | **P1** | «~125M, <1 % de ajuste de d_ff» es **falso** para C2–C5. Con 16L/768d, igualar a 125,86M obliga a bajar d_ff de 2048 a **1600 (−22 %) en C2 (H=12)**, 1344 (−34 %) en C3, 1408 (−31 %) en C4 y 1792 (−12,5 %) en C5. Sin ajuste pesan +13 % a +24 %. En 30L/576d igual (−21 % a −37,5 %). Solo Canon cumple (0,35–0,5 %). El texto no fija cabezas, `expand` ni N | Tabla de diseño por candidato (cabezas, d_k, d_v, expand, N, k de la convolución, d_ff) con recuento por componente: tolerancia ±0,5 % en total y ±1 % en no-embedding | Test de conteo por candidato pasa y el documento cita el d_ff real |
| A2-3 | P2 | A paridad de parámetros, los candidatos difieren **3–16 % en FLOP/token**: iso-tokens e iso-FLOP no pueden darse a la vez. El término recurrente es estimación mía (**NV** frente al kernel real) | Brazo primario a iso-tokens; FLOP teórico y tok/s medido se reportan aparte | El plan fija iso-tokens |
| A2-4 | P2 | El estado de Mamba-2 está subestimado ×2: 13,3 MiB (30L) y 9,25 MiB (16L) frente a 6,77 y 4,7 del texto. Su fórmula equivale a `expand=1` | Declarar `expand` y recalcular | Tabla con `expand` explícito |
| A2-15 | P3 | La cola de convolución de `estado_gdn` sigue la convención Qwen3.5; con q, k, v de H cabezas son 2,57 MiB frente a 2,43 (+6 %) | Parametrizar por el diseño real | — |

Cifras de KV (GQA y SWA 5:1) y estado GDN: **coinciden** con las del documento (GQA 16L: 32/128/512 MiB a 2K/8K/32K; SWA W=512; GDN 3:1 de 12 capas: 2,43 MiB).

## 5. Formulaciones y estabilidad

| Elemento | Veredicto |
|---|---|
| Regla GDN `S_t = α S_{t-1}(I − β k kᵀ) + β v kᵀ` | Coincide con el artículo y con `gdn_recurrente` (que almacena el estado transpuesto, k×v: cuidado al portar a `fla`) |
| Forma WY `(I + tril(β E⊙KKᵀ, −1)) W = β(V − d·K S₀)` | Derivada a mano y contrastada: `gdn_wy` la implementa sin errores de signo |
| Estabilidad con puerta −1000 | `E` se construye por suma desde el origen de cada columna, con todos los exponentes ≤ 0. Error FP32 frente a recurrente FP64: 3,8e-7–1,2e-6 (T=512–2048). El test fija 2e-6: margen ×1,7. Gradientes con −1000 y −inf sin NaN. El 3,6e-5 de una versión anterior **no se pudo reproducir**: ese código no está en el árbol |
| GQA | `enable_gqa=True` es idéntico a `repeat_interleave` (diferencia 0,0 en FP64): sustitución segura |
| SWA | La máscara incluye la clave actual; sufijo con caché probado. La ventana con máscara densa **no ahorra FLOP ni memoria** |
| Inicialización | N(0; 0,02) con 1/√(2L) en `attn_output` y `ffn_down`: convención GPT-2, no μP ni CompleteP. Con QK-norm, |q·k|/√dh ≤ 8, así que FP16 no desborda los logits de atención |

| ID | Gr. | Hallazgo | Corrección | Resolución |
|---|---|---|---|---|
| A2-5 | P2 | `gdn_wy` y `gdn_recurrente` no validan su contrato. Con k sin normalizar L2 divergen (≈8e214 → NaN en FP32); con `log_alpha=+0,5` explotan (2,9e11 en 64 pasos) | Aserciones de contrato en la capa `nn.Module` (norma de k, β∈[0,1], log_alpha ≤ 0) | Un test falla si k no está normalizada |
| A2-6 | P2 | `solve_triangular` **no está implementado en BF16 en CPU**; en CUDA `NV` | Forzar FP32 para estado, puertas y sistema triangular dentro del núcleo | Test de paridad BF16 frente a FP64 con tolerancia calibrada |
| A2-7 | P2 | `reiniciar()` pone a 1,0 todo parámetro 1-D (`A_log`, `dt_bias` de GDN y Mamba), y el 1/√(2L) va por nombre de tensor, así que no escalaría las proyecciones de salida de los híbridos. Todo en silencio | Inicialización por tipo de tensor con lista explícita; error ante un nombre desconocido | Cada parámetro de cada candidato cae en exactamente una regla |
| A2-8 | P2 | La SWA de referencia usa máscara densa: el −8/−10 % de FLOP de C1 solo existe con ventana nativa. Con contexto de entrenamiento 2K, W=512 actúa en 3/4 de las posiciones y las cifras de 32K no se entrenan | Backend de ventana nativo; extensión de contexto como experimento aparte | tok/s medido |
| A2-17 | P3 | La paridad de gradientes de `test_ablacion.py` solo usa bloque 4 y sin puertas extremas | Añadir gradientes con −1000, β∈{0,1}, bloque no divisor y estado inicial con gradiente | Tests añadidos |

## 6. Optimizadores y escalado

- **Muon** solo cubre matrices 2D ocultas. Con embeddings atados y V=32K, AdamW sigue con el 15 % (125M) y el 57–59 % (10–14M) de los parámetros, así que el efecto se diluye en los pilotos pequeños. Su ley de escala está medida en 399M–1,5B (A2-12, P2).
- **CompleteP** declara +12–34 % relativo a μP. No es un ajuste sobre la inicialización GPT de Zenith. Se trata como experimento con baseline AdamW afinado (barrido de LR en ambos), no como supuesto.
- Con embeddings atados la matriz de salida comparte escala con la entrada: a V=32K y d=576 los logits iniciales tienen σ≈0,5, sin problema.
- Cuantización: el exportador solo escribe FP32 (`exportar_gguf.py:82-83`). No existe aún medición de pérdida INT8/INT4; no se audita lo que no existe.

## 7. Pruebas matemáticas y de paridad exigidas

Tolerancias: FP64 abs ≤1e-12 · FP32 frente a FP64 abs ≤2e-6 (medido 5e-7–1,2e-6; subir a 4e-6 si T>512) · BF16/FP16 frente a FP32 rel ≤2e-2 en logits (**a calibrar, no medido**). Referencia independiente en NumPy FP64 con bucle explícito. El detalle por candidato está en `HANDOFF_CODEX.md` §5.
