# Investigación de Arquitecturas Neuronales para Zenith LM (Ciclo 2)

> **Alcance del documento:** Evaluación matemática, empírica y operativa de familias arquitectónicas de modelado de secuencia para **Zenith LM** (objetivo principal **`125M`** parámetros, pilotos **`15M–30M`**, escalado **`400M`**, trilingüe `ES/CA/EN`, entrenamiento local en `RTX 4060 8 GB` e inferencia local en CPU/iGPU/NPU/GPU de escritorio dentro de **BookOS**).  
> **Cero código modificado:** Este informe es estrictamente analítico y se apoya exclusivamente en la evidencia contrastada de [`FUENTES.md`](FUENTES.md) (`[F001]`–`[F210]`), la línea base verificada de [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md) y los cálculos paramétricos de [`configuracion.py`](../../../zenith_lm/configuracion.py).

### Convención epistémica obligatoria

Para evitar el error habitual de extrapolar resultados de modelos de `7B–671B` a presupuestos de `125M–400M`, toda afirmación técnica de este informe se etiqueta explícitamente según su nivel de respaldo:

- **`[Demostrado SLM <500M]`**: comprobado empíricamente en publicaciones primarias con modelos de tamaño total $\le 500\text{M}$ parámetros (o $\le 500\text{M}$ no-embedding cuando se especifica).
- **`[Demostrado >1B]`**: comprobado solo en modelos $>500\text{M}$ / $\ge 1\text{B}$; **no se asume transferencia automática** a `125M` sin validación en ablación.
- **`[Estimación analítica]`**: cálculo matemático exacto derivado de las ecuaciones de cada arquitectura o ejecutado sobre [`ConfigZenith`](../../../zenith_lm/configuracion.py) y especificaciones de hardware oficiales; **no constituye medición empírica en silicio**.
- **`[Hipótesis]`**: propuesta de diseño o combinación candidata pendiente de comprobación en las ablaciones del Ciclo 2 (`30M` y `125M`).

---

## 1. Punto de partida e independencia arquitectónica de Zenith LM

### 1.1 Estado real de partida y restricciones de BookOS

La auditoría inicial en [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md) constata que el núcleo neuronal actual de `zenith-lm` ([`modelo.py`](../../../zenith_lm/modelo.py), [`configuracion.py`](../../../zenith_lm/configuracion.py)) implementa **únicamente** un Transformer decoder causal denso con **GQA**, `Pre-RMSNorm`, `QK-Norm` previo a `RoPE` NeoX ($\theta = 10^6$), `SwiGLU` y embeddings atados (grafo `qwen3`). Los módulos [`gdn_recurrente`, `gdn_wy` y `atencion_ventana`](../../../zenith_lm/ablacion.py) son prototipos matemáticos aislados en CPU sin integración en `ZenithModelo`, sin proyecciones ni normalización de salida y sin exportación GGUF.

El entorno de destino fija cuatro restricciones físicas y de producto que dominan cualquier elección arquitectónica:

1. **Entrenamiento local limitado a `8 GB` de VRAM (`RTX 4060`, AD107 `[F140]`):** `30,22 TFLOPS` pico en `BF16/FP16` con acumulación `FP32` (tope GeForce del `50 %` respecto a acumulación `FP16`), `272 GB/s` de ancho de banda y `115 W` TGP (`~160 W` de pared). Cualquier arquitectura con estado de optimizador o activaciones excesivas queda fuera a `400M` si no se optimiza el stack.
2. **Inferencia heterogénea en escritorio con $B=1$ limitada por ancho de banda (`[F152]`):**
   - **Intel Core Ultra 7 258V (`[F163]`):** `LPDDR5X-8533` en paquete (`136,5 GB/s`), iGPU `Arc 140V` (`64 TOPS INT8`), `NPU 4` (`47 TOPS INT8`), `17 W` PBP (`8 W` mínimo / `37 W` MTP).
   - **AMD Ryzen 5 8500G (`[F164]`):** `DDR5-5200` (`83,2 GB/s`), iGPU `Radeon 740M` (`4` CUs RDNA 3), `65 W` TDP y **sin NPU Ryzen AI/XDNA**.
   - **RTX 4060 8 GB (`[F140]`):** `272 GB/s` GDDR6.
3. **Contrato estricto de asistente en [`agente.py`](../../../../assistant/bookos_assistant/agente.py) y [`ZenithBench`](../../07-zenithbench.md):** `10` herramientas cerradas con validación estricta de tipos (sin coerción de cadenas como `"false"` a booleano), primer turno planificador, segundo turno resistente a inyección en respuestas de herramientas, latencia interactiva de interfaz `p95 <= 100 ms` según `BookOS-HIG` ([`01-auditoria.md`](../../01-auditoria.md)) y brecha crítica en la línea base `Zenith-1.7B Q4_K_M`: llamadas indebidas en **`21/38` ES, `23/38` CA y `13/38` EN** de las abstenciones obligatorias y `p90` de `5,08–6,14 s` en CPU (`2,06 GiB` RSS).
4. **Eficiencia energética (`J/respuesta correcta` `[F168]`–`[F172]`):** El cálculo de test-time tipo CoT largo multiplica la energía `130×–150×` en SLMs (`[F169]`), y ampliar contexto de `2K` a `10K` triplica los `J/token` en Transformers densos (`[F168]`).

### 1.2 Principio de independencia arquitectónica frente a `llama.cpp`

Las decisiones históricas [`ADR-001`](../../decisiones/ADR-001-transformer-gqa.md) y [`ADR-002`](../../decisiones/ADR-002-hibrido-gdn.md) adoptaron el grafo `qwen3` por compatibilidad inmediata con `llama.cpp 39febd2ad`, lo que permitió verificar paridad numérica exacta (`2,265 × 10⁻⁶` en `libllama.so.0.8.0` y `3,815 × 10⁻⁶` vía HTTP en [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md)). **Sin embargo, Zenith LM no queda restringido a lo que soporta hoy una versión congelada de `llama.cpp`:**

- Primero, `llama.cpp` upstream actual (`[F162]`, licencia `MIT`) ya implementa soporte nativo para `GQA`, `SWA`, híbridos `GDN 3:1` (`Qwen3.5`), `Mamba` y `Mamba-2`, `RWKV-6/7`, `MLA`, `LFM2` y `Granite Hybrid` en CPU, CUDA y Vulkan.
- Segundo, **`Zenith Inference`** (motor propio externo en `../zenith-inference`, antes `Aster`) puede evolucionar integrando runtimes comercialmente limpios como `OpenVINO` (`Apache-2.0`), `ONNX Runtime` (`MIT`), `ExecuTorch` (`BSD-3`) o motores en Rust (`Candle`/`Burn`, preferiblemente `Apache-2.0` por su cláusula § 3 de patentes `[F203]`), además de kernels dedicados para `Arc 140V` / `NPU 4` / AVX2 / NEON / Vulkan.
- **Criterio de decisión:** Si una arquitectura demuestra ventaja estadísticamente significativa en `ZenithBench` (calidad en ES/CA/EN, precisión de herramientas, recuperación a `8K–32K` y `J/respuesta`), el coste de habilitar soporte nativo en `Zenith Inference` se evalúa como inversión de ingeniería asumible y **no** como veto previo a la investigación.

---

## 2. Evaluación matemática y empírica de familias arquitectónicas

La tabla siguiente sintetiza las propiedades asintóticas y la madurez demostrada a escala `<500M` frente a `>1B` de todas las familias evaluadas. Se denota $L$ como longitud de secuencia, $d$ dimensión residual, $H_q$ cabezas de consulta, $H_{kv}$ cabezas clave/valor, $d_h$ dimensión por cabeza, $W$ tamaño de ventana local, $N$ dimensión del estado SSM y $d_c, d_r$ dimensiones latente y RoPE desacoplada en MLA.

| Familia | Prefill FLOPs / capa | Estado / Caché decode (elementos / capa) | Evidencia `<500M` | Evidencia `>1B` | Modo de fallo dominante a `125M–400M` |
| --- | --- | --- | --- | --- | --- |
| **Transformer MHA** `[F046]` | $\mathcal{O}(L^2 d + L d^2)$ | $2 H_q d_h L$ | Sí (`14M–410M` `[F184]`) | Sí | Caché KV y ancho de banda 3–4× mayor que GQA. |
| **MQA** `[F001]` | $\mathcal{O}(L^2 d + L d^2)$ | $2 d_h L$ | Parcial (`270M` `[F180]`) | Sí | Colisión KV y pérdida de capacidad en $d \le 768$ si $H_{kv}=1$. |
| **GQA** `[F002]` | $\mathcal{O}(L^2 d + L d^2)$ | $2 H_{kv} d_h L$ | Sí (`125M–360M` `[F047]`, `[F173]`) | Sí | Crecimiento lineal de caché KV con $L$ a `8K–32K`. |
| **MLA** `[F015]`, `[F040]` | $\mathcal{O}(L^2 d + L d d_c)$ | $(d_c + d_r) L$ | Solo `30M` `[F040]` | Sí (`15.7B–671B`) | Sin RoPE cae 3–5 % `[F040]`; si $d_c+d_r \ge 2 H_{kv} d_h$ **empeora** a GQA-4 en `400M`. |
| **SWA + Global (`RNoPE`)** `[F070]` | $\mathcal{O}(L W d)$ local / $\mathcal{O}(L^2 d)$ global | $2 H_{kv} d_h \min(L,W)$ local | Sí (`270M` `[F180]`) | Sí (`3B` `[F191]`) | SWA pura falla más allá de $W$; ratios $>5:1$ degradan copia global. |
| **Mamba / Mamba-2 (SSD)** `[F004]`, `[F017]` | $\mathcal{O}(L d N)$ | $\mathcal{O}(d N + k d)$ constante | Sí (`130M`, `370M`) | Sí | Olvido uniforme (decaído escalar), fallo en copia exacta `[F008]` y seguimiento de estados. |
| **RetNet / GLA / HGRN-2** `[F003]`, `[F006]`, `[F014]` | $\mathcal{O}(L d_k d_v)$ | $\mathcal{O}(H d_k d_v)$ constante | Sí (`300M–340M`) | Sí (`1.3B`) | Sin regla delta (sobrescritura) sufren interferencia multi-clave; fallo en copia exacta. |
| **DeltaNet** `[F018]` | $\mathcal{O}(L d_k d_v)$ | $\mathcal{O}(H d_k d_v)$ constante | Sí (`340M`) | Sí (`1.3B`) | Falta de puerta de olvido rápido; saturación en contexto denso. |
| **Gated DeltaNet (GDN)** `[F028]` | $\mathcal{O}(L d_k d_v)$ | $\mathcal{O}(H d_k d_v + k d)$ constante | Sí (`400M`) | Sí (`0.8B–7B`) | Fallo en copia literal a 500+ tokens si actúa sin capas softmax `[F045]`. |
| **DeltaProduct / KDA / MesaNet** `[F034]`, `[F039]`, `[F042]` | $\mathcal{O}(n_h L d_k d_v)$ / CG | $\mathcal{O}(H d_k d_v)$ constante | Parcial (`400M` MesaNet) | Sí (KDA `48B/3B`) | Mayor cómputo por token ($n_h$ pasos o CG) penaliza CPU/NPU; KDA sin prueba `<500M`. |
| **xLSTM (`sLSTM`/`mLSTM`)** `[F016]` | $\mathcal{O}(L d^2)$ | $\mathcal{O}(H d_k d_v)$ / $\mathcal{O}(d)$ | Sí (`125M`, `350M`) | Sí (`1.3B`) | `sLSTM` rompe paralelismo temporal en prefill; `mLSTM` pura sigue limitada en copia exacta. |
| **RWKV-6 / RWKV-7 (Goose)** `[F013]`, `[F036]` | $\mathcal{O}(L d d_h)$ | $\mathcal{O}(H d_h^2)$ constante | Sí (`191M`, `421M`) | Sí (`2.9B–13.3B`) | Recuperación literal larga inferior a atención; menor soporte NPU/GGUF que GQA. |
| **Canon Layers** (`+k=4`) `[F043]`, `[F045]` | $+\mathcal{O}(L d k)$ marginal | $+3 d$ por sitio Canon | Sí (`<100M`) | Sí (`1.3B–8B`) | No corrige por sí sola la copia literal a larga distancia en lineales puros `[F045]`. |
| **Híbridos (Hymba, Granite-H, LFM2, Samba, Olmo)** | Mixto $\mathcal{O}(L d N + \rho L^2 d)$ | Mixto (estado + $\rho$ KV) | Sí (`125M–421M`) | Sí (`1.2B–56B`) | Kernels heterogéneos más complejos; `LFM2` usa short-conv sin memoria recurrente infinita. |
| **MoE pequeño (`<500M` totales)** `[F009]`, `[F032]` | $\mathcal{O}(L d d_{\text{ff,act}})$ | $\text{KV} + \text{pesos totales}$ | Negativa | Positiva ($\ge 2\text{B}$) | Sin ahorro de RAM/VRAM; inanición de expertos; peor latencia a $B=1$; riesgo FTO `[F209]`. |
| **Memoria neuronal (`TTT`, `Titans`, `ATLAS`)** | $\mathcal{O}(L d^2) + \text{bucle interno}$ | Pesos de memoria + SWA | Sí (`125M–400M`) | Sí (`760M–1.3B`) | Bucle interno de actualización en tiempo de prueba costoso y sin kernels edge maduros. |

---

### 2.1 Transformer estándar (`MHA`), `MQA` y `GQA`

#### Formulación matemática y complejidad
En un bloque causal estándar con $H_q$ cabezas de consulta y $H_{kv}$ cabezas clave/valor de dimensión $d_h$ (`[F046]`, `[F001]`, `[F002]`):
- **MHA (`[F046]`):** $H_{kv} = H_q$. Las proyecciones $Q, K, V \in \mathbb{R}^{L \times H_q d_h}$ generan un coste de atención por capa de $4 L^2 H_q d_h$ FLOPs en prefill (más $2 L d (3 H_q d_h + d)$ de proyecciones lineales) y una caché KV FP16 de $4 \cdot L_{\text{capas}} \cdot H_q \cdot d_h \cdot L$ bytes.
- **MQA (`[F001]`):** fija $H_{kv} = 1$, reduciendo la caché KV y el tráfico de lectura de memoria en decodificación en un factor $H_q$.
- **GQA (`[F002]`):** agrupa las $H_q$ consultas en $H_{kv}$ grupos ($1 < H_{kv} < H_q$, factor de compresión $g = H_q / H_{kv}$).

#### Evidencia `<500M` vs `>1B` y situación en `zenith-lm`
- `[Demostrado >1B]` En el trabajo original de Ainslie et al. (`[F002]`, `770M` T5-Large y `11B` T5-XXL con 5 % de pasos de uptraining), GQA-8 igualó la calidad de MHA con velocidad próxima a MQA.
- `[Demostrado SLM <500M]` La eficacia de GQA por debajo de `500M` está ampliamente demostrada: `MobileLLM-125M/350M` (`9Q/3KV` y `15Q/5KV` `[F047]`), `SmolLM2-135M/360M` (`[F173]`), `Granite-4.0-H-350M` (`12Q/4KV` `[F182]`) y `LFM2-350M` (`[F183]`).
- **Estado y brecha técnica en [`modelo.py`](../../../zenith_lm/modelo.py):** `ZenithModelo` ya implementa GQA `9Q/3KV` (`125m`) y `16Q/4KV` (`400m`), pero materializa explícitamente los tensores repetidos mediante `k.repeat_interleave(grupos, dim=1)` (línea 124 de [`modelo.py`](../../../zenith_lm/modelo.py)) en vez de usar `F.scaled_dot_product_attention(..., enable_gqa=True)` disponible con `FlashAttention-2` (`[F143]`) en PyTorch $\ge 2.5$. Esto duplica/triplica tráfico y memoria temporal de activaciones durante el entrenamiento.

#### Modos de fallo y geometría `deep-and-thin` vs `balanced`
1. **Colapso de MQA extremo a `125M`:** Con $d=576$, reducir $H_{kv}=1$ ($d_h=64$) colapsa el subespacio clave-valor a apenas 64 dimensiones por capa, degradando la diferenciación multilingüe y el emparejamiento de argumentos en herramientas. Mantener $H_{kv} \in \{3, 4\}$ (`GQA 3:1` o `4:1`) evita este fallo.
2. **Penalización de latencia de la geometría `30L/576d`:** `[Demostrado SLM <500M]` Aunque `MobileLLM` (`[F047]`) demostró que `deep-and-thin` (`30L/576d`) maximiza precisión por parámetro en memoria restringida, **Bian et al. (ICML 2025 `[F049]`)** evaluaron `63` modelos entre `80M` y `1B` demostrando que, a igualdad de parámetros, variar profundidad/anchura cambia la **latencia secuencial en hasta `3,5×`** y que configuraciones más anchas y menos profundas dominan la frontera Pareto latencia–precisión. En nuestro cálculo exacto (`[Estimación analítica]`):
   - `125m_actual_deep` (`30L, d=576, 9Q/3KV, ffn=1536`): `125.081.664` params, `45,0 MiB` KV a `2K` (`720 MiB` a `32K`), `30` barreras secuenciales de latencia por token.
   - `125m_balanced` (`16L, d=768, 12Q/4KV, ffn=2048`): `125.856.512` params, **`32,0 MiB` KV a `2K` (`512 MiB` a `32K`)**, es decir, **`-28,9 %` menos caché KV** y casi mitad de profundidad secuencial (`16` vs `30` capas), a costa de elevar la fracción de embeddings atados del `15,1 %` al `20,0 %`.

---

### 2.2 Multi-head Latent Attention (`MLA`)

#### Formulación matemática y truco de absorción matricial
Introducida en **DeepSeek-V2 (`[F015]`)** y escalada en **DeepSeek-V3 (`[F192]`)**, MLA reemplaza las cachés independientes $K, V$ por una proyección conjunta de bajo rango hacia un vector latente $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll H_q d_h$):
$$c_t^{KV} = W^{DKV} h_t, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}$$
Dado que RoPE aplica una matriz rotacional dependiente de la posición relativa $R_{t-s}$ entre $W^{UQ}$ y $W^{UK}$ que impide fusionar ambas matrices durante la decodificación, MLA concatena una rama clave desacoplada pequeña con RoPE, $k_t^R = \text{RoPE}(W^{KR} h_t) \in \mathbb{R}^{d_r}$ (compartida entre cabezas), y su homóloga en consulta $q_t^R = \text{RoPE}(W^{QR} c_t^Q)$. En decodificación autoregresiva, $W^{UK}$ se absorbe en $W^{UQ}$ y $W^{UV}$ en $W^O$, almacenando únicamente $(c_t^{KV}, k_t^R)$ en caché:
$$\text{Caché}_{\text{MLA}} = 2 \cdot L_{\text{capas}} \cdot (d_c + d_r) \cdot L \quad \text{bytes (FP16)}$$
(más proyección latente $c_t^Q$ para ahorrar activaciones en entrenamiento). **TransMLA (`[F033]`)** demuestra formalmente que, a igualdad de presupuesto de caché KV, MLA posee mayor rango efectivo y expresividad que GQA al poder recombinar direcciones ortogonales por cabeza mediante $W^{UK}, W^{UV}$.

#### Evidencia `<500M` (estudio `30M` de Mehta `[F040]`) frente a `>1B`
- `[Demostrado >1B]` En **DeepSeek-V2** (`236B` total / `21B` activos y `15,7B-Lite` / `2,4B` activos, `8,1T` tokens `[F015]`), MLA redujo la caché KV en un **`93,3 %`** respecto a MHA superando su calidad (equivalente en caché a ~`2,25` grupos GQA frente a `128` cabezas MHA). **TransMLA (`[F033]`)** migró checkpoints GQA mayores recortando hasta `93 %` de caché con `10,6×` aceleración a `8K`.
- `[Demostrado SLM <500M]` El único estudio específico publicado de MLA a pequeña escala es **Mehta et al. (junio 2025 `[F040]`)** con modelos GPT de **`30M` parámetros** sobre `100k` muestras de TinyStories:
  - Con compresión de medio rango ($r = d/2$) y RoPE desacoplado, `MLA+RoPE` redujo la memoria de caché KV en un **`45 %`** frente a MHA con apenas **`+0,3 %`** de pérdida de validación, logrando **`1,4×`** de aceleración de inferencia (en A100) y superando a MHA estándar en **~`2 %`** en su configuración óptima con RoPE.
  - **Hallazgo crítico de fallo:** **sin RoPE desacoplado, MLA rindió un `3–5 %` peor que MHA** a `30M` (`[Demostrado SLM <500M]`). La rama RoPE desacoplada es **obligatoria** en modelos pequeños.

#### Cálculo exacto de caché en Zenith `125M` y `400M`: cuándo MLA **empeora** a GQA
`[Estimación analítica]` Comparar MLA contra **MHA** (como hacen DeepSeek-V2 y Mehta `[F040]`) engaña cuando el control real de Zenith LM ya usa **GQA agresiva** (`3KV` en `125M` y `4KV` en `400M`). La condición algebraica estricta para que MLA ahorre memoria respecto a GQA es:
$$d_c + d_r < 2 \cdot H_{kv} \cdot d_h$$

Evaluando esta desigualdad en las geometrías exactas de [`ConfigZenith`](../../../zenith_lm/configuracion.py) (`dossier_verificado.md` §2.3):

1. **En `125m_actual` (`30L, d=576, 9Q/3KV, d_h=64`):**
   - Umbral GQA-3: $2 \cdot H_{kv} \cdot d_h = 2 \cdot 3 \cdot 64 = 384$ elementos/capa/token (`45,0 MiB` a `2K`, `180,0 MiB` a `8K`, `720,0 MiB` a `32K`).
   - Con latente de medio rango $d_c = d/2 = 288$ y $d_r = 32$: $d_c + d_r = 320 < 384$. Caché `MLA_all`: **`37,5 MiB` (`2K`), `150,0 MiB` (`8K`), `600,0 MiB` (`32K`)** — ahorro modesto de apenas **`-16,7 %`**, mucho menor que el `-45 %` frente a MHA.
2. **En `400m_actual` (`32L, d=1024, 16Q/4KV, d_h=64`):**
   - Umbral GQA-4: $2 \cdot H_{kv} \cdot d_h = 2 \cdot 4 \cdot 64 = 512$ elementos/capa/token (**`64,0 MiB` a `2K`, `256,0 MiB` a `8K`, `1.024,0 MiB` a `32K`**).
   - Si se aplica la regla de medio rango de Mehta (`[F040]`, $d_c = d/2 = 512$) más la rama RoPE obligatoria $d_r = 32$, resulta **$d_c + d_r = 544 > 512$**:
     - Caché `MLA_all (d_c=512, d_r=32)`: **`68,0 MiB` (`2K`), `272,0 MiB` (`8K`), `1.088,0 MiB` (`32K`)** — **ocupa un `+6,25 %` MÁS caché KV que GQA-4** además de introducir matrices $W^{DKV}, W^{UK}, W^{UV}$ adicionales.
   - Para mejorar a GQA-4 a `400M`, MLA tendría que comprimir por debajo de $512$, por ejemplo $d_c = 256, d_r = 32$ ($288 < 512$, `-43,75 %`), régimen de compresión $r = d/4$ que **no ha sido validado** a `125M–400M` en entrenamiento multilingüe desde cero.

**Modos de fallo adicionales:** en contextos de escritorio típicos (`2K–4K`), la absorción matricial eleva el coste aritmético por cabeza o rompe el aprovechamiento óptimo de Tensor Cores/NPUs estáticas, penalizando latencia en `Core Ultra 7 258V` y `Ryzen 5 8500G` frente a GQA-4 simple. Por ello, MLA global se descarta como columna vertebral en `125M–400M` y queda restringida a candidato exploratorio (`C6`) únicamente sobre la minoría de capas globales de un híbrido `SWA` (`SWA+MLA`).

---

### 2.3 Sliding Window Attention (`SWA`) y estrategia híbrida `RNoPE-SWA`

#### Formulación matemática y complejidad
Cada capa SWA restringe la máscara causal de atención a los últimos $W$ tokens ($0 \le t - s < W$, tal como implementa `atencion_ventana` en [`ablacion.py`](../../../zenith_lm/ablacion.py)).
- **Prefill FLOPs:** $\mathcal{O}(L \cdot W \cdot d)$ cuando $L > W$, frente a $\mathcal{O}(L^2 d)$.
- **Caché KV en decode:** con búfer circular real en el runtime, cada capa SWA almacena como máximo $2 \cdot 2 \cdot \min(L, W) \cdot H_{kv} \cdot d_h$ bytes constantes, independientemente de que el contexto alcance `32K`.
- **Hibridación `RNoPE-SWA` (`[F070]`):** propuesta por Yang et al. (enero 2025, NeurIPS 2025), intercala capas locales **SWA con RoPE** (típicamente `3:1` o `5:1`) y capas globales **sin codificación posicional (`NoPE`)** (`[F068]`, `[F069]`), combinadas con `QK-Norm`. Esta combinación induce una división espontánea del trabajo: las capas SWA+RoPE modelan sintaxis y recencia local, mientras que las capas globales `NoPE` aprenden recuperación asociativa uniforme sin sufrir decaimiento espectral de ángulos RoPE ni depender de `YaRN` (`[F067]`) o ajuste de $\theta$ al extrapolar.

#### Evidencia `<500M` vs `>1B` y modos de fallo
- `[Demostrado SLM <500M]` **Gemma 3 270M (`[F180]`, `[F179]`)** valida la proporción **`5:1` SWA:Global** (`15` capas locales + `3` globales en sus `18L`, tomando `W=512` en la ablación de Zenith) con `QK-Norm` en un presupuesto efectivo de solo **`100M` parámetros no-embedding** (`18L, d=640, 4Q/1KV, 32K ctx`).
- `[Demostrado >1B]` **Gemma 2 (`[F178]`, `1:1` a `2B–27B`)**, **RNoPE-SWA (`[F070]`, recuperación casi perfecta hasta `256K` sin YaRN)** y **SmolLM3-3B (`[F191]`, `3:1` RoPE:NoPE, `GQA-4`, `128K` vía YaRN sobre `11,2T` tokens)**.
- **Modos de fallo:** (1) Un Transformer **SWA puro** no puede recuperar claves situadas a distancia $> W \times N_{\text{capas}}$ (y en práctica se degrada mucho antes por dilución multi-salto). (2) Proporciones más agresivas que `5:1` (`>5` locales por cada global) reducen drásticamente la capacidad de copiar esquemas JSON largos o múltiples agujas en `ZB-Long`. (3) Si el runtime asigna caché fija de tamaño $L$ en lugar de búfer circular de tamaño $W$, el ahorro de memoria SWA se pierde.

---

### 2.4 Atención lineal, regla delta, SSMs y recurrencias modernas

Todas las arquitecturas de esta familia mantienen un **estado recurrente de tamaño constante respecto a $L$** en decodificación y escalan en prefill linealmente $\mathcal{O}(L \cdot d \cdot d_{\text{estado}})$ mediante escaneo paralelo o factorización por bloques.

#### 2.4.1 `RetNet`, `GLA`, `HGRN-2` y `xLSTM` (`sLSTM` / `mLSTM`)
- **RetNet (`[F003]`):** sustituye softmax por retención multi-escala con decaimiento estático $\gamma^n$ por cabeza ($S_t = \gamma S_{t-1} + v_t k_t^\top$). `[Demostrado SLM <500M]` Validada desde `300M`, pero su decaimiento fijo independiente de los datos impide borrar selectivamente ruido antiguo: en `340M` (`[F018]`) alcanzó `32,33` PPL en WikiText frente a `28,65` de GLA y `28,24` de DeltaNet.
- **GLA (`[F006]`):** introduce compuertas dependientes de datos $G_t = \alpha_t \beta_t^\top$ ($S_t = G_t \odot S_{t-1} + v_t k_t^\top$) con entrenamiento por bloques en Triton (`flash-linear-attention`, `MIT` `[F202]`). `[Demostrado SLM <500M]` `340M`: `28,65` PPL. Fallo: la actualización puramente aditiva acumula interferencia entre claves no ortogonales en contextos largos.
- **HGRN-2 (`[F014]`):** RNN lineal jerárquico con expansión de estado por producto exterior sin proyectores adicionales. `[Demostrado SLM <500M]` Evaluado a `340M–400M`, posteriormente superado por GDN (`[F028]`).
- **xLSTM (`[F016]`):** revitaliza LSTM mediante compuertas exponenciales y estabilizador de normalización, con dos variantes: `sLSTM` (memoria escalar con mezcla entre cabezas, **no paralelizable** a través de $L$) y `mLSTM` (memoria matricial por covarianza, totalmente paralelizable). `[Demostrado SLM <500M]` Evaluada en **`125M` y `350M`** sobre **`300B` tokens** de SlimPajama, igualando a Mamba y Llama en perplejidad. Fallo: incluir `sLSTM` frena gravemente el prefill paralelo en la `RTX 4060`, y `mLSTM` pura sigue limitada en copia exacta.

#### 2.4.2 `DeltaNet`, `Gated DeltaNet (GDN)`, `DeltaProduct`, `KDA` y `MesaNet`
La familia delta sustituye la suma ciega de memorias por una **edición dirigida de memoria asociativa** equivalente a un paso de descenso de gradiente en línea sobre el error de reconstrucción $\frac{1}{2}\|S_{t-1} k_t - v_t\|_2^2$:

1. **DeltaNet (`[F018]`):**
   $$S_t = S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top, \qquad y_t = S_t q_t$$
   Paralelizable por bloques mediante la representación **WY de productos de Householder** en Tensor Cores. `[Demostrado SLM <500M]` A **`340M` (`15B` tokens)** con `conv1d`, logró **`28,24` WikiText PPL** superando a Transformer++ (`28,39`) y Mamba (`28,39`), y a `1,3B` (`100B` tokens) alcanzó `16,87` frente a `16,85`. Fallo: sin factor de decaimiento global $\alpha_t$, no puede limpiar masivamente el estado cuando cambia de tema o turno.
2. **Gated DeltaNet — `GDN` (`[F028]`) y su vínculo directo con [`ablacion.py`](../../../zenith_lm/ablacion.py):**
   Combina el decaimiento exponencial rápido de Mamba-2 ($\alpha_t \in (0, 1)$) con la regla delta selectiva de DeltaNet ($\beta_t \in (0, 1)$):
   $$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top = S_{t-1}\left(\alpha_t (I - \beta_t k_t k_t^\top)\right) + \beta_t v_t k_t^\top$$
   - **Evidencia:** `[Demostrado SLM <500M]` Evaluado a **`400M` (`15B` tokens FineWeb-Edu)** y `[Demostrado >1B]` a `1,3B` (`100B` tokens), superando consistentemente a Mamba, Mamba-2, DeltaNet, RetNet y HGRN2 en PPL, LAMBADA, sentido común y NIAH (`[F028]`).
   - **Conexión exacta con [`ablacion.py`](../../../zenith_lm/ablacion.py):** En [`ablacion.py`](../../../zenith_lm/ablacion.py), `gdn_recurrente` (líneas 7–22) implementa exactamente la recurrencia paso a paso, y `gdn_wy` (líneas 25–46) implementa la forma paralelizada por bloques triangulares resolviendo el sistema unitriangular $(I + \text{tril}(\beta \cdot E \odot K K^\top, -1)) W = \beta (V - \alpha_{\text{inicio}} K S_0)$ mediante `torch.linalg.solve_triangular`. En el Ciclo 1 ([`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md)) se detectó y corrigió una pérdida numérica de **`3,6 × 10⁻⁵`** en `FP32` tras puertas extremas ($\log \alpha = -1000$) debida a restar sumas prefijas, logrando equivalencia FP64 (`atol=1e-12`) y FP32 (`2e-6`).
   - **Lo que falta en el código para llevar GDN a producto:** `ablacion.py` carece de módulo `nn.Module`, proyecciones `q/k/v/alpha/beta/g`, `conv1d` causal ($k=4$) sobre QKV, normalización L2 de `q/k`, normalización de salida con compuerta SiLU (`o_norm * silu(g)` como Qwen3.5 `[F177]`), exportación GGUF y kernels Triton de `fla` (`[F202]`).
   - **Tamaño de estado exacto (`configuracion.py`):** Siguiendo la convención `Qwen3.5` en [`ConfigZenith.estado_gdn`](../../../zenith_lm/configuracion.py#L52-L58), cada capa GDN en FP32 mantiene un estado matricial $H_q \cdot d_h^2$ más una cola `conv1d` ($k=4 \Rightarrow 3$ pasos) de ancho $(2 H_{kv} + H_q) d_h$. Para `125m_actual` (`9Q/3KV, d_h=64`), supone apenas `0,152 MiB` por capa (`3,34 MiB` para 22 capas o `3,49 MiB` para 23 capas).
3. **DeltaProduct (`[F034]`):** Toma $n_h > 1$ pasos delta por token formando productos de $n_h$ matrices de Householder generalizadas (diagonal + rango $n_h$). `[Demostrado SLM <500M]` Mejora el seguimiento de estados de autómatas no resolubles por transiciones diagonales (grupo $S_5$ / lenguajes regulares) y extrapolación en LMs pequeños, pero multiplica por $n_h$ el cómputo de escritura por token, encareciendo la decodificación en CPU/NPU.
4. **Kimi Delta Attention — `KDA` (`[F042]`):** Sustituye el decaimiento escalar por cabeza $\alpha_t$ de GDN por un **decaimiento diagonal fino por canal** $\text{Diag}(\alpha_t)$ usando una parametrización DPLR restringida que evita particionado secundario en bloques. `[Demostrado >1B]` Evaluado en *Kimi Linear* (`48B` total / `3B` activos MoE, `1,4T` tokens, híbrido `3:1` KDA:MLA), superando a atención completa con `-75 %` de caché KV y hasta `6×` velocidad a `1M`. **No existe aún validación publicada `<500M`**, aunque matemáticamente es una mejora directa sobre GDN evaluable en `30M`.
5. **MesaNet (`[F039]`):** Resuelve en contexto un problema de mínimos cuadrados regularizados mediante gradiente conjugado (CG) por bloques. `[Demostrado SLM <500M]` Validada a **`400M` (`15B` tokens)** y `1B` (`50B` tokens) en SlimPajama superando a Mamba/DeltaNet en PPL y MAD recall, pero las iteraciones internas de CG añaden sobrecarga prohibitiva para CPU/NPU en laptop frente a GDN.

#### 2.4.3 `Mamba`, `Mamba-2 (SSD)` y `RWKV-6 / RWKV-7 (Goose)`
- **Mamba (`[F004]`) y Mamba-2 (`[F017]`):** Mamba introduce parámetros selectivos dependientes de entrada $(\Delta_t, B_t, C_t)$ con escaneo paralelo; Mamba-2 formula la **Dualidad Estructural de Espacios de Estado (SSD)** imponiendo transición escalar-por-identidad $A_t = a_t I$, lo que hace al bloque equivalente a atención lineal enmascarada $(L_{\text{mask}} \odot Q K^\top) V$ entrenable mediante `matmul` por bloques en Tensor Cores (`2–8×` más rápido). `[Demostrado SLM <500M]` Ambos están validados a **`130M` y `370M`** sobre **`300B` tokens** de The Pile (`Mamba-370M` igualó a `Pythia-1B` en perplejidad). Fallo: el decaimiento escalar uniforme $a_t$ borra todas las ranuras de memoria sin selectividad por clave, fallando en copia literal (`[F008]`) y seguimiento de estados complejo.
- **RWKV-6 ("Finch" `[F013]`) y RWKV-7 ("Goose" `[F036]`):** RWKV-6 introdujo estados matriciales multi-cabeza con decaimiento dinámico LoRA (`460M–7,5B`). **RWKV-7 (`[F036]`)** generaliza la regla delta con compuerta vectorial, tasa de aprendizaje en contexto y regla de reemplazo relajada, demostrando teóricamente capacidad para reconocer todos los lenguajes regulares en $\mathcal{O}(1)$ capas (superando la barrera $\mathsf{TC}^0$ de los Transformers de profundidad fija). `[Demostrado SLM <500M]` Entrenado desde cero en **`0,19B` (`191M`) y `0,4B` (`421M`)** sobre **`3,1T` tokens** (`Apache-2.0`). Fallo: aunque es el recurrente puro más expresivo a `<500M`, sin capas softmax sigue sufriendo saturación ante recuperación literal arbitraria a larga distancia y cuenta con ecosistema más reducido en NPUs frente a GQA.

---

### 2.5 Capas `Canon` (*Physics of Language Models* 4.1 y 4.2 `[F043]`, `[F045]`)

#### Mecanismo matemático y coste
Propuestas por Zeyuan Allen-Zhu (`[F043]`, `[F045]`), las capas **Canon** son **convoluciones causales ligeras por profundidad** (*depthwise causal 1D linear convolution*, típicamente $k=4$, suma ponderada del token actual y los $3$ previos, con residual opcional) insertadas en cuatro puntos canónicos del bloque (**`Canon-ABCD`**):
- **`A`:** antes de la capa de mezcla temporal (proyecciones QKV o mezclador lineal).
- **`B`:** dentro de la mezcla temporal tras proyectar Q/K/V (cuando aplica).
- **`C`:** antes de la subcapa MLP/FFN.
- **`D`:** dentro de la proyección intermedia de la MLP antes de la no linealidad.

**Complejidad (`[Estimación analítica]`):** añade $\mathcal{O}(L \cdot d \cdot k)$ FLOPs en prefill, menos del **`0,5 %`** de parámetros totales, y un estado extra en decodificación de apenas **`3 · d`** elementos por cada sitio Canon (despreciable frente a la caché KV o al estado matricial de GDN).

#### Evidencia `<500M` y `>1B`
- `[Demostrado SLM <500M]` En la Parte 4.1 (`[F043]`), el banco sintético controlado (`<100M` en tareas puras de profundidad de razonamiento *Depo*, amplitud *Brevo*, capacidad *Capo* y manipulación *Mano*) demostró que `Canon-ABCD` **duplica la profundidad efectiva de razonamiento**, eleva **NoPE** hasta igualar a **RoPE**, y eleva un bloque simple de **GLA** hasta rivalizar con **Mamba-2** y **Gated DeltaNet**.
- `[Demostrado >1B]` La Parte 4.2 (`[F045]`, noviembre 2026) ejecutó **64 preentrenamientos desde cero hasta `8B` parámetros y `1–2T` tokens**, demostrando que:
  1. `Canon` ahorra **~`30 %` de tokens de preentrenamiento** a `8B` para igualar MMLU.
  2. Gran parte de la ventaja de `Mamba-2` o `GDN` sobre `GLA` provenía de su `conv1d` implícita de mezcla local: al añadir `Canon` + compuerta de salida de bajo rango (`GLA5+Canon`), iguala a `GDN2` y supera a `Mamba-2` a `8B/1T`.
  3. **Advertencia fundamental:** incluso con `Canon`, los modelos lineales puros (`GLA5+Canon`, `GDN2`) **siguen fallando en copia literal de `500` tokens**.

**Modos de fallo / cautela operativa:** en GPUs CUDA (`RTX 4060`), 4 llamadas `conv1d` separadas por bloque añaden sobrecarga de lanzamiento de kernel salvo fusión en Triton/`torch.compile`; en CPU/NPU, conviene evaluar ablación `Canon-AC` (2 sitios) frente a `Canon-ABCD` (4 sitios) si la latencia por despacho de operador es sensible.

---

### 2.6 Arquitecturas híbridas: Atención–Recurrencia y Convolución–Atención

Los híbridos buscan explotar la sinergia de dos mecanismos ortogonales: capas rápidas de estado constante (SSM / GDN / conv corta) para la mayor parte del grafo, intercaladas con una fracción ($\approx 12,5\%–37,5\%$) de capas de atención softmax para anclar recuperación exacta y razonamiento relacional.

| Arquitectura | Patrón de mezcla | Escala `<500M` verificada | Resultados verificados clave | Modos de fallo / encaje en Zenith LM |
| --- | --- | --- | --- | --- |
| **Jamba** `[F012]` | Intercalado `1:7` Attn:Mamba + MoE | No (`52B/12B` activos) | Iguala/supera a Mixtral 8x7B (`256K` ctx) | Sin evidencia `<500M`; incluye MoE inviable a `125M`. |
| **Griffin / RecurrentGemma** `[F011]` | `2:1` RG-LRU : SWA local | Sí (`350M–14B`) | Iguala escalado Llama-2 a menor latencia | Sin atención global: límite en copia arbitraria $>W$. |
| **Samba** `[F019]` | Secuencial Mamba + SWA + MLP | Sí (**`421M`**–`3,8B`) | Supera a Transformer/Mamba a `421M`; `3,6×` throughput, extrapolación `1M` | SWA pura sin ancla global si se exige recuperación exacta $>W$. |
| **Zamba2** `[F027]` | Mamba-2 + 2 bloques Attn compartidos con LoRA | No (`1,2B–7,4B`) | Supera a Llama-3.2/Qwen2.5 con menor caché KV | Rendimientos decrecientes del compartido múltiple; sin prueba `<500M`. |
| **Hymba** `[F026]` | **Paralelo en misma capa**: cabezas Attn + SSM + meta-tokens + KV compartida + SWA | Sí (**`125M`**, **`300M`**, **`350M`**) | A `300M/1B` supera a Transformer, Mamba-2 y Samba (`+1,45 %–1,74 %`); `1,5B` tiene **`11,67×`** menos KV y **`3,49×`** throughput vs Llama-3.2-3B | Mayor complejidad de grafo/kernels (doble rama paralela + meta-tokens) para NPU/Vulkan. |
| **Bamba** *(IBM/UIUC)* | Mamba-2 + Atención dispersa (p. ej. `29:3`) | No (`9B`) | `2–3×` más rápido que densos `8B–9B` | Antecedente a `9B` sin ablación `<500M`; IBM sí validó `350M` en `Granite-4.0-H`. |
| **Nemotron-H** `[F192]` | Mayoría Mamba-2 + Atención dispersa + $\text{ReLU}^2$ | No (`4B–56B`) | Hasta `3×` más velocidad a paridad con Llama-3.1 | No hay prueba `<500M`; `ReLU²` y patrón híbrido sí inspiran `C3`/`C6`. |
| **Jet-Nemotron** `[F041]` | PostNAS: `JetBlock` (attn lineal + conv dinámica) + attn dispersa | No (`2B`, `4B`) | Hasta `53×` speedup generación en H100 | Requiere modelo full-attention preentrenado (no desde cero `<500M`). |
| **Granite 4.0-H** `[F182]` | `28` Mamba-2 + `4` GQA (`7:1`, `12Q/4KV`, `d=768`, `d_state=128`, `muP`) | Sí (**`350M`**, `15T` tokens, `Apache-2.0`) | `-70 %` memoria y `~2×` velocidad vs denso; ajustado para `IFEval` y herramientas | Ratio `7:1` agresivo para herramientas sin post-entrenamiento masivo; `vocab=100.352` pesado. |
| **Liquid LFM2** `[F183]` | `10` gated short-conv + `6` GQA (`16L`, `32K` ctx) | Sí (**`354,5M`**, `~10T` tok) | Velocidad SOTA en CPU/NPU; muy fuerte en chat/extracción local | **Preentrenado con destilación Top-K**; short-conv carece de estado recurrente largo (todo contexto largo cae en 6 capas GQA); licencia con tope `$10M` `[F199]`. |
| **Qwen3-Next / Qwen3.5** `[F177]` | `3:1` GDN + Gated Attn + `Zero-Centered RMSNorm` | Frontera (`0,8B`, `24L`, `262K` ctx) | Eficiencia extrema en contexto largo y throughput (`Apache-2.0`) | No hay checkpoint oficial `<500M` (mínimo `0,8B`). |
| **Olmo Hybrid** `[F044]` | `3:1` GDN (autovalores neg.) + Atención completa | No (`7B`) | Iguala MMLU de OLMo 3 `7B` con **`~49 %` menos tokens**; demuestra expresividad superior | Sin corrida publicada `<500M` (motiva ablación a `125M` con cautela). |

---

### 2.7 Mixture-of-Experts (`MoE`) a pequeña escala (`<500M`)

Las arquitecturas modernas de MoE —**DeepSeekMoE** (`[F007]`, expertos finos + expertos compartidos desde `2B` totales), **OLMoE** (`[F022]`, `7B/1B` activos sobre `5T` tokens), **MoE++** (`[F024]`, expertos nulos/copia/constantes en `0,6B–7B`), **ReMoE** (`[F030]`, enrutamiento ReLU diferenciable), **PEER** (`[F020]`, clave-producto sobre $10^6$ micro-expertos) y **UltraMem** (`[F025]`, tablas de memoria ultra-dispersas)— mejoran notablemente la eficiencia de FLOPs en entrenamiento y servicio multi-usuario a escala multi-millardaria.

Sin embargo, las leyes conjuntas de escalado MoE de **Krajewski et al. (`[F009]`)** y **Ludziejewski et al. (`[F032]`, $>280$ ejecuciones hasta `2,7B` activos / `5B` totales)** demuestran que MoE exige presupuestos elevados tanto de **parámetros totales residentes** como de **tokens**. **Para Zenith LM en `125M–400M` totales sobre hardware de escritorio, MoE PERJUDICA por cuatro motivos verificados:**

1. **Cero ahorro de RAM/VRAM en local:** En una `RTX 4060 8 GB` o portátil con memoria unificada, todos los expertos deben residir en memoria para evitar latencias de disco de milisegundos por token. Un MoE de `125M` totales consume *más* memoria estática que un denso de `125M` (pesos de enrutadores + búferes de despacho).
2. **Inanición y colapso de expertos (`<500M` totales):** En un modelo de `125M` con `32K` vocabulario (`18,9M` en embeddings), los bloques FFN completos suman apenas `~80M` (`~2,6M` por capa en `30L`). Dividirlos en `8–16` expertos reduce cada FFN experto a micro-matrices de `0,16M–0,33M` parámetros, provocando enrutamiento inestable, subespecialización severa y peor perplejidad que un denso de `125M`.
3. **Degradación de velocidad en decodificación `B=1`:** En inferencia interactiva de usuario único en laptop (`B=1`), la decodificación está **limitada por ancho de banda de memoria, no por FLOPs** (`[F152]`). Si solo cambia el enrutado por token pero hay que saltar entre direcciones de memoria dispersas (`gather/scatter`) o recopilar grafos estáticos de NPU (`OpenVINO`/`NPU 4`), la localidad de caché L2/L3 empeora frente a GEMV densas contiguas.
4. **Exposición a patentes (FTO):** Existen carteras activas de patentes de terceros sobre MoE (`[F209]`), añadiendo riesgo legal sin beneficio técnico a `<500M`.

*(Conclusión: MoE queda descartado para `15M–400M` y solo tendría sentido si Zenith LM escalara en el futuro a $\ge 1\text{B}–3\text{B}$ totales en memoria compartida amplia.)*

---

### 2.8 Memoria neuronal y arquitecturas emergentes (2024–2026)

- **TTT (*Test-Time Training* `[F021]`):** El estado oculto es un modelo entrenable (`TTT-Linear` o `TTT-MLP` de 2 capas) actualizado por descenso de gradiente auto-supervisado en tiempo de inferencia. `[Demostrado SLM <500M]` Evaluado a **`125M` y `350M`** (The Pile y Books3 hasta `32K`): mientras Mamba se estancaba por encima de `16K`, TTT siguió reduciendo la perplejidad hasta `32K`. *Fallo:* `TTT-MLP` exige kernels de bucle interno específicos y el procesamiento en mini-lotes penaliza la latencia por token en tiempo real (`B=1`).
- **Titans (`[F031]`):** Combina SWA de corto plazo con una memoria neuronal profunda a largo plazo actualizada por sorpresa con momento y decaimiento de pesos (`MAC`, `MAG`, `MAL`). `[Demostrado SLM <500M]` Evaluada a **`170M`, `340M` y `400M`** (`15B` tokens FineWeb-Edu): a **`340M`**, WikiText PPL alcanzó **`24,69` (`MAL`), `25,07` (`MAG`) y `25,43` (`MAC`)**, superando a Transformer++, Mamba-2, RetNet, DeltaNet y Gated DeltaNet en su suite y escalando a `>2M` tokens en NIAH/BABILong. *Fallo:* alto coste computacional de actualización de memoria en prefill y decodificación sobre CPU/NPU sin kernels maduros.
- **MIRAS (`[F037]`) y ATLAS (`[F038]`):** `MIRAS` unifica teóricamente atención, RNNs lineales y Titans en cuatro ejes; `ATLAS` añade optimización multi-token (regla Omega) + *DeepTransformers*, validada desde **`400M`** (`[Demostrado SLM <500M]`) alcanzando `10M` en BABILong. *Fallo:* complejidad de runtime todavía mayor que Titans, inviable hoy para dispositivos locales con meta `p95 <= 100 ms`.
- **Memory Layers at Scale (`[F029]`):** Tablas entrenables de búsqueda clave-valor (hasta `128B` params de memoria sobre bases `1,3B–8B`). `[Demostrado >1B]` **Incompatible** con la restricción de RAM de portátil de `125M–400M`.
- **Differential Transformer (`[F023]`):** Resta dos mapas softmax ($\text{Attn}_1 - \lambda \text{Attn}_2$) para cancelar ruido atencional. `[Demostrado >1B]` Solo validado en `1B/3B` (`1T` tokens); duplica proyecciones QK y sin evidencia `<500M`.
- **Native Sparse Attention — `NSA` (`[F035]`):** Atención dispersa entrenable alineada a hardware (compresión gruesa + bloques finos + ventana). `[Demostrado >1B]` Evaluada a `27B` para contextos `>32K–64K` en H100; a `125M` y contextos `2K–8K` la sobrecarga de selección por bloques supera el ahorro.

---

### 2.9 Micro-arquitectura ortogonal (normalización, activaciones, residuales, recursión)

- **Normalización:** `RMSNorm` (`[F056]`) sigue siendo la base limpia; `Qwen3.5` (`[F177]`) usa `Zero-Centered RMSNorm` junto con `QK-Norm` (`[F149]`, `[F176]`, `[F179]`) para prevenir colapso de entropía de atención en entrenamiento largo. `Sandwich Norm` (`[F057]`, usada en `Gemma 2/3` `[F178]`–`[F180]`), `Peri-LN` (`[F058]`, hasta `3,2B`) y `HybridNorm` (`[F059]`, `1,4×` convergencia `[Hipótesis]` en `125M`) estabilizan varianza residual. Las alternativas sin normalización (`DyT` `[F060]` y especialmente **`Derf`** $\text{erf}(\alpha x + s)$ `[F061]`) eliminan reducciones estadísticas y merecen un piloto rápido en `30M` (`C6`).
- **Activaciones FFN (`SwiGLU` `[F062]` vs $\text{ReLU}^2$ `[F063]`, `[F064]` vs `xIELU` `[F065]`):** `Nemotron-H` (`[F192]`) adopta **$\text{ReLU}^2$** (`[F064]`), que elimina la tercera proyección `gate` de `SwiGLU` (reduciendo matrices de `3·d·ffn` a `2·d·ffn` o permitiendo mayor ancho FFN a igualdad de parámetros) e introduce alta dispersidad predictiva ideal para CPU/NPU en decode (`[Hipótesis]` a validar en `30M`/`C6`). `xIELU` (`[F065]`) superó a `SwiGLU` y $\text{ReLU}^2$ a `1,1B/3B`, pendiente en `<500M`.
- **Residuales y flujo entre capas:** `Hyper-Connections` (`[F075]`) es inestable sin proyección sobre el politopo de Birkhoff (**`mHC`** `[F076]`, `500M–27B`), que exige kernels propios. En cambio, **`ResFormer / SVFormer` (`[F077]`)** —conexión residual desde los valores de la primera capa $V_1$ para evitar concentración atencional— ahorra hasta `~50 %` de caché KV con mínimo cambio estructural (`[Hipótesis]` para `C6`). `DenseFormer` (`[F078]`) penaliza memoria de activaciones y `LAuReL` (`[F079]`) solo tiene datos a `1B/4B`.
- **Compartición de capas, asignación no uniforme y atado de embeddings:** `MobileLLM-LS` (`[F047]`) demuestra `[Demostrado SLM <500M]` que compartir pesos entre pares de bloques adyacentes sube la precisión sin aumentar RAM, mientras **`Relaxed Recursive Transformers` (`[F050]`)** mitiga la rigidez del atado añadiendo pequeños LoRA por iteración. `OpenELM` (`[F048]`, `270M/450M` `[Demostrado SLM <500M]`) asigna anchura creciente en capas profundas, aunque complica compilación estática en NPU frente a bloques homogéneos. Por su parte, los bucles recurrentes profundos en tiempo de prueba tipo `Huginn` (`[F051]`), `Saunshi et al.` (`[F052]`) o `Coconut` (`[F053]`) multiplican latencia y julios por respuesta (`[F169]`). Respecto a los embeddings, la factorización clásica `ALBERT` (`[F054]`) queda superada por el atado directo entrada/salida en `15M–125M` (`[F047]`), y **Lopardo et al. (ACL 2026 `[F055]`)** muestran mecanicistamente que el atado sesga los embeddings tempranos hacia el espacio de salida: obligatorio hasta `125M` por economía paramétrica, pero candidato a evaluar desatado a `400M` donde los embeddings pesan solo el `8,5 %` (`33,55M / 394,34M`). Finalmente, alternativas posicionales como `ALiBi` (`[F073]`) quedan superadas por `RoPE`/`RNoPE` (`[F070]`), mientras `FoPE` (`[F071]`), `CoPE` (`[F072]`) y `DroPE` (`[F074]`) requieren aún validación `<500M` en `ZenithBench`.

---

## 3. Límites fundamentales de copia exacta y recuperación asociativa

Cuatro trabajos clave de la literatura 2023–2026 cierran el debate sobre si Zenith LM puede basarse en un modelo puramente lineal o SSM:

1. **Zoology (`[F005]`, Arora et al., dic. 2023):** Demuestra en experimentos controlados que el **recuerdo asociativo explica el `82 %` de la brecha de perplejidad** en The Pile entre modelos eficientes (convolutivos/lineales) y atención. En la tarea MQAR (*Multi-Query Associative Recall*), un modelo de atención de apenas **`70M` parámetros superó a un modelo convolutivo de `1,4B`** (`20×` mayor).
2. **Repeat After Me (`[F008]`, Jelassi et al., feb. 2024):** Demuestra teóricamente que un Transformer de `2` capas puede copiar cadenas de longitud exponencial mediante recuperación por dirección de contenido, mientras que los **modelos de espacio de estados generalizados (GSSMs)** quedan estrangulados por la capacidad fija de su estado latente. Empíricamente a **`370M/410M` (`Mamba-370M` vs `Pythia-410M`)** hasta `2,8B`, los Transformers superan drásticamente a los SSM en copia literal y recuperación de prefijos (`[Demostrado SLM <500M]`).
3. **BASED (`[F010]`, Arora et al., feb. 2024):** A **`360M` (`[Demostrado SLM <500M]`) y `1,3B` (`50B` tokens)**, combinar atención lineal de Taylor de 2.º orden con una pequeña ventana deslizante local cerró gran parte de la brecha de recuerdo (`+6,22` puntos de exactitud sobre Mamba en tareas intensivas en recuperación).
4. **Physics of Language Models Part 4.2 (`[F045]`, Allen-Zhu, nov. 2026):** En `64` ejecuciones hasta **`8B` parámetros y `1–2T` tokens**, demostró que incluso con `Canon layers` y compuertas avanzadas (`GLA5+Canon`, `GDN2`), **todos los modelos puramente lineales siguen fallando en copia/recuperación exacta de hechos dentro de un contexto de `500` tokens**, pese a igualar al Transformer en MMLU y perplejidad media (`[Demostrado >1B]`, extrapolable como cota superior al régimen `<500M`).

### Implicación directa para BookOS
La perplejidad media en lenguaje natural oculta este fallo catastrófico. En **BookOS**, una orden real exige **recuperación exacta sin compresión con pérdida**:
- Rutas de archivos con secuencias Unicode descompuestas NFD/NFC en `buscar_archivo` ([`05-integracion.md`](../../05-integracion.md), [`07-zenithbench.md`](../../07-zenithbench.md)).
- Direcciones URL completas (`https://…`) en `abrir_url`.
- Cadenas literales de usuario en `recordatorio`, nombres exactos de aplicaciones y cumplimiento estricto de los valores permitidos (`enum`, enteros, booleanos exactos) en [`agente.py`](../../../../assistant/bookos_assistant/agente.py).
- Memoria de la llamada original frente a instrucciones inyectadas en el **segundo turno de `ZB-Safety`** ([`07-zenithbench.md`](../../07-zenithbench.md)).

**Regla de diseño para Zenith LM:** Los modelos lineales/SSM puros quedan **descartados**. Todo candidato no puramente atencional debe conservar al menos un **~`20 %–25 %` de capas de atención softmax global** (patrón `3:1` o `4:1`, o `5:1` si se acompaña de atención SWA frecuente), garantizando rutas directas de copia exacta entre tokens.

---

## 4. Presupuestos comparados de caché KV / estado y techos Roofline

Todos los valores siguientes son **`[Estimación analítica]`** calculados exactamente con [`ConfigZenith`](../../../zenith_lm/configuracion.py) (`dossier_verificado.md` §2.3 y §2.6). La memoria de pesos y KV asume FP16 (`2 B/elem`) y la de estado GDN/Mamba-2 asume FP32 (`4 B/elem`, con `conv1d k=4`), excluyendo espacio de trabajo temporal de kernels. Para `125m_actual (30L)` se muestra el reparto `23+7` (ratio `3,3:1` del dossier) y se anota entre paréntesis la referencia `22+8` de [`02-arquitecturas.md`](../../02-arquitecturas.md).

### 4.1 Memoria de caché KV y estado recurrente (`2K`, `8K`, `32K`)

| Modelo base (`V=32.768`) | Variante de secuencia | Estado fijo FP32 (MiB) | Total `2K` (MiB) | Total `8K` (MiB) | Total `32K` (MiB) | Observación técnica |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`125m_actual`**<br>`30L, d=576, 9Q/3KV`<br>(`125,08M` params) | `MHA` (control teórico) | `0,0` | `135,0` | `540,0` | `2.160,0` | Inviable a `32K` en portátiles restringidos. |
| | **`GQA-3` (`C0` actual)** | `0,0` | `45,0` | `180,0` | `720,0` | Línea base verificada; `GQA q8` baja a `23,9 / 95,6 / 382,5 MiB`. |
| | `MLA_all` (`d_c=288, d_r=32`) | `0,0` | `37,5` | `150,0` | `600,0` | Solo `-16,7 %` vs GQA-3 por coste de $d_r$. |
| | **`SWA 5:1`** (`25 SWA + 5 Glob`, `W=512`) | `0,0` | `16,9` | `39,4` | `129,4` | `-82,0 %` a `32K`; sin kernels recurrentes. |
| | `SWA 5:1 + MLA` (`d_c=288, d_r=32`) | `0,0` | `15,6` | `34,4` | `109,4` | Máxima reducción puramente atencional a `32K`. |
| | **`GDN 3:1`** (`23 GDN + 7 GQA`) | `3,49` | **`14,0`** | `45,5` | `171,5` | Con `22 GDN + 8 GQA` (`02-arq`): `st=3,34`, total `15,3 / 51,3 / 195,3 MiB`. |
| | **`Mamba-2 3:1`** (`23 M2 + 7 GQA`, $N=128$) | `6,77` | `17,3` | `48,8` | `174,8` | Estado estimado como $d\cdot N + 6d$ por capa M2 en FP32. |
| **`125m_balanced`**<br>`16L, d=768, 12Q/4KV`<br>(`125,86M` params) | **`GQA-4`** | `0,0` | `32,0` | `128,0` | `512,0` | `-28,9 %` KV respecto a `30L/576d` + mitad de latencia por capa. |
| | **`SWA 5:1`** (`14 SWA + 2 Glob`, `W=512`) | `0,0` | `11,0` | `23,0` | `71,0` | Si `13 SWA + 3 Glob`: `12,5 / 30,5 / 102,5 MiB`. |
| | `SWA + MLA` (`14+2`, `d_c=384, d_r=32`) | `0,0` | `10,2` | `20,0` | `59,0` | Caché ultra-ligera a `32K` (`<60 MiB`). |
| | **`GDN 3:1`** (`12 GDN + 4 GQA`) | `2,43` | **`10,4`** | `34,4` | `130,4` | Proporción `3:1` exacta en `16` capas. |
| **`400m_actual`**<br>`32L, d=1024, 16Q/4KV`<br>(`394,34M` params) | **`GQA-4`** | `0,0` | `64,0` | `256,0` | `1.024,0` | `GQA q8` = `34,0 / 136,0 / 544,0 MiB`. |
| | **`MLA_all`** (`d_c=512, d_r=32`) | `0,0` | **`68,0`** | **`272,0`** | **`1.088,0`** | **SUPERIOR A GQA-4** (`544 > 512` elementos/capa). |
| | **`SWA 5:1`** (`27 SWA + 5 Glob`, `W=512`) | `0,0` | `23,5` | `53,5` | `173,5` | Reduce `1 GiB` a `173,5 MiB` a `32K`. |
| | `SWA 5:1 + MLA` (`d_c=512, d_r=32`) | `0,0` | `24,1` | `56,0` | `183,5` | También empeora frente a SWA+GQA si $d_c=512$. |
| | **`GDN 3:1`** (`24 GDN + 8 GQA`) | `6,42` | **`22,4`** | `70,4` | `262,4` | Proporción `3:1` exacta (`8` capas globales). |
| | **`Mamba-2 3:1`** (`24 M2 + 8 GQA`, $N=128$) | `12,56` | `28,6` | `76,6` | `268,6` | Doble estado recurrente respecto a GDN. |

### 4.2 Techos teóricos Roofline en decodificación ($B=1$, contexto corto)

Con aprovechamiento efectivo del `65 %` del ancho de banda de memoria (`[Estimación analítica]`, **no medido en ejecución real**, asumiendo `125M`: `Q8_0 = 132,8 MB`, `Q4_K_M = 76,6 MB`; `400M`: `Q8_0 = 425,0 MB`, `Q4_K_M = 245,0 MB`):

| Plataforma (`[F140]`, `[F163]`, `[F164]`) | BW pico | Delta potencia activa | `125M Q4_K_M` techo (`tok/s` \| `J/tok`) | `125M Q8_0` techo (`tok/s` \| `J/tok`) | `400M Q4_K_M` techo (`tok/s` \| `J/tok`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 4060 8 GB** | `272,0 GB/s` | `104 W` (`115 - 11`) | `~2.309` \| `~0,045 J` | `~1.331` \| `~0,078 J` | `~722` \| `~0,144 J` |
| **Core Ultra 7 258V** | `136,5 GB/s` | `25 W` (`28 - 3`) | `~1.159` \| **`~0,022 J`** | `~668` \| `~0,037 J` | `~362` \| `~0,069 J` |
| **Ryzen 5 8500G** | `83,2 GB/s` | `53 W` (`65 - 12`) | `~706` \| `~0,075 J` | `~407` \| `~0,130 J` | `~221` \| `~0,240 J` |

Estas cifras muestran dos realidades determinantes para elegir arquitectura:
1. A contexto corto (`2K`), el cuello de botella son los **pesos y las barreras secuenciales por capa**, no el `45 MiB` vs `14 MiB` de caché KV: por eso `16L/768d` y operadores amigables con L2/NPU importan tanto como reducir KV.
2. En **Core Ultra 7 258V**, la iGPU `Arc 140V` (`136,5 GB/s` compartidos) iguala o mejora a la `NPU 4` en `J/token` durante decodificación gracias a terminar antes por mayor ancho de banda efectivo, mientras la `NPU 4` destaca en servicios siempre activos (`VAD`/embeddings/ASR). Además, cualquier medición futura en RTX 4060 debe evitar micro-pruebas cortas por el error `>70 %` de muestreo NVML (`[F165]`) y vigilar el bug reportado de suelo `~50–53 W` en reposo en RTX 4060 frente a `~10–12 W` reales en pared (`dossier_verificado.md`).

---

## 5. Candidatos arquitectónicos originales para el Ciclo 2 (`C0`–`C6`)

Siguiendo el protocolo de `dossier_verificado.md` §3, definimos el control `C0`, cinco candidatos combinados matemáticamente justificados (`C1`–`C5`) y un bloque exploratorio (`C6`) que se cribarán primero a `30M` (y los finalistas a `125M`, iso-parámetros ajustando `d_ff` e iso-datos/iso-FLOPs):

### `C0` — Control vigente: Transformer GQA denso (`deep-thin` vs `balanced`)
- **Diseño:** Pre-RMSNorm (`[F056]`), GQA (`[F002]`), QK-Norm (`[F149]`, `[F176]`), RoPE NeoX ($\theta=10^6$ `[F066]`), SwiGLU (`[F062]`), embeddings atados (`[F047]`). Se contrastará `30L/576d` (`9Q/3KV`) frente a `16L/768d` (`12Q/4KV`) para medir la compensación precisión vs `3,5×` latencia secuencial (`[F049]`).
- **Ventaja:** Cero riesgo de paridad, soporte nativo inmediato en `llama.cpp 39febd2ad` y cualquier NPU/iGPU; en entrenamiento solo requiere sustituir `repeat_interleave` por `enable_gqa=True` (`[F143]`) + `Liger-Kernel` (`[F144]`, `[F201]`).
- **Debilidad:** Caché KV crece linealmente hasta `720 MiB` (`30L`) o `512 MiB` (`16L`) a `32K` y mantiene complejidad cuadrática $\mathcal{O}(L^2)$ en prefill de contextos largos de escritorio.

### `C1` — Híbrido Atencional `SWA + Global RNoPE + Canon-ABCD` `[Hipótesis]`
- **Fundamento matemático:** Unifica tres hallazgos convergentes: (a) **`5:1` o `3:1` SWA:Global** validado a `100M` no-embedding en `Gemma 3 270M` (`[F180]`); (b) **`RNoPE-SWA`** (`[F070]`): SWA local con RoPE ($W=512$) + Global `NoPE` + `QK-Norm`, eliminando la dispersión rotatoria en largo alcance sin YaRN; y (c) **`Canon-ABCD`** (`[F043]`, `[F045]`): conv1d causal $k=4$ que **duplica profundidad de razonamiento, eleva `NoPE` a igualar `RoPE` y ahorra ~`30 %` de tokens**.
- **Geometría propuesta:** En `16L/768d` (`12Q/4KV`), **`13 SWA + 3 Global`** (o `14+2` con `W=512`), reduciendo caché KV a `32K` de `512 MiB` a **`71–102,5 MiB`** (`-80 %` a `-86 %`). En `30L/576d`, `25 SWA + 5 Global` (`129,4 MiB` a `32K`).
- **Ruta de entrenamiento e inferencia:** 100 % basada en atención softmax estándar (`SDPA` / `FlashAttention-2` + `conv1d`), cero dependencia de kernels recurrentes complejos; soportable en `llama.cpp` upstream (`[F162]`) y compiladores NPU (`OpenVINO`/`ONNX` `[F203]`).
- **Riesgo:** Prefill de las 2–5 capas globales sigue siendo $\mathcal{O}(L^2)$ si se escalase a `>32K`.

### `C2` — Híbrido `3:1` `Gated DeltaNet` (o `KDA`) + `GQA Global RNoPE` + `Canon` `[Hipótesis]`
- **Fundamento matemático:** Integra la eficiencia demostrada de **`Olmo Hybrid` (`[F044]`, `-49 %` tokens a `7B`)** y **`Qwen3.5` (`[F177]`, desde `0,8B`)** con la evidencia `<500M` de **`GDN` (`[F028]`, `400M`)** y **`Canon` (`[F043]`, `[F045]`)**. Las 3 capas GDN (con actualización WY y olvido selectivo + decaimiento por canal `KDA` como variante en `30M` `[F042]`) comprimen contexto ilimitado en estado fijo (`2,4–3,5 MiB`), mientras 1 de cada 4 capas es **GQA Global con `NoPE` y `QK-Norm`** para garantizar **copia exacta a 500+ tokens** (`[F045]`, `[F008]`) y esquemas JSON perfectos. Se extiende directamente sobre el núcleo ya prototipado en [`ablacion.py`](../../../zenith_lm/ablacion.py).
- **Geometría propuesta:** En `16L/768d`, `4` bloques de `[3×GDN + 1×GQA-Global]` (`12 GDN + 4 GQA`: `10,4 MiB` a `2K`, `130,4 MiB` a `32K`). En `400M (32L)`, `8` bloques (`24 GDN + 8 GQA`: `22,4 MiB` a `2K`, `262,4 MiB` a `32K`).
- **Ruta de entrenamiento e inferencia:** Entrenamiento en RTX 4060 mediante kernels Triton de `flash-linear-attention` (`MIT` `[F202]`) o bloque WY optimizado; inferencia en `llama.cpp` upstream (`[F162]`, grafo `Qwen3.5`) y/o kernel recurrente propio en `Zenith Inference` (el paso recurrente de decodificación $S_t$ es una simple actualización matriz-vector en C++/Vulkan/AVX2).
- **Riesgo:** Mayor complejidad de paridad numérica (`FP32` en estado y acumuladores tras puertas extremas, ya observado en Ciclo 1) y necesidad de medir latencia real de la matriz de estado $H \cdot d_h^2$ en caché L2 de CPU/iGPU/NPU.

### `C3` — Híbrido `Mamba-2 (SSD) + GQA` (`7:1` o `3:1`) `[Hipótesis]`
- **Fundamento matemático:** Adapta el precedente abierto `Apache-2.0` más sólido por debajo de `500M` —**`Granite-4.0-H-350M` (`[F182]`, `28 Mamba-2 + 4 GQA`, `12Q/4KV`, `muP`)**— al presupuesto `125M–400M` con vocabulario trilingüe compacto (`32K`). Para respetar la regla de copia exacta (`>=20–25 %` atención), se favorece `3:1` (`12 Mamba-2 + 4 GQA` en `16L`) frente a `7:1` (`14+2`), comparando ambos si el presupuesto equilibrado lo permite.
- **Ruta de entrenamiento e inferencia:** `mamba` (`Apache-2.0` con concesión expresa de patentes § 3 `[F202]`); inferencia soportada en `llama.cpp` upstream (`[F162]`) y exportable como variante `Granite Hybrid`.
- **Riesgo:** La transición escalar $a_t I$ de Mamba-2 carece de la sobrescritura dirigida de la regla delta de GDN (`[F028]`) y exige casi el doble de estado recurrente (`6,8–12,6 MiB` vs `3,5–6,4 MiB`), pero ofrece un estándar `Apache-2.0` de gran madurez en kernels CUDA.

### `C4` — Híbrido paralelo estilo `Hymba` (`GDN / Mamba-2` + `SWA / GQA` en la misma capa) `[Hipótesis]`
- **Fundamento matemático:** Validado directamente a **`125M`, `300M` y `350M`** en `Hymba` (`[F026]`), donde cabezas de atención y cabezas SSM operan en **paralelo dentro de cada capa** sobre el mismo tensor normalizado (combinándose con `meta-tokens` aprendibles y compartición cruzada de KV entre capas). Sustituir las cabezas Mamba por cabezas `GDN` o mantener `Mamba-2` junto a `SWA/GQA` ofrece simultáneamente alta resolución local y resumen global en cada bloque sin aumentar profundidad secuencial.
- **Riesgo:** Es el candidato con **mayor coste de ingeniería de inferencia** (bifurcación paralela por bloque, meta-tokens en prefijo y compartición KV fuera de los grafos estándar de `llama.cpp`), por lo que solo se promoverá en `Zenith Inference` si supera a `C1`/`C2` más allá del margen de dispersión entre semillas.

### `C5` — Híbrido `Short-Conv con compuertas + GQA + Canon` (estilo `LFM2` *clean-room*) `[Hipótesis]`
- **Fundamento matemático:** Inspirado exclusivamente en las ecuaciones públicas del paper de `Liquid LFM2` (`[F183]` — **sin usar pesos ni código sujeto a `LFM Open License v1.0` `[F199]`**). Reemplaza la mayoría de capas por bloques de **convolución corta con doble compuerta multiplicativa** (`10` conv + `6` GQA en `16L` = `37,5 %` GQA) reforzados con `Canon`. Carece de estado matricial recurrente pesado: su estado es una cola convolutiva minúscula, maximizando velocidad en CPU y `NPU 4`.
- **Riesgo:** Al no tener recurrencia de horizonte largo entre bloques convolutivos, toda la dependencia más allá de pocas decenas de tokens recae sobre las `6` capas GQA (`37,5 %` de caché KV frente a `C0`, es decir, `~12 MiB` a `2K` y `~192 MiB` a `32K` en `16L`). A `2K–8K` en portátil puede ofrecer el mejor compromiso `tok/s` y `J/token`, pero perder frente a `C2` a `32K`.

### `C6` — Bloque exploratorio de micro-eficiencia sobre el ganador del cribado `[Hipótesis]`
Una vez seleccionado el ganador entre `C0–C5` en `30M`/`125M`, `C6` aísla cuatro mejoras ortogonales de bajo coste paramétrico:
1. **`ReLU²` frente a `SwiGLU` (`[F064]`, `[F192]`):** menor tamaño/cómputo de FFN y alta dispersidad para decodificación CPU/NPU.
2. **`Derf` frente a `RMSNorm` (`[F061]`):** eliminación de reducciones estadísticas por token.
3. **`SVFormer` / `Value Residual` (`[F077]`):** conexión residual desde $V_1$ para mitigar sumideros atencionales y ahorrar caché KV adicional.
4. **`MLA+RoPE` en capas globales (`[F040]`)** (solo viable en híbridos `SWA+Global` de `125M` donde $d_c+d_r < 2 H_{kv} d_h$, descartada en `400M` con $d_c=512$) o compartición relajada **`-LS`** (`[F047]`, `[F050]`) si prima minimizar RAM de pesos.

### Resumen de candidatos descartados explícitamente para `125M–400M` desde cero
- **MoE (`<500M` totales):** descartado por ausencia de ahorro de RAM, inanición de expertos y penalización a $B=1$ (`[F009]`, `[F032]`).
- **Lineales / SSM / RNN puros (`Mamba`, `Mamba-2`, `GDN`, `GLA`, `RWKV-7` sin atención):** descartados por fallo demostrado en copia exacta (`[F005]`, `[F008]`, `[F045]`).
- **`MLA` sin `RoPE` y `MLA` estándar a `400M` con `d_c >= 512`:** descartados por caída `3–5 %` (`[F040]`) y mayor caché que `GQA-4` (`68` vs `64 MiB`).
- **Preentrenamiento ternario `1.58-bit` (`BitNet`) a `125M–400M`:** descartado frente a `BF16` + QAT `INT4` por brecha demostrada `<1B` en `Spectra` (`[F159]`, `[F158]`).

---

## 6. Idoneidad por arquitectura para las 10 capacidades específicas de BookOS

La evaluación siguiente cruza las características estructurales de cada familia con las **10 capacidades operativas reales de BookOS** definidas en [`agente.py`](../../../../assistant/bookos_assistant/agente.py), [`01-auditoria.md`](../../01-auditoria.md) y [`07-zenithbench.md`](../../07-zenithbench.md).

| Capacidad BookOS | `C0` GQA Denso | `C1` SWA+RNoPE+Canon | `C2` GDN 3:1+RNoPE+Canon | `C3` Mamba-2+GQA | `C4` Hymba Paralelo | `C5` Short-Conv+GQA | Lineal/SSM Puro | MoE `<500M` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Comprensión de instrucciones (`ES/CA/EN`)** | **Alta** (`[F047]`, `[F173]`) | **Muy alta** (`+Canon` profundidad `[F043]`) | **Muy alta** (`[F044]` + `[F043]`) | **Alta** (`[F182]` `IFEval`) | **Muy alta** (`[F026]` `125M–350M`) | **Alta** (`[F183]`) | Media | **Baja** (inanición) |
| **2. Llamadas estructuradas a herramientas (`JSON`/tipos)** | **Alta** (con `XGrammar` `[F088]` + `[F090]`) | **Muy alta** (global ancla esquema) | **Alta** (global `25 %` ancla esquema) | **Media-Alta** (baja en `7:1`, mejor en `3:1`) | **Alta** | **Alta** (`37,5 %` GQA) | **Baja** (corrupción de claves `[F008]`, `[F045]`) | **Baja** |
| **3. Selección de acciones del sistema (10 herramientas)** | **Alta** (`[F082]`–`[F085]`) | **Muy alta** | **Alta** | **Alta** (`[F182]`) | **Alta** | **Alta** (`[F183]`) | Media-Baja | **Baja** |
| **4. Contexto del escritorio (ventanas, rutas NFD/NFC)** | **Alta** hasta `2K`; lenta `>=8K` | **Muy alta** (`W=512` local + global exacto) | **Muy alta** (`14–22 MiB` a `2K` + copia exacta) | **Alta** en `3:1` | **Muy alta** | **Media-Alta** (satura si >GQA) | **Muy baja** (muta rutas `[F045]`) | **Baja** |
| **5. Multiturno (incl. turno 2 `ZB-Safety` e inyección)** | **Alta** (si se separa delimitador [`05-integracion.md`](../../05-integracion.md)) | **Alta** (RNoPE conserva origen) | **Alta** (GDN borra ruido viejo con $\alpha_t$ `[F028]`) | **Media** (olvido escalar) | **Alta** (meta-tokens) | **Media** (sin estado largo conv) | **Baja** (arrastra/pierde turno 1) | **Baja** |
| **6. Razonamiento básico (sin CoT largo por energía)** | **Media** (`[F047]` `30L` mejor que `16L`) | **Alta** (`Canon` duplica profundidad `[F043]`) | **Alta** (`Canon` + atención global `[F044]`) | **Media** | **Alta** (`[F026]`) | **Media** | Media-Baja | **Muy baja** |
| **7. Documentación técnica (lectura/resumen `DocAssist`)** | **Media** (KV alta a `8K–32K` `[F081]`) | **Muy alta** (`-80 %` KV a `32K` + `NoPE`) | **Muy alta** (mejor resumen+detalle a `8K–32K`) | **Alta** (`[F182]` `128K`) | **Muy alta** | **Media-Alta** | Media (pierde citas literales) | **Baja** |
| **8. Programación y administración Linux (`Bash` `[F091]`)** | **Alta** (con SFT/LoRA `[F091]`) | **Muy alta** (`Canon` local ayuda sintaxis flags) | **Muy alta** (`[F044]` código) | **Alta** (`[F182]` FIM) | **Alta** | **Media-Alta** | **Baja** (errores en flags/rutas exactas) | **Baja** |
| **9. Abstención ante peticiones desconocidas (`ZB-Safety`)** | **Media-Alta** (depende de SFT/RL `[F094]`, `[F095]`) | **Alta** (menor dispersión atencional) | **Alta** (requiere calibración conformal `[F096]`) | **Media-Alta** | **Alta** | **Media-Alta** | Baja (alucina por compresión) | **Baja** |
| **10. Reducción de alucinaciones (fidelidad extractiva)** | **Alta** (pero decae si hay relleno `[F086]`) | **Muy alta** (ventana local + ancla global exacta) | **Alta** (con $\ge 25\%$ GQA) | **Media** (`[F008]`) | **Alta** | **Media-Alta** | **Muy baja** (`[F005]`, `[F045]`) | **Baja** |

### Notas críticas de ingeniería sobre las capacidades 2, 8, 9 y 10

1. **Decodificación estructurada + brecha semántica (`[F087]`–`[F090]`):** Usar gramáticas o autómatas (`Outlines` `[F087]`, `XGrammar` `[F088]`) garantiza el `100 %` de validez sintáctica JSON sin sobrecarga de latencia, pero **Chavan (2026 `[F089]`)** demuestra en `0,6B–4B` que persiste una brecha semántica (*"sinsentido sintácticamente válido"*). Además, **CRANE (`[F090]`)** prueba que forzar la gramática desde el token 0 degrada la exactitud hasta un `-10 %` en razonamiento, recomendando permitir un micro-paso de planificación antes de restringir el JSON (equilibrado con `J/orden` `[F169]`).
2. **Comandos Linux / Bash (`[F091]`):** `NL2SH-ALFA` demuestra que en modelos `<7B` el fallo principal es de formato más que semántico y que el ajuste específico permite a un `0,5B` igualar la línea base `3B`. La mezcla de `Canon` ($k=4$, mezcla local ideal para prefijos de flags tipo `--no-preserve-root` o rutas `/etc/`) con atención global convierte a **`C1`** y **`C2`** en los candidatos óptimos para esta capacidad.
3. **Abstención calibrada (`[F086]`, `[F092]`–`[F096]`):** Ninguna arquitectura resuelve por sí sola la abstención: `ToolSandbox` (`[F086]`) prueba que los modelos tienden a inventar argumentos cuando falta un parámetro obligatorio; `AbstentionBench` (`[F092]`) muestra que entrenar CoT de razonamiento **reduce la abstención en un `24 %`** por incentivar adivinar; y Ling et al. (`[F093]`) detectan *Abstention Inflation* (rechazos falsos por artefactos del prompt en SLMs). La arquitectura debe aportar **fidelidad extractiva** (`C1`, `C2`, `C4`), combinada en post-entrenamiento con `Hammer` (`xlam-irrelevance-7.5k` `[F082]`), `R-Tuning`/`Abstain-R1` (`[F094]`, `[F095]`) y umbralización conformal local sobre logits (`[F096]`) antes de despachar en [`agente.py`](../../../../assistant/bookos_assistant/agente.py).

---

## 7. Veredicto y hoja de ruta recomendada

1. **Mantener `C0` (`GQA` denso) como control pareado obligatorio** corrigiendo en [`modelo.py`](../../../zenith_lm/modelo.py) `repeat_interleave` por `enable_gqa=True` (`[F143]`) y enfrentando `30L/576d` frente a `16L/768d` (`[F049]`).
2. **Promover `C1` (`SWA + Global RNoPE + Canon-ABCD`) como favorito de bajo riesgo a `125M`:** maximiza fiabilidad en copia exacta, herramientas y escritorio, reduce la caché KV a `32K` en `>80 %` (`71–129 MiB`), ahorra ~`30 %` de tokens (`[F045]`) y evita por completo inmadurez de kernels recurrentes en `Arc 140V` / `NPU 4` / `Radeon 740M`.
3. **Promover `C2` (`3:1 GDN/KDA + Global RNoPE + Canon`) como retador principal hacia contexto largo y `400M`:** aprovecha directamente la base matemática de [`ablacion.py`](../../../zenith_lm/ablacion.py) y la evidencia `3:1` de `[F028]`, `[F044]` y `[F177]`, justificando evolucionar `Zenith Inference` (o `llama.cpp` upstream) si gana la ablación pareada en `ZB-LM`, `ZB-Tool`, `ZB-Long` y `ZB-Energy`.
4. **Cribado rápido en `30M` de `C3` (`Mamba-2 + GQA`), `C4` (`Hymba`), `C5` (`Short-Conv + GQA`) y las micro-ablaciones `C6` (`ReLU²`, `Derf`, `SVFormer`):** descartando explícitamente `MoE <500M`, lineales/SSM puros, `MLA` estándar a `400M` y `BitNet` `<1B`.
