# Eficiencia de Entrenamiento en Hardware Restringido — Zenith LM (Ciclo 2)

> **Alcance y disciplina epistémica:** Este informe analiza la pila completa de optimización, precisión numérica, gestión de memoria, kernels, calendarios de aprendizaje, transferencia de hiperparámetros, mezcla de datos y crecimiento progresivo para entrenar **Zenith LM** (`15M` y `30M` pilotos, `125M` objetivo primario y `400M` escalado posible) en una **única GPU NVIDIA GeForce RTX 4060 8 GB (Ada Lovelace SM 8.9)**, con respaldo opcional en **Google Colab T4 (16 GB)** o **L4 (24 GB)**.
>
> Todas las afirmaciones llevan etiqueta explícita de origen:
> - **`[Publicado]`**: medida empírica o especificación oficial verificada en las fuentes primarias de [FUENTES.md](FUENTES.md) (`[F001]`–`[F210]`).
> - **`[Estimación analítica]`**: cálculo exacto de parámetros, bytes, FLOPs o horas derivado mediante [`ConfigZenith`](../../../zenith_lm/configuracion.py) y ecuaciones de techo hardware.
> - **`[Medido localmente / Pendiente en RTX 4060]`**: distingue entre mediciones reales ya registradas en CPU (`torch 2.15.0+cpu`, [ESTADO_ACTUAL.md](ESTADO_ACTUAL.md)) y métricas CUDA/SM 8.9 pendientes de calibración en la máquina objetivo.
> - Etiquetas de escala: `[Demostrado SLM <500M]`, `[Demostrado >1B]` e `[Hipótesis]`.

---

## 1. Línea base actual del código de entrenamiento en Zenith LM

La auditoría inicial de [ESTADO_ACTUAL.md](ESTADO_ACTUAL.md) verifica que el bucle de entrenamiento actual ([`entrenamiento.py`](../../../zenith_lm/entrenamiento.py), [`modelo.py`](../../../zenith_lm/modelo.py), [`configuracion.py`](../../../zenith_lm/configuracion.py), [`lotes.py`](../../../zenith_lm/lotes.py), [`punto_control.py`](../../../zenith_lm/punto_control.py)) garantiza reproducibilidad determinista y reanudación bit a bit en CPU, pero incorpora decisiones conservadoras del Ciclo 1 que desaprovechan capacidad de cómputo y VRAM en Ada SM 8.9:

| Componente | Estado actual verificado en `zenith-lm` | Limitación en RTX 4060 8 GB (`SM 8.9`) | Evidencia local |
| --- | --- | --- | --- |
| **Atención GQA** | `ZenithModelo._bloque` expande K y V con `k.repeat_interleave(grupos, dim=1)` antes de `F.scaled_dot_product_attention(..., is_causal=True)`. | Materializa copias explícitas `K/V` (`3·q` elementos por token y capa en [`_activaciones_por_token_y_capa`](../../../zenith_lm/configuracion.py#L73-L78)) en lugar de usar `enable_gqa=True` nativo. | [`modelo.py`](../../../zenith_lm/modelo.py#L121-L125) |
| **Compilación y kernels** | Sin `torch.compile`, sin `Liger-Kernel`, sin `fla` (`flash-linear-attention`). | Las capas `rms`, `rotar`, `F.silu(...) * F.linear(...)` y la pérdida lanzan múltiples kernels aislados, estrangulados por los `272 GB/s` de la RTX 4060. | [`modelo.py`](../../../zenith_lm/modelo.py#L30-L55) |
| **Pérdida y logits** | `suma_perdida` trocea en bloques (`trozo=1024`) con `torch.utils.checkpoint` recalculando `_suma_ce` en FP32 (`256 MiB` en `V=32.768`). | Evita el OOM de materializar `[B·T, V]` completo (`512 MiB` en `1×2048`), pero aún materializa un bloque FP32 de logits y su gradiente en VRAM (`~0,25 GiB`) en vez de fusionar en SRAM. | [`modelo.py`](../../../zenith_lm/modelo.py#L148-L168) |
| **Recomputación** | Recomputación binaria por bloque (`recomputar: true/false` usando `checkpoint(..., use_reentrant=False)`). | Carece de recomputación selectiva por operación (SAC); a `125M` el sobrecoste completo ronda `~33%` de tiempo extra aunque sobre VRAM en `bf16`. | [`modelo.py`](../../../zenith_lm/modelo.py#L138-L142) |
| **Optimizador** | `torch.optim.AdamW` (`fused=True` en CUDA) con `weight_decay` desacoplado sobre pesos 2D (salvo `token_embd.weight`) y estados FP32 (`16 B/param` totales). | A `400M` (`394,34M` params) consume **`5,88 GiB`** solo en pesos BF16 + gradientes BF16 + maestro FP32 + momentos FP32 (`16·P`), dejando margen mínimo en `8 GiB`. | [`entrenamiento.py`](../../../zenith_lm/entrenamiento.py#L175-L182) |
| **Calendario y escalado** | Calentamiento lineal + decaimiento coseno ligado al horizonte total `pasos`; inicialización GPT estándar (`std=0.02`, `1/sqrt(2·capas)`). | El coseno impide reutilizar puntos de control intermedios sin saltar la curva (`--nuevo-horizonte`); la inicialización estándar no transfiere hiperparámetros en anchura y profundidad simultáneamente (`15M/30M -> 125M/400M`). | [`entrenamiento.py`](../../../zenith_lm/entrenamiento.py#L188-L196) |
| **Estado CUDA real** | Preparados [`cuda-4060-125m.json`](../../../configs/cuda-4060-125m.json) (`bf16`), [`colab-t4-125m.json`](../../../configs/colab-t4-125m.json) (`fp16`), [`requisitos/cuda.txt`](../../../requisitos/cuda.txt) (`torch==2.15.0` `cu132`) y [`zenith_colab.ipynb`](../../../colab/zenith_colab.ipynb). | **`[Medido localmente / Pendiente en RTX 4060]`**: todas las ejecuciones reales hasta hoy ocurrieron en CPU (`4.156 MiB` RSS sin recomputar vs `2.622 MiB` recomputando a `125M` ctx `1024`; `test_humo_cuda` omitida). | [`memoria-cpu.json`](../../mediciones/ciclo-1/memoria-cpu.json), [`ciclo-1/ESTADO.md`](../../mediciones/ciclo-1/ESTADO.md) |

---

## 2. Optimizadores: AdamW frente a Muon y alternativas eficientes en VRAM

### 2.1 AdamW base frente a la familia Muon (`Muon`, `Moonlight`, `Essential AI`, `Scion`, `Dion`)

- **Línea base `AdamW` en precisión mixta** (`[Estimación analítica]`): mantiene pesos en BF16 (`2 B`), gradientes en BF16 (`2 B`), copia maestra FP32 (`4 B`) y dos momentos FP32 $m, v$ (`8 B`) = **`16 bytes/parámetro`** totales (`8 B/param` estrictamente en estados del optimizador; o `12 B/param` en estados + maestro si los gradientes se liberan por capa).
- **`Muon` (*MomentUm Orthogonalized by Newton–Schulz*) (`[F132]`)** (`[Publicado]`, `[Demostrado SLM <500M]`):
  - **Partición por geometría tensorial**: aplica momento de Nesterov seguido de `5` pasos de iteración quíntica Newton–Schulz (`newtonschulz5`) en `bfloat16` exclusivamente sobre las **matrices lineales ocultas 2D** (proyecciones Q/K/V/O y FFN). Los embeddings, la cabeza LM (si está desatada), las ganancias de RMSNorm y los parámetros 1D permanecen en `AdamW`.
  - **Reducción de VRAM**: al eliminar el segundo momento $v$ en matrices 2D, almacena **un único búfer de momento $B$** (`4 B/param` en FP32, o `2 B` en BF16), recortando a la **mitad (50 %)** la memoria de estado de optimizador en todas las matrices 2D (`[Publicado]` `[F133]`). En `125M` (`84,9 %` de parámetros 2D ocultos con `V=32K`) baja pesos+maestro+grads+estados de `1,86 GiB` (`AdamW`) a **`1,47 GiB`**; en `400M` (`91,5 %` 2D) baja de **`5,88 GiB` a `4,53 GiB`** (`[Estimación analítica]`).
  - **Sobrecoste de Newton–Schulz (`[Publicado]` / `[Estimación analítica]`)**: para una matriz $n \times m$ ($m \le n$) con $T=5$ iteraciones y tamaño de lote de tokens $B$, el coste analítico relativo frente al paso denso es $\approx \frac{T \cdot m}{B}$ (`[F132]`). A `124M` ($m=768$, $B=524.288$ tokens) representa apenas **`~0,7 %`** de FLOPs y se mantiene `<1–2 %` hasta `1.5B` compilado con `torch.compile`. **Advertencia crítica para RTX 4060 8 GB (`[Pendiente en RTX 4060]`):** como Newton–Schulz solo se ejecuta **una vez por paso global del optimizador** (después de acumular los `K` microlotes), usar lotes globales grandes (p. ej. `65K–524K` tokens) amortiza el coste por completo; en cambio, actualizar cada pocos miles de tokens o sin `torch.compile` penalizaría a los `24 SMs` de AD107.
  - **Ganancias empíricas**: en `modded-nanogpt` (`124M`, `[F132]`) redujo junto a ajustes arquitectónicos el consumo de ~10B a `<330M` tokens hasta pérdida `3.28`.
- **Correcciones de escalado `Moonlight` (`[F133]`)** (`[Publicado]`, `[Demostrado >1B]`): el `Muon` original sufría deriva de norma RMS de pesos y activaciones al escalar. Añadir **(a) `weight decay` desacoplado** y **(b) escalado RMS por matriz $\text{scale} = 0,2 \cdot \sqrt{\max(m, n)}$** iguala el RMS de actualización de Muon al de AdamW (~`0,2`), permitiendo reutilizar directamente `lr` y `weight_decay` de AdamW sin reajustes exhaustivos. Logra **`~2×` eficiencia computacional** ($\approx 0,519\times$ FLOPs de AdamW) en leyes de escalado densas y en Moonlight `3B/16B` MoE (`5.7T` tokens).
- **Validación práctica de `Essential AI` (`[F134]`)** (`[Publicado]`, `[Demostrado SLM <500M]` desde `100M` hasta `4B`): valida Muon desde `100M` y `500M` (`25B` tokens) hasta `4B` (`50B` tokens), demostrando que **amplía sustancialmente el tamaño de lote crítico** respecto a AdamW (retiene eficiencia con lotes de hasta `16M` tokens ahorrando **`~10–15 %` de tokens**) e introduce una corrección telescópica $\mu\text{P}$ para conservar transferencia exacta al crecer en escala.
- **`Scion` y `Dion` (`[F135]`)** (`[Publicado]`):
  - **`Scion`** (Pethick et al.): optimizador LMO (*Linear Minimization Oracle* / Frank–Wolfe) con restricción de norma que solo guarda **1 copia de pesos y 1 de gradientes** (sin estados Adam adicionales) y ofrece transferencia *zero-shot* de hiperparámetros en anchura. Aún menos validado que `Muon+Moonlight` en arquitecturas híbridas recurrentes (`GDN`/`Mamba-2`), por lo que queda como candidato secundario de ahorro extremo.
  - **`Dion`** (Ahn et al., `160M–3B`): sustituye Newton–Schulz por iteración de potencia amortizada con realimentación de error de bajo rango para eliminar comunicaciones *all-gather* bajo FSDP distribuido. En **una sola GPU RTX 4060** (o una sola L4 en Colab) no hay fragmentación FSDP que amortizar, de modo que **`Muon` compilado de rango completo es más simple, exacto y maduro**.

### 2.2 Comparativa de optimizadores alternativos y de baja memoria para 8 GB de VRAM

| Optimizador | Fuente | Estado extra (`B/param`) | Evidencia empírica publicada | Escala demostrada | Viabilidad en RTX 4060 8 GB (`15M–400M`) |
| --- | --- | --- | --- | --- | --- |
| **AdamW (FP32 estados)** | Línea base | `8 B` ($m,v$) + `4 B` maestro | Referencia estándar de estabilidad en Zenith LM. | Todas | **Viable `15M–125M`**; muy justo en **`400M`** (`5,88 GiB` estáticos). |
| **Muon + AdamW (Moonlight)** | `[F132]`, `[F133]`, `[F134]` | `4 B` (2D, o `2 B` BF16) / `8 B` (1D/emb) | `~2×` eficiencia FLOP (`~0,519×` FLOPs); ampliación del lote crítico (`10–15 %` menos tokens). | `[Demostrado SLM <500M]` (`100M–124M`) y `[>1B]` | **Candidato principal `15M–400M`** (`[Pendiente en RTX 4060]` medir latencia NS en AD107). |
| **C-AdamW (*Cautious*)** | `[F136]` | `8 B` (`0 B` extra vs AdamW) | Máscara en 1 línea si $\text{signo}(g) \neq \text{signo}(m)$; hasta **`1.47×` aceleración** en LLaMA; preserva función hamiltoniana. | `[Demostrado SLM <500M]` (`60M`, `130M`, `350M`, `1B`) | **Reemplazo inmediato sin coste VRAM** sobre el `AdamW` actual en `15M–125M` (o combinado con 8-bit a `400M`). |
| **8-bit AdamW** (`torchao` / `bnb`) | `[F139]`, `[F204]` | **`2 B`** (-75 % estados vs FP32) | Cuantización por bloques sin pérdida de convergencia; `torchao` compila con `torch.compile` mejor que `bitsandbytes`. | `[Demostrado SLM <500M]` y `[>1B]` | **Salvavidas obligatorio a `400M`** si se mantiene AdamW (`3,67 GiB` vs `5,88 GiB`). |
| **APOLLO / APOLLO-Mini** | `[F139]` | **`~0,5–1 B`** (rango-1 / canal) | Proyección aleatoria pura **sin SVD**; supera a `GaLore` hasta `3×` throughput (lotes `4×` mayores); `7B` en `<12 GB`. | `[Demostrado SLM <500M]` (`60M–13B`) | **Mejor opción de VRAM extrema** para **`400M`** con contexto largo `8K–32K` (`3,31 GiB`). |
| **GaLore** | `[F139]` | `~2,76 B` (SVD bajo rango) | Recorta hasta `-65,5 %` memoria de optimizador (`-82,5 %` en 8-bit), probado en `130M–7B`. | `[Demostrado SLM <500M]` (`130M`, `350M`) | **Superado por APOLLO**, que elimina la SVD periódica costosa en CPU/GPU. |
| **AdEMAMix** | `[F137]` | **`12 B`** (+50 % estados: 2 EMAs + $v$) | `110M` iguala `500k` pasos AdamW en `256k`; `1.3B` en `101B` tokens iguala `AdamW` en `197B` (`~49 %` menos tokens). | `[Demostrado SLM <500M]` (`110M`) y `[>1B]` | Útil en **`15M–125M`** si domina la escasez de tokens; penaliza **`400M`** en 8 GB (`+1,5 GiB`). |
| **SOAP** | `[F137]` | `>8 B` + $O(m^2+n^2)$ bases | Adam en eigenbase Shampoo: **`>40 %` menos pasos** y **`>35 %` menos tiempo** en `360M` y `660M`. | `[Demostrado SLM <500M]` (`360M`) | **Descartado en 8 GB para `400M`** por sobrecoste de memoria de precondicionadores y autodescomposición; poco práctico en AD107. |
| **Lion** | `[F138]` | `4 B` (-50 % estados) | Actualización por signo; exige `lr` `3–10×` menor y `wd` `3–10×` mayor; mayor sensibilidad en LM frente a visión. | `[Demostrado >1B]` / mixto SLM | **Superado por Muon** a igual presupuesto de 1 solo estado de momento. |
| **Schedule-Free AdamW** | `[F138]` | `8 B` | Promediado de iterados sin horizonte fijo; iguala o supera coseno en GPT-2 `124M`. | `[Demostrado SLM <500M]` (`124M`) | Viable si no se fija horizonte, pero **`WSD`** ofrece mejor control para fases de *annealing* y extensión de contexto. |
| **Adafactor** | `[F137]` (ref.), `[F139]` | $O(n+m)$ sublineal | Factoriza $v$ por filas/columnas y suele prescindir del primer momento; riesgo de inestabilidad sin recorte de actualización. | Clásico (`T5`) | **Obsoleto** frente a `8-bit AdamW`, `Muon` y `APOLLO` en PyTorch 2.x. |

---

## 3. Precisión mixta, hardware objetivo y por qué FP8 suele empeorar `15M–125M`

### 3.1 Perfil hardware comparado: RTX 4060 8 GB frente a Colab T4 y L4 (`[Publicado]`, `[F140]`)

| Parámetro hardware | **NVIDIA RTX 4060 (AD107)** | **Colab L4 (AD104)** | **Colab T4 (TU104)** |
| --- | --- | --- | --- |
| **Arquitectura / CC** | Ada Lovelace (`SM 8.9`), TSMC 4N | Ada Lovelace (`SM 8.9`) | Turing (`SM 7.5`) |
| **SMs / Tensor Cores** | `24 SMs` / `96` (4.ª gen) | `58 SMs` / `240` (4.ª gen) | `40 SMs` / `320` (2.ª gen) |
| **VRAM / Bus / Ancho de banda** | **`8 GB` GDDR6**, 128-bit, **`272 GB/s`**, **`24 MB` L2** | **`24 GB` GDDR6**, **`~300 GB/s`** | **`16 GB` GDDR6**, **`~320 GB/s`** |
| **TGP / TDP** | **`115 W`** (`~110 W` carga sostenida) | `72 W` | `70 W` |
| **FP32 CUDA pico** | `15,11 TFLOPS` (`2,46 GHz` boost) | `30,3 TFLOPS` | `8,1 TFLOPS` |
| **BF16 Tensor (acum. FP32)** | **`30,22 TFLOPS`** *(tope GeForce 50 %)* | **`121 TFLOPS`** denso (`242` disperso) | **No soportado nativamente** |
| **FP16 Tensor (acum. FP32)** | **`30,22 TFLOPS`** *(tope GeForce 50 %)* | **`121 TFLOPS`** denso | `65 TFLOPS` (mixto/disperso) |
| **FP16 Tensor (acum. FP16)** | **`60,45 TFLOPS`** denso | `121 TFLOPS` denso | — |
| **FP8 Tensor (`E4M3`/`E5M2`)** | `60,45 TFLOPS` denso / `121 TFLOPS` disperso 2:4 | `242 TFLOPS` denso / `485` disperso | **No soportado** |

1. **Tope GeForce del 50 % en acumulación FP32 (`[Publicado]` `[F140]`)**: en las tarjetas GeForce Ada (AD107 incluido), NVIDIA recorta a la mitad la tasa de Tensor Cores cuando se acumula en FP32 (`30,22 TFLOPS`) frente a la acumulación en FP16 (`60,45 TFLOPS`) o el silicio profesional L4 (`121 TFLOPS`, `~4×` más rápido que la RTX 4060 en cómputo denso BF16). Para preentrenamiento estable desde cero, **debe mantenerse acumulación FP32** (y normas/residual en FP32 como ya hace [`modelo.py`](../../../zenith_lm/modelo.py#L26-L33)); la acumulación FP16 queda descartada por riesgo de cancelación/desbordamiento en pasos tempranos.
2. **Incompatibilidad `BF16`/`FP16` entre RTX 4060 y Colab T4 (`[Publicado]`)**: la Colab T4 (`SM 7.5`) carece de Tensor Cores BF16 y FP8 nativos; ejecutar `bf16` en T4 cae a emulación o FP32 lento. Por eso [`configs/cuda-4060-125m.json`](../../../configs/cuda-4060-125m.json) fija acertadamente `"precision": "bf16"` (sin `GradScaler`), mientras [`configs/colab-t4-125m.json`](../../../configs/colab-t4-125m.json) fija `"precision": "fp16"` (con `GradScaler`), y [`zenith_colab.ipynb`](../../../colab/zenith_colab.ipynb#L96-L97) verifica `bf16` antes de lanzar. Si Colab asigna una **L4**, debe conmutarse a `bf16`.
3. **Cuello de banda de memoria (`272 GB/s`)**: con un punto de cresta aritmético de $30{,}22\text{ TFLOPS} / 272\text{ GB/s} \approx \mathbf{111\text{ FLOP/byte}}$, cualquier operación no fusionada (RMSNorm, RoPE, SwiGLU, `repeat_interleave`, softmax o entropía cruzada) queda estrangulada por memoria GDDR6.

### 3.2 Por qué `FP8` suele empeorar `15M–125M` y solo merece prueba local a `400M`

- **`[Publicado]` (`[F141]`)**: el flujo nativo de `torchao.float8` + `torch.compile` logra hasta `+50 %` de rendimiento en `Llama 3 70B` y paridad numérica a `8B` (`100B` tokens), pero la propia documentación oficial advierte sobrecarga de cálculo dinámico de escalas (`amax`), *casting* y transposiciones alrededor de cada capa lineal cuando las matrices son pequeñas.
- **Análisis en las escalas de Zenith LM (`[Estimación analítica]` + `[Pendiente en RTX 4060]`)**:
  - En **`15M` ($d=256$)**, **`30M` ($d=384$)** y **`125M` ($d=576$ o $d=768$)**, las multiplicaciones matriciales duran pocos microsegundos incluso en 24 SMs. Añadir reducciones `amax` globales por tensor, escalado y recuantización `BF16 <-> E4M3/E5M2` en `Q/K/V/O` y `gate/up/down` introduce lecturas/escrituras adicionales en los `272 GB/s` que **no se amortizan**, produciendo a menudo una **ralentización neta** y mayor ruido de cuantización en matrices estrechas (`[F141]`, `[F192]`).
  - Solo en **`400M` ($d=1024, d_{ff}=2816$)** las GEMMs empiezan a superar el umbral donde el doblado teórico a `60,45 TFLOPS` (`FP8`) podría compensar el *casting* con `torchao.float8` + `torch.compile`. Incluso allí, **no debe adoptarse sin prueba local A/B de throughput y BPB frente a `BF16`** en RTX 4060.

---

## 4. Pila de kernels y reducción de memoria para SM 8.9 (PyTorch 2.x)

1. **Recomputación completa frente a recomputación selectiva por operación (`SAC`) (`[F142]`, `[Publicado]`)**:
   - La recomputación completa de bloques (implementada hoy en `ZenithModelo.ocultos` vía `checkpoint(self._bloque, ...)`) minimiza las activaciones guardadas a costa de **~33 % de sobrecoste de tiempo** (`8·N·D` en lugar de `6·N·D` para las proyecciones densas, más atención).
   - **TorchTitan (`[F142]`)** demuestra que **SAC (*Selective Activation Checkpointing*)** —guardar las salidas de la multiplicación matricial de atención o las operaciones costosas y recomputar únicamente las activaciones elementales/MLP baratas o activar checkpointing cada `k` bloques— recupera **`10–20 %` de velocidad** respecto a la recomputación completa.
   - **Regla operativa por escala (`[Estimación analítica]`)**: en **`15M` y `30M`** **desactivar** recomputación (`recomputar: false`) porque sobra >6,5 GiB de VRAM; en **`125M`** medir con `medir_memoria.py --cuda` si entra sin recomputar (o con SAC ligero a `ctx=2048, micro_lote=2..4`); en **`400M`** usar **SAC por operación o recomputación cada 2 bloques**.

2. **Acumulación exacta por suma de objetivos válidos (`[Publicado]` + verificado localmente)**:
   - Cuando la VRAM de 8 GB obliga a microlotes pequeños (`micro_lote = 1..4`) con máscaras de asistente (`IGNORAR = -100`) o longitudes variables, promediar pérdidas por microlote introduce el sesgo de "media de medias".
   - [`ZenithModelo.suma_perdida`](../../../zenith_lm/modelo.py#L148-L168) y [`Entrenador.paso`](../../../zenith_lm/entrenamiento.py#L230-L238) ya implementan la solución matemáticamente exacta: acumulan la suma sobre los objetivos válidos y dividen cada contribución por el total global $N_{\text{válidos}} = \sum_{m=1}^K |M_m|$. Esta invariante debe conservarse intacta al sustituir la pérdida por `FusedLinearCrossEntropy`.

3. **SDPA con `enable_gqa=True` y FlashAttention-2 (`[F143]`, `[Publicado]`)**:
   - Reemplazar `k, v = k.repeat_interleave(grupos, dim=1)` en [`modelo.py`](../../../zenith_lm/modelo.py#L124-L125) por `F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)` (disponible desde PyTorch 2.5; el entorno fija `torch==2.15.0` en [`cuda.txt`](../../../requisitos/cuda.txt)) elimina tanto los kernels de copia como el almacenamiento de `K/V` repetidos en las activaciones guardadas.
   - En Ada `SM 8.9`, el backend de trabajo es **FlashAttention-2 (`[F143]`)** (el backend `cuDNN SDPA` de PyTorch prioriza Hopper/Blackwell). Debe verificarse localmente mediante `torch.nn.attention.sdpa_kernel` que `enable_gqa=True` selecciona `FlashAttention` y no cae silenciosamente al backend `Math` (que materializaría la matriz `T×T` en `O(T²)` VRAM).

4. **`torch.compile` en modelos pequeños (`[Publicado]` + `[Pendiente en RTX 4060]`)**:
   - En `nanoGPT` (`124M`) `torch.compile` reduce el tiempo por iteración ~`1,5–2×` tras la compilación inicial (`~143 ms -> ~87 ms`), fusionando `rms`, `rotar`, proyecciones residuales y activaciones (`[Publicado]`).
   - En **`15M–30M`** con microlotes pequeños, la latencia de lanzamiento del controlador CPU/CUDA puede eclipsar el cómputo de los kernels salvo que se fijen formas estáticas de lote/contexto y se use `mode="reduce-overhead"` (CUDA Graphs) verificando ausencia de *graph breaks* (`fullgraph=True`) junto con `checkpoint(..., use_reentrant=False)`.

5. **`Liger-Kernel` (`BSD-2-Clause`, `[F144]`, `[F201]`)**:
   - Conjunto de kernels Triton de LinkedIn para **RMSNorm, RoPE, SwiGLU, CrossEntropy y `FusedLinearCrossEntropy`**, con equivalencia matemática exacta en *forward* y *backward*.
   - **`[Publicado]`**: aporta de media **`+20 %` de rendimiento (`tok/s`)** y **`-60 %` de VRAM** frente a PyTorch/HuggingFace sin fusionar. En AD107 (`272 GB/s`) elimina múltiples viajes de lectura/escritura en GDDR6 y es plenamente compatible con distribución propietaria (`BSD-2`, `[F201]`).

6. **Formulación matemática de `Cut Cross-Entropy` (CCE, `[F145]`) e implementación limpia (`[F200]`, `[F201]`)**:
   - **Problema**: la capa final $\mathcal{L}_{\text{CE}}(H, W_V, y)$ sobre estados ocultos $H \in \mathbb{R}^{N \times d}$ ($N = B \cdot T$) y matriz de embeddings/salida $W_V \in \mathbb{R}^{V \times d}$ genera un tensor intermedio de logits $Z = H W_V^\top \in \mathbb{R}^{N \times V}$ cuya memoria en FP32 (valores + gradientes) asciende a $8 N V$ bytes. A `1×2048` con `V=32.768`, son **`0,50 GiB`** (o `0,25 GiB` por trozo de `1024` tokens hoy en `ZenithModelo`); si se amplía a `4×2048` con `V=49.152`, exigiría **`3,00 GiB`**, provocando OOM inmediato en 8 GB (`[Estimación analítica]`).
   - **Formulación matemática (`[F145]`, `[Publicado]`)**: en lugar de materializar $Z$ en HBM/GDDR6, CCE particiona el vocabulario en bloques $V_b$ y los tokens en bloques $N_t$, calculando en SRAM de bloque:
     1. El logit exacto del token objetivo $z_{i, y_i} = \langle h_i, w_{y_i} \rangle$ en una sola pasada indexada.
     2. El término log-sum-exp en línea (*online* $\text{LSE}$) acumulando $(m_i, \ell_i)$ sobre los bloques $V_b$ en registros/SRAM sin escribir $Z$ a memoria global:
        $$\text{LSE}_i = \log \sum_{b} \exp(\text{LSE}_{i,b}), \qquad \mathcal{L}_i = \text{LSE}_i - z_{i, y_i}$$
     3. En el *backward*, se recalculan por bloques los valores de softmax $p_{i,j} = \exp(\langle h_i, w_j \rangle - \text{LSE}_i)$ en SRAM para acumular $\nabla_{h_i} \mathcal{L} = \sum_j (p_{i,j} - \mathbb{1}[j=y_i]) w_j$ y $\nabla_{w_j} \mathcal{L} = \sum_i (p_{i,j} - \mathbb{1}[j=y_i]) h_i$ (con ordenamiento por índice de token y salto de bloques con gradiente despreciable bajo umbral numérico).
   - **Resultado publicado (`[F145]`)**: en Gemma 2 `2B` ($V=256\text{K}$) reduce la memoria de pérdida de `~24 GB` a `1 MB` (y de toda la cabeza clasificadora de `~28 GB` a `~1 GB`). En Zenith (`15M–400M`), baja la memoria de logits a **`~0,01 GiB`**.
   - **Restricción legal obligatoria (`[F200]`)**: **queda prohibido empaquetar o incluir el repositorio `apple/ml-cross-entropy` en BookOS / Zenith LM**, ya que su licencia no-OSI (*"personal, non-exclusive license"*) **excluye expresamente toda concesión de derechos de patente**. Debe utilizarse la formulación matemática pública (`[F145]`) implementada mediante **`Liger-Kernel` (`FusedLinearCrossEntropy`, `BSD-2-Clause`, `[F201]`)** o un kernel **Triton propio *clean-room*** (ver [LICENCIAS_Y_RIESGOS.md](LICENCIAS_Y_RIESGOS.md)).

7. **`flash-linear-attention` (`fla`, `[F006]`, `[F028]`, `[F202]`)**:
   - Provee kernels Triton por bloques (`chunk_gla`, `chunk_gdn`, `chunk_mamba2`, licencia `MIT`) con escalado de memoria $O(T)$ en lugar de $O(T^2)$ y compilación directa a `SM 8.9`.
   - **Aviso crítico de *autotuning* en RTX 4060 AD107 (`[Pendiente en RTX 4060]`)**: las reglas con estado matricial (`GLA`, `GDN`) presentan **mayor presión de registros y memoria compartida (SRAM) por SM** que los SSM escalares; como la AD107 solo cuenta con **`24 SMs`** (frente a 128 SMs de RTX 4090 o 132 de H100), los tamaños de bloque por defecto (`BT=64`) y `num_warps` de `fla` pueden provocar *register spilling* o baja ocupación si no se ejecuta un barrido de *autotuning* específico sobre RTX 4060 y se valida la paridad numérica frente a las referencias CPU [`gdn_recurrente` y `gdn_wy`](../../../zenith_lm/ablacion.py#L7-L46) en BF16/FP32.

---

## 5. Calendarios, transferencia de hiperparámetros, estabilización, mezcla y crecimiento

### 5.1 Calendarios de tasa de aprendizaje (`Cosine` frente a `WSD`, `1-sqrt` y `Multi-Step`)

- **Limitación del coseno actual ([`entrenamiento.py`](../../../zenith_lm/entrenamiento.py#L188-L196))**: el calendario coseno exige fijar el horizonte $T$ desde el paso 0; detener antes deja el modelo sub-enfriado y alargar el entrenamiento obliga a saltar o recalentar la tasa (`--nuevo-horizonte`).
- **`WSD` (*Warmup–Stable–Decay*, `MiniCPM` `[F146]`, `[Publicado]`)**: divide el entrenamiento en **(1) calentamiento**, **(2) meseta estable a LR alta constante** y **(3) fase corta de enfriamiento (`~10 %` de los tokens)**. Su ventaja decisiva en una única RTX 4060 es la **reutilización de puntos de control**: permite mantener un único tronco estable y bifurcar enfriamientos rápidos de ~10 % en `2B`, `5B`, `10B` o `20B` tokens, o ensayar distintas mezclas de *annealing* final sin reentrenar desde cero.
- **Enfriamiento `1-sqrt` (`[F146]`, `[Publicado]`)**: Hägele et al. demuestran que sustituir la cola lineal o coseno por el decaimiento $1 - \sqrt{t}$ en la fase de enfriamiento supera sistemáticamente al decaimiento lineal e iguala o supera al coseno completo en igualdad de cómputo.
- **`Multi-Step` (`DeepSeek LLM` `[F146]`, `[Publicado]`)**: reduce la LR en escalones discretos (p. ej. `0,316×` al 80 % y `0,1×` al 90 %); útil para preentrenamiento continuo, aunque `WSD + 1-sqrt` ofrece mayor flexibilidad en ablaciones de corto/medio alcance.

### 5.2 Transferencia de hiperparámetros: $\mu\text{P}$ y `CompleteP`

- **$\mu\text{P}$ (`[F147]`, `[Publicado]`)**: transfiere LR óptima e inicialización *zero-shot* en **anchura** desde modelos proxy de `13M–40M` hasta `350M–6.7B` (~7 % del presupuesto de ajuste). Sin embargo, el $\mu\text{P}$ clásico no garantiza invariancia al cambiar **profundidad** ($L$: p. ej. de `12L` a `30L` o de `16L` a `32L`).
- **`CompleteP` (`[F148]`, `[Publicado]`, NeurIPS 2025)**: demuestra que fijar el escalado de la rama residual en **$L^{-1}$** ($\alpha = 1$, en lugar de $L^{-1/2}$) junto con reglas unificadas de inicialización y LR por profundidad y anchura mantiene todas las capas en régimen no perezoso (*non-lazy feature learning*), logrando transferencia *zero-shot* simultánea en **profundidad + anchura** y **`12–34 %` más eficiencia de cómputo** que parametrizaciones previas.
- **Integración con `Muon` (`[F133]`, `[F134]`)**: combinar `CompleteP` en capas residuales/embeddings con el escalado RMS $0,2\sqrt{\max(m, n)}$ de Moonlight (`[F133]`) y la corrección telescópica $\mu\text{P}$ de Essential AI (`[F134]`) permite calibrar hiperparámetros en pilotos `30M` (`12L`) y transferirlos directamente a `125M` (`16L` o `30L`) y `400M` (`32L`).

### 5.3 Estabilización numérica (`[F149]`, `[F057]`)

- **`QK-Norm`**: normalización RMS sobre $Q$ y $K$ antes de RoPE (`[F149]` *Small-scale proxies* y *OLMo 2*), **ya implementada en `ZenithModelo._bloque`**. Previene explosiones de logits de atención sin coste apreciable.
- **`Logits z-loss`** (`10⁻⁴ · log² Z`, PaLM / OLMo 2 `[F149]`): penaliza la deriva del normalizador $Z = \sum_v \exp(z_v)$ en la capa de salida, evitando divergencias tardías en `bf16` y facilitando su integración exacta dentro del kernel de entropía cruzada fusionada (`Liger` / Triton).
- **Normalización y promediado**: `OLMo 2` (`[F149]`) reordena la normalización para acotar el crecimiento de la corriente residual (alternativa más simple que *Sandwich Norm* `[F057]`), acompañada de recorte global de gradiente (`1,0`, ya presente en `entrenamiento.py`) y **EMA/SWA** de pesos sobre los últimos checkpoints del enfriamiento `WSD` sin coste adicional de cómputo en *forward* (`[Demostrado >1B]`, `[Hipótesis]` a evaluar en `30M/125M`). Además, `[F149]` valida usar proxies `30M` con LR alta para detectar inestabilidades antes de escalar.

### 5.4 Mezcla automatizada de datos (`RegMix`, `DoReMi`, `AutoScale`, `[F150]`)

- **`DoReMi` (`[F150]`)**: utiliza optimización robusta por grupos (DRO) sobre un modelo proxy de `280M` para reducir hasta `2.6×` los pasos en `8B`, pero entrenar múltiples trayectorias `280M` resulta pesado para una sola RTX 4060.
- **`RegMix` (`[F150]`, `[Publicado]`, `[Demostrado SLM <500M]`)**: entrena cientos de micro-modelos proxy de **`1M` de parámetros** sobre distintas proporciones de fuentes y ajusta una regresión ligera, igualando o superando a `DoReMi` con **~10 % de su cómputo**. **Es 100 % ejecutable en una sola RTX 4060 en cuestión de horas** para optimizar la mezcla trilingüe ES/CA/EN + código + sintético de Zenith LM.
- **`AutoScale` (`[F150]`)**: modela el desplazamiento de la mezcla óptima al aumentar parámetros y tokens (`+28–38 %` de velocidad de convergencia frente a mezclas fijas), útil al proyectar proporciones de `30M` a `125M/400M`.

### 5.5 Curriculum / Annealing y entrenamiento progresivo (`GStack`, `YaRN` / `ABF`)

- **Curriculum y *annealing* (`[F173]`, `[F146]`, `[F149]`)**: `SmolLM2` (`[F173]`) observó que a `135M` y `360M` una **mezcla altamente filtrada desde el paso 0** supera a currículos complejos, reservando los datos de máxima calidad educativa/matemática/código/herramientas para el **10 % final de enfriamiento `WSD`** (`MiniCPM` `[F146]`, `OLMo 2` `[F149]`). En Zenith LM, el *annealing* final concentrará datos limpios de diálogo BookOS, herramientas y sintético verificado `Apache-2.0`.
- **Crecimiento progresivo en profundidad (`GStack` `[F151]`, `[Publicado]`)**: entrena un modelo menos profundo y duplica bloques ($L_1 \dots L_n \to L_1 \dots L_n, L_1 \dots L_n$), recortando en `7B` de `300B` a `194B` tokens (`54,6 %` de ahorro). En Zenith LM constituye una **vía experimental atractiva (`[Hipótesis]` en `<500M`)** para inicializar un `400M` (`32L`) a partir de un modelo intermedio de `16L`, siempre contrastado contra entrenamiento desde cero a igualdad de FLOPs. (`LLaMA Pro` `[F151]` añade bloques identidad congelando los previos para inyección de dominio).
- **Extensión progresiva de contexto (`2K -> 8K -> 32K`)**: entrenar la fase estable completa a **`2K`** (máximo `tok/s`, mínima memoria de activaciones y atención) y extender a **`8K–32K`** únicamente en los últimos ~5–10 % de tokens mediante **`RoPE ABF`** (`[F151]`, subiendo $\theta$, donde Zenith ya parte de $\theta = 10^6$) + **`YaRN`** (`[F067]`, interpolación NTK por partes + temperatura pre-softmax), o bien evitar el coste de recalibración adoptando capas globales sin RoPE (`RNoPE-SWA` `[F070]`).

---

## 6. Viabilidad exacta en 8 GB VRAM y presupuestos experimentales

### 6.1 Tabla de viabilidad en RTX 4060 8 GB (`BF16` + maestro `FP32`, contexto `1×2048`)

Todos los valores de memoria estática, activaciones con recomputación completa de bloque (`AC(1×2K)`) y logits proceden del cálculo verificado en el dossier del Ciclo 2 sobre [`ConfigZenith`](../../../zenith_lm/configuracion.py) (`1 GiB = 2³⁰ B`), tomando `~0,50 GiB` de reserva para contexto CUDA, búferes de trabajo y fragmentación del asignador PyTorch:

| Escala Zenith LM (`% params 2D`) | `AdamW` FP32 (estático) | `Muon` híbrido (estático) | `8-bit AdamW` (estático) | `APOLLO-Mini` (estático) | `AC(1×2K)` BF16 | Logits FP32 completos (`1×2K`) vs trozo `1024` vs **CCE / Liger** | Margen libre en `8 GiB` (con CCE + AC + CUDA `0,5 GiB`) | Veredicto operativo en RTX 4060 8 GB (`[Estimación analítica]`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| **`15M`** (`V=16K`, `72,0 %` 2D) | `0,22 GiB` | `0,18 GiB` | `0,14 GiB` | `0,13 GiB` | `0,036 GiB` | `0,25 GiB` / `0,125 GiB` / **`~0,01 GiB`** | **`~7,2–7,3 GiB`** | **Holgado sin recomputar** (`micro_lote` grande, ideal para `RegMix` y pruebas rápidas). |
| **`30M`** (`V=32K`, `58,1 %` 2D) | `0,45 GiB` | `0,38 GiB` | `0,28 GiB` | `0,25 GiB` | `0,054 GiB` | `0,50 GiB` / `0,25 GiB` / **`~0,01 GiB`** | **`~7,0–7,1 GiB`** | **Holgado sin recomputar** (escala óptima para Nivel 0 de tokenizadores y cribado de arquitecturas). |
| **`125M`** (`V=32K`, `84,9 %` 2D) | `1,86 GiB` | `1,47 GiB` | `1,16 GiB` | `1,05 GiB` | `0,120 GiB` | `0,50 GiB` / `0,25 GiB` / **`~0,01 GiB`** | **`~5,5–6,3 GiB`** | **Cómodo** con `Muon` o `C-AdamW` + CCE/Liger + SAC ligero o sin AC en `micro_lote` moderado. |
| **`400M`** (`V=32K`, `91,5 %` 2D) | **`5,88 GiB`** | **`4,53 GiB`** | **`3,67 GiB`** | **`3,31 GiB`** | `0,222 GiB` | `0,50 GiB` / `0,25 GiB` / **`~0,01 GiB`** | `~1,4 GiB` (`AdamW`) / **`~2,7 GiB` (`Muon`)** / **`~3,9 GiB` (`8b/APOLLO`)** | **Exige CCE/Liger + AC/SAC + `micro_lote=1..2`**; con `AdamW` FP32 queda al límite del asignador (`~1,4 GiB`); **`Muon`, `8-bit AdamW` o `APOLLO` son obligatorios** para entrenar estable a `2K–8K`. |

> **Nota sobre la comparación CPU medida vs CUDA estimado (`[Medido localmente / Pendiente en RTX 4060]`):** en el Ciclo 1 (`FP32` completo en CPU, `125M`, `ctx=1024`), el proceso consumió `4.156 MiB` RSS sin recomputar y `2.622 MiB` RSS recomputando ([`memoria-cpu.json`](../../mediciones/ciclo-1/memoria-cpu.json)). Pasar a `BF16` con `CCE/Liger` y `enable_gqa=True` en CUDA debe verificarse ejecutando [`medir_memoria.py --cuda`](../../mediciones/ciclo-1/medir_memoria.py) y el protocolo de calibración de 10 minutos de [`09-protocolo-ciclo-2.md`](../../09-protocolo-ciclo-2.md) sobre la RTX 4060 física antes de fijar `micro_lote` y `acumulacion`.

### 6.2 Tres presupuestos experimentales en RTX 4060 8 GB frente a Colab L4 (`[Estimación analítica]`)

Tomando la capacidad verificada de la RTX 4060 (`30,22 TFLOPS` pico BF16 con acumulación FP32), tres regímenes de eficiencia sostenida (**MFU 45 % / 35 % / 25 %** = **`13,60 / 10,58 / 7,55 TFLOPS`**), factor de recomputación `1,15×` en `30M` (SAC ligero o sin AC más atención) y `1,33×–1,35×` en `125M–400M`, consumo de pared del equipo completo estimado en `~160 W` (`110 W` GPU + `50 W` host), y referencia en **Colab L4 (`121 TFLOPS` @ `35 % MFU` = `42,4 TFLOPS`, `~4×` más rápida que RTX 4060)**:

| Presupuesto | Desglose por nivel experimental | Tokens totales | FLOPs nominales / efectivos | Horas en RTX 4060 (`45%–35%–25%` MFU) | Energía pared (`45%–25%` MFU; `@35%`) | Equivalente Colab L4 (`@35%` MFU) |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **1. Mínimo** *(cribado rápido + 2 finalistas)* | N0a Tok (`3×0,60B @ 30M`: `9,8 h` `@35%`) + N0b Arqs (`5×1,00B @ 30M`: `27,2 h`) + N0c Micro (`4×0,60B @ 30M`: `13,0 h`) + N1 Finalistas (`2×3 sem×2,00B @ 125M`: `314,4 h`) | **`21,20B`** | `1,07e19` / `1,39e19` | **`283,4–364,4–510,1 h`** (`15,2 días` `@35%`) | **`45,3–81,6 kWh`** (`209,9 MJ` `@35%`) | **`91,0 GPU-h`** |
| **2. Equilibrado** *(recomendado)* | N0a Tok (`4×2 sem×1,00B @ 30M`: `43,5 h`) + N0b Arqs (`6×2 sem×1,50B @ 30M`: `97,9 h`) + N0c Micro/Opt/Mezcla (`8×1,00B @ 30M`: `43,5 h`) + N1 Finalistas (`3×3 sem×2,50B @ 125M`: `589,4 h`) + N1b Piloto largo ganador (`1×10,00B @ 125M`: `262,0 h`) | **`66,50B`** | `3,05e19` / `3,95e19` | **`806,0–1.036,2–1.450,7 h`** (`43,2 días` `@35%`) | **`129,0–232,1 kWh`** (`596,9 MJ` `@35%`) | **`258,8 GPU-h`** |
| **3. Exhaustivo** *(iso-tok + iso-FLOP + sonda 400M)* | N0a Tok (`5×3 sem×1,50B @ 30M`: `122,3 h`) + N0b Arqs (`7×3 sem×2,00B @ 30M`: `228,3 h`) + N0c Micro/Muon/CompleteP/Mix (`12×1,50B @ 30M`: `97,9 h`) + N1 Finalistas (`4×3 sem×4,00B @ 125M`: `1.257,4 h`) + N1b Piloto (`1×20,00B @ 125M`: `523,9 h`) + N2 Sonda 400M (`2×8,00B @ 400M`: `1.361,4 h`) | **`166,50B`** | `1,04e20` / `1,37e20` | **`2.793,3–3.591,3–5.027,9 h`** (`149,6 días` `@35%`) | **`446,9–804,5 kWh`** (`2.068,6 MJ` `@35%`) | **`896,9 GPU-h`** |

**Conclusión operativa para la planificación de cómputo**:
1. Toda la **Fase de Nivel 0 (`30M`)** cabe comodísimamente en la **RTX 4060 local** incluso en el escenario equilibrado (`~185 h` totales `@35% MFU` ≈ `7,7 días` de GPU local, `<30 kWh`), permitiendo validar tokenizadores, `RegMix`, `CompleteP`, `Muon`/`C-AdamW` y cribar arquitecturas sin gasto externo.
2. En cuanto el piloto ganador de `125M` escale hacia `10B–20B` tokens o se ejecute la sonda `400M` (`8B` tokens × 2 brazos ≈ `1.361 h` en RTX 4060), la descarga selectiva a **Colab L4** (`~4×` más rápida en cómputo BF16 y con `24 GB` VRAM) recorta los tiempos de meses a semanas y permite evaluar lotes grandes sin estrangular la memoria.

---

## 7. Mediciones locales obligatorias en RTX 4060 antes de fijar receta

1. **Calibración real de 10 minutos (`15M/30M/125M/400M`)** con [`medir_memoria.py --cuda`](../../mediciones/ciclo-1/medir_memoria.py): registrar `vram_pico_mib`, `vram_reservada_pico_mib`, `tokens_s` y `tokens_procesados_s` comparando `repeat_interleave` vs `enable_gqa=True` + `FlashAttention-2`, `torch.compile`, `Liger-Kernel` (`FusedLinearCrossEntropy`) y `SAC` vs recomputación completa.
2. **Benchmark de `Muon` (`Moonlight` + `torch.compile`) frente a `C-AdamW` y `8-bit AdamW`**: medir sobrecoste real de `newtonschulz5` en los 24 SMs de AD107 a diferentes frecuencias de paso global (`acumulacion`).
3. ***Autotuning* de `fla` (`chunk_gdn`, `chunk_mamba2`) en SM 8.9**: verificar ocupación de SRAM/registros en AD107 y paridad numérica BF16/FP32 frente a [`ablacion.py`](../../../zenith_lm/ablacion.py).
4. **Sonda `torchao.float8` solo en `400M`**: comprobar si compensa frente a `BF16` sin degradar `ZB-LM` (BPB) ni generar pasos no finitos.
