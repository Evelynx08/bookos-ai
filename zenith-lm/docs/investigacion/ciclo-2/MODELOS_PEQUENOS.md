# Estado del Arte en Modelos Pequeños (`10M–500M`), Destilación y Transferibilidad a Zenith LM (Ciclo 2)

> **Alcance del documento:** Revisión comparativa crítica de modelos de lenguaje por debajo de `500M` de parámetros, referencias ibéricas/europeas multilingües y transferencia de técnicas desde modelos `>500M` hacia **Zenith LM** (`15M`, `30M`, `125M` y `400M`, trilingüe `ES/CA/EN`).  
> **Disciplina de linaje y citas:** Este informe **separa estrictamente** en secciones y tablas distintas los modelos entrenados **desde cero** de los obtenidos por **destilación de logits o poda estructurada**, utiliza únicamente identificadores verificados de [`FUENTES.md`](FUENTES.md) (`[F001]`–`[F210]`) y datos reales de [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md) / [`configuracion.py`](../../../zenith_lm/configuracion.py), y aplica las etiquetas `[Demostrado SLM <500M]`, `[Demostrado >1B]`, `[Estimación analítica]` e `[Hipótesis]`. Cero código modificado.

---

## Resumen ejecutivo para Zenith LM (`15M–400M`, `ES/CA/EN`)

1. **Separación metodológica innegociable:** Varios referentes `<500M` muy citados en clasificaciones públicas —**`Gemma 3 270M`** y **`FunctionGemma-270M`** (`[F179]`, `[F180]`, `[F181]`), **`LFM2-350M`** (`[F183]`), **`Qwen3-0.6B`** instruct/thinking (`[F176]`) y **`MobileLLM-R1.5`** (`[F174]`)— **no** son modelos entrenados únicamente desde cero con entropía cruzada estándar: incorporan **destilación de logits** (en preentrenamiento o post-entrenamiento) desde maestros mucho mayores. Comparar un modelo propio de `125M` desde cero frente a ellos sin separar linajes invalida cualquier conclusión arquitectónica o de datos.
2. **El tamaño de vocabulario domina el presupuesto `15M–125M`:** Vocabularios multilingües masivos (`256K` en `Salamandra` `[F186]` y `Gemma 3` `[F180]`; `151.936` en `Qwen2.5/Qwen3` `[F175]`, `[F176]`; `100.352` en `Granite 4.0` `[F182]`) consumen entre el `59 %` y más del `200 %` de un presupuesto de `15M–125M`. Para Zenith LM (`ES/CA/EN`) es imprescindible un **vocabulario compacto dedicado (`24K–48K`, control `32K`) con embeddings atados**, siguiendo la ley de escalado de vocabulario (`[F097]`) y la estrategia de adaptación trilingüe de **FLOR (`[F188]`)**.
3. **Convergencia empírica en `125M–400M` desde cero:** Los Transformers puros líderes desde cero (`MobileLLM` `[F047]`, `SmolLM2` `[F173]`, `MobileLLM-R1` `[F174]`) convergen en `GQA + SwiGLU + RoPE + embeddings atados` con arquitectura profunda (`30–32` capas), mientras que **`Granite-4.0-H-350M`** (`[F182]`) y **`Hymba-125M/350M`** (`[F026]`) demuestran que los híbridos recurrente/SSM + atención descienden con éxito a `125M–350M` (`[Demostrado SLM <500M]`).
4. **Sobreentrenamiento extremo y selección mediante proxies:** Los SLM competitivos entrenan `5.000–40.000` tokens/parámetro (`2T–15T` tokens), muy por encima del óptimo Chinchilla (`20 tok/param` `[F111]`, `[F113]`, `[F114]`), mientras **`DataDecide`** (`[F185]`) demuestra `[Demostrado SLM <500M]` que modelos de **`150M` a `15B` tokens** predicen los rankings de mezcla de `1B` con `~80 %` de acierto, validando la escalera `30M -> 125M -> 400M` de Zenith LM.

---

## 1. Modelos entrenados DESDE CERO (`10M–500M`)

Esta sección recoge **exclusivamente** modelos preentrenados desde inicialización aleatoria mediante predicción estándar del siguiente token (sin destilación de logits de un maestro ni poda de un modelo mayor).

### 1.1 Matriz comparativa verificada (exclusiva de modelos desde cero)

| Modelo / Familia | Parámetros (Totales / No-Emb) | Tipo arquitectónico | Capas / `d` / `d_ff` | Cabezas (`Q / KV`) | Vocabulario y tokenizador | Corpus y volumen de tokens | Receta y licencia |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **SmolLM v1 `135M`** | `~134,5M` (atados) | Transformer denso (`Llama`: RoPE, SwiGLU, RMSNorm) | `30 / 576 / 1536` | `9 / 3` (`GQA`) | `49.152` | **`600B` tokens** (`SmolLM-Corpus`: FineWeb-Edu, Cosmopedia v2, Python-Edu) | Desde cero; predecesor directo de v2 |
| **SmolLM v1 `360M`** | `~361,8M` (atados) | Transformer denso | `32 / 960 / 2560` | `15 / 5` (`GQA`) | `49.152` | **`600B` tokens** (`SmolLM-Corpus`) | Desde cero |
| **SmolLM2 `135M`** `[F173]` | `~134,5M` (atados) | Transformer denso (`8K` ctx, `theta=100k`) | `30 / 576 / 1536` | `9 / 3` (`GQA`) | `49.152` | **`2T` tokens** (FineWeb-Edu, DCLM, Stack-Edu, FineMath) | Desde cero multietapa + SFT (`SmolTalk`) + DPO (`Apache-2.0`) |
| **SmolLM2 `360M`** `[F173]` | `~361,8M` (atados) | Transformer denso (`8K` ctx, `theta=100k`) | `32 / 960 / 2560` | `15 / 5` (`GQA`) | `49.152` | **`4T` tokens** (FineWeb-Edu, DCLM, Stack-Edu, FineMath) | Desde cero multietapa + SFT + DPO (`Apache-2.0`) |
| **MobileLLM `125M`** `[F047]` | `~124,6M` (atados) | Transformer `deep-and-thin` (`2K` ctx) | `30 / 576 / 1536` | `9 / 3` (`GQA`) | `32.000` | **`1T` tokens** (mezcla web/código) | Desde cero + compartición opcional de bloques `-LS` |
| **MobileLLM `350M`** `[F047]` | `~345,3M` (atados) | Transformer `deep-and-thin` (`2K` ctx) | `32 / 960 / 2560` | `15 / 5` (`GQA`) | `32.000` | **`1T` tokens** | Desde cero + `-LS` |
| **MobileLLM-R1 `140M` / `360M`** `[F174]` | `140M` / `360M` *(+ `950M`)* | Transformer `deep-and-thin` | Derivada de MobileLLM | `GQA` | Compacto | **`~2T` tokens** (co-evolución datos-modelo STEM/código) | **R1 base/RL:** desde cero *(**R1.5** usa KD on-policy; ver §2)* |
| **Qwen2.5-0.5B** `[F175]` | `~0,5B` (`~358M` no-emb; atados) | Transformer denso (RoPE, SwiGLU, sesgo QKV) | `24 / 896 / 4864` | `14 / 2` (`GQA`) | `151.936` (Qwen BPE) | **`18T` tokens** (web + sintético Math/Coder) | Desde cero (`Apache-2.0`) |
| **Qwen3-0.6B-Base** `[F176]` *(Frontera `>500M`)* | `~0,6B` total / **`~0,44B` no-emb** (atados) | Transformer denso + **`QK-Norm`** (`32K` ctx) | `28 / 1024 / 3072` | `16 / 8` (`GQA`, `d_h=128`) | `151.936` (Qwen BPE) | **`36T` tokens** (`119` lenguas + sintético) | **Solo `-Base`:** 3 etapas desde cero (`Apache-2.0`). *(El instruct `Qwen3-0.6B` usa KD; ver §2)* |
| **Mamba & Mamba-2 `130M`** `[F004]`, `[F017]` | `~130M` | SSM selectivo / SSD puro | `24 / 768` / — | SSM (`N=16` en v1) | `50.277 / 50.280` (GPT-NeoX) | **`300B` tokens** (`The Pile`) | Desde cero en comparación controlada vs Pythia (`Apache-2.0` `[F202]`) |
| **Mamba & Mamba-2 `370M`** `[F004]`, `[F017]` | `~370M` | SSM selectivo / SSD puro | `48 / 1024` / — | SSM | `50.277 / 50.280` | **`300B` tokens** (`The Pile`) | Desde cero vs Pythia (`Apache-2.0` `[F202]`) |
| **RWKV-7 (Goose) `0.1B` / `0.4B`** `[F036]` | **`191M`** (`0.1B` World) / **`421M`** (`0.4B` Pile) | RNN lineal (regla delta generalizada + puerta vectorial) | `0.1B`: `12 / 768`<br>`0.4B`: `24 / 1024` | `d_h=64` | `65.536` (World) / `50.277` (Pile) | **`3,1T` tokens** (World multilingüe) | Desde cero (`Apache-2.0`). *(En RWKV-6 `[F013]` los pesos públicos fueron `1,6B/3B`)* |
| **Hymba `125M` / `300M` / `350M`** `[F026]` *(ablaciones)* | `125M` / `300M` / `350M` *(público: `1,5B`)* | **Híbrido paralelo** (cabezas Attn + SSM + meta-tokens + KV compartida) | `125M`: `24 / 512`<br>`350M`: `32 / 768` | `125M`: `8Q/4KV`<br>`350M`: `12Q/4KV` (`d_state=16`) | Compacto / Llama-3 | `125M`: **`1T`**; `300M`: **`100B`**; `350M`: **`250B`** | Estudios de escalado desde cero (lanzamiento abierto principal `1,5B`) |
| **Granite-4.0-H-350M** `[F182]` | `~350M` | **Híbrido `28` Mamba-2 + `4` GQA** (`GraniteMoeHybrid`, 0 expertos) | `32 / 768 / 2048` | `12Q/4KV` Attn; `48` cabezas Mamba (`d_h=32, d_state=128`) | `100.352` | **`15T` tokens** (4 etapas: `10T+2T+2T+0,5T`) | Desde cero con **`muP`**, FIM y herramientas; **`Apache-2.0`** |
| **Granite-4.0-350M** `[F182]` | `~350M` | Transformer denso (hermano de `-H-350M`) | `32 / 768 / 2048` | `GQA` | `100.352` | **`15T` tokens** (mismo currículo) | Desde cero para runtimes sin kernels Mamba-2; **`Apache-2.0`** |
| **Pythia `14M`–`410M`** `[F184]` | `14M` (`1,19M`), `31M` (`4,74M`), `70M` (`18,9M`), `160M` (`85,1M`), `410M` (`302M`) | Transformer GPT-NeoX (Attn+MLP paralelo, MHA, RoPE) | `6/6/6/12/24` capas; `128/256/512/768/1024` dim | `4/8/8/12/16` (`MHA`) | `50.277` (GPT-NeoX-20B) | **`~300B` tokens** (`The Pile`, orden exacto) | Desde cero científico (`154` checkpoints públicos) |
| **DataDecide `4M`–`530M`** `[F185]` | `14` tamaños: `4M–530M` *(+ `750M, 1B`)* | Transformer denso estilo OLMo | Escalado por tamaño | Escalado por tamaño | OLMo | **`25` corpus × `3` semillas @ `100 tok/param`** (`150M @ 15B`) | Desde cero controlado para predecir mezcla óptima a `1B` |
| **BitNet `125M` / `350M`** `[F160]` & **Spectra** `[F159]` | `125M / 350M`; Spectra `99M–3,9B` | Cuantizado nativo `1-bit` / ternario `1,58-bit` (`BitLinear` STE) | Transformer estándar / SqReLU | `MHA / GQA` | Estándar | `100B+` (BitNet) / `54` corridas (Spectra) | Preentrenamiento QAT/STE desde cero |

---

### 1.2 Análisis técnico, fortalezas y limitaciones por familia desde cero

#### 1.2.1 `SmolLM` v1, `SmolLM2` (`135M / 360M` `[F173]`), `MobileLLM` (`125M / 350M` `[F047]`) y `MobileLLM-R1` (`140M / 360M` `[F174]`)
- **Arquitectura de referencia en `125M–360M`:** `[Demostrado SLM <500M]` **MobileLLM** (`[F047]`) estableció el patrón dominante para `<500M` densos: priorizar **profundidad sobre anchura** (`30L/576d` a `125M`; `32L/960d` a `350M`), usar `GQA` (`9Q/3KV` y `15Q/5KV`), `SwiGLU` y **atado de embeddings entrada/salida** para liberar más del `20 %` de parámetros hacia capas profundas, más compartición inmediata por bloques (`-LS`) sin aumentar RAM.
- **Evolución centrada en datos:** **SmolLM v1** (`135M/360M` sobre `600B` tokens de `SmolLM-Corpus`) y **SmolLM2** (`[F173]`, `2T` tokens a `135M`, `4T` a `360M`, ampliando el contexto a `8K` con `rope_theta=100.000` y vocabulario `49.152`) demostraron que el sobreentrenamiento masivo con curación educativa (`FineWeb-Edu`, `DCLM`, `Stack-Edu`, `FineMath`) lleva a un `135M` desde cero a liderar benchmarks ingleses en su escala. De hecho, el preset `125m` actual de [`configuracion.py`](../../../zenith_lm/configuracion.py) hereda exactamente la geometría `30L / 576d / 9Q / 3KV / 1536 FFN` de `SmolLM2-135M` con vocabulario `32.768`.
- **Razonamiento emergente desde cero (`MobileLLM-R1` `[F174]`):** En septiembre de 2025, `MobileLLM-R1` (`140M` y `360M`) demostró que co-evolucionar datos curados STEM/código permite entrenar razonadores desde cero con `~2T` tokens sin necesitar `10T–36T` tokens.
- **Limitaciones documentadas:** (1) `SmolLM2` y `MobileLLM` son esencialmente **monolingües en inglés**; su tokenizador inglés fragmenta catalán y español (ver [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md)). (2) `MobileLLM` tiene contexto `2K` corto; `MobileLLM-R1` degrada su conocimiento general fuera de STEM/código. (3) Como prueba Bian et al. (`[F049]`), `30L/576d` maximiza calidad por parámetro a costa de mayor latencia secuencial por capa frente a `16L/768d`.

#### 1.2.2 `Qwen2.5-0.5B` (`[F175]`) y `Qwen3-0.6B-Base` (`[F176]`)
- **La trampa del vocabulario `151.936`:** `[Estimación analítica]` Con `vocab=151.936`, incluso atando entrada y salida, los embeddings consumen **`~136M`** parámetros en `Qwen2.5-0.5B` (`d=896`, ~`27 %`) y **`~155,6M`** en `Qwen3-0.6B-Base` (`d=1024`, ~`26 %`), dejando `~358M` y `~440M` parámetros no-embedding respectivamente. Por eso Qwen **no pudo lanzar** un modelo `125M` con ese tokenizador: `151.936 × 576 = 87,5M` solo en embeddings (`70 %` del modelo).
- **Aporte técnico transferible:** `Qwen3-0.6B-Base` (`[F176]`, entrenado **desde cero** en `36T` tokens, `Apache-2.0`) consolida `QK-Norm` en atención `GQA` para estabilidad de entrenamiento largo. Su versión `Qwen3-0.6B` instruct/thinking pertenece **estrictamente a la Sección 2** por usar *Strong-to-Weak Distillation*.

#### 1.2.3 Modelos recurrentes y SSM puros desde cero: `Mamba`, `Mamba-2` (`[F004]`, `[F017]`), `RWKV-6 / RWKV-7` (`[F013]`, `[F036]`)
- **`Mamba` y `Mamba-2` `130M / 370M`:** `[Demostrado SLM <500M]` Sobre `300B` tokens de The Pile, igualaron o superaron a `Pythia-160M/410M/1B` en perplejidad con estado constante en decodificación. Sin embargo, Jelassi et al. (`[F008]`) demostraron a **`370M/410M`** que fallan drásticamente en copia literal respecto a Transformers de igual escala.
- **`RWKV-6` y `RWKV-7 (Goose)`:** `[Demostrado SLM <500M]` Mientras los pesos públicos principales de `RWKV-6 (Finch)` (`[F013]`) se publicaron a `1,6B/3B` (con ablaciones desde `460M`), **`RWKV-7 (Goose)` (`[F036]`)** liberó pesos **`Apache-2.0` desde cero a `0.1B` (`191M`, `12L/768d`) y `0.4B` (`421M`, `24L/1024d`)** sobre **`3,1T` tokens multilingües**. Rompe el límite teórico $\mathsf{TC}^0$ de los Transformers de profundidad fija mediante regla delta generalizada vectorial, pero como recurrente puro sigue por debajo de la atención en copia exacta de cadenas arbitrarias largas y posee menor madurez de compilación en NPUs móviles.

#### 1.2.4 Híbridos desde cero `<500M`: `Hymba` (`[F026]`) y `Granite-4.0-H-350M / 4.0-350M` (`[F182]`)
- **`Hymba-125M / 300M / 350M` (`[F026]`):** `[Demostrado SLM <500M]` Aunque el lanzamiento público principal fue `Hymba-1.5B`, el informe valida ablaciones desde cero en **`125M` (`24L/512d, 8Q/4KV`, `1T` tokens), `300M` (`100B` tokens) y `350M` (`32L/768d, 12Q/4KV`, `250B` tokens)**, superando a Transformers puros, Mamba-2 y Samba a `300M`.
- **`Granite-4.0-H-350M` y `Granite-4.0-350M` (`[F182]`):** `[Demostrado SLM <500M]` Es la referencia abierta **`Apache-2.0`** más limpia desde cero de arquitectura híbrida por debajo de `500M`: `28` capas Mamba-2 + `4` capas GQA (`12Q/4KV`, `d=768, d_ff=2048, d_state=128`), parametrización **`muP`**, soporte `FIM` y **`15T` tokens** en 4 etapas. Resulta muy significativo para Zenith LM que IBM publicase en paralelo el hermano denso **`Granite-4.0-350M`** debido a que varios motores edge/PEFT aún carecen de kernels Mamba-2 maduros. Su única penalización a `125M` sería su vocabulario de `100.352` tokens.

#### 1.2.5 Suites científicas y el problema de los embeddings a `15M–30M`: `Pythia` (`[F184]`) y `DataDecide` (`[F185]`)
- **`Pythia` (`14M–410M` `[F184]`):** `[Demostrado SLM <500M]` Su vocabulario GPT-NeoX de `50.277` tokens deja apenas **`1,19M` parámetros no-embedding en `Pythia-14M`** (`91,5 %` embeddings) y **`4,74M` en `Pythia-31M`** (`84,7 %` embeddings). Esto explica por qué los pilotos de `15M` y `30M` de Zenith LM **colapsarían como meras tablas de búsqueda** si usaran vocabularios grandes.
- **`DataDecide` (`4M–530M` `[F185]`):** `[Demostrado SLM <500M]` Evaluó `14` tamaños (`4M, 6M, 8M, 10M, 14M, 16M, 20M, 60M, 90M, 150M, 300M, 530M`, `750M`, `1B`) × `25` corpus × `3` semillas a `100 tok/param`. Demostró que **`150M` a `15B` tokens predice las mejores mezclas de preentrenamiento a `1B` con `~80 %` de precisión**, avalando directamente usar `30M` para cribado rápido de tokenizadores/arquitecturas y `125M` como predictor fiable antes de escalar a `400M`.

**Cálculos exactos de fracción de embeddings en Zenith LM (`ConfigZenith`, `[Estimación analítica]`):**

| Escala Zenith (`d / L`) | `V=16.384` | `V=24.576` | `V=32.768` | `V=49.152` | `V=128.000` (`125K × 1024`) |
| --- | --- | --- | --- | --- | --- |
| **`15M`** (`d=256, L=12`) | `4,19M` (`28,0 %`) | `6,29M` (`41,9 %`) | `8,39M` (`55,9 %`) | `12,58M` (`83,9 %`) | `32,77M` (`218,5 %` imposible) |
| **`30M`** (`d=384, L=14`) | `6,29M` (`21,0 %`) | `9,44M` (`31,5 %`) | `12,58M` (`41,9 %`) | `18,87M` (`62,9 %`) | `49,15M` (`163,8 %` imposible) |
| **`125M` actual** (`d=576, L=30`) | `9,44M` (`7,5 %`) | `14,16M` (`11,3 %`) | **`18,87M` (`15,1 %`)** | `28,31M` (`22,6 %`) | `73,73M` (`58,9 %`) |
| **`125M` equilibrado** (`d=768, L=16`) | `12,58M` (`10,1 %`) | `18,87M` (`15,1 %`) | **`25,17M` (`20,1 %`)** | `37,75M` (`30,2 %`) | — |
| **`400M` actual** (`d=1024, L=32`) | `16,78M` (`4,3 %`) | `25,17M` (`6,4 %`) | **`33,55M` (`8,5 %`)** | `50,33M` (`12,8 %`) | `131,07M` (`33,2 %`) |

*(Nota sobre pilotos concretos verificados en `ConfigZenith`: `15m_v16k` con `4Q/2KV, ffn=768` totaliza `13,64M` con `30,8 %` emb; `30m_v32k` con `6Q/2KV, ffn=1024` totaliza `31,47M` con `40,0 %` emb; `30m_deep` con `d=320, L=18, 5Q/1KV, ffn=896` totaliza `30,41M` con `34,5 %` emb.)*

#### 1.2.6 Preentrenamiento de `1 / 1.58` bits (`BitNet` `[F160]` y `Spectra` `[F159]`) frente a `QAT INT4`
- **`[Demostrado SLM <500M]`** Aunque `BitNet` (`[F160]`) exploró `125M` y `350M` a `1-bit` y `bitnet.cpp` acelera `2,37–6,17×` en CPU x86 mediante kernels LUT (`TL1/TL2/I2_S`), **`Spectra` (`[F159]`, 54 modelos de `99M` a `3,9B`)** demuestra concluyentemente que **por debajo de `~1B` parámetros (`99M–390M`), el preentrenamiento en `FP16/BF16` supera sistemáticamente al ternario nativo `1,58-bit`** (el cruce solo ocurre cerca de `1B–3,9B`; el posterior modelo público `BitNet b1.58 2B4T` opera ya a `2B / 4T` `>500M`).
- **Conclusión de cuantización para `125M–400M`:** Como confirman Dettmers & Zettlemoyer (`[F153]`), Li et al. (`[F154]`), **`SLMQuant` (`[F155]`, en `SmolLM-135M` y `Qwen2.5-0.5B` donde `W8A8` pierde `<0,5 %` pero `W4A8` colapsa)** y **`Signal-Noise Perspective` (`[F156]`)**, los SLM `<500M` tienen baja redundancia y amplifican el error residual entre capas. Por ello, Zenith LM debe **preentrenar en `BF16`** y proteger el despliegue a `3–4 bits` mediante **`ParetoQ` / `QAT INT4`** (`[F158]`, `[F161]` — donde `4-bit QAT` en `MobileLLM-125M` llegó a superar ligeramente a `BF16`: `48,7` vs `48,5`) más rotaciones `SpinQuant` (`[F157]`) si se requiere PTQ.

---

## 2. Modelos obtenidos por DESTILACIÓN o PODA (Separación estricta)

Ninguno de los modelos de esta sección debe compararse en igualdad de condiciones con los modelos desde cero de la Sección 1.

### 2.1 Matriz comparativa verificada (exclusiva de modelos destilados o podados)

| Modelo | Parámetros totales | Método de compresión / destilación | Modelo maestro / origen | Presupuesto de tokens, restricciones y detalles |
| --- | --- | --- | --- | --- |
| **Gemma 3 `270M`** `[F179]`, `[F180]` | `~270M` (`~170M` emb + `~100M` bloques; `18L, 640d, 4Q/1KV, d_head=256, 5:1 SWA:Glob`) | **Destilación de logits en preentrenamiento** (linaje Gemma 3: top-256 logits renormalizados) + **`INT4 QAT`** | Maestros mayores Gemma 3 / Gemini (`[F179]`) | **`6T` tokens**, `262.144` vocab, `32K` ctx. Licencia *Gemma Terms* prohíbe destilar (`[F196]`). |
| **FunctionGemma-270M** `[F181]` | `~270M` (base `Gemma 3 270M`) | **Destilación previa (linaje Gemma 3)** + SFT específico para llamadas a herramientas | Base `Gemma 3 270M` (`[F180]`) | Sube de **`58 % -> 85 %`** en *Mobile Actions*; sujeto a *Gemma Terms* (`[F196]`). |
| **Liquid `LFM2-350M`** `[F183]` | **`354.483.968`** (`16L`: `10` gated short-conv + `6` GQA; `65.536` vocab; `32K` ctx) | **Destilación de logits Top-K desacoplada y templada en preentrenamiento** + SFT/preferencias | Maestro mayor LFM2 (p. ej. nivel `7B+` `[F183]`) | **`~10T` tokens**. Limitado para conocimiento general, código complejo o matemáticas. Licencia **`LFM Open License v1.0`** con tope de **`10M USD`** (`[F199]`). |
| **Qwen3-0.6B** *(Instruct/Thinking)* `[F176]` | `~0,6B` (`~0,44B` no-emb) | **Strong-to-Weak Distillation en post-entrenamiento** (Etapa 4: CoT off-policy + alineación KL forward on-policy) | **`Qwen3-32B`** / **`Qwen3-235B-A22B`** | La base es desde cero (`36T` tok), pero los modos `/think` y `/no_think` del `0.6B` liberado dependen de destilación (`Apache-2.0`). |
| **MobileLLM-R1.5 `140M / 360M`** `[F174]` | `140M` / `360M` *(+ `950M`)* | **Destilación de conocimiento On-Policy** (KL forward a nivel de token sobre trayectorias del estudiante) | **`Llama-3.1-Nemotron-Nano-4B-v1`** | Duplica (`>2×`) la exactitud GSM8K/MATH en `360M` frente al `MobileLLM-R1` no destilado. |
| **Gemma 2 `2B` & Gemma 3 `1B`** `[F178]`, `[F179]` | `2B` / `1B` (`>500M`) | **Destilación de logits en preentrenamiento** (Gemma 2: logits completos; Gemma 3: top-256 renormalizados) + RL/SFT | Maestros mayores Gemma 2 / Gemma 3 | `2T` tokens cada uno (`Gemma 2`: `1:1` SWA; `Gemma 3`: `5:1` SWA, `32K` ctx). *Gemma Terms* (`[F196]`). |
| **Llama 3.2 `1B`** `[F189]` | `1,24B` (`16L, 2048d, 128.256` vocab, `>500M`) | **Poda estructurada (anchura + profundidad) + destilación de logits** en preentrenamiento | **`Llama 3.1 8B`** (podado) + **`8B / 70B`** (maestros) | Hasta **`9T` tokens** de recuperación/destilación. Licencia comunitaria restrictiva (`[F197]`: tope `700M MAU`, exige prefijo `"Llama"`). |
| **Minitron `4B / 8B`** `[F190]` | `4B` / `8B` (`>500M`) | **Poda estructurada por importancia de activaciones (`anchura > profundidad`) + corrección + KD logits/estados** | `Nemotron-4 15B`, `Llama 3.1 8B`, `Mistral NeMo 12B` | Recupera calidad con una fracción de tokens respecto a entrenar desde cero. |
| **MobileLLM-Pro `1B`** `[F174]` | `~1B` (`>500M`) | **Destilación posicional implícita** (`128K` ctx) + **fusión de especialistas** + `INT4 QAT` | Maestros mayores de contexto largo/dominio | Lanzado nov. 2025; atención local/global intercalada. |

### 2.2 Por qué comparar un `125M` desde cero contra un `270M–1B` destilado es un error metodológico grave

Mezclar ambas tablas bajo métricas como *"mejor modelo sub-500M"* introduce **cuatro sesgos experimentales invalidantes**:

1. **Asimetría extrema de banda de información por token:** Un modelo desde cero de `125M` recibe únicamente supervisión rígida `1-hot` ($\le \log_2 |V| \approx 15$ bits de entropía objetivo), penalizando todas las alternativas semánticamente plausibles. Un modelo destilado (`Gemma 3 270M`, `LFM2-350M`, `MobileLLM-R1.5`) recibe distribuciones suaves (`top-256` o `top-K` logits) que transfieren la geometría probabilística completa del maestro (*dark knowledge* sobre sinónimos, estructura sintáctica y ramificación de argumentos).
2. **Contabilidad oculta de FLOPs y cómputo del maestro:** Un modelo destilado sobre `6T–10T` tokens consume implícitamente todo el preentrenamiento previo del maestro (`7B–235B` parámetros en `10T–36T` tokens) más miles de millones de pasadas forward del maestro. Atribuir sus puntuaciones únicamente a su arquitectura de `270M–350M` falsea por completo las leyes de escalado iso-FLOP e iso-datos.
3. **Distorsión del suelo de capacidad en razonamiento y herramientas:** A `125M–350M`, la predicción pura del siguiente token difícilmente descubre de forma espontánea cadenas de razonamiento estables o llamadas multilingües complejas, mientras que la destilación *on-policy* (`MobileLLM-R1.5` duplica `MATH` a `360M` `[F174]`; `Qwen3-0.6B` `[F176]`) transfiere políticas ya resueltas.
4. **Riesgo de contaminación de diseño y de licencias:** Si Zenith LM evaluara sus ablaciones desde cero contra `FunctionGemma` (`[F181]`) o `LFM2-350M` (`[F183]`), podría descartar erróneamente arquitecturas válidas (`C1`, `C2`). Asimismo, usar como profesores a modelos bajo *Gemma Terms* (`[F196]`), *Llama 3.2 License* (`[F197]`), *DeepSeek-V3 Model License* (`[F198]`), *LFM Open License* (`[F199]`), *Qwen Research License* (`[F205]`) o APIs comerciales (`OpenAI`, `Anthropic`, `Gemini` `[F193]`–`[F195]`) está **prohibido (`BLOCKED`)** para un modelo propietario.

**Protocolo estricto para Zenith LM:**
- **Fase 1 (Preentrenamiento y ablación desde cero):** Zenith `30M / 125M / 400M` se evalúa **únicamente** frente a controles desde cero (`C0`, `SmolLM2-135M/360M` `[F173]`, `MobileLLM-125M/350M` `[F047]`, `MobileLLM-R1` `[F174]`, `Granite-4.0-350M / -H-350M` `[F182]`, `RWKV-7 0.1B/0.4B` `[F036]`, `Mamba-2 130M/370M` `[F017]`).
- **Fase 2 (Eventual destilación o síntesis autorizada):** Si posteriormente se aplica generación sintética o destilación usando exclusivamente profesores `Apache-2.0` / `MIT` verificados (`Qwen3` `[F176]`, `[F205]`; `Salamandra` `[F186]`; `DeepSeek-R1` `[F198]`), sus resultados se compararán por separado contra los baselines destilados (`Gemma 3 270M`, `FunctionGemma`, `LFM2-350M`, `MobileLLM-R1.5`).

---

## 3. Modelos ibéricos y europeos (`>500M`): transferencia a `125M` trilingüe (`ES/CA/EN`)

Ningún modelo público ibérico o europeo relevante está en el rango `<500M`; todos superan `1B`, pero ofrecen lecciones valiosas sobre corpus, equilibrio lingüístico y tokenización trilingüe:

| Modelo / Programa | Parámetros | Corpus y composición | Vocabulario | Licencia / rol para Zenith LM |
| --- | --- | --- | --- | --- |
| **Salamandra-2B** (`BSC-LT/salamandra-2b`) `[F186]` | `~2,25B` desde cero | `12,875T` tokens en `35` lenguas UE (MareNostrum 5), con **`2×` upsampling de ES y CA** | **`256.000`** | **`Apache-2.0`** — **Profesor autorizado** para ES/CA (`Salamandra-7B Instruct` en cuarentena según [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md)). |
| **EuroLLM-1.7B** `[F187]` | `~1,7B` (`~1,67B`) desde cero | `4T` tokens lenguas UE (incl. ES/CA); currículo `EN 50% -> 32,5%` y **código/math `5% -> 23%`** | **`128.000`** BPE | Receta de currículo progresivo multilingüe → código. |
| **FLOR (`FLOR-1.3B / 6.3B`)** `[F188]` | `1,3B` / `6,3B` (adaptación desde BLOOM `1,7B/7,1B`) | Adaptación continua **trilingüe `CA / ES / EN`** (`~140B` tokens para `6,3B`) | **Compacto adaptado `CA/ES/EN`** (reemplaza el `250K` de BLOOM) | **`https://aclanthology.org/2024.lrec-main.650/`** — Modelo metodológico clave de reducción de vocabulario. |
| **Àguila-7B** *(BSC / Projecte AINA)* | `7B` (adaptación continua desde Falcon-7B) | Entrenamiento continuo trilingüe `CA / ES / EN` | **`50.257`** BPE dedicado | Precedente práctico de tokenizador ~`50K` para tríada `CA/ES/EN`. |
| **ALIA** *(Iniciativa pública española / BSC)* | Infraestructura nacional (`Salamandra` + corpus públicos) | Recursos institucionales abiertos como **`ALIA_DOGV`** (`gplsi/alia_dogv`, ES/VA, `CC-BY-4.0` `[F118]`) | N/A | Fuente directa auditada en `fuentes.json` ([`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md)). |

### Qué NO transfiere vs qué SÍ transfiere a `125M` (`ES/CA/EN`)

1. **Por qué el vocabulario `256K` (`Salamandra` / `Gemma 3`) y `128K` (`EuroLLM`) es LETAL a `15M–125M` (`[Estimación analítica]`):**
   - A `d=576` (`125m_actual`), un vocabulario de `256.000` entradas (`Salamandra`) cuesta `147,46M` parámetros (`117,9 %` del presupuesto de `125,08M`), y uno de `262.144` (`Gemma 3`) cuesta `150,99M` (`120,7 %` — deja saldo negativo para las capas del Transformer). Incluso `128.000` consume **`73,73M` (`58,9 %` de `125M`)** y `>163 %` a `30M`, violando la ley empírica de **Tao et al. (NeurIPS 2024 `[F097]`)**: $N_v^{\text{opt}} \propto N_{nv}^{0.83}$.
   - Además, los tokens raros de 32 lenguas europeas reciben actualizaciones dispersas y destruyen la densidad semántica de los bloques ocultos.
2. **Por qué SÍ transfiere la estrategia de `FLOR` (`[F188]`):**
   - **FLOR** demostró que sustituir un vocabulario multilingüe masivo (`250K`) por un **vocabulario reducido específico de `CA / ES / EN`** optimiza la fertilidad catalana y española y evita el olvido catastrófico.
   - Combinado en Zenith LM con **BPE consciente de paridad (`Parity-Aware BPE` `[F108]`, regla `fair-max`)** y una **regex de pretokenización corregida** frente a `qwen2` (para no romper proclíticos catalanes `l'arbre`, *ela geminada* `l·l` ni `¿`/`¡` en español [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md)), un vocabulario de **`24K–32K`** (`16K` en `15M`) ofrece compresión equitativa en `ES/CA/EN` gastando solo el **`11,3 %–15,1 %`** de `125M` (`14,2M–18,9M`).
3. **Qué SÍ transfiere de la receta de datos de `Salamandra`, `EuroLLM` y `CATalog`/`ALIA`:**
   - El **sobremuestreo controlado de catalán y español** (`2×` en `Salamandra` `[F186]`), pero acotado por **UniMax (`[F126]`)** y Muennighoff et al. (`[F112]`): **nunca superar `~4` épocas de repetición** sobre catalán único (`CATalog` `CC0/CC-BY-4.0` `[F117]`, `FineWeb2 cat_Latn` `[F120]`, `HPLT v2.0 cat-Latn` `[F125]`), ya que en corpus naturales (`CulturaX` `[F124]`) el catalán es apenas `0,20 %` frente a `5,93 %` español y `45,13 %` inglés.
   - El **desplazamiento progresivo hacia código y texto técnico** de `EuroLLM` (`5 % -> 23 %` `[F187]`), alineado con las necesidades de programación/Linux (`[F091]`) y documentos técnicos (`[F081]`) de BookOS, y respaldado por **MSL (`[F127]`)** que valida que proporciones medidas a `85M` se transfieren a `1,2B`.

---

## 4. Transferibilidad de técnicas desde modelos `>500M` a `125M` frente a `400M`

La tabla siguiente evalúa qué técnicas de cinco arquitecturas de referencia `>500M` descienden de forma rentable a `125M` (y pilotos `15M–30M`) frente a `400M`.

| Modelo fuente (`>500M`) | Técnicas clave | ¿Transfiere a **`125M`** (y `15M–30M`)? | ¿Transfiere a **`400M`**? | Qué **NO** transfiere y salvedades críticas |
| --- | --- | --- | --- | --- |
| **Olmo Hybrid (`7B`)** `[F044]` | Híbrido `3:1` `GDN + Atención completa`; autovalores negativos en GDN; `-49 %` tokens vs Olmo 3 `7B`. | **Parcial / Retador (`C2`):** En `16L` (`12 GDN + 4 GQA`) ahorra caché a `32K` (`130` vs `512 MiB`), pero a `15M–30M` y contexto `2K` el coste de kernels GDN frente a `C0/C1` debe demostrarse en ablación. | **SÍ (Alto valor):** A `400M` (`24 GDN + 8 GQA`), pasa de `1.024 MiB` KV a `262 MiB` a `32K` y replica el rango exacto ya validado de GDN `[F028]`. | La mejora de `~2×` en eficiencia de tokens demostrada a `7B` (`[Demostrado >1B]`) es **`[Hipótesis]`** a `125M`; depende además de madurar inferencia GDN en CPU/NPU (`Zenith Inference` / `llama.cpp` `[F162]`). |
| **Qwen3-Next (`80B-A3B`) & Qwen3.5 (`0,8B–397B`)** `[F177]` | `3:1` `GDN + Gated Attn`, **`Zero-Centered RMSNorm`**, `QK-Norm`, `MoE` disperso, `MTP`. (`Qwen3.5-0.8B`: `24L`, `262K` ctx). | **`Zero-Centered RMSNorm + QK-Norm`: SÍ.** `GDN 3:1`: candidato `C2` solo si `ZenithBench` a `8K–32K` compensa la complejidad de runtime. | **`Zero-Centered RMSNorm + QK-Norm + GDN 3:1`: SÍ** (respaldado por `Qwen3.5-0.8B` y `Granite-4.0-H-350M` `[F182]`). | **Sparse MoE NO transfiere** (`15M–400M` sin ahorro de RAM, inanición de expertos `[F009]`, `[F032]`). `MTP` añade cabeza de proyección adicional poco rentable cuando los embeddings atados pesan `15–20 %`. |
| **SmolLM3 (`3B`)** `[F191]` | Currículo `11,2T` por etapas, **`3:1` GQA + `NoPE` (`RNoPE`)**, `YaRN` `128K`, modo dual `/think` y `/no_think`. | **Currículo por etapas + `RNoPE` + `YaRN`: SÍ** (base directa de `C1` y estabilidad larga sin sobrecarga de memoria). | **Currículo + `RNoPE` + `YaRN`: SÍ** (escala limpia hasta `32K–128K`). | **Modo `/think` CoT largo desde cero NO transfiere a `125M`:** colapsa sin KD (`MobileLLM-R1.5` `[F174]`), degrada abstención (`-24 %` en `[F092]`) y multiplica `130×–150×` los julios por orden (`[F169]`). |
| **DeepSeek-V3 (`671B-A37B`)** `[F192]` | **`MLA`**, `MTP`, entrenamiento **`FP8`**, `DeepSeekMoE` sin pérdida auxiliar. | **NO (casi nada):** ni `MLA` estándar, ni `MoE`, ni `FP8`. | **`MTP` marginal**; **`MLA` NO** salvo compresión agresiva $d_c + d_r < 512$ no validada. | **`MLA` a `400M` con `d_c=512, d_r=32` gasta MÁS caché (`68 MiB`) que `GQA-4` (`64 MiB`)**. **`FP8`** introduce sobrecarga de casting/escala y riesgo numérico en capas estrechas (`15M–125M` `[F141]`). **`MoE`** inviable `<500M`. |
| **Nemotron-H (`4B–56B`)** `[F192]` | Híbrido `Mamba-2 + Atención dispersa`, **`ReLU²`** en FFN, `FP8`, poda+KD `MiniPuzzle`. | **`ReLU²`: SÍ como piloto `C6` (`[F064]`)**; `Mamba-2+GQA`: solo en `C3` si justifica frente a `C1`/`C2`. | **`Mamba-2 + GQA` (`C3`): SÍ** (validado a `350M` por `Granite-4.0-H-350M` `[F182]`) + **`ReLU²`**. | **`MiniPuzzle` (poda+KD) y `FP8` NO transfieren** al preentrenamiento desde cero en `125M–400M` (entrenar desde cero en `RTX 4060` / `L4` es más barato y limpio que podar un `4B`). |

---

## 5. Prescripción operativa por escala para Zenith LM

1. **Pilotos de cribado (`15M` y `30M`):** Exclusivamente **GQA denso (`C0`) o variantes atencionales rápidas (`C1` con `SWA+RNoPE+Canon`)**, `SwiGLU` (probando `ReLU²` en `C6`), `QK-Norm`, embeddings atados y **vocabulario trilingüe dedicado `16K` (`15M`) / `24K–32K` (`30M`)** con `Parity-Aware BPE` (`[F108]`) y estrategia `FLOR` (`[F188]`). Cero `MoE`, cero `FP8`, cero `MLA` sin RoPE.
2. **Modelo núcleo objetivo (`125M`):** Enfrentar en ablación controlada de 3 semillas (`2,0B–2,5B` tokens de cribado en `RTX 4060`, seguido de piloto largo `10B–20B+` o escalado con currículo multietapa tipo `SmolLM2`/`EuroLLM`) a:
   - **`C0`** (`GQA` denso, comparando `30L/576d` vs `16L/768d` `[F049]`),
   - **`C1`** (`SWA + Global RNoPE + Canon-ABCD` — favorito por compatibilidad, copia exacta y `-80 %` caché a `32K`), y
   - **`C2`** (`GDN 3:1 + Global RNoPE + Canon` — retador híbrido sobre [`ablacion.py`](../../../zenith_lm/ablacion.py)),
   evaluando estrictamente contra modelos **desde cero** (`SmolLM2-135M`, `MobileLLM-125M`, `MobileLLM-R1-140M`, `Granite-4.0-350M/-H-350M`, `RWKV-7 0.1B`).
3. **Escalado a `400M` (segunda etapa):** Si la métrica `J/respuesta correcta` (`[F169]`, `[F170]`, `[F171]`) y `ZB-Tool`/`ZB-Safety` ([`07-zenithbench.md`](../../07-zenithbench.md)) justifican subir capacidad de `125M` a `400M`, **`C2` (`24 GDN + 8 GQA + Canon`)** y **`C1` (`27 SWA + 5 Global RNoPE + Canon`)** pasan a ser las opciones óptimas (`22,4–23,5 MiB` a `2K` y `173,5–262,4 MiB` a `32K` frente a `1.024 MiB` en `GQA-4` y `1.088 MiB` en `MLA d_c=512`), complementadas con **QAT `INT4`** (`[F158]`, `[F161]`) y destilación/síntesis únicamente desde profesores `Apache-2.0`/`MIT` (`Qwen3`, `Salamandra`, `DeepSeek-R1`).
