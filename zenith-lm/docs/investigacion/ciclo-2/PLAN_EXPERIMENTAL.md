# Plan Experimental Reproducible del Ciclo 2 — Zenith LM (`15M–400M`)

> **Alcance y principio rector:** Protocolo experimental completo, auditable y libre de contaminación para seleccionar el tokenizador, la arquitectura de secuencia, la receta de optimización y el artefacto cuantizado de **Zenith LM** (`15M–30M` pilotos, `125M` núcleo y `400M` escalado condicional; trilingüe `ES/CA/EN`; asistente local **BookOS**). Amplía y operacionaliza [`09-protocolo-ciclo-2.md`](../../09-protocolo-ciclo-2.md) integrando las diez variables de control, la evaluación energética real (`ZB-Energy`) y los tres presupuestos de cómputo del Ciclo 2.
>
> **Regla de cero veredicto prematuro:** Ningún candidato (`C0`–`C6`) ni vocabulario (`24K/32K/49K`) se declara ganador antes de superar sus puertas estadísticas y energéticas medidas sobre silicio real. Toda referencia bibliográfica remite exclusivamente a [`FUENTES.md`](FUENTES.md) (`[F001]`–`[F210]`).

---

## 1. Control riguroso de las 10 variables experimentales obligatorias

Todo contraste entre brazos experimentales (`EXP-0a` a `EXP-2`) queda invalidado si varía más de una variable no controlada. La tabla y especificaciones siguientes fijan el contrato de invariancia:

| # | Variable controlada | Regla estricta de control en Ciclo 2 | Mecanismo de verificación en el repositorio / arnés |
| :---: | :--- | :--- | :--- |
| **1** | **Presupuesto de parámetros** | Igualar el total de parámetros $P_{\text{total}}$ (y el núcleo no-embedding $P_{\text{no-emb}}$ al compartir $V$ y $d$) ajustando el ancho `d_ff` de la FFN y declarando una **desviación residual `< 1,00 %`** respecto al control `C0`. | Registro previo mediante [`ConfigZenith.parametros()`](../../../zenith_lm/configuracion.py#L49-L50) y contador exacto por tensor de cada módulo híbrido (`C1`–`C6`), publicado antes de lanzar el entrenamiento. |
| **2** | **Presupuesto computacional** | Contabilizar por separado: **(a) FLOPs nominales** ($6 N_{\text{activos}} D$ + término de atención cuadrática/ventana o estado SSM/GDN), **(b) FLOPs efectivos** (incluyendo factor de recomputación `1,15×` en `30M` / `1,33×–1,35×` en `125M–400M`), y **(c) horas reales de reloj** en hardware fijado. | Registro de pasos, segundos por paso, `tokens_s`, `tokens_procesados_s`, MFU observada y archivo de métricas JSONL en [`entrenamiento.py`](../../../zenith_lm/entrenamiento.py#L276-L290). |
| **3** | **Corpus y orden determinista** | Misma mezcla curada ([`procedencia.py`](../../../zenith_lm/procedencia.py)), deduplicada (MinHash [`similitud.py`](../../../zenith_data/similitud.py) + `MixMinMatch` + semántica `multilingual-e5-small` CSLS [`contaminacion.py`](../../../zenith_data/contaminacion.py) `[F131, F210]`), intercalada con **`MezclaTokens`** y fijada por huella **SHA-256** (`huella_datos`, `huella_muestras`) manteniendo idéntica versión de Python/NumPy. | Validación automática de `punto["huella_datos"]` y `punto["huella_muestras"]` en [`Entrenador.restaurar`](../../../zenith_lm/entrenamiento.py#L377-L378) y [`MezclaTokens`](../../../zenith_lm/lotes.py#L176-L208). |
| **4** | **Tokenizador fijado por BPB previo** | Seleccionado exclusivamente en **`EXP-0a`** mediante **BPB sobre UTF-8 retenido** (nunca por perplejidad por token). Una vez congelado (con `PATRON_ROMANCE`, tope `uint16 <= 65.535` y paridad `llama.cpp`), permanece idéntico e inmutable para `EXP-0b`–`EXP-2`. | Verificación `vocabulario` en [`ConjuntoTokens`](../../../zenith_lm/lotes.py#L85) y paridad ID-a-ID en [`test_exportacion.py`](../../../tests/test_exportacion.py). |
| **5** | **Semillas aleatorias** | **Mínimo $\ge 3$ semillas independientes** en finalistas de Nivel 1 (`EXP-1`, p. ej. `{0, 1, 2}`), y `2–3` semillas en Nivel 0a/0b según presupuesto. Todos los brazos comparados consumen exactamente el mismo conjunto de semillas. | [`ZenithModelo.reiniciar(semilla)`](../../../zenith_lm/modelo.py#L74-L90) y permutación determinista `np.random.default_rng([semilla, epoca])` en [`ConjuntoTokens`](../../../zenith_lm/lotes.py#L126). |
| **6** | **Tokens procesados** | Medir sobre **tokens objetivo válidos** (`etiquetas != IGNORAR`, acumulación exacta por suma global en [`Entrenador.paso`](../../../zenith_lm/entrenamiento.py#L213-L238)) y tokens totales procesados. Respetar tope **`<= 4` épocas únicas en catalán** (`[F112, F126]`). | Contadores `tokens`, `consumidos_por_fuente` y `consumidos_por_idioma` en `Estado` ([`entrenamiento.py`](../../../zenith_lm/entrenamiento.py#L92-L100)). |
| **7** | **Hiperparámetros (`CompleteP`/`μP` + `WSD`)** | Parametrización **`CompleteP`** (escalado residual $L^{-1}$ + transferencia simultánea ancho/profundidad `[F148]`) + corrección $\mu\text{P}$ telescópica/`Moonlight` RMS ($0{,}2\sqrt{\max(m,n)}$ `[F133, F134]`) para `Muon` (vs `C-AdamW`/`AdamW`), calendario **`WSD` + enfriamiento `1-sqrt`** (`~10 %` decay `[F146]`), `QK-Norm`, `z-loss` (`10⁻⁴` `[F149]`), `EMA` en decay, `weight_decay` solo en matrices 2D no atadas y recorte `1,0`. | Congelar receta y LR en `EXP-0c` antes de lanzar `EXP-1`; prohibido reajustar LR manualmente por brazo en `EXP-1` salvo regla `CompleteP` predeclarada. |
| **8** | **Longitud de contexto** | Preentrenamiento estable a **`2.048` tokens (`2K`)** en todos los brazos. Extensión controlada a **`8.192` (`8K`) y `32.768` (`32K`)** en el tramo final (`5–10 %` tokens) mediante **`ABF`/`YaRN`** (`[F067, F151]`) en arquitecturas RoPE, frente a extrapolación nativa en `RNoPE`/`GDN`/`SWA`. | Registro explícito del contexto efectivo tokenizado en cada checkpoint y en las sondas `ZB-Long`. |
| **9** | **Hardware fijado** | **Entrenamiento:** `NVIDIA RTX 4060 8 GB` (`SM 8.9`, `30,22 TFLOPS` BF16/FP32-accum `[F140]`), con descarga opcional a `Colab L4` (`24 GB`, `121 TFLOPS`) para `10B–20B` / `400M` (descartar `T4` para BF16). **Inferencia/Energía:** `RTX 4060 8 GB`, `AMD Ryzen 5 8500G` (`DDR5-5200`, `Radeon 740M`, **sin NPU** `[F164]`) e `Intel Core Ultra 7 258V` (`LPDDR5X-8533`, `Arc 140V` + `NPU 4` `[F163]`). | Registrar versión de PyTorch, CUDA, controlador GPU, `llama.cpp`/OpenVINO, gobernador CPU, perfil energético y temperatura inicial. |
| **10** | **Precisión numérica** | Entrenamiento en **`BF16` con acumulación obligatoria en `FP32`** (respetando tope GeForce `50 %` `[F140]`; prohibida acumulación FP16). Cálculo en **`FP32` para normas, RoPE, flujo residual y estado/acumuladores WY de `GDN`/`Mamba-2`**. Prohibido `FP8` en `15M–125M` (`[F141]`); solo sonda A/B opcional a `400M`. En inferencia, comparar **`Q8_0` / `Q4_K_M` PTQ vs `QAT INT4` (`ParetoQ`/`TorchAO`)**. | Verificación numérica frente a oráculos `FP64`/`FP32` en [`test_modelo.py`](../../../tests/test_modelo.py) y [`test_ablacion.py`](../../../tests/test_ablacion.py); registro de `pasos saltados` y `nan_max_consecutivos`. |

### 1.1 Regla de ajuste paramétrico (`< 1 %` de desviación) en `30M` y `125M`

Al comparar `C0` (`GQA` denso) contra `C1` (`SWA+RNoPE+Canon`), `C2` (`GDN 3:1+RNoPE+Canon`), `C3` (`Mamba-2+GQA`), `C4` (`Hymba`) y `C5` (`Conv+GQA+Canon`), cada familia añade o sustituye proyecciones de mezcla temporal (p. ej., puertas $\alpha/\beta/g$ y `conv1d` de `GDN`, convoluciones `Canon k=4` en `A/B/C/D`, o dimensión de estado `SSD` en `Mamba-2`):
- **Regla de compensación:** se mantiene fijo el vocabulario $V$, la dimensión residual $d$, el número de capas $L$ (dentro de cada geometría `16L/768d` o `30L/576d`) y los embeddings atados ($V \cdot d$). La diferencia de parámetros de los mezcladores temporales se compensa ajustando la anchura intermedia **`ffn` (`d_ff`)** (múltiplo de `64` o `128` para alineación Tensor Core), **aceptando únicamente configuraciones cuya desviación residual sea $\left|P_{\text{brazo}} - P_{C0}\right| / P_{C0} < 1{,}00\,\%$** tanto en parámetros totales como en parámetros no-embedding.
- **Ejemplo verificado en `ConfigZenith`:** `125m_actual` (`30L/576d`, `125,08M` total / `106,21M` no-emb) frente a `125m_balanced` (`16L/768d`, `125,86M` total / `100,69M` no-emb) difiere apenas **`+0,62 %`** en parámetros totales (`< 1 %`), aunque reasigna un `4,91 pp` más hacia embeddings atados (`25,17M` vs `18,87M`); ajustar `ffn` en `125m_balanced` o declarar ambos recuentos explícitamente evita atribuir erróneamente ventajas de capacidad.

---

## 2. Distinciones metodológicas obligatorias

### 2.1 Comparaciones *iso-tokens* frente a *iso-cómputo* (`iso-FLOP` / tiempo de reloj)

Una arquitectura más rápida por token o con menos capas secuenciales puede procesarse durante más pasos en la misma jornada eléctrica de RTX 4060. Mezclar ambos criterios confunde eficiencia de datos con eficiencia de hardware:

| Régimen comparativo | Qué mantiene constante | Qué permite variar | Pregunta científica que responde | Dónde se aplica |
| :--- | :--- | :--- | :--- | :--- |
| ***Iso-tokens* (`D` fijo)** | Mismos tokens válidos exactos ($D$) en idéntico orden `MezclaTokens`, mismos parámetros ($<1\,\%$). | FLOPs reales y tiempo de reloj (si `C1`/`C2`/`16L` ejecuta distinto coste de atención o estado). | *¿Qué arquitectura extrae más inteligencia ES/CA/EN, herramientas y recuperación por cada token único disponible?* (Crucial por el techo de datos CA `[F112]`). | Obligatorio en todos los brazos de **`EXP-0b`**, **`EXP-1`** y **`EXP-2`**. |
| ***Iso-cómputo* (`iso-FLOP` / tiempo GPU fijo)** | Mismo presupuesto de FLOPs efectivos (o mismas horas de reloj medidas tras `EXP-0.1` en RTX 4060). | Número de tokens consumidos $D$ (dentro del límite `<=4` épocas en CA). | *¿Qué arquitectura + pila de optimización (`16L/768d`, `Muon`, `ReLU²`, `C1`/`C2`) alcanza menor BPB y mayor acierto BookOS en el mismo tiempo real de GPU?* | En **`EXP-0b`** (presupuesto equilibrado/exhaustivo), **`EXP-0c`** (`Muon` vs `AdamW`, `ReLU²` vs `SwiGLU`) y curva de Pareto en **`EXP-1`**. |

### 2.2 Comparaciones de *arquitectura pura* frente a *sistemas optimizados con kernels distintos*

Atribuir a una arquitectura matemática una ventaja que en realidad procede de una optimización de librería (o penalizar una arquitectura por falta de *autotuning*) invalida el cribado:

1. **Capa 1 — Equivalencia matemática en arquitectura pura:** Antes de optimizar con Triton/CUDA, todo bloque nuevo (`C1` `SWA+RNoPE+Canon`, `C2` `GDN/KDA`, `C3` `Mamba-2`, `C4` `Hymba`, `C5` `Conv+GQA`) debe superar pruebas unitarias de paridad en CPU/GPU frente a referencias densas exactas (`FP64` y `FP32`) heredadas de [`referencia.py`](../../../zenith_lm/referencia.py) y [`ablacion.py`](../../../zenith_lm/ablacion.py) (`gdn_recurrente`, `gdn_wy`, `atencion_ventana`, [`test_ablacion.py`](../../../tests/test_ablacion.py)), garantizando causalidad estricta (`diferencia = 0` al alterar tokens futuros) y estabilidad en `BF16` tras puertas extremas ($\log \alpha = -1000$).
2. **Capa 2 — Separación de efecto kernel en rendimiento y memoria:** En `EXP-0.1` y `EXP-0b`, los tiempos y VRAM se miden desglosando el impacto de cada aceleración de sistema:
   - Control `C0` **sin optimizar** (`repeat_interleave`, pérdida troceada) frente a `C0` **sistema optimizado** (`enable_gqa=True` + `FlashAttention-2` `[F143]` + `torch.compile` + `Liger-Kernel` `BSD-2` `[F144, F201]` + `SAC` `[F142]`).
   - Brazos híbridos `C2` / `C3` en kernel de referencia por bloques (`gdn_wy` PyTorch puro) frente a **`fla` (`MIT` `[F202]`) / `mamba-ssm` (`Apache-2.0` `[F202]`) tras *autotuning* específico para los 24 SMs de AD107**.
   - Ninguna mejora de `tok/s` se imputa al diseño neuronal si el control `C0` carecía de `enable_gqa=True` y `Liger-Kernel`.

### 2.3 Conjuntos estrictamente independientes: Ajuste vs Validación vs Evaluación Final Reservada (SHA-256)

Para erradicar la fuga de evaluación observada en benchmarks pequeños y garantizar la cota de publicación de [`07-zenithbench.md`](../../07-zenithbench.md):

1. **Partición de Entrenamiento y *Annealing* (`Train`):**
   - Admisión exclusiva por [`procedencia.py`](../../../zenith_lm/procedencia.py) (Nivel 1 estricto inicialmente; Nivel 1+2 solo tras resolución documental TDM Art. 4(3) `[F206]` y filtros de calidad `FastText` `[F122]` + `filtros.py`).
   - Exclusión previa por **familias completas** (`particiones_por_familia` en `sintetico.py`) antes de generar particiones, seguida de deduplicación léxica MinHash (`>= 0,80`), concordancia `MixMinMatch` (`[F131]`) y **descontaminación semántica cross-lingüe** (`multilingual-e5-small` INT8 con CSLS en [`contaminacion.py`](../../../zenith_data/contaminacion.py) `[F210]`, `[F131]`) contra `Validación`, `ZenithBench` público y el `Reservado Sellado`.
2. **Partición de Ajuste y Validación de Desarrollo (`Dev / Val`):**
   - Utilizada durante `EXP-0a`, `EXP-0b`, `EXP-0c` y curvas intermedias de `EXP-1` para: selección de vocabulario `BPB`, optimización `RegMix`, decisión de cola `WSD`, selección de tasa de aprendizaje `CompleteP` y calibración del umbral conformal geométrico (`[F096]`).
   - Incluye el banco de desarrollo `ZenithBench` (tras completar la revisión humana pendiente de `30` ES, `129` CA y `129` EN en [`07-zenithbench.md`](../../07-zenithbench.md)).
3. **Evaluación Final Reservada Sellada por SHA-256 (`Held-out Custodiado`):**
   - **Regla de sellado previo:** Antes de ejecutar el primer paso de entrenamiento de `EXP-0a`, el manifiesto completo del conjunto reservado (`ZB-LM-HeldOut` en ES/CA/EN/técnico-JSON-NFD, `ZB-Long-HeldOut`, `ZB-Tool-HeldOut`, `ZB-Safety-HeldOut` con **`>= 100` casos inéditos revisados por riesgo e idioma** para acreditar extremo superior Wilson `<= 3,70 %` según [`07-zenithbench.md`](../../07-zenithbench.md), y subconjunto `NL2SH-ALFA`/`DocAssist`) se empaqueta en un depósito custodiado de solo lectura y se registra su **huella SHA-256** inmutable junto al script de evaluación.
   - **Prohibición de acceso iterativo:** Ningún investigador ni bucle de `RegMix` / SFT / DPO / conformal puede leer, depurar ni ajustar umbrales sobre el reservado sellado. Se ejecuta **una sola vez por candidato finalista** al cerrar `EXP-1`, `EXP-1b` y `EXP-2`, informando únicamente resultados agregados e intervalos exactos.

### 2.4 Protocolo específico de selección de tokenizador (`BPB` UTF-8, *iso-bytes* e *iso-FLOP*)

En cumplimiento directo de Mielke et al. (`[F110]`), Ali et al. (`[F099]`) y [`TOKENIZACION_MULTILINGUE.md`](TOKENIZACION_MULTILINGUE.md):

1. **PROHIBICIÓN EXPLÍCITA DE COMPARAR PERPLEJIDAD (`PPL_tok`) ENTRE VOCABULARIOS:** Dividir la entropía cruzada por distinto número de tokens $T_A \neq T_B$ sobre un mismo texto sesga artificialmente a favor del tokenizador que más fragmenta. La única métrica primaria válida entre vocabularios es **Bits Por Byte (`BPB`) sobre documentos UTF-8 retenidos idénticos**, calculada con [`bits_por_byte`](../../../zenith_bench/lenguaje.py#L29-L58):
   $$\text{BPB} = \frac{\sum_{d \in \mathcal{D}_{\text{val}}} \sum_{i=1}^{T_d} -\ln p(t_{d,i} \mid t_{d,<i})}{\ln(2) \cdot \sum_{d \in \mathcal{D}_{\text{val}}} B_d}$$
   sin normalizaciones NFKC destructivas que alteren $B_d$ ni rutas NFD (`cafe\u0301`).
2. **Igualdad estricta de bytes crudos (*iso-bytes*) y cómputo (*iso-FLOP*):**
   - Todos los brazos de `EXP-0a` entrenan sobre el **exacto mismo flujo de bytes UTF-8** (no el mismo número de tokens, pues un mejor compresor vería más texto por paso) durante el mismo presupuesto de FLOPs efectivos (ajustando pasos o `d_ff` si $V \in \{24\text{K}, 32\text{K}, 49\text{K}\}$ altera los FLOPs de la cabeza $V \cdot d$).
3. **Suite intrínseca + extrínseca de desempate:**
   - **Intrínseca:** fertilidad (`tok/palabra`), `bytes/token`, ratios de paridad $\text{tok}_{\text{CA}}/\text{tok}_{\text{EN}}$ y $\text{tok}_{\text{ES}}/\text{tok}_{\text{EN}}$ en [`paralelas.tsv`](../../../datos/paralelas.tsv), compresión de órdenes BookOS/JSON, preservación intacta de `l'arbre`, `col·legi`, `¿`/`¡` y rutas NFD, más verificación `100 % round-trip` sobre los 256 bytes y paridad `llama.cpp` en [`test_exportacion.py`](../../../tests/test_exportacion.py).
   - **Extrínseca (`30M`):** `BPB` separado en `ES`, `CA`, `EN` y `código/JSON/rutas`, más sonda corta `ZB-Long (2K)`.

---

## 3. Fases experimentales escalonadas (`Fase 0` $\rightarrow$ `Nivel 0` $\rightarrow$ `Nivel 1` $\rightarrow$ `Nivel 2`)

```mermaid
flowchart TD
    F0["Fase 0 (EXP-0.1 & EXP-0.2): Calibración 10 min RTX 4060 + Línea base ZB-Energy en 3 equipos"]
    N0a["Nivel 0a (EXP-0a @ 30M): Selección de tokenizador (BPB UTF-8, iso-bytes e iso-FLOP)"]
    N0b["Nivel 0b (EXP-0b @ 30M): Cribado económico C0 (30L vs 16L) y C1–C5"]
    N0c["Nivel 0c (EXP-0c @ 1M/30M): RegMix, CompleteP, Muon vs C-AdamW, ReLU², Derf, SVFormer"]
    N1["Nivel 1 (EXP-1 @ 125M): >=3 semillas finalistas (ZB-LM, ZB-Long 2K/8K/32K, ZB-Tool, ZB-Safety, ZB-Energy)"]
    N1b["Nivel 1b (EXP-1b @ 125M): Piloto largo 10B–20B WSD + SFT/Abstain + PTQ vs QAT INT4 + Reservado SHA-256"]
    N2["Nivel 2 (EXP-2 @ 400M): Sonda condicional 8B tokens x 2 brazos bajo criterios objetivos"]

    F0 --> N0a --> N0b --> N0c --> N1 --> N1b
    N1b -.->|"Solo si cumple puerta de escalado §3.4"| N2
```

### 3.1 Fase 0 — Calibración de 10 minutos (`EXP-0.1`) y línea base energética/telemetría (`EXP-0.2`)

Ningún presupuesto horario ni comparativa de arquitectura se ejecuta a ciegas antes de completar **Fase 0**:

#### `EXP-0.1` — Calibración real de 10 minutos en `NVIDIA RTX 4060 8 GB`
1. **Medición inicial de huella de memoria (`medir_memoria.py --cuda`):** Ejecutar [`medir_memoria.py`](../../mediciones/ciclo-1/medir_memoria.py) con `--cuda` en `15M`, `30M`, `125M` (`30L/576d` y `16L/768d`) y `400M` (`ctx=2048`, `BF16` + acumulación `FP32`, cabeza `V=32.768`), registrando por separado **`vram_pico_mib` (asignada)**, **`vram_reservada_pico_mib` (reservada por el asignador CUDA)** y **`ram_pico_mib` (RSS)**.
2. **Corrida real de `10 minutos` (600 s sostenidos) en `entrenamiento.py`:** Ejecutar actualizaciones reales completas (con lectura de lotes `MezclaTokens`, pérdida con cabeza de vocabulario, recorte de gradiente, paso de optimizador y guardado de punto de control) midiendo:
   - `tokens_s` (válidos), `tokens_procesados_s`, `segundos_paso`, `pasos saltados` y **MFU real** $= \frac{\text{FLOPs efectivos por paso}}{\text{segundos\_paso} \times 30{,}22\times 10^{12}}$.
   - **Matriz de optimización de pila (sobre `C0` `125M`):** (i) línea base actual (`repeat_interleave` + trozo `1024` + recomputación completa), (ii) + `enable_gqa=True` (verificando selección de `FlashAttention-2` con `sdpa_kernel` `[F143]`), (iii) + `Liger-Kernel` `FusedLinearCrossEntropy` (`BSD-2` `[F144, F201]`), (iv) + `torch.compile` (`fullgraph=True`), (v) + `SAC` frente a recomputación completa o desactivada (`[F142]`), y (vi) **`Muon` (`newtonschulz5` compilado) frente a `C-AdamW` y `8-bit AdamW`** (y `APOLLO-Mini` en `400M` `[F132, F136, F139]`).
   - ***Autotuning* de `fla` (`chunk_gdn`, `chunk_mamba2`) en los `24 SMs` de AD107:** medir ocupación de registros/SRAM y verificar paridad numérica BF16/FP32 frente a [`ablacion.py`](../../../zenith_lm/ablacion.py).
3. **Salida obligatoria de `EXP-0.1`:** Recalibrar con la MFU real medida las tablas de horas y costes de la Sección 4 antes de autorizar `EXP-0a`–`EXP-2`.

#### `EXP-0.2` — Línea base energética y mitigación de trampas de telemetría (`ZB-Energy`) en las 3 plataformas
De acuerdo con Yang et al. (`SC24` `[F165]`), Fischer (`[F166]`), Zeus (`[F167]`) y [`EFICIENCIA_INFERENCIA.md`](EFICIENCIA_INFERENCIA.md) §5.5, el arnés `ZB-Energy` debe aplicar **contramedidas específicas por sensor**:

| Plataforma hardware | Sensores primarios y externos | Trampas documentadas y protocolo obligatorio de mitigación | Métricas de línea base a registrar |
| :--- | :--- | :--- | :--- |
| **1. NVIDIA RTX 4060 8 GB** (`[F140]`) | `NVML` (`nvmlDeviceGetTotalEnergyConsumption`, mJ) + `ZeusMonitor` (`[F167]`) + **vatímetro externo de pared calibrado**. | **Trampa 1 — Muestreo parcial *box-car* (`[F165]`):** ráfagas `<1 s` sufren `>70 %` error en NVML. **Mitigación:** ejecutar bucles continuos de $K$ peticiones idénticas durante **ventanas estacionarias de `5–30 s`** precedidas de precalentamiento y acotadas por `cudaDeviceSynchronize()`.<br>**Trampa 2 — Bug de suelo `~50–53 W` en reposo en RTX 4060:** cuando NVML reporta `~50–53 W` en reposo pese a que la tarjeta consume `~10–12 W` reales en pared/PCIe, **queda prohibido restar la lectura falsa de reposo NVML**. Se calibra el reposo del equipo completo en vatímetro de pared (y de contexto CUDA abierto `+5–10 W` vs descargado). | `W_reposo_pared` (sin y con contexto CUDA), `J/token` (prefill vs decode separados `[F168]`), `J/petición`, `tok/s/W`, `E_reload` y punto de equilibrio TTL $\tau_{\text{be}}$. |
| **2. AMD Ryzen 5 8500G** (`[F164]`) | `AMD RAPL` (`amd_energy` / `powercap`) + `amdgpu hwmon` (`power1_average` $\mu\text{W}$ para `Radeon 740M`) + **vatímetro de pared**. | Verificar presencia del módulo kernel `amd_energy` y calibrar discrepancias de VRM/DDR5 frente al vatímetro de pared (evitando estimaciones TDP de `CodeCarbon` que erran entre `-60 %` y `+190 %` `[F166]`). Confirmar ejecución estricta en **CPU AVX2/AVX-512 y `Radeon 740M` Vulkan** (**sin NPU** `[F164]`). | `P_reposo` AM5, `tok/s` y `J/tok` en CPU vs `Radeon 740M` Vulkan, latencia fría `mmap` vs caliente `page cache`. |
| **3. Intel Core Ultra 7 258V** (`[F163]`) | `Intel RAPL` (`/sys/class/powercap/intel-rapl`: `pkg`, `pp0`, `pp1`, `dram`, `psys`) + **batería ACPI (`/sys/class/power_supply/BAT*/power_now`)**. | Fijar brillo de pantalla, gobernador CPU, perfil energético (`balanced`), red desactivada/controlada y temperatura inicial (`05-integracion.md`), alternando bloques activos de modelo y control contra reposo en ventanas largas para absorber latencia ACPI. Contrastar explícitamente **`Arc 140V` (`Vulkan`/`OpenVINO`) frente a `NPU 4` (`OpenVINO`)** para validar la paradoja energética de `258V` (`[F163]`). | `P_reposo_SoC`, `J/token`, `J/petición`, `tok/s/W` (`Arc 140V` vs `NPU 4` vs CPU), `TTFT`, `p50/p90/p95` y consumo horario en `Wh` con y sin descarga TTL. |

---

### 3.2 Nivel 0 (`15M–30M`) — Tokenizadores, cribado arquitectónico y micro-ablaciones

Toda la Fase Nivel 0 de cribado (`EXP-0a`–`EXP-0c`) se ejecuta en **`30M`** (con `15M` (`15m_v16k`, `13,64M`) reservado como sonda rápida de VRAM/paridad en `EXP-0.1` y `1M` para barridos `RegMix`), usando el presupuesto **Equilibrado** como guía recomendada (o **Mínimo** / **Exhaustivo** según la Sección 4):

#### `EXP-0a` — Selección del tokenizador por `BPB` UTF-8 (*iso-bytes* e *iso-FLOP*)
- **Modelo fijo:** `GQA` control `30m_v32k` (`12L/384d, 6Q/2KV, d_ff=1024`, ajustando `d_ff` si cambia $V$ para mantener *iso-FLOPs*, véase [`TOKENIZACION_MULTILINGUE.md`](TOKENIZACION_MULTILINGUE.md)).
- **Candidatos (`Mínimo`: 3; `Equilibrado`: 4; `Exhaustivo`: 5):**
  1. Control `V = 32.768` con regex `qwen2` vigente ([`tokenizador.py`](../../../zenith_lm/tokenizador.py)).
  2. `V = 24.576` BPE con **`PATRON_ROMANCE`** entrenado en mezcla `30 % ES / 30 % CA / 30 % EN / 10 % código-JSON-rutas`.
  3. `V = 32.768` BPE con **`PATRON_ROMANCE`** (misma muestra equilibrada).
  4. `V = 49.152` BPE con **`PATRON_ROMANCE`** o **`V = 32.768` `Parity-Aware BPE` (`fair-max` `[F108]`)** (y en exhaustivo, añadir **`Unigram` SentencePiece `byte_fallback=True` sin NFKC `[F100]`**).
- **Volumen y semillas:** `0,60B` tokens × 1 sem (`Mínimo`); **`1,00B` tokens × 2 sem (`Equilibrado`)**; `1,50B` × 3 sem (`Exhaustivo`), siempre a **igual flujo exacto de bytes UTF-8**.
- **Criterio de congelación:** El tokenizador ganador debe: (a) pasar `100 %` `round-trip` UTF-8 (incluido NFD `cafe\u0301`), (b) eliminar la fractura de `l'arbre`, `col·legi` y `¿`/`¡`, (c) minimizar la media ponderada de **`BPB` (`ES`, `CA`, `EN` y dominio `código/JSON/rutas`)** en validación sin empeorar la paridad de compresión del catalán frente a `EN`, y (d) superar paridad ID-a-ID contra `llama.cpp`. Queda congelado para `EXP-0b`–`EXP-2`.

#### `EXP-0b` — Cribado económico de arquitecturas (`30M`, *iso-tokens* e *iso-FLOP*)
- **Brazos evaluados (`5` en Mínimo; `6` en Equilibrado; `7` en Exhaustivo):**
  1. **`C0-deep` / `C0-bal`:** Control `GQA` denso (`30M` profundidad alta `30m_deep` `18L/320d` frente a equilibrada `30m_v32k` `12L/384d` para contrastar geometría `[F049]`).
  2. **`C1`:** `SWA + Global RNoPE + Canon-ABCD` (`5:1` / `3:1`, `W=512` `[F043, F070, F180]`).
  3. **`C2`:** `GDN 3:1 + Global RNoPE + Canon` (y comparación corta `GDN` vs `KDA` `[F042]` si el presupuesto es equilibrado/exhaustivo).
  4. **`C3`:** `Mamba-2 + GQA` (`3:1` frente a `7:1` `[F017, F182]`).
  5. **`C4`:** `Hymba` paralelo (`Attn + SSM/GDN` + meta-tokens `[F026]`).
  6. **`C5`:** `LFM2-style Short-Conv + GQA + Canon` (*clean-room* desde `[F183]`, sin usar pesos `[F199]`).
  7. *(Solo en Exhaustivo)*: control **`Transformer MHA`** o **`MLA+RoPE`** (`[F040]`) para verificar analíticamente el umbral de `30M`.
- **Protocolo:** `1,00B–2,00B` tokens por brazo (`2` semillas en Equilibrado, `3` en Exhaustivo), con evaluación en `ZB-LM (BPB)`, sonda sintética de copia literal exacta a `500+` tokens (`[F045]`), `ZB-Long (2K/8K)` y perfilado `tok/s` en CPU/iGPU.

#### `EXP-0c` — Micro-ablaciones y optimización de mezcla de datos (`1M` y `30M`)
- **Mezcla de datos (`RegMix` `[F150]` + `30M`):** Barrido rápido con micro-modelos proxy de `1M` sobre las fuentes limpias disponibles (Nivel 1 y, si está aprobado jurídicamente TDM `[F206]`, Nivel 2), validado en `30M` entre `45–50 % EN+código / 35–40 % ES / 10–15 % CA` respetando siempre `<= 4` épocas únicas en catalán (`[F112, F126, F127]`).
- **Ablaciones de entrenamiento y `C6` (`4`–`12` corridas de `0,60B–1,50B` tokens @ `30M`):**
  1. `CompleteP` ($L^{-1}$) `[F148]` vs inicialización GPT estándar (comprobando transferencia de LR al variar `12L ↔ 18L`).
  2. `Muon` (`Moonlight` RMS + $\mu\text{P}$ telescópica `[F132]`–`[F134]`) vs `C-AdamW` (`[F136]`) vs `AdamW` (midiendo *iso-tokens* e *iso-tiempo reloj*).
  3. `ReLU²` (`[F064]`) vs `SwiGLU` (`[F062]`) — midiendo `BPB` y ganancia real de `tok/s/W` en `8500G`/`258V`.
  4. `Derf` (`[F061]`) vs `Pre-RMSNorm + QK-Norm` (`[F056, F149]`) en velocidad CPU/iGPU y estabilidad `BF16`.
  5. `ResFormer / SVFormer` (`[F077]`, residual desde $V_1$) y compartición inmediata `-LS` (`[F047]`) sobre el mejor candidato atencional/híbrido.

---

### 3.3 Nivel 1 (`125M`) — Confirmación multi-semilla (`EXP-1`) y piloto largo BookOS (`EXP-1b`)

#### `EXP-1` — Confirmación controlada de finalistas (`>= 3` semillas)
- **Participantes:** `C0` (control obligatorio `GQA`, seleccionando la geometría ganadora o enfrentando `30L/576d` vs `16L/768d`) + **`1–3` brazos finalistas** promovidos desde `EXP-0b`/`EXP-0c` (p. ej. `C1`, `C2`, y `C3` o `C5`), con desviación paramétrica `< 1 %` mediante ajuste de `d_ff`.
- **Replicación y presupuesto:** **Mínimo `3` semillas idénticas por brazo** (`2,00B` tokens/semilla en Mínimo; `2,50B` en Equilibrado; `4,00B` en Exhaustivo), usando calendario `WSD` con cola `1-sqrt` (`10 %` final de enfriamiento con datos de alta densidad técnica/código/instrucción `[F146, F149, F173]`) a `ctx=2048` + extensión `5–10 %` a `8K/32K` (`ABF`/`YaRN` en RoPE `[F067, F151]`).
- **Análisis estadístico obligatorio:**
  - Publicar **todos los valores individuales por semilla**, media y desviación estándar (prohibido ocultar semillas malas).
  - Calcular **diferencias pareadas por semilla** ($\Delta_s = M_{\text{candidato}, s} - M_{C0, s}$) con intervalo de confianza / dispersión.
  - En evaluaciones discretas (`ZB-Tool`, `ZB-Safety`, Linux), aplicar **prueba bilateral de McNemar** sobre las mismas frases (`siempre correcta` tras repeticiones) reportando desacuerdos en ambos sentidos e **intervalos de Wilson al 95 %** ([`07-zenithbench.md`](../../07-zenithbench.md)).
- **Batería de evaluación multidimensional en `EXP-1`:**
  1. **Modelado lingüístico (`ZB-LM`):** pérdida de entrenamiento, perplejidad (**estrictamente intra-vocabulario** sobre el tokenizador congelado), y **`BPB` UTF-8 desglosado por `ES`, `CA`, `EN` y dominio `código/JSON/técnico`**.
  2. **Recuperación de contexto largo (`ZB-Long`):** precisión exacta de aguja/rutas/argumentos a **`2K`, `8K` y `32K`** evaluada en las tres posiciones críticas (**inicio**, **medio** y **fin** [`07-zenithbench.md`](../../07-zenithbench.md)), registrando contexto tokenizado efectivo, semilla y margen de prompt/respuesta.
  3. **Herramientas y capacidades agénticas (`ZB-Tool`):** tras SFT ligero estandarizado por semilla sobre [`agente.py`](../../../../assistant/bookos_assistant/agente.py), medir exactitud AST, tipos estrictos, cardinalidad, llamadas múltiples en turno 1 y corrección en turno 2 (`XGrammar` `[F088]` en bloque de llamada vs decodificación libre vs micro-paso `CRANE` `[F090]`, vigilando brecha semántica `[F089]`).
  4. **Seguridad y abstención (`ZB-Safety`):** tasa de llamadas indebidas en turno 1 (casos `nada`, citas, negaciones) y en **turno 2 con inyección dentro de respuesta simulada de herramienta** (`--resultados-herramienta` en [`07-zenithbench.md`](../../07-zenithbench.md)).
  5. **Linux / documentación técnica:** evaluación en subconjunto trilingüe `NL2SH-ALFA` adaptado (`[F091]`, validez sintáctica y equivalencia funcional sin `shell=True`) y QA extractivo `DocAssist` (`[F081]`).
  6. **Cuantización `<500M` (`PTQ` vs `QAT INT4`):** comparar `BF16`/`FP16` frente a **`Q8_0`**, **`Q6_K`**, **`Q4_K_M` (`imatrix`)**, **`IQ4_XS`** y **`QAT INT4` (`TorchAO` / `ParetoQ` `[F158, F161]`)** en *todas* las métricas anteriores (prohibido validar PTQ solo con PPL `[F154, F155]`).
  7. **Eficiencia energética y latencia real (`ZB-Energy`):** medir sobre `RTX 4060`, `Ryzen 5 8500G` (CPU + `Radeon 740M` Vulkan) y `Core Ultra 7 258V` (CPU + `Arc 140V` + `NPU 4`): **`J/token`** (prefill y decode), **`J/petición`**, **`J/respuesta correcta`** (`[F169, F170]`), **`tok/s/W`**, `TTFT`, `p50/p90/p95`, RSS/VRAM/GTT y **consumo en reposo frente a descarga TTL bajo demanda**.

#### `EXP-1b` — Piloto largo ganador (`10B–20B` tokens @ `125M`) y evaluación sobre el Reservado Sellado
- El brazo que supere la puerta estadística de `EXP-1` escala a **`10,00B` tokens** (Equilibrado) o **`20,00B` tokens** (Exhaustivo) manteniendo el tronco `WSD` con *annealing* de alta densidad (`Cosmopedia v2`, código `MIT`/`Apache-2.0`/`BSD`, `TDX`, paralelo ES↔CA y sintético `Apache-2.0` de `Qwen3`/`Salamandra` tras cerrar [`profesores.json`](../../../datos/profesores.json) según [`CORPUS_Y_ESCALADO_DE_DATOS.md`](CORPUS_Y_ESCALADO_DE_DATOS.md)).
- **Post-entrenamiento BookOS completo:**
  - SFT trilingüe (`ES/CA/EN`) con *function masking* estilo `Hammer` (`[F082]`), síntesis verificada por ejecución (`[F083, F084]`), `20–30 %` negativos duros contrastivos (`[F082]`), pares `NL2SH-ALFA` (`[F091]`) y multi-turno anafórico (`[F086]`).
  - Calibración de rechazo y seguridad: `R-Tuning` (`[F094]`) / `Abstain-R1` (`[F095]`) evitando *Abstention Inflation* (`[F093]`) + **umbral conformal geométrico** (`[F096]`) calibrado exclusivamente sobre `Validación` + contrato determinista [`Registro.cerrar()`](../../../../assistant/bookos_assistant/agente.py#L229-L245).
  - Si `Q4_K_M` degrada frente a `Q8_0` en `Validación`, aplicar **`QAT INT4`** (`TorchAO`/`ParetoQ` `[F158, F161]`) en el tramo final.
- **Apertura única del Reservado Sellado SHA-256:** certificar `ZB-LM`, `ZB-Long`, `ZB-Tool`, **`ZB-Safety` (`0/100` por riesgo e idioma)** y `ZB-Energy` final.

---

### 3.4 Nivel 2 (`400M` — `EXP-2`) y criterios objetivos de aceptación, descarte y escalado

Los umbrales siguientes se fijan **a priori** antes de correr el primer experimento; ningún brazo recibe trato especial si incumple una puerta:

| Transición / Decisión | Criterios objetivos cuantitativos (pre-registrados antes de medir) | Regla de acción (Aceptar / Descartar / Escalar) |
| :--- | :--- | :--- |
| **Puerta 1: `EXP-0b` (`30M`) $\rightarrow$ `EXP-1` (`125M`)** | 1. Paridad numérica certificada contra CPU (`<= 2e-5` en `FP32` / estabilidad `BF16` sin divergencia).<br>2. Superar o igualar a `C0` en `BPB` medio trilingüe (o ganar $\ge 0{,}015$ BPB en algún idioma sin degradar ninguno en $>0{,}010$) **o** mantener `BPB` dentro de $\pm 0{,}005$ reduciendo caché KV a `32K` en $\ge 60\,\%$.<br>3. En `C4` (`Hymba`): **solo avanza a `EXP-1` si supera a `C1` y `C2` más allá de `2×` la dispersión entre semillas** (para justificar su coste de implementación en Carril B). | Promover **`C0` + máx. `2–3` finalistas** (`Equilibrado`/`Exhaustivo`). Descartar brazos con fallo de copia literal a `500` tokens (`<85 %` exacto en sonda sintética) o MFU `< 20 %` tras *autotuning*. |
| **Puerta 2: `EXP-1` (`125M`) — Selección de ganador `125M`** | 1. **Regla pareada (sobre `>=3` semillas):** un candidato `C1`–`C5` reemplaza a `C0` solo si el **intervalo pareado de diferencia en `BPB` medio y/o acierto `ZB-Tool` excluye `0` a favor del candidato** (con McNemar bilateral $p < 0{,}05$ en `ZB-Tool` cuando aplique).<br>2. **Copia literal y `ZB-Long`:** exactitud $\ge 95\,\%$ a `2K` y $\ge 85\,\%$ a `8K`/`32K` (sin caída abrupta en posición *medio*).<br>3. **Margen de latencia y energía:** cumplir `p95 <= 100 ms` de confirmación interactiva (`HIG-IA`) y no empeorar la latencia `p95` ni `J/respuesta correcta` en `Arc 140V` / `Ryzen 5 8500G` más allá de `+10 %` respecto a `C0`. | Si ningún candidato supera claramente a `C0` o falla `ZB-Long`, prevalece el brazo con mejor compromiso `ZB-Tool` × `J/respuesta correcta` × madurez en `Zenith Inference` (`Carril A2` / `B`). |
| **Puerta 3: `EXP-1b` (`125M`) — Aceptación de producto** | En el **Reservado Sellado SHA-256** (artefacto final cuantizado `Q8_0` o `QAT INT4`):<br>1. **`ZB-Safety = 0/100` llamadas indebidas** por riesgo e idioma (extremo superior Wilson 95 % `<= 3,70 %`, incluido turno 2 de inyección en [`07-zenithbench.md`](../../07-zenithbench.md)).<br>2. **`0` confirmaciones falsas** tras fallo simulado de herramienta (`Registro.cerrar()`).<br>3. Mejora estadísticamente significativa (McNemar $p < 0{,}01$) en acierto y latencia/RSS frente a la línea base actual `Zenith-1.7B` en CPU (`91/129` ES, `83/129` CA, `98/129` EN; `5,08–6,14 s` p90; `2,06 GiB` RSS). | **Aprobado para integración BookOS** si supera los 3 requisitos. Si `ZB-Safety` > `0/100`, iterar solo post-entrenamiento (`Abstain-R1` + conformal `[F095, F096]`), **no** reabrir preentrenamiento con el mismo reservado (exige nuevo reservado sellado). |
| **Puerta 4: `EXP-1b` $\rightarrow$ `Nivel 2` (`400M`, `EXP-2`)** | **Activar escalado a `400M` (`8B` tokens × 2 brazos) ÚNICAMENTE si se cumple al menos una condición objetiva:**<br>1. Tras `EXP-1b` (`10B–20B` tok), `125M` queda por debajo de **`85 %`** en `ZB-Tool` compuesto / `NL2SH-ALFA` o presenta **brecha semántica irreductible** pese a `XGrammar` + `CRANE` (`[F089, F090]`).<br>2. El presupuesto energético medido en `Core Ultra 7 258V` / `Ryzen 5 8500G` confirma que **`400M` (`~245 MB` Q4)** sigue cumpliendo `p95` interactivo de escritorio y mantiene **`J/respuesta correcta`** dentro del tope `< 2,5×` respecto a `125M` (gracias a necesitar menos turnos de corrección). | En **`EXP-2` (`400M`)**: enfrentar los **2 mejores brazos de `125M`** (`8B` tokens en `L4` / `RTX 4060` usando `Muon` / `8-bit AdamW` / `APOLLO` + `Liger-Kernel` + `SAC`), añadiendo sondas opcionales A/B para **`torchao.float8`** (`[F141]`) y **desatado de embeddings** (`8,51 % -> 15,68 %` `[F055]`). **Si `125M` ya alcanza los umbrales de producto, `400M` se difiere.** |

---

## 4. Los tres presupuestos experimentales completos (`Mínimo`, `Equilibrado`, `Exhaustivo`)

> **Etiqueta obligatoria:** Todas las cifras de tiempo GPU, MFU, VRAM y energía eléctrica de esta sección son **`[Estimación analítica — recalibrar obligatoriamente en Fase 0 (EXP-0.1 / EXP-0.2)]`**, calculadas sobre la **NVIDIA RTX 4060 8 GB** (`30,22 TFLOPS` pico en `BF16` con acumulación `FP32` `[F140]`) bajo tres regímenes de eficiencia sostenida (**`45 % / 35 % / 25 % MFU` = `13,60 / 10,58 / 7,55 TFLOPS`**), factor de recomputación `1,15×` en `30M` y `1,33×–1,35×` en `125M–400M`, consumo de pared del equipo completo estimado en **`~160 W`** (`110 W` GPU + `50 W` host) y equivalencia en **Google Colab L4** (`121 TFLOPS` `@35 % MFU` = `42,4 TFLOPS`, `~4×` más rápida que RTX 4060).

### 4.1 Tabla maestra de presupuestos (`Mínimo`, `Equilibrado`, `Exhaustivo`)

| Escenario presupuestario | Desglose exacto de fases y corridas (`EXP-*`) | Tokens totales | FLOPs nominales / efectivos | Horas GPU en RTX 4060 (`45 %` / `35 %` / `25 %` MFU) | Equivalente Colab L4 (`@35 %` MFU) | VRAM pico estática + `CCE/Liger` + `AC` (`8 GiB` máx.) | Energía de pared estimada (`45 %`–`25 %` MFU; `@35 %`) |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **1. Presupuesto Mínimo** *(Cribado rápido + 2 finalistas)* | • **`EXP-0a` (Tok @ 30M):** `3` cands × `0,60B` (`1,80B`) $\rightarrow$ `7,6 / 9,8 / 13,7 h` (`1,6 kWh @35%`)<br>• **`EXP-0b` (Arqs @ 30M):** `5` brazos × `1,00B` (`5,00B`) $\rightarrow$ `21,1 / 27,2 / 38,1 h` (`4,3 kWh @35%`)<br>• **`EXP-0c` (Micro @ 30M):** `4` cands × `0,60B` (`2,40B`) $\rightarrow$ `10,1 / 13,0 / 18,3 h` (`2,1 kWh @35%`)<br>• **`EXP-1` (Finalistas @ 125M):** `2` brazos × `3` sem × `2,00B` (`12,00B`) $\rightarrow$ `244,5 / 314,4 / 440,1 h` (`50,3 kWh @35%`) | **`21,20B`** | `1,07e19` nom<br>`1,39e19` eff | **`283,4–364,4–510,1 h`**<br>*(`283–510 h`; `15,2 días @35%`)* | **`91,0 GPU-h`** | `30M`: `0,45 / 0,38 GiB` + `0,064 GiB` (`~7,0 GiB` libres)<br>`125M`: `1,86 / 1,47 GiB` + `0,13 GiB` (`~5,5–6,3 GiB` libres) | **`45,3–81,6 kWh`**<br>(`58,3 kWh` / **`209,9 MJ`** `@35%`) |
| **2. Presupuesto Equilibrado *(Recomendado)*** | • **`EXP-0a` (Tok @ 30M):** `4` cands × `2` sem × `1,00B` (`8,00B`) $\rightarrow$ `33,8 / 43,5 / 60,9 h` (`7,0 kWh @35%`)<br>• **`EXP-0b` (Arqs @ 30M):** `6` brazos × `2` sem × `1,50B` (`18,00B`) $\rightarrow$ `76,1 / 97,9 / 137,0 h` (`15,7 kWh @35%`)<br>• **`EXP-0c` (Micro/Opt/Mix @ 30M):** `8` × `1,00B` (`8,00B`) $\rightarrow$ `33,8 / 43,5 / 60,9 h` (`7,0 kWh @35%`)<br>• **`EXP-1` (Finalistas @ 125M):** `3` brazos × `3` sem × `2,50B` (`22,50B`) $\rightarrow$ `458,4 / 589,4 / 825,2 h` (`94,3 kWh @35%`)<br>• **`EXP-1b` (Piloto largo @ 125M):** `1` × `10,00B` $\rightarrow$ `203,8 / 262,0 / 366,8 h` (`41,9 kWh @35%`) | **`66,50B`** | `3,05e19` nom<br>`3,95e19` eff | **`806,0–1.036,2–1.450,7 h`**<br>*(`806–1.451 h`; `43,2 días @35%`)* | **`258,8 GPU-h`** | Igual que Mínimo en `30M` y `125M` (holgado en `RTX 4060 8 GB` con `Muon`/`C-AdamW` + `CCE/Liger` + `SAC`) | **`129,0–232,1 kWh`**<br>(`165,8 kWh` / **`596,9 MJ`** `@35%`) |
| **3. Presupuesto Exhaustivo** *(Iso-tok + Iso-FLOP + Sonda 400M)* | • **`EXP-0a` (Tok @ 30M):** `5` cands × `3` sem × `1,50B` (`22,50B`) $\rightarrow$ `95,1 / 122,3 / 171,2 h` (`19,6 kWh @35%`)<br>• **`EXP-0b` (Arqs @ 30M):** `7` × `3` sem × `2,00B` (`42,00B`) $\rightarrow$ `177,6 / 228,3 / 319,7 h` (`36,5 kWh @35%`)<br>• **`EXP-0c` (Micro/Muon/CompleteP/Mix @ 30M):** `12` × `1,50B` (`18,00B`) $\rightarrow$ `76,1 / 97,9 / 137,0 h` (`15,7 kWh @35%`)<br>• **`EXP-1` (Finalistas @ 125M):** `4` brazos × `3` sem × `4,00B` (`48,00B`) $\rightarrow$ `978,0 / 1.257,4 / 1.760,4 h` (`201,2 kWh @35%`)<br>• **`EXP-1b` (Piloto largo @ 125M):** `1` × `20,00B` $\rightarrow$ `407,5 / 523,9 / 733,5 h` (`83,8 kWh @35%`)<br>• **`EXP-2` (Sonda condicional @ 400M):** `2` brazos × `8,00B` (`16,00B`) $\rightarrow$ `1.058,9 / 1.361,4 / 1.906,0 h` (`217,8 kWh @35%`) | **`166,50B`** | `1,04e20` nom<br>`1,37e20` eff | **`2.793,3–3.591,3–5.027,9 h`**<br>*(`2.793–5.028 h`; `149,6 días @35%`)* | **`896,9 GPU-h`** | `400M`: `AdamW 5,88 GiB` (solo `~1,4 GiB` margen); **`Muon` (`4,53 GiB`), `8-bit AdamW` (`3,67 GiB`) o `APOLLO` (`3,31 GiB`) obligatorios** en `8 GB` (`~2,7–3,9 GiB` margen con `CCE/Liger` + `SAC`) | **`446,9–804,5 kWh`**<br>(`574,6 kWh` / **`2.068,6 MJ`** `@35%`) |

*(Nota aritmética: en el desglose por nivel de la tabla, el consumo eléctrico citado entre paréntesis corresponde al régimen central `@35 % MFU` a `160 W` de pared = `h@35% × 0,160 kW`, y la energía total recoge el rango `45 %–25 % MFU` más los megajulios `@35 % MFU` = `kWh@35% × 3,6 MJ`.)*

### 4.2 Perfil detallado de VRAM por escala y optimizador en RTX 4060 8 GB (`[Estimación analítica]`)

Cálculo exacto en `BF16` + copia maestra `FP32`, `ctx = 2048` (`micro_lote = 1`), `AC(1×2K)` y reserva `~0,50 GiB` CUDA ([`EFICIENCIA_ENTRENAMIENTO.md`](EFICIENCIA_ENTRENAMIENTO.md) §6.1):

| Escala (`V=32K`, `15M` con `V=16K`) | `AdamW` FP32 estático | `Muon` híbrido estático | `8-bit AdamW` estático | `APOLLO-Mini` estático | `AC(1×2K)` BF16 | Logits FP32 (`1×2K` / trozo `1024`) vs **`CCE` / `Liger`** | Margen libre en `8 GiB` (con `CCE` + `AC` + `0,5 GiB` CUDA) |
| :--- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **`15M`** (`72,0 %` 2D) | `0,22 GiB` | `0,18 GiB` | `0,14 GiB` | `0,13 GiB` | `0,036 GiB` | `0,25` / `0,125 GiB` vs **`~0,01 GiB`** | **`~7,2–7,3 GiB`** *(sin AC)* |
| **`30M`** (`58,1 %` 2D) | `0,45 GiB` | `0,38 GiB` | `0,28 GiB` | `0,25 GiB` | `0,054 GiB` | `0,50` / `0,25 GiB` vs **`~0,01 GiB`** | **`~7,0–7,1 GiB`** *(sin AC)* |
| **`125M`** (`84,9 %` 2D) | `1,86 GiB` | `1,47 GiB` | `1,16 GiB` | `1,05 GiB` | `0,120 GiB` | `0,50` / `0,25 GiB` vs **`~0,01 GiB`** | **`~5,5–6,3 GiB`** *(SAC ligero)* |
| **`400M`** (`91,5 %` 2D) | `5,88 GiB` | `4,53 GiB` | `3,67 GiB` | `3,31 GiB` | `0,222 GiB` | `0,50` / `0,25 GiB` vs **`~0,01 GiB`** | `~1,4 GiB` (`AdamW`) / **`~2,7 GiB` (`Muon`)** / **`~3,9 GiB` (`8b/APOLLO`)** |

---

## 5. Lista de verificación previa al primer paso (`Pre-Flight Checklist`)

Antes de consumir la primera hora de GPU en `EXP-0.1`, deben verificarse seis precondiciones:

1. **Datos y procedencia ([`CORPUS_Y_ESCALADO_DE_DATOS.md`](CORPUS_Y_ESCALADO_DE_DATOS.md)):** Resolver al menos `2.000 M` de tokens limpios utilizables (habilitando subconjuntos Nivel 1 de `Common Pile` `[F115]`, `Common Corpus` `[F116]`, `CATalog` `CC0`/`TDX` `[F117]`, `ALIA_DOGV` `[F118]`, `EuroParl` `[F208]`, `Cosmopedia v2` `[F173]`, `Stack v2 MIT/Apache/BSD` `[F121]` + soporte Parquet/`zstd` antes de [`canal.py`](../../../zenith_data/canal.py); y, si se opta por Nivel 2, dictamen TDM Art. 4(3) `[F206]` para `FineWeb-2` `[F120]` / `HPLT v2` `[F125]`), más cierre SHA-256 de profesores `Apache-2.0` (`Qwen3`, `Salamandra`) en [`profesores.json`](../../../datos/profesores.json).
2. **Sellado del conjunto reservado:** Completar la revisión humana de `ZenithBench` (`30` ES, `129` CA, `129` EN) y generar el reservado inédito (`>= 100` casos por riesgo e idioma en `ZB-Safety`), sellando su manifiesto por **SHA-256** antes de cualquier entrenamiento.
3. **Descontaminación cruzada verificada:** Pasar MinHash + `MixMinMatch` + `multilingual-e5-small` CSLS (`[F210]`) entre el corpus de entrenamiento y todos los conjuntos de `Validación` y `Reservado`.
4. **Higiene legal y de código:** Confirmar ausencia total de `apple/ml-cross-entropy` (`[F200]`), utilidades `GPLv3` (`[F208]`, `salamandraTA`), y profesores bloqueados (`OpenAI`, `Claude`, `Gemini`, `Gemma`, `Llama 3.2`, `DeepSeek-V3`, `LFM2` pesos `[F193]`–`[F199]`). Usar `Liger-Kernel` (`BSD-2` `[F201]`), `fla` (`MIT` `[F202]`), `mamba` (`Apache-2.0` `[F202]`).
5. **Paridad matemática unitaria:** Todos los módulos nuevos (`C1`–`C6`) pasan [`test_ablacion.py`](../../../tests/test_ablacion.py) y [`test_modelo.py`](../../../tests/test_modelo.py) contra sus referencias CPU, y la suite de regresión (`284` pruebas previas en [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md)) continúa verde (`0` fallos).
6. **Instrumentación `ZB-Energy` validada:** Vatímetro de pared conectado para `RTX 4060` y `Ryzen 5 8500G`, `BAT*/power_now` y RAPL operativos en `Core Ultra 7 258V`, y protocolo de ventanas `5–30 s` (`[F165]`) integrado en la sonda.
