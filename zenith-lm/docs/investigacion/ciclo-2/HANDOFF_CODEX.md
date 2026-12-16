# Handoff de Ingeniería para Codex — Ciclo 2 de Zenith LM

> **Propósito:** Especificación técnica accionable, ordenada por fases (`Fase 0` $\rightarrow$ `Nivel 0` $\rightarrow$ `Nivel 1` $\rightarrow$ `Zenith Inference`), para implementar las extensiones de código, datos, telemetría y exportación del Ciclo 2 **tras recibir autorización explícita**. Ninguna modificación de código ni entrenamiento largo debe lanzarse antes de superar las puertas unitarias y de Fase 0 aquí descritas.
>
> **Referencias vinculantes:** [`PLAN_EXPERIMENTAL.md`](PLAN_EXPERIMENTAL.md), [`RECOMENDACIONES.md`](RECOMENDACIONES.md), [`LICENCIAS_Y_RIESGOS.md`](LICENCIAS_Y_RIESGOS.md) y [`FUENTES.md`](FUENTES.md) (`[F001]`–`[F210]`).

---

## 1. Contexto exacto heredado (línea base verificada)

De acuerdo con [`ESTADO_ACTUAL.md`](ESTADO_ACTUAL.md) y la inspección directa de `zenith-lm/`:

- **Revisión base:** `HEAD 11b690d4780f9f830cae784a647c83e19a6e9716` (*`mejoras a la 2`*), árbol de trabajo limpio (`git status --short` vacío).
- **Entorno verificado en CPU:** `zenith-lm/.venv` con Python `3.14.10`, `torch 2.15.0+cpu`, `numpy 2.5.3`, `tokenizers 0.23.3`, `onnxruntime 1.31.1`, `CUDA disponible: false` en el equipo de auditoría CPU.
- **Suite de regresión verde al cierre del Ciclo 1.1:** **`284` pruebas superadas + `1` omisión esperada por CUDA** (`96/97` en [`tests/`](../../../tests/) con `test_humo_cuda` omitida + `188/188` en [`assistant/tests/`](../../../../assistant/tests/)).
- **Estado real de los módulos críticos:**
  - [`zenith_lm/modelo.py`](../../../zenith_lm/modelo.py) y [`zenith_lm/configuracion.py`](../../../zenith_lm/configuracion.py): implementan **únicamente** un Transformer `GQA` denso (`qwen3`) con `Pre-RMSNorm`, `QK-Norm`, `RoPE` NeoX ($\theta=10^6$), `SwiGLU` y embeddings atados (`presets`: `125m` = `576/30/9/3/64/1536`, `125.081.664` params; `400m` = `1024/32/16/4/64/2816`, `394.335.232` params). Usa `k.repeat_interleave(grupos, dim=1)` en lugar de `enable_gqa=True`, carece de `torch.compile`, `Liger-Kernel`, `SAC`, `Canon`, `SWA`, `NoPE`, `GDN` o `Mamba-2`, y calcula pérdida troceada (`trozo=1024`).
  - [`zenith_lm/ablacion.py`](../../../zenith_lm/ablacion.py): contiene **solo tres funciones matemáticas densas aisladas en CPU** (`gdn_recurrente`, `gdn_wy`, `atencion_ventana`) probadas frente a paridad FP64/FP32 en [`tests/test_ablacion.py`](../../../tests/test_ablacion.py) (incluida corrección ante cancelación `-1000` en `gdn_wy`). No forman capas `nn.Module`, carecen de proyecciones, `conv1d` causal, norma de salida, exportación GGUF y kernels CUDA/Triton (`fla`).
  - [`zenith_lm/entrenamiento.py`](../../../zenith_lm/entrenamiento.py), [`lotes.py`](../../../zenith_lm/lotes.py) y [`punto_control.py`](../../../zenith_lm/punto_control.py): `AdamW` + calentamiento lineal y coseno, acumulación exacta por suma sobre objetivos válidos (`etiquetas != IGNORAR`), `uint16` determinista en `MezclaTokens`/`ConjuntoTokens`, checkpoints atómicos con SHA-256 y `weights_only=True`. Sin `Muon`, `C-AdamW`, `8-bit AdamW`, `APOLLO`, `WSD/1-sqrt` ni `CompleteP`.
  - [`zenith_lm/tokenizador.py`](../../../zenith_lm/tokenizador.py) y [`exportar_gguf.py`](../../../zenith_lm/exportar_gguf.py): BPE ByteLevel reversible con regex `qwen2` (que fractura `l'arbre`, `col·legi`, `¿`/`¡` y suelda `\u0301` NFD) y exportador GGUF v3 FP32 para `general.architecture = "qwen3"`, `tokenizer.ggml.pre = "qwen2"`.
  - [`zenith_data/canal.py`](../../../zenith_data/canal.py) y [`datos/fuentes.json`](../../../datos/fuentes.json): `Canal` solo lee `jsonl`, `jsonl.gz` y texto plano (sin `Parquet`/`zstd`). De `21` fuentes, solo `5` son leíbles, quedando apenas `10.797` B (`2.430` tokens BPE) de inglés limpio (`carpentries-shell-en`); en [`datos/profesores.json`](../../../datos/profesores.json), `qwen35-4b`, `qwen35-9b` y `salamandra-7b` siguen `pendiente`.
  - [`zenith_bench/`](../../../zenith_bench/): `ZB-Tool`, `ZB-Safety`, `ZB-LM` (`bits_por_byte`) y `ZB-Long` implementados en CPU/HTTP; faltan sensores energéticos Linux `ZB-Energy`, cierre de revisión humana (`30` ES, `129` CA, `129` EN) y el **Reservado Sellado SHA-256** (`>=100` casos inéditos por riesgo e idioma).
  - Motor externo: `../zenith-inference` (`0.2.1`, Rust, externo a este repo; nota: [`inference/Cargo.toml`](../../../../inference/Cargo.toml) dentro de `bookos-ai` es `bookos-battery-predict`, no el motor LLM).

---

## 2. Especificaciones técnicas módulo por módulo (ordenadas por fases)

### Fase 0 — Calibración de 10 minutos (`EXP-0.1`) y telemetría `ZB-Energy` (`EXP-0.2`)

#### 2.1 `zenith_lm/modelo.py` y `zenith_lm/configuracion.py` (optimizaciones sin alterar paridad)
Objetivo: acelerar el control `C0` en `RTX 4060 8 GB` (`SM 8.9`, `BF16` con acumulación `FP32` `[F140]`) manteniendo **paridad matemática bit-a-bit / `<= 2e-5`** frente a [`referencia.py`](../../../zenith_lm/referencia.py) y sin romper las pruebas existentes de `ZenithModelo`.

1. **Sustitución de `repeat_interleave` por `enable_gqa=True` (`[F143]`):**
   - En [`ZenithModelo._bloque`](../../../zenith_lm/modelo.py#L121-L125), sustituir `k.repeat_interleave(grupos, dim=1)` y `v.repeat_interleave(grupos, dim=1)` por `F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)` (manteniendo una vía de respaldo solo si algún entorno/backend lo exige o verificando en PyTorch `2.15.0` que `torch.nn.attention.sdpa_kernel` selecciona `FlashAttention` y **no** cae silenciosamente al backend `Math` en `SM 8.9`).
   - Actualizar/parametrizar [`_activaciones_por_token_y_capa`](../../../zenith_lm/configuracion.py#L73-L78) sin invalidar la prueba `test_tablas_de_documentacion` en [`tests/test_modelo.py`](../../../tests/test_modelo.py#L33-L36) (que exige que `tabla_memoria()` y `tabla_computo()` coincidan literalmente con `03-zenith-lm.md` y `04-entrenamiento-y-datos.md`).
2. **Entropía cruzada lineal fusionada con `Liger-Kernel` (`BSD-2-Clause` `[F144, F201]`):**
   - Añadir ruta opcional en [`ZenithModelo.suma_perdida`](../../../zenith_lm/modelo.py#L148-L168) (p. ej. `perdida_fusionada: bool = False` o método de backend en `ConfigEntrenamiento`) usando `LigerFusedLinearCrossEntropyLoss` (`BSD-2` `[F201]`), implementando la formulación matemática sin materializar logits de `[F145]`.
   - **PROHIBICIÓN ABSOLUTA (`[F200]`):** **NUNCA** importar, copiar ni empaquetar código del repositorio **`apple/ml-cross-entropy`**.
   - **Invariante obligatoria:** conservar exactamente `reduction="sum"` sobre objetivos válidos (`etiquetas != IGNORAR`) y dividir cada microlote por el total global `validos` del paso en `Entrenador.paso` (soporte `z-loss` `10⁻⁴` `[F149]` integrado en la cabeza sin materializar `[B·T, V]`).
3. **Recomputación selectiva (`SAC` `[F142]`) y `torch.compile`:**
   - Ampliar el control binario `recomputar: bool` hacia modos configurables (`"ninguna"`, `"selectiva"`, `"completa"`), preservando el comportamiento por defecto `False`/`True` actual para compatibilidad con configuraciones existentes (`cuda-4060-125m.json`, `diminuto-cpu.json`).
   - Añadir bandera opcional `compilar: bool = False` en `ConfigEntrenamiento` aplicando `torch.compile(..., fullgraph=True)` cuando la arquitectura tenga formas estáticas (`mode="reduce-overhead"` en `15M–30M`), validado junto a `checkpoint(..., use_reentrant=False)`.

#### 2.2 `zenith_bench/` y arnés `ZB-Energy` (`EXP-0.2`)
Objetivo: construir el módulo de telemetría energética real (p. ej. `zenith_bench/energia.py` + comando CLI integrado) para `RTX 4060 8 GB`, `AMD Ryzen 5 8500G` e `Intel Core Ultra 7 258V`:

1. **Lectores de sensores nativos en Linux:**
   - **Intel Core Ultra 7 258V (`[F163]`):** leer contadores `/sys/class/powercap/intel-rapl*` (`pkg`, `pp0`, `pp1`, `dram`, `psys`) en $\mu\text{J}$ y batería ACPI `/sys/class/power_supply/BAT*/power_now` en $\mu\text{W}$ / `energy_now` en $\mu\text{Wh}$. Registrar brillo de pantalla, gobernador CPU, perfil energético (`balanced`/`performance`), red y temperatura inicial (`05-integracion.md`).
   - **AMD Ryzen 5 8500G (`[F164]`):** detectar y leer `AMD RAPL` (`amd_energy` / `powercap`) y `amdgpu hwmon` (`/sys/class/drm/card*/device/hwmon/hwmon*/power1_average` para `Radeon 740M`). **Prohibido** asumir o instanciar backend NPU en `8500G` (el silicio Phoenix 2 no tiene NPU `[F164]`).
   - **NVIDIA RTX 4060 8 GB (`[F140]`):** usar `pynvml` (`nvmlDeviceGetTotalEnergyConsumption` en mJ acumulados) y/o `ZeusMonitor` (`[F167]`), además de campo obligatorio en el JSON de informe para lectura calibrada de **vatímetro externo de pared**.
2. **Reglas metodológicas innegociables del arnés:**
   - **Ventanas estacionarias obligatorias de `5–30 s` (`Yang et al., SC24 [F165]`):** ejecutar bucles continuos de $K$ peticiones idénticas precedidos de precalentamiento y acotados por `torch.cuda.synchronize()` / sincronización HTTP en el motor; **prohibido** reportar energía de una sola petición `<1 s` con `nvidia-smi`.
   - **Prohibición de basal falsa NVML en RTX 4060:** cuando `NVML` devuelva `~50–53 W` en reposo sin carga, marcar la lectura de reposo NVML como inválida y **no** restarla; exigir basal de pared (`~10–12 W` reales) y medir explícitamente la diferencia entre contexto CUDA abierto (`+5–10 W`) y descarga TTL.
   - **Prohibición de estimaciones por TDP (`CodeCarbon` `[F166]`):** nunca rellenar energía estimada por TDP como si fuera medida.
   - **Separación de fases y métricas:** registrar `J/token` (*prefill* y *decode* separados `[F168]`), `J/petición`, **`J/respuesta correcta`** (`[F169, F170]`), `tok/s/W = tok/s ÷ (P_activo - P_reposo)`, `TTFT`, `p50/p90/p95`, `E_reload` y $\tau_{\text{be}}$ en las 3 plataformas.

#### 2.3 Calibración `EXP-0.1` en `RTX 4060`
- Ejecutar [`docs/mediciones/ciclo-1/medir_memoria.py`](../../mediciones/ciclo-1/medir_memoria.py) con `--cuda` (ampliándolo si procede a `ctx=2048` y presets `15M/30M/125M/400M` con `Liger-Kernel`/`Muon`/`8-bit`/`APOLLO`) y una corrida sostenida de **10 minutos (`600 s`)** registrando `vram_pico_mib`, `vram_reservada_pico_mib`, `ram_pico_mib`, `tokens_s`, `tokens_procesados_s`, `saltados` y **MFU real** sobre `30,22 TFLOPS` (`[F140]`), más *autotuning* `fla` (`chunk_gdn`, `chunk_mamba2`) en los `24 SMs` de AD107.

---

### Nivel 0 — Tokenizador (`EXP-0a`), Datos (`CORPUS`) y Bloques/Optimizadores (`EXP-0b` / `EXP-0c`)

#### 2.4 `zenith_lm/tokenizador.py` (`EXP-0a`)
1. **Incorporación de `PATRON_ROMANCE` sin romper `qwen2` existente:**
   - Añadir la constante `PATRON_ROMANCE` verificada en [`TOKENIZACION_MULTILINGUE.md`](TOKENIZACION_MULTILINGUE.md) §3.3:
     ```python
     PATRON_ROMANCE = (
         r"(?i:'ls|'ns|'re|'ve|'ll|'s|'t|'m|'d|'l|'n"
         r"|’ls|’ns|’re|’ve|’ll|’s|’t|’m|’d|’l|’n)"
         r"|(?i: ?(?:[ldnsmt]['’])(?!(?:[stmd]|re|ve|ll)\b))"
         r"| ?(?:[lL]\u00B7[lL]|\p{L}\p{M}*)+"
         r"|\p{N}"
         r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
         r"|\s*[\r\n]+|\s+(?!\S)|\s+"
     )
     ```
   - Exponer parámetro explícito `patron: str = "qwen2"` en [`entrenar`](../../../zenith_lm/tokenizador.py#L21) y guardar/registrar el perfil empleado en el artefacto junto a su SHA-256 (sin alterar la firma por defecto para mantener compatibilidad con [`tests/test_exportacion.py`](../../../tests/test_exportacion.py)).
   - Mantener intactos `ESPECIALES` (`0..31`), `initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet())`, tope `vocabulario <= 65535` (`uint16` en [`lotes.py`](../../../zenith_lm/lotes.py)), verificación SHA-256 (`_ruta_huella`) y `encode_special_tokens = True` (recordando usar `parse_special=false` sobre entradas de usuario en runtime).
2. **Soporte experimental en arnés `EXP-0a`:**
   - Permitir construir los candidatos `V ∈ {24.576, 32.768, 49.152}` con `PATRON_ROMANCE`, variante **`Parity-Aware BPE`** (`fair-max` `[F108]`) y variante **`Unigram` (`SentencePiece` `Apache-2.0` `[F204]` con `byte_fallback=True` y normalización `identity`, jamás `nmt_nfkc` `[F100]`)**.
   - El arnés `EXP-0a` debe garantizar muestreo uniforme de entrenamiento del tokenizador (`~30 % ES / 30 % CA / 30 % EN / 10 % código-JSON-rutas`), entrenamiento del LM `30M` sobre **idéntico flujo de bytes UTF-8 (*iso-bytes*)** e *iso-FLOP*, y evaluación exclusivamente por **`BPB` UTF-8** ([`bits_por_byte`](../../../zenith_bench/lenguaje.py)) sin NFKC.

#### 2.5 `zenith_data/` (Ingesta streaming, curación, descontaminación y profesores)
1. **Lector streaming `Parquet` / `zstd` previo a [`canal.py`](../../../zenith_data/canal.py):**
   - Añadir utilidades streaming (p. ej. `leer_parquet`, `leer_jsonl_zst` mediante `pyarrow`/`zstandard`) manteniendo inalterados `leer_jsonl`, `leer_jsonl_gz`, `leer_texto`, la puerta [`exigir_leible`](../../../zenith_lm/procedencia.py#L79-L83) y la transacción atómica SQLite de [`Canal`](../../../zenith_data/canal.py#L73).
   - Implementar adaptadores específicos de ingesta y filtrado legal estricto:
     - **`Common Pile v0.1`** `[F115]` y **`Common Corpus`** `[F116]`: filtrar por documento a `PD`/`CC0`/`CC-BY-4.0`/`MIT`/`Apache-2.0`/`BSD` y propagar `atribucion`.
     - **`The Stack v2`** `[F121]`: filtrar **obligatoriamente por metadatos SWHID** exclusivamente a repositorios `MIT`, `Apache-2.0` y `BSD`, respetando lista *opt-out* y rechazando repositorios *unlicensed*.
     - **`CATalog`** `[F117]`: leer `licenses.json` para admitir **solo** lotes `CC0-1.0` (`DOGC`, `DOGV`, `Les Corts`, `BOUA`, `Parlament`) y `CC-BY-4.0` no-web (`TDX`), excluyendo `NC`, `SA` y `DSA` y separando lotes de rastreo web (`OSCAR`/`MaCoCu`) hacia la política Nivel 2.
     - **`ALIA_DOGV`** `[F118]`, **`EuroParl`** `[F208]` (excluyendo `© External source`) y **`Cosmopedia v2`** (`Apache-2.0` `[F173]`).
     - **`FineWeb-2`** `[F120]`, **`FineWeb-Edu`** `[F119]`, **`HPLT v2.0`** `[F125]` y **`DCLM`** `[F122]`: implementar la ingesta detrás de bandera explícita de política Nivel 2 (`web_rastreada` TDM Art. 4(3) `[F206]`), permaneciendo bloqueada por defecto en [`procedencia.py`](../../../zenith_lm/procedencia.py) hasta autorización expresa.
2. **Filtrado de calidad y deduplicación a gran escala:**
   - Entrenar e integrar un clasificador **`FastText` ligero trilingüe estilo `DCLM`** (`[F122]`) acoplado con las reglas de [`filtros.py`](../../../zenith_data/filtros.py) (`analizar_idioma`, `anonimizar`, preservando UTF-8/NFD exacto en rutas y JSON).
   - Escalar [`similitud.py`](../../../zenith_data/similitud.py) con pre-deduplicación LSH por cubetas en memoria y cruce **`MixMinMatch`** (`[F131]`) para fusionar corpus web sin saturar transacciones unitarias de SQLite, más filtro semántico cross-lingüe por lotes validados/índice ANN sobre [`semantico.py`](../../../zenith_data/semantico.py) (`CodificadorE5`, `multilingual-e5-small` INT8 `MIT` `[F210]`) y [`contaminacion.py`](../../../zenith_data/contaminacion.py) (`CSLS`) ejecutado **antes** de entrenar el tokenizador y los modelos.
3. **Sellado del Reservado y cierre de [`datos/profesores.json`](../../../datos/profesores.json):**
   - Aplicar [`particiones_por_familia`](../../../zenith_data/sintetico.py#L98-L104) y generar el manifiesto inmutable del conjunto reservado (`ZB-LM-HeldOut`, `ZB-Long-HeldOut`, `ZB-Tool-HeldOut`, `ZB-Safety-HeldOut` con `>=100` casos inéditos revisados por riesgo e idioma) con su **huella SHA-256 custodiada** antes de lanzar `EXP-0a`.
   - Resolver revisión inmutable, SHA-256 de GGUF local y `salidas_autorizadas: true` en `profesores.json` únicamente para profesores **`Apache-2.0`/`MIT`** (`Qwen3`/`Qwen3.5`, `Salamandra 7B Instruct`, `DeepSeek-R1`), manteniendo `OpenAI`/`Claude`/`Gemini` en `rechazada`.

#### 2.6 `zenith_lm/modelo.py` y `zenith_lm/configuracion.py` (arquitecturas modulares `C0–C6` y `CompleteP`)
Objetivo: soportar `C1`–`C6` de forma limpia y modular sin alterar la clase ni los nombres de tensores de `ZenithModelo` estándar (`qwen3`) cuando se instancian presets heredados.

1. **Extensión de `ConfigZenith` (con valores por defecto retrocompatibles):**
   - Añadir campos opcionales con valores por defecto idénticos al modelo vigente (de modo que `ConfigZenith(576, 30, 9, 3, 64, 1536, 32768)` siga produciendo exactamente los mismos tensores y `parametros() == 125_081_664`):
     - `arquitectura`: `"gqa"` (`C0`), `"swa_rnope_canon"` (`C1`), `"gdn_hibrido"` (`C2`), `"mamba2_hibrido"` (`C3`), `"hymba_paralelo"` (`C4`), `"conv_gqa_canon"` (`C5`).
     - `patron_capas`: tupla explícita por capa o ratio (`5:1`, `3:1`, `7:1`), `ventana_swa: int | None` (`W=512`), `capas_nope: tuple[int, ...]`, `canon_sitios: tuple[str, ...]` (`"A"`, `"B"`, `"C"`, `"D"`, `k=4`), `variante_gdn`: `"gdn"` | `"kda"`, `activacion`: `"swiglu"` | `"relu2"`, `norma`: `"rmsnorm"` | `"zero_centered_rmsnorm"` | `"derf"`, `svformer: bool = False`, `compartir_adyacentes: bool = False` (`-LS`), `mla_dim_latente: int | None = None`, `mla_dim_rope: int | None = None`, `completep: bool = False`.
   - Añadir presets nuevos de Ciclo 2 sin tocar `PRESETS["125m"]` ni `PRESETS["400m"]`: `15m_v16k` (`13,64M`), `30m_v32k` (`31,47M`), `30m_deep` (`30,41M`), `125m_balanced` (`16L/768d/12Q/4KV/2048`, `125,86M`), más calculador exacto de parámetros y caché KV/estado para cada variante `C1–C6`, garantizando `< 1,00 %` de desviación paramétrica respecto a `C0` ajustando `ffn`.
2. **Implementación modular de los bloques `C1`–`C6`:**
   - **Bloque `Canon` (`k=4` `[F043, F045]`):** convolución causal *depthwise* 1D (`groups=canales`, relleno izquierdo `k-1=3` para causalidad estricta, residual opcional), con estado de inferencia incremental de últimos `3·canales` elementos en `FP32`.
   - **Bloque `SWA` + `RNoPE` (`C1`, `[F070]`):** capas locales usando `F.scaled_dot_product_attention` con máscara causal de ventana `W=512` (y paridad con [`atencion_ventana`](../../../zenith_lm/ablacion.py#L49-L61)) + `RoPE`; capas globales omitiendo `rotar()` (`NoPE`) conservando `QK-Norm` (`rms` en `FP32`).
   - **Bloque `GDN` / `KDA` (`C2`, `[F028, F042, F177]`):** envolver las ecuaciones de [`gdn_recurrente` y `gdn_wy`](../../../zenith_lm/ablacion.py#L7-L46) en un `nn.Module` con proyecciones `q/k/v/alpha/beta/g`, `conv1d` causal `k=4`, norma L2 de `q/k`, `o_norm * silu(g)` y `Zero-Centered RMSNorm` opcional. En CUDA, despachar kernels Triton de **`flash-linear-attention` (`fla`, `MIT` `[F202]`)** autotuneados para AD107 (`24 SMs`); en CPU/test, despachar `gdn_wy` / `gdn_recurrente` en `FP32`/`FP64`.
   - **Bloque `Mamba-2` (`C3`, `[F017, F182]`):** integrar bloque SSD de `mamba-ssm` (`Apache-2.0` § 3 `[F202]`) con referencia densa CPU para pruebas de paridad, combinado `3:1` o `7:1` con GQA.
   - **Bloque `Hymba` (`C4`, `[F026]`):** ramas paralelas Atención + GDN/Mamba-2 en la misma capa sobre entrada normalizada, *meta-tokens* aprendibles y compartición opcional de KV entre capas.
   - **Bloque `Short-Conv + GQA + Canon` (`C5`, *clean-room* `[F183]`):** escrito **100 % desde cero** a partir de las ecuaciones públicas del informe técnico `[F183]` (convolución corta causal con doble compuerta multiplicativa + `6/16` capas GQA + `Canon`). **PROHIBIDO copiar código ni pesos de `LFM2` (`[F199]`).**
   - **Micro-ablaciones `C6` y `CompleteP` (`[F148]`):** soporte de `ReLU²` (`F.relu(F.linear(h, w_up)).square()` eliminando `ffn_gate`), `Derf` ($\text{erf}(\alpha x + s)$ `[F061]`), `SVFormer` (residual desde $V_1$ `[F077]`), `-LS` (`[F047]`), `MLA+RoPE` en capas globales `125M` (`[F040]`), y escalado residual **`L^{-1}`** en `reiniciar()` + reglas de inicialización/LR por capa cuando `completep=True`.

#### 2.7 `zenith_lm/entrenamiento.py` (y `punto_control.py` / `lotes.py`)
1. **Optimizadores en `ConfigEntrenamiento` (`optimizador: "adamw" | "c_adamw" | "muon" | "adamw_8bit" | "apollo_mini"`):**
   - **`Muon` (`[F132]`–`[F134]`):** particionar parámetros automáticamente: matrices ocultas 2D (`ndim >= 2` y fuera de `token_embd.weight` / `lm_head`) van a `Muon` (momento Nesterov + `newtonschulz5` en `BF16` compilable + `weight_decay` desacoplado + escalado RMS `0,2 * sqrt(max(m, n))` + corrección $\mu\text{P}$ telescópica opcional); parámetros 1D (`norm`, `Derf`, etc.) y `token_embd.weight` permanecen en `AdamW` con sus grupos de `weight_decay`.
   - **`C-AdamW` (`[F136]`):** implementar enmascarado cauteloso $\text{signo}(g) == \text{signo}(m)$ con cero VRAM extra.
   - **`8-bit AdamW` (`torchao` `BSD-3` `[F204]`) y `APOLLO-Mini` (`[F139]`):** habilitar para `EXP-2` (`400M` en `RTX 4060 8 GB`).
2. **Planificador `WSD + 1-sqrt` (`[F146]`):**
   - Añadir `planificador: "coseno" | "wsd"` (preservando `"coseno"` por defecto). En `"wsd"`: calentamiento lineal (`calentamiento` pasos) $\rightarrow$ meseta constante a `cfg.lr` $\rightarrow$ cola de enfriamiento `1 - sqrt(t)` en los últimos `pasos_enfriamiento` (~`10 %`). Permitir arrancar una bifurcación de enfriamiento limpia desde un checkpoint de la meseta estable (`--bifurcar-enfriamiento`).
3. **Estabilización y contexto progresivo:**
   - Añadir `z_loss_peso: float = 0.0` (`1e-4` en Ciclo 2 `[F149]`), `EMA` opcional sobre los pesos durante la fase de enfriamiento, y script/opción de extensión `2K -> 8K -> 32K` (`ABF` subiendo `theta` + interpolación `YaRN` `[F067, F151]` para brazos RoPE).
   - **Invariante crítica en `punto_control.py` / `restaurar()`:** serializar estados de *ambos* optimizadores cuando se usa el par `Muon + AdamW` (y de `EMA` si está activa) manteniendo `weights_only=True`, verificación SHA-256, `huella_datos`, `huella_muestras` y `huella_pesos` idéntica al reanudar en otro proceso.

---

### Nivel 1 (`EXP-1` / `EXP-1b`) — Post-entrenamiento BookOS, Cuantización QAT y Evaluación Completa

#### 2.8 `zenith_data/sintetico.py` y `zenith_bench/`
1. **Generación SFT BookOS y calibración de abstención:**
   - Ampliar [`sintetico.py`](../../../zenith_data/sintetico.py) con el generador de datos SFT trilingüe (`ES/CA/EN`) usando profesores locales `Apache-2.0`/`MIT` validados (`Qwen3`, `Salamandra`): *function masking* estilo **`Hammer`** (`[F082]`), `20–30 %` negativos duros contrastivos (citas, negaciones, herramientas inexistentes, parámetros faltantes), llamadas paralelas múltiples en turno 1, corrección en turno 2 (`[F086]`), pares **`NL2SH-ALFA`** (`[F091]`, sin `shell=True`) y ajuste de rechazo calibrado **`R-Tuning` / `Abstain-R1`** (`[F094, F095]`) evitando *Abstention Inflation* (`[F093]`).
2. **Módulo de abstención conformal y decodificación restringida:**
   - Implementar calibrador conformal geométrico (`[F096]`) calibrado **exclusivamente sobre el conjunto de Validación** (jamás sobre el Reservado) para transformar logits de baja confianza en petición de aclaración o abstención segura antes de emitir llamada.
   - Integrar soporte en el arnés de evaluación para **`XGrammar`** (`[F088]`) restringiendo **únicamente** el bloque de llamada a herramienta, permitiendo evaluar la variante con micro-paso previo estilo **`CRANE`** (`[F090]`) y medir la brecha semántica (`[F089]`).
3. **Flujo `QAT INT4` (`TorchAO` / `ParetoQ` `[F158, F161]`):**
   - Añadir fase opcional de entrenamiento consciente de cuantización `INT4` (`torchao` `BSD-3` `[F204]` y cuantizador elástico estilo `ParetoQ` `[F158]`) en el tramo final de SFT para el candidato ganador `125M`/`400M` si `Q4_K_M` PTQ degrada `ZB-Tool`, `ZB-Safety` o `ZB-Long`.

---

### Fase de Despliegue — `zenith_lm/exportar_gguf.py` y puente a `../zenith-inference`

#### 2.9 Separación explícita en **Carril A** y **Carril B**
1. **Carril A (`llama.cpp` *upstream* actualizado + `exportar_gguf.py`):**
   - **Actualización de motor en `../zenith-inference`:** migrar de `llama.cpp 39febd2ad` a **`llama.cpp` *upstream* (`MIT` `[F162]`)**, habilitando soporte nativo para `SWA+NoPE` (`--swa-full`), `GDN 3:1` (`qwen35.cpp`), `Mamba-2+GQA` (`granitehybrid`), `LFM2`, `MLA` (`deepseek2.cpp`) y backends CPU (`AVX2`/`AVX-512`/`KleidiAI`), `CUDA`, `Vulkan` (`ggml-vulkan` para `Arc 140V` + `Radeon 740M`) y `OpenVINO` (`ggml-openvino` para `NPU 4`).
   - **Sincronización del pretokenizador (`ADR-004`):** registrar el perfil `"zenith-romance"` en `src/llama-vocab.cpp` coincidente bit a bit con `PATRON_ROMANCE`, emitir `"tokenizer.ggml.pre": "zenith-romance"` (o `"qwen2"` en modelos de control) en [`exportar_gguf.py`](../../../zenith_lm/exportar_gguf.py#L65), y validar paridad total en [`tests/test_exportacion.py`](../../../tests/test_exportacion.py).
   - **Extensión ligera `ggml` para `Canon` ($k=4$) / `C1` / `C2`:** si el ganador de `EXP-1` incluye `Canon`, añadir operador causal `ggml-conv1d` (`k=4`) en CPU/CUDA/Vulkan (~200–400 LOC) y su mapeo de tensores en `exportar_gguf.py`, además de soporte para cuantización `Q8_0`/`Q4_K_M` (`imatrix`) y emisión automática del archivo `NOTICE` con todas las atribuciones (`CC-BY-4.0`, UE, `MIT`, `BSD-2/3`, `Apache-2.0`).
2. **Carril B (prototipo nativo Rust en `../zenith-inference`):**
   - **Cuándo activarlo:** obligatorio únicamente si **`C4` (`Hymba`)** gana `EXP-0b`/`EXP-1`, si se decide adoptar **`ParetoQ 2–3 bit`** (`<50 MB`, complementado con `ExecuTorch` `BSD-3` `[F158, F203]`), o si se persigue independencia total frente a `llama.cpp` mediante **`Burn + CubeCL`** (seleccionando explícitamente la opción **`Apache-2.0`** de su licencia dual por la cláusula § 3 de patentes `[F203]`) y/o **`OpenVINO`** (`Apache-2.0` para `Arc 140V` / `NPU 4` `[F203]`).
   - **Reglas de integración BookOS (`05-integracion.md`):** mantener `parse_special=false` en toda entrada externa, compactación determinista sincronizada, **`XGrammar`** solo en el bloque de llamada, **`enable_thinking=False`** por defecto, y **gestión energética TTL**: descarga obligatoria del contexto CUDA/GPU tras inactividad (`<= 30–120 s` según $\tau_{\text{be}} \approx 0{,}05\text{–}0{,}4\text{ s}$) manteniendo `mmap` en *page cache* caliente de CPU. Resolver explícitamente antes de distribuir el régimen de licencia de `../zenith-inference` frente a `LicenseRef-BookOS` ([`LICENCIAS_Y_RIESGOS.md`](LICENCIAS_Y_RIESGOS.md) §6.2).

---

## 3. Pruebas unitarias y puertas de regresión obligatorias (antes de entrenar)

Ningún experimento (`EXP-0a`–`EXP-2`) puede lanzarse hasta que todas las pruebas siguientes estén implementadas y en verde:

1. **Mantenimiento íntegro de la suite actual (`284+` pruebas):**
   - Las `96` pruebas CPU existentes en [`tests/`](../../../tests/) (`test_humo_cuda` debe pasar también al ejecutarse en la `RTX 4060`) y las `188` pruebas en [`assistant/tests/`](../../../../assistant/tests/) deben permanecer al **100 % en verde** sin degradar el comportamiento retroactivo de `ZenithModelo`, `ConfigZenith` o `tokenizador.py` (`qwen2`).
2. **Paridad matemática `FP64`/`FP32` y estabilidad `BF16` de cada módulo nuevo:**
   - **Bloque `GDN` / `KDA` (`C2`):** paridad de `nn.Module` (`gdn_wy` y kernel Triton `fla`) frente a [`gdn_recurrente`](../../../zenith_lm/ablacion.py#L7-L22) en `FP64` (`atol <= 1e-11`), `FP32` (`atol <= 2e-5` / `2e-6`) y `BF16` acotada, incluyendo **prueba explícita tras puertas extremas ($\log \alpha = -1000$, $\beta \in \{0, 1\}$)** y equivalencia de gradientes `autograd` en todas las proyecciones y estado.
   - **Bloques `SWA+RNoPE` (`C1`), `Canon` ($k=4$), `Mamba-2` (`C3`), `Hymba` (`C4`), `Short-Conv` (`C5`), `ReLU²`/`Derf`/`SVFormer`/`MLA+RoPE` (`C6`):** paridad contra oráculos densos paso-a-paso en `FP64`/`FP32` y equivalencia de sufijo con estado/búfer circular cacheado frente a prefill completo.
   - **`enable_gqa=True` + `Liger-Kernel` (`FusedLinearCrossEntropy`):** paridad exacta de logits, pérdida y gradientes frente a `repeat_interleave` y `_suma_ce` en `FP32`/`BF16`, verificando selección de `FlashAttention-2` en `RTX 4060`.
3. **Causalidad estricta:**
   - Para todo módulo nuevo (`Canon`, `SWA`, `RNoPE`, `GDN`, `Mamba-2`, `Hymba`, `Short-Conv`, `SVFormer`), mutar cualquier token futuro $t' > t$ en `(B, T)` debe arrojar **`diferencia exacta == 0,0`** en los logits y estados ocultos de todas las posiciones $\le t$.
4. **Reversibilidad byte-a-byte y paridad de exportación (`PATRON_ROMANCE`):**
   - `100 % round-trip` exacto sobre los 256 bytes `chr(0)..chr(255)`, rutas NFD (`"cafe\u0301"`), catalán (`"l'arbre"`, `"l’arbre"`, `"porta'l"`, `"dóna'ls"`, `"col·legi"`, `"L·L"`), castellano (`"¿Qué"`, `"¡Hola"`), JSON y delimitadores literales (`<|im_start|>` con `parse_special=false`), más paridad exacta de `tokens` y `logprobs` (`atol=1e-3`) contra `llama-server` actualizado en [`tests/test_exportacion.py`](../../../tests/test_exportacion.py).
5. **Suma exacta de pérdida en acumulación con `IGNORAR`:**
   - Verificar que `Entrenador.paso` con `Liger-Kernel` + `z-loss` produce gradientes equivalentes entre `micro_lote=4, acumulacion=1` y `micro_lote=1, acumulacion=4` cuando cada microlote contiene distinta fracción de tokens enmascarados (`IGNORAR = -100`), incluido un microlote totalmente enmascarado (`validos == 0` en ese microlote).
6. **Reanudación bit-a-bit entre procesos independientes:**
   - Probar en subprocesos separados que `Entrenador.guardar()` + `Entrenador.restaurar()` reproducen exactamente la misma `huella_pesos`, trayectoria de pérdida, `Muon`+`AdamW` estados, `WSD`/`1-sqrt` tasa de aprendizaje y estados RNG tanto en CPU como en CUDA (`RTX 4060`).
7. **Procedencia, deduplicación y sellado SHA-256:**
   - Verificar que [`procedencia.exigir_leible`](../../../zenith_lm/procedencia.py#L79-L83) bloquea `Wikipedia`, `-NC`, `-SA`, `The Stack v2` *unlicensed* y `web_rastreada` sin permiso; que `Canal` reanuda atómicamente tras corte en `Parquet`/`zstd`; y que el script de evaluación rechaza cualquier modificación en el manifiesto del Reservado Sellado SHA-256.

---

## 4. Fronteras estrictas (lo que Codex NO debe hacer sin aprobación)

1. **NO modificar `ZenithModelo` de producción ni romper compatibilidad retroactiva:** conservar inalterados `PRESETS["125m"]`, `PRESETS["400m"]`, el grafo `qwen3` por defecto, el patrón `qwen2` por defecto y las firmas públicas verificadas por las `284` pruebas actuales; toda arquitectura o optimizador nuevo debe entrar detrás de parámetros/banderas explícitas.
2. **PROHIBIDO introducir dependencias o fuentes restringidas:**
   - **Jamás** importar, copiar o enlazar **`apple/ml-cross-entropy`** (`[F200]`).
   - **Jamás** incorporar código **`GPL-3.0`** (`OPUS` scripts `[F208]`, `salamandraTA` `[F186]`) ni código/pesos de **`Liquid LFM2`** (`LFM Open License v1.0`, tope `$10M` `[F199]`).
   - **Jamás** conectar, consultar ni ingerir salidas de APIs comerciales (**`OpenAI`**, **`Anthropic/Claude`**, **`Google/Gemini`** `[F193]`–`[F195]`) ni modelos con cláusula derivada (**`Gemma`/`FunctionGemma`** `[F196]`, **`Llama 3.2`** `[F197]`, **`DeepSeek-V3`** `[F198]`, **`Qwen Research License`** `[F205]`, **`Mistral MRL/MNPL`**).
   - **Jamás** activar fuentes `web_rastreada` (`FineWeb-2`, `FineWeb-Edu`, `HPLT v2.0`, `DCLM`) ni `Wikipedia`/`CC-BY-SA`/`NC` en [`datos/fuentes.json`](../../../datos/fuentes.json) sin autorización documental expresa de Nivel 2 (`[F206, F207]`).
3. **PROHIBIDO acceder al Reservado Sellado SHA-256 durante desarrollo o ajuste:** una vez generado y sellado el conjunto reservado inédito antes de `EXP-0a`, Codex **no** puede leer sus textos, inspeccionar errores por caso, ajustar `RegMix`, calibrar el umbral conformal ni modificar hiperparámetros usando sus resultados.
4. **PROHIBIDO lanzar entrenamientos largos (`EXP-0b`, `EXP-1`, `EXP-1b`, `EXP-2`) antes de completar Fase 0 (`EXP-0.1`, `EXP-0.2`):** cualquier corrida multi-hora en `RTX 4060` o `Colab L4` exige haber completado primero las pruebas unitarias de paridad, el sellado del reservado, la descontaminación E5 CSLS y la calibración real de 10 minutos + `ZB-Energy`.
5. **PROHIBIDO modificar registros históricos o decisiones arquitectónicas:** no editar [`ADR-001`](../../decisiones/ADR-001-transformer-gqa.md)–[`ADR-005`](../../decisiones/ADR-005-evaluacion-pareada.md), [`09-protocolo-ciclo-2.md`](../../09-protocolo-ciclo-2.md) ni los documentos históricos de los Ciclos 0, 0.1, 1 y 1.1.
