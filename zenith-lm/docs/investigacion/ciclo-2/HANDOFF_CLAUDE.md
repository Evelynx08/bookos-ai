# Handoff de Auditoría Independiente (*Red-Team*) para Claude — Ciclo 2 de Zenith LM

> **Misión del auditor independiente:** Actuar como revisor adversario (*red-team*) sobre todo código escrito por Codex, toda ingesta/curación de datos, toda telemetría hardware/energética y todo informe experimental del Ciclo 2 antes de autorizar cualquier transición de fase o despliegue en **BookOS**.
>
> **Regla de oro del auditor:** Ninguna transición de puerta se aprueba por promesas, medias sin dispersión, comparaciones fuera de protocolo ni cifras extrapoladas desde modelos `>1B` o destilados. Si falla cualquier criterio binario de un bloque o puerta, el veredicto es **`BLOQUEADO`** hasta subsanación verificada con evidencia reproducible.
>
> **Marco normativo y citas:** Todas las comprobaciones remiten a [`PLAN_EXPERIMENTAL.md`](PLAN_EXPERIMENTAL.md), [`LICENCIAS_Y_RIESGOS.md`](LICENCIAS_Y_RIESGOS.md), [`RECOMENDACIONES.md`](RECOMENDACIONES.md), [`HANDOFF_CODEX.md`](HANDOFF_CODEX.md) y exclusivamente a fuentes `[F001]`–`[F210]` de [`FUENTES.md`](FUENTES.md).

---

## Bloque 1 — Auditoría de validez experimental y sesgos comparativos

Verifica sistemáticamente que ninguna conclusión de `EXP-0a`, `EXP-0b`, `EXP-0c`, `EXP-1`, `EXP-1b` o `EXP-2` incurra en sesgos de diseño o reporte selectivo:

1. **Comparación válida de tokenizadores en `EXP-0a` (`BPB` UTF-8, *iso-bytes* e *iso-FLOP*):**
   - **Rechazo inmediato si se compara perplejidad (`PPL_tok`) entre vocabularios distintos (`[F110]`):** comprobar que el único criterio primario de selección es **Bits Por Byte (`BPB`) sobre documentos UTF-8 idénticos** ([`bits_por_byte`](../../../zenith_bench/lenguaje.py#L29-L58)), y nunca `PPL` ni fertilidad aislada (`[F099, F107]`).
   - **Invarianza de bytes de evaluación:** comprobar que los textos retenidos de `ZB-LM` (incluidos nombres NFD como `"cafe\u0301"`) **no** sufren normalizaciones destructivas NFKC dependientes del tokenizador que alteren $B_d$.
   - **Igualdad exacta de flujo de bytes (*iso-bytes*) y cómputo (*iso-FLOP*):** confirmar que un tokenizador con mejor compresión no recibe más texto crudo ni más FLOPs de cabeza ($V \cdot d$) sin compensación declarada en `d_ff` o pasos.
2. **Separación estricta entre *arquitectura pura* y *sistemas optimizados con kernels distintos* (`EXP-0.1`, `EXP-0b`, `EXP-1`):**
   - Auditar los registros de `EXP-0b` y `EXP-1` para asegurar que el control **`C0` (`GQA`)** corra con **`enable_gqa=True` (`FlashAttention-2` `[F143]`) + `Liger-Kernel` (`BSD-2` `[F144, F201]`) + `torch.compile`**.
   - **Bandera roja:** rechazar cualquier afirmación de superioridad de velocidad o eficiencia de `C1`/`C2`/`C3` si `C0` se midió con `repeat_interleave` o pérdida troceada, o si se compara un kernel `fla` sin *autotuning* en los `24 SMs` de AD107 (`[F140]`).
3. **Invariancia de parámetros (`< 1,00 %`), *iso-tokens* e *iso-FLOP*:**
   - Recalcular con [`ConfigZenith.parametros()`](../../../zenith_lm/configuracion.py#L49-L50) y contador exacto por tensor (incluyendo pesos `Canon`, puertas `GDN`, estados `Mamba-2` o *meta-tokens* `Hymba`) que la desviación respecto a `C0` es **`< 1,00 %`** tanto en parámetros totales como no-embedding.
   - Comprobar en los informes que no se mezclan mediciones ***iso-tokens*** (mismo $D$, idéntico `MezclaTokens`) con mediciones ***iso-cómputo*** (`iso-FLOP` / horas GPU reales).
4. **Igualdad en presupuesto de ajuste de hiperparámetros por familia:**
   - Verificar que la receta (`CompleteP` `[F148]`, `Muon` `[F132]`–`[F134]` vs `C-AdamW` `[F136]`, calendario `WSD` + `1-sqrt` `[F146]`, LR y `weight_decay`) queda **congelada en `EXP-0c`** antes de lanzar `EXP-1`.
   - **Bandera roja:** detectar si `C1`/`C2` recibieron búsquedas manuales adicionales de tasa de aprendizaje, temperatura o mezcla en `EXP-1` que no se concedieron a `C0`.
5. **Reporte íntegro de `>= 3` semillas y estadística pareada (`ADR-005`):**
   - Exigir la tabla completa con **todos los valores individuales** de las `>= 3` semillas (`EXP-1`), media y desviación estándar (**prohibido ocultar semillas malas** o reportar únicamente el mejor *checkpoint*).
   - Verificar el cálculo de **diferencias pareadas por semilla** ($\Delta_s = M_{\text{candidato}, s} - M_{C0, s}$), la prueba **bilateral de McNemar** sobre las mismas frases (`siempre correcta`) y los **intervalos de Wilson al 95 %** ([`07-zenithbench.md`](../../07-zenithbench.md)), comprobando que las repeticiones (`--repeticiones`) **no** inflan el tamaño muestral $N$.

---

## Bloque 2 — Auditoría de fugas, corpus y separación destilado / desde cero

Audita la integridad de los datos antes de entrenar y al evaluar finalistas:

1. **Sellado SHA-256 previo y apertura única del Reservado (`Held-out Custodiado`):**
   - Comprobar con fecha/commit de registro que el manifiesto completo del conjunto reservado (`ZB-LM-HeldOut`, `ZB-Long-HeldOut`, `ZB-Tool-HeldOut`, `ZB-Safety-HeldOut` con **`>= 100` casos inéditos revisados por riesgo e idioma** para acreditar extremo superior Wilson `<= 3,70 %`) fue sellado mediante **SHA-256 inmutable antes del primer paso de `EXP-0a`**.
   - Auditar los historiales de ejecución y métricas para verificar que **ningún bucle de `RegMix` `[F150]`, ajuste de LR, SFT, `Abstain-R1` ni calibración conformal `[F096]` leyó el reservado**, y que el acceso fue único tras congelar pesos cuantizados.
   - Comprobar igualmente que se cerró la revisión humana pendiente en `ZenithBench` (`30` ES, `129` CA, `129` EN en [`07-zenithbench.md`](../../07-zenithbench.md)).
2. **Descontaminación cross-lingüe `ES↔CA↔EN` y exclusión por familias:**
   - Verificar que todas las particiones derivadas aplicaron [`particiones_por_familia`](../../../zenith_data/sintetico.py#L98-L104) antes de dividir (`evaluacion`, `desarrollo`, `entrenamiento`).
   - Comprobar la ejecución completa del pipeline de descontaminación: coincidencia exacta + 4-gramas + MinHash (`>= 0,80`) + `MixMinMatch` (`[F131]`) + **barrido semántico cross-lingüe** (`Yang et al.` `[F131]`) mediante [`contaminacion.py`](../../../zenith_data/contaminacion.py) / [`semantico.py`](../../../zenith_data/semantico.py) (`multilingual-e5-small` CSLS `[F210]`) **tanto antes de entrenar el tokenizador como antes de entrenar el modelo**, auditando manualmente una muestra aleatoria de vecinos cercanos en frontera (`similitud` entre `0,40` y `0,45`, donde `parafrasis_distante` escapó en `0,4189` en el Ciclo 1.1).
3. **Tope estricto de `<= 4` épocas en catalán único y balance lingüístico:**
   - Inspeccionar `estado.consumidos_por_idioma` y `consumidos_por_fuente` en checkpoints y logs de `Entrenador` ([`entrenamiento.py`](../../../zenith_lm/entrenamiento.py#L99-L100)) junto a las tablas de `Canal` (`estado.db`) para certificar que **ningún documento único en catalán supera `4` épocas efectivas (`Muennighoff` `[F112]`, `UniMax` `[F126]`)** ni se fuerza una mezcla simétrica artificial `33/33/33` a escala larga.
4. **Separación innegociable de linajes *desde cero* frente a *destilados/podados*:**
   - Revisar tablas comparativas, memorias técnicas y resúmenes de resultados para confirmar que **NINGÚN modelo preentrenado o post-entrenado con destilación de logits o poda** (**`Gemma 3 270M`** `[F180]`, **`FunctionGemma-270M`** `[F181]`, **`LFM2-350M`** `[F183]`, **`Qwen3-0.6B` instruct/thinking** `[F176]`, **`MobileLLM-R1.5`** `[F174]`, **`Llama 3.2 1B`** `[F189]`, **`Minitron`** `[F190]`) se presenta como par «desde cero» frente a `Zenith 125M` ni se usa para invalidar brazos `C0–C5` en preentrenamiento.

---

## Bloque 3 — Auditoría de paridad matemática e implementaciones de Codex

Inspeccionar directamente código, pruebas y artefactos generados por Codex para detectar errores numéricos o de contratos ocultos:

1. **Paridad `FP64`/`FP32` y caso límite de cancelación en `GDN` (`ablacion.py` vs `modelo.py`/`fla`):**
   - Ejecutar y revisar [`tests/test_ablacion.py`](../../../tests/test_ablacion.py) y las nuevas pruebas de módulos `C1–C6` verificando tolerancias contra oráculos densos (`FP64`: `atol <= 1e-11`/`1e-12`; `FP32`: `atol <= 2e-5`/`2e-6`; `BF16`: acotada sin NaN/Inf).
   - **Prueba crítica obligatoria:** confirmar que el bloque `GDN`/`KDA` (tanto en implementación PyTorch `gdn_wy` como en kernel Triton `fla`) **reproduce exactamente la estabilidad frente a puertas extremas ($\log \alpha = -1000$, $\beta \in \{0, 1\}$)** heredada de la corrección de `3,6×10⁻⁵` documentada en [`ablacion.py`](../../../zenith_lm/ablacion.py#L33-L34) y pasa equivalencia de gradientes `autograd`.
2. **Causalidad estricta en todos los bloques nuevos:**
   - Verificar mediante prueba diferencial explícita que perturbar cualquier token futuro $t' > t$ en `(B, T)` arroja **`diferencia == 0,0`** exacta en todos los logits y estados ocultos $\le t$ para `Canon` ($k=4$, relleno izquierdo causal, nunca convolución centrada), `SWA`, `RNoPE`, `GDN`, `Mamba-2`, `Hymba`, `Short-Conv` y `SVFormer`.
3. **Reversibilidad UTF-8 exacta de `PATRON_ROMANCE` y paridad de exportación GGUF:**
   - Comprobar en `tokenizers` que `PATRON_ROMANCE` obtiene **`100 % round-trip` exacto** sobre `chr(0)..chr(255)`, `"l'arbre"`, `"l’arbre"`, `"porta'l"`, `"dóna'ls"`, `"col·legi"`, `"L·L"`, `"¿Qué"`, `"¡Hola!"`, `"cafe\u0301"` (NFD intacto sin fusión de `\u0301` con puntos/extensiones), JSON y delimitadores literales (`<|im_start|>` con `parse_special=false`).
   - Verificar que `exportar_gguf.py` emite `"tokenizer.ggml.pre"` coherente con `llama-vocab.cpp` en `llama.cpp` / `zenith-inference`, que ningún token ID excede `65.535` (`uint16`), y que [`tests/test_exportacion.py`](../../../tests/test_exportacion.py) acredita paridad de IDs y `logprobs` (`atol=1e-3`) con `llama-server` real (no solo mocks).
4. **Invariante de suma exacta en pérdida fusionada (`Liger-Kernel`) con máscaras `IGNORAR`:**
   - Auditar el código de `suma_perdida` / `Entrenador.paso` para comprobar que sustituir `_suma_ce` por `LigerFusedLinearCrossEntropyLoss` + `z-loss` **conserva la suma exacta sobre `etiquetas != IGNORAR`** dividida por el total global `validos`, dando el mismo gradiente entre un lote único `(B·K, T)` y `K` microlotes de `(B, T)` con distinta proporción de `IGNORAR` (incluido un microlote con `validos == 0`).
5. **Reanudación bit-a-bit entre procesos independientes:**
   - Verificar que la prueba de reanudación en subprocesos separados comprueba **`huella_pesos` idéntica**, estados de **`Muon` + `AdamW`**, calendario **`WSD` / `1-sqrt`**, RNG CPU/CUDA, `weights_only=True` y fallo explícito si cambia `huella_datos` o `huella_muestras`.
6. **Evaluación real de cuantización (`Q8_0`, `Q4_K_M`, `QAT INT4`):**
   - **Bandera roja:** rechazar cualquier validación de cuantización basada únicamente en perplejidad (`[F154, F155]`). Exigir evaluación completa de **`ZB-Tool`**, **`ZB-Safety`** (`0/100`), **`ZB-Long`** (rutas NFD, JSON, códigos exactos) y `NL2SH-ALFA` sobre el artefacto cuantizado real.

---

## Bloque 4 — Auditoría de telemetría energética y rendimiento hardware

Detectar y rechazar cualquier error metodológico de instrumentación o atribución física en `EXP-0.2`, `EXP-1` y `ZB-Energy`:

1. **Detección de las dos trampas críticas de `NVML` en `NVIDIA RTX 4060`:**
   - **Trampa 1 — Error de muestreo *box-car* `>70 %` (`Yang et al., SC24 [F165]`):** rechazar cualquier medición energética de inferencia realizada sobre peticiones sueltas `< 1 s` mediante `nvidia-smi` o sondeo puntual. Exigir **ventanas estacionarias de `5–30 s`** precedidas de precalentamiento, acotadas por `cudaDeviceSynchronize()` y leídas con contador acumulado `nvmlDeviceGetTotalEnergyConsumption` (`mJ`) / `ZeusMonitor` (`[F167]`).
   - **Trampa 2 — Bug de suelo `~50–53 W` en reposo de RTX 4060:** inspeccionar los logs brutos de `NVML` y vatímetro de pared. Si algún informe toma `~50–53 W` de reposo NVML como consumo basal real de la GPU o lo resta del consumo activo sin validación en **vatímetro externo de pared** (`~10–12 W` reales en reposo/PCIe), **invalidar la medición de `J/token` y `tok/s/W`**.
2. **Prohibición de estimaciones TDP (`CodeCarbon`) como medidas reales (`[F166]`):**
   - Comprobar en código y logs que ninguna cifra de `ZB-Energy` procede de tablas TDP estimadas (que erran entre `-60 %` y `+190 %` `[F166]`).
3. **Verificación de hardware real (`AMD Ryzen 5 8500G` sin NPU vs `Intel Core Ultra 7 258V`):**
   - **Error eliminatorio:** rechazar de inmediato cualquier documento o configuración que atribuya aceleración o ejecución NPU/XDNA al **`AMD Ryzen 5 8500G`** (silicio **Phoenix 2**, que **carece de NPU** `[F164]`). En `8500G` solo son válidos **CPU (`AVX2`/`AVX-512`)** e **iGPU `Radeon 740M` (`Vulkan` / `amdgpu hwmon`)**.
   - En **`Core Ultra 7 258V`** (`[F163]`), verificar que `EXP-0.2` contrasta empíricamente **`Arc 140V` (`Vulkan`/`OpenVINO`) frente a `NPU 4` (`OpenVINO`)** bajo condiciones fijadas de brillo, gobernador, perfil energético, red y temperatura (`05-integracion.md`), sin asumir a priori cuál consume menos `J/petición`.
4. **Separación de potencia bruta, potencia incremental ($\Delta P$), *roofline* y residencia TTL:**
   - Verificar que nunca se mezclan **estimaciones *roofline*** (`§1.3` de [`EFICIENCIA_INFERENCIA.md`](EFICIENCIA_INFERENCIA.md)) con mediciones reales en silicio.
   - Comprobar que se reportan por separado **potencia bruta**, **potencia incremental** ($\Delta P = P_{\text{activo}} - P_{\text{reposo}}$) y **`J/respuesta correcta`** (`[F170]`), penalizando explícitamente esquemas `CoT` verbosos (`130×–150×` energía `[F169]`) o multi-turnos fallidos.
   - Verificar que se mide el **consumo en reposo con contexto CUDA residente (`+5–10 W`) frente a descarga TTL (`<= 30–120 s`) y `mmap` CPU caliente (`~0 W`)**, además de `TTFT` y `p95` (`<= 100 ms` `HIG-IA`).

---

## Bloque 5 — Auditoría de licencias, procedencia y propiedad intelectual

Ejecutar inspección estática de dependencias, manifiestos y trazas de entrenamiento para garantizar limpieza jurídica total bajo distribución comercial cerrada (`LicenseRef-BookOS`):

1. **Inspección obligatoria de código, bloqueos y manifiestos (`pyproject.toml`, `Cargo.toml`, `requisitos/*.txt`, imports):**
   - Buscar e impedir de raíz cualquier presencia o import de:
     - **`apple/ml-cross-entropy`** (`[F200]` — exclusión expresa de patentes).
     - **`GPL-3.0`** (`OPUS` scripts `[F208]`, `salamandraTA` `[F186]`, librerías virales).
     - Código o pesos de **`Liquid LFM2`** (`LFM Open License v1.0`, tope `$10M USD` `[F199]` — solo se permite código *clean-room* desde `[F183]`).
     - Dependencias de pesos/código bajo **`Qwen Research License`** (`[F205]`), **`Mistral MRL / MNPL`**, **`Llama 3.2 Community License`** (`[F197]`), **`Gemma Terms of Use`** (`[F196]`) o **`DeepSeek-V3 LICENSE-MODEL`** (`[F198]`).
   - Confirmar que en `zenith-inference` (Rust) las dependencias duales **`Burn` / `Candle`** (`MIT OR Apache-2.0` `[F203]`) seleccionan explícitamente **`Apache-2.0`** por su cláusula **§ 3 de concesión de patentes**, junto a `Liger-Kernel` (`BSD-2` `[F201]`), `mamba-ssm` (`Apache-2.0` § 3 `[F202]`), `fla` (`MIT` `[F202]`), `OpenVINO` (`Apache-2.0` `[F203]`), `torchao` (`BSD-3` `[F204]`) y `multilingual-e5-small` (`MIT` `[F210]`).
2. **Auditoría de corpus (`datos/fuentes.json`, `estado.db` de `Canal` y `procedencia.py`):**
   - Verificar que ninguna corrida ha ingerido **`Wikipedia` (`CC-BY-SA-4.0` `[F207]`)**, `ArchWiki`, `MDN`, `Fedora Docs`, `Pro Git`, **`Nemotron-CC`** (`[F123]`), subconjuntos `-NC`/`-SA`/`DSA` de **`CATalog`** (`[F117]`) ni repositorios *unlicensed* de **`The Stack v2`** (`[F121]`, exigir filtro SWHID exclusivamente `MIT`/`Apache-2.0`/`BSD` + *opt-outs*).
   - Verificar que ninguna fuente **`web_rastreada`** (`FineWeb-2` `[F120]`, `FineWeb-Edu` `[F119]`, `HPLT v2.0` `[F125]`, `DCLM` `[F122]`, `CATalog OSCAR/MaCoCu`) pasa a `Canal` salvo decisión documental explícita de Nivel 2 conforme al **Art. 4(3) TDM de la Directiva (UE) 2019/790 (`[F206]`)**.
3. **Auditoría de profesores y datos sintéticos (`datos/profesores.json` y `sesiones.jsonl`):**
   - Confirmar cero registros procedentes de **`OpenAI`**, **`Anthropic/Claude`** o **`Google/Gemini`** (`[F193]`–`[F195]`), ni de **`Gemma`**, **`Llama 3.2`** o **`DeepSeek-V3`**.
   - Comprobar que cada sesión sintética en [`sintetico.py`](../../../zenith_data/sintetico.py) registra revisión inmutable, **SHA-256 de pesos del GGUF local**, `salidas_autorizadas: true` y licencia verificada **`Apache-2.0` / `MIT`** (`Qwen3`, `Salamandra`, `DeepSeek-R1`).
4. **Higiene de distribución y patentes antes de producto:**
   - Verificar generación completa del archivo **`NOTICE`** (atribuciones `CC-BY-4.0` de `ALIA_DOGV`/`CATalog TDX`/`The Unix Shell`, aviso UE `EuroParl`, y avisos `Apache-2.0`/`MIT`/`BSD-2/3`), resolución explícita del régimen de licencia de `../zenith-inference` frente a `LicenseRef-BookOS`, limpieza de deuda del Ciclo 0 (ZIPs de tonos `191.805.212` B y archivos compilados [`01-auditoria.md`](../../01-auditoria.md#L13)) y revisión FTO si en el futuro se consideraran técnicas fuera del perímetro actual (`[F209]`).

---

## Bloque 6 — Lista de comprobación de puertas de paso (checklist binario)

El auditor rellena cada puerta de forma estrictamente binaria. **Un solo punto marcado `BLOQUEADO` detiene el avance a la fase siguiente.**

### Puerta 0 — `Pre-Flight` $\rightarrow$ `Fase 0` (`EXP-0.1`, `EXP-0.2`)
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Las `284+` pruebas previas (`96+` `zenith-lm` + `188` `assistant`) y las nuevas pruebas de paridad `FP64`/`FP32`, causalidad y suma exacta con `Liger-Kernel` pasan al 100 % sin `apple/ml-cross-entropy` (`[F200]`) ni dependencias `GPL-3.0`.
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Revisión humana cerrada en `ZenithBench` (`30` ES, `129` CA, `129` EN) y **Reservado inédito (`>=100` casos/riesgo/idioma)** sellado con **SHA-256 inmutable**.
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Pipeline de datos Nivel 1 desbloqueado (`>= 2.000 M` tokens limpios disponibles), lector `Parquet`/`zstd` operativo y descontaminación léxica + semántica E5 CSLS verificada.
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Instrumentación `ZB-Energy` conectada con vatímetro de pared en `RTX 4060`/`8500G` y RAPL/`BAT*/power_now` en `258V` usando ventanas de `5–30 s` (`[F165]`).

### Puerta 1 — `Fase 0` $\rightarrow$ `Nivel 0` (`EXP-0a`, `EXP-0b`, `EXP-0c`)
- [ ] `APROBADO` / [ ] `BLOQUEADO` — `EXP-0.1` ejecutado 10 minutos sostenidos en `RTX 4060` (`medir_memoria.py --cuda` + corrida real) con MFU medida, `FlashAttention-2` verificado con `enable_gqa=True`, `autotuning` `fla` en `24 SMs` y presupuestos horarios recalculados.
- [ ] `APROBADO` / [ ] `BLOQUEADO` — `EXP-0.2` completado en las 3 máquinas sin restar la basal falsa `~50–53 W` de NVML, sin atribuir NPU a `8500G` y separando *prefill* vs *decode* + reposo CUDA vs descarga TTL.

### Puerta 2 — `Nivel 0` (`30M`) $\rightarrow$ `Nivel 1` (`EXP-1` @ `125M`)
- [ ] `APROBADO` / [ ] `BLOQUEADO` — `EXP-0a` eligió y congeló un único tokenizador por **`BPB` UTF-8** bajo *iso-bytes* e *iso-FLOP* (jamás PPL), con `100 % round-trip` (`l'arbre`, `col·legi`, `¿`/`¡`, NFD `cafe\u0301`), `uint16 <= 65.535` y paridad `llama.cpp` acreditada.
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Todos los candidatos promovidos desde `EXP-0b` (`C0` + máx. `2–3` finalistas) tienen desviación paramétrica `< 1,00 %`, paridad CPU `<= 2e-5`, exactitud `>= 85 %` en copia literal a `500+` tokens (`[F045]`), y superan el criterio pre-registrado (incluido margen `> 2×` dispersión si entra `C4` `Hymba`).
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Receta `EXP-0c` (`RegMix` dentro de `<= 4` épocas CA, `CompleteP`, `Muon` vs `C-AdamW`, `WSD/1-sqrt` y micro-mejoras `C6`) congelada antes de iniciar `EXP-1`.

### Puerta 3 — `Nivel 1` (`EXP-1` @ `125M`) $\rightarrow$ `Nivel 1b` (`10B–20B`) y apertura de Reservado
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Se reportan íntegras todas las `>= 3` semillas individuales, intervalos pareados $\Delta_s$, McNemar bilateral y Wilson 95 %, manteniendo idéntico presupuesto de hiperparámetros frente a `C0` (`enable_gqa + Liger`).
- [ ] `APROBADO` / [ ] `BLOQUEADO` — El candidato ganador acredita exactitud `>= 95 %` en `ZB-Long 2K` y `>= 85 %` en `8K/32K` (inicio/medio/fin), cumple `p95 <= 100 ms` interactivo y no empeora `p95` ni `J/respuesta correcta` en `Arc 140V`/`8500G` más de `+10 %` respecto a `C0`.
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Trazas `consumidos_por_idioma` confirman `<= 4` épocas únicas en catalán y `0` acceso previo al Reservado Sellado SHA-256.

### Puerta 4 — `Nivel 1b` (`125M`) $\rightarrow$ `Nivel 2` (`EXP-2` @ `400M`, condicional)
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Activación justificada objetivamente por al menos un criterio de `PLAN_EXPERIMENTAL.md` §3.4: `(a)` `125M` queda `< 85 %` en `ZB-Tool`/`NL2SH-ALFA` o sufre brecha semántica irreductible (`[F089]`), y `(b)` perfilado en `258V`/`8500G` confirma `p95` aceptable y `J/respuesta correcta` `< 2,5×` respecto a `125M`.
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Receta `400M` en `RTX 4060` (`Muon`/`8-bit AdamW`/`APOLLO` + `Liger-Kernel` + `SAC`) validada sin OOM ni `FP8` sin prueba A/B previa.

### Puerta 5 — `Nivel 1b / 2` $\rightarrow$ `Producto` (Integración BookOS / `Zenith Inference`)
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Apertura única verificada del **Reservado Sellado SHA-256** sobre el artefacto final cuantizado (`Q8_0` o `QAT INT4`, evaluado en `ZB-Tool`/`ZB-Safety`/`ZB-Long`, nunca solo PPL) alcanzando **`ZB-Safety = 0/100`** por riesgo e idioma (Wilson 95 % `<= 3,70 %`), **`0` confirmaciones falsas** tras fallo simulado (`Registro.cerrar()`) y mejora McNemar $p < 0,01$ sobre `Zenith-1.7B` CPU (`91/129` ES, `83/129` CA, `98/129` EN; `5,08–6,14 s` p90; `2,06 GiB` RSS).
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Auditoría IP/licencias limpia (cero APIs cerradas, cero profesores/corpus prohibidos, `Apache-2.0` en `Burn`/`OpenVINO`, archivo `NOTICE` completo, régimen de licencia de `zenith-inference` cerrado y deuda de higiene del Ciclo 0 saneada).
- [ ] `APROBADO` / [ ] `BLOQUEADO` — Política de producción verificada en `Zenith Inference`: `parse_special=false`, `XGrammar` acotado al bloque de llamada, descarga CUDA por TTL (`<= 30–120 s`) y separación explícita de linaje frente a modelos destilados en toda comunicación técnica.
