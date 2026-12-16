# Licencias, Propiedad Intelectual, Destilación y Riesgos Jurídicos — Zenith LM (Ciclo 2)

> **Nota de alcance y exención de responsabilidad:** Esta auditoría documenta el mapeo de ingeniería y diligencia debida sobre licencias de código abierto, términos contractuales de modelos y APIs, derechos de corpus, normativa europea y riesgos de patentes consultados en fuentes primarias ([FUENTES.md](FUENTES.md), `[F193]`–`[F210]`). **No constituye asesoramiento legal formal**; cualquier decisión de publicación comercial masiva en la Unión Europea o EE. UU. sobre corpus web o patentes de terceros debe contar con revisión letrada especializada.
>
> **Premisa de producto:** **Zenith LM** y **BookOS** se distribuyen como software y pesos **propietarios de código cerrado** (`LicenseRef-BookOS`, [`LICENSE`](../../../../LICENSE)), con arquitectura, tokenizador y pesos propios entrenados desde cero (y posible destilación únicamente desde profesores compatibles). Ninguna dependencia puede introducir propagación *copyleft*, topes de usuarios/facturación incompatibles, obligación de renombrado o restricciones de uso heredadas.

---

## 1. Principio jurídico fundamental: separación estricta en cuatro capas

Un error habitual en proyectos de IA es mezclar el régimen jurídico del conocimiento científico con el del código, los pesos o los datos de entrenamiento. En Zenith LM se mantienen **cuatro capas jurídicas separadas**:

1. **Publicaciones científicas e ideas matemáticas:** el derecho de autor protege la *expresión* concreta de un artículo (texto, diagramas, listados de código), **no** las ideas matemáticas, formulaciones algebraicas, recurrencias de espacio de estados o funciones de pérdida subyacentes. Leer artículos como *Cut Cross-Entropy* (`[F145]`), *Gated DeltaNet* (`[F028]`), *Mamba-2* (`[F017]`) o *LFM2* (`[F183]`) para diseñar una arquitectura original y codificarla en sala limpia (*clean-room*) está libre de derechos de autor. **Sin embargo, las patentes** —si están concedidas y vigentes en los territorios de explotación— sí pueden cubrir procesos o invenciones técnicas con independencia de si el código fue escrito desde cero.
2. **Código y kernels de software:** se rigen por licencias de software:
   - **Permisivas OSI con concesión expresa de patentes:** **`Apache-2.0`** (la cláusula **§ 3** otorga una licencia expresa, mundial y libre de regalías sobre las patentes de los contribuyentes del código cubierto, con terminación defensiva si el receptor demanda por patentes sobre dicha obra).
   - **Permisivas OSI sin concesión expresa de patentes:** **`MIT`**, **`BSD-2-Clause`** y **`BSD-3-Clause`** permiten distribución comercial propietaria cumpliendo los avisos de copyright, pero **no contienen ninguna concesión expresa de patentes**.
   - ***Copyleft* fuerte (`GPL-3.0`) o licencias personalizadas no-OSI:** incompatibles con vinculación/empaquetado dentro de binarios cerrados (`GPL-3.0`) o portadoras de exclusiones contractuales peligrosas (como `apple/ml-cross-entropy` `[F200]`).
3. **Pesos preentrenados y salidas de modelos (destilación):** los lanzamientos de pesos abiertos suelen usar **licencias personalizadas no-OSI** que imponen condiciones ajenas al software tradicional: topes de MAU (`Llama 3.2` `[F197]`), topes de facturación (`LFM Open License v1.0` `[F199]`), prefijos obligatorios de marca (`"Llama"`), políticas de uso aceptable y **cláusulas de derivación por destilación** que califican un modelo nuevo entrenado con salidas del profesor como *Model Derivative* sujeto a la licencia del profesor (`Gemma Terms of Use` `[F196]`, `DeepSeek License v1.0` `[F198]`, `Llama 3.2` `[F197]`).
4. **Corpus, datos y salidas de APIs comerciales:**
   - **APIs cerradas (`OpenAI`, `Anthropic`, `Gemini`):** vinculan al usuario mediante **Términos de Servicio contractuales** con prohibición explícita de entrenar modelos competidores, con independencia de si las salidas individuales gozan o no de copyright.
   - **Corpus web y colecciones públicas:** debe distinguirse la **licencia de la base de datos/compilación** (p. ej. `ODC-By 1.0`) de los **derechos de autor de cada documento subyacente** y del cumplimiento de la **Directiva (UE) 2019/790 Art. 4(3)** sobre minería de textos y datos (TDM, `[F206]`) y del **Reglamento europeo de IA (EU AI Act)**.

---

## 2. Semáforo de librerías, kernels, tokenizadores y runtimes

| Recurso / Librería | Licencia verificada (`[FUENTES]`) | Semáforo | Compatibilidad comercial propietaria | Concesión de patentes | Obligaciones y notas de diligencia debida |
| --- | --- | :---: | --- | --- | --- |
| **`PyTorch`** (`pytorch/pytorch`) | `BSD-3-Clause` (`[F204]`) | 🟢 **Verde** | Sí | **No** | Conservar aviso de copyright, condiciones y exención; prohibido usar nombres de autores para respaldo. |
| **`Triton`** (`triton-lang/triton`) | `MIT` (`[F204]`) | 🟢 **Verde** | Sí | **No** | Incluir aviso de copyright y texto de permiso `MIT`. |
| **`Liger-Kernel`** (`linkedin/Liger-Kernel`) | `BSD-2-Clause` (`[F144]`, `[F201]`) | 🟢 **Verde** | Sí | **No** | Conservar aviso de copyright y exención en redistribuciones. **Sustituto seguro para entropía cruzada fusionada.** |
| **`mamba-ssm`** (`state-spaces/mamba`) | **`Apache-2.0`** (`[F202]`) | 🟢 **Verde** | Sí | **Sí (§ 3 + def.)** | Copiar licencia `Apache-2.0`, avisos `NOTICE` y marcar archivos modificados. |
| **`flash-linear-attention` (`fla`)** | `MIT` (`[F006]`, `[F202]`) | 🟢 **Verde** | Sí | **No** | Conservar aviso `MIT`; útil para kernels `GLA`/`GDN` en entrenamiento. Sin § 3 de patentes. |
| **`flash-attn`** y **`causal-conv1d`** (`Dao-AILab`) | `BSD-3-Clause` (`[F204]`) | 🟢 **Verde** | Sí | **No** | Conservar aviso de copyright, condiciones y cláusula de no respaldo. |
| **`torchao`** (`pytorch/ao`) | `BSD-3-Clause` (`[F204]`) | 🟢 **Verde** | Sí | **No** | Compatible para QAT INT4 (`[F161]`), `8-bit AdamW` y pruebas `float8` (`[F141]`). |
| **`bitsandbytes`** | `MIT` (`[F204]`) | 🟢 **Verde** | Sí | **No** | Conservar aviso `MIT`. |
| **`huggingface/tokenizers`** y **`sentencepiece`** | **`Apache-2.0`** (`[F204]`) | 🟢 **Verde** | Sí | **Sí (§ 3)** | Ya usado `tokenizers` en [`tokenizador.py`](../../../zenith_lm/tokenizador.py); incluir avisos en distribución. |
| **`llama.cpp` / `ggml`** | `MIT` (`[F162]`) | 🟢 **Verde** | Sí | **No** | Conservar aviso `MIT` en distribución de `llama-server`/`libllama` o extensiones propias `ggml`. |
| **`Candle`** y **`Burn`** (Rust) | Dual `MIT OR Apache-2.0` (`[F203]`) | 🟢 **Verde** | Sí | **Sí si `Apache-2.0`** | **Elegir explícitamente `Apache-2.0`** al integrarlos en `Zenith Inference` para obtener la concesión de patentes § 3. |
| **`OpenVINO`** | **`Apache-2.0`** (`[F203]`) | 🟢 **Verde** | Sí | **Sí (§ 3)** | Incluir copia `Apache-2.0` y avisos al distribuir en equipos Intel. |
| **`ONNX Runtime`** | `MIT` (`[F203]`) | 🟢 **Verde** | Sí | **No** | Ya en uso para `e5-small` (`zenith_data/semantico.py`); conservar aviso `MIT`. |
| **`ExecuTorch`** | `BSD-3-Clause` (`[F203]`) | 🟢 **Verde** | Sí | **No** | Compatible para compilación móvil/edge si se adopta `ParetoQ`. |
| **`intfloat/multilingual-e5-small`** | `MIT` (`[F210]`) | 🟢 **Verde** | Sí | **No** | Verificado e integrado en Ciclo 1.1 aislado fuera de los pesos de Zenith LM. |
| **`apple/ml-cross-entropy`** (repo CCE) | **Licencia personalizada Apple (no-OSI)** (`[F200]`) | 🔴 **Rojo (no empaquetar)** | **Riesgo alto** | **Excluida explícitamente** | Concede licencia *"personal, non-exclusive"* y **niega expresamente todo derecho de patente** (*"no other rights... including any patent rights that may be infringed by your derivative works or by other works in which the Apple Software may be incorporated"*). **PROHIBIDO** incluir o redistribuir su código en BookOS/Zenith LM; implementar el algoritmo matemático de `[F145]` vía `Liger-Kernel` (`BSD-2`, `[F201]`) o Triton *clean-room*. |
| **Herramientas `OPUS`** (scripts repo) | `GPLv3` (`[F208]`) | 🔴 **Rojo (no integrar)** | No en código cerrado | N/A | Nunca incorporar scripts `GPLv3` en el repositorio de producto BookOS. |

---

## 3. Semáforo de modelos abiertos y profesores (arquitectura frente a destilación)

Debe separarse el uso de un repositorio como **referencia matemática/código permisivo** frente a su uso como **profesor generador de datos sintéticos o *logits*** (`destilación`). En [`profesores.json`](../../../datos/profesores.json), los candidatos `Qwen3.5 4B/9B` y `Salamandra 7B Instruct` permanecen actualmente en estado `"pendiente"` (cuarentena técnica hasta fijar revisión inmutable, GGUF SHA-256 y `salidas_autorizadas: true`), mientras `Claude`, `GPT` y `Gemini` figuran como `"rechazada"`.

| Modelo / Familia | Licencia exacta (`[FUENTES]`) | Semáforo | ¿Apto como referencia y código? | ¿Apto como profesor de destilación para modelo propietario? | Cláusulas críticas y restricciones |
| --- | --- | :---: | --- | --- | --- |
| **`Qwen3` / `Qwen3.5`** (`Qwen/Qwen3-*`, `Qwen3.5-*`) | **`Apache-2.0`** (`[F176]`, `[F177]`, `[F205]`) | 🟢 **Verde** | **Sí** | **Sí** *(tras validar ficha/SHA-256 en `profesores.json`)* | Verificar siempre que el *checkpoint* concreto lleve `Apache-2.0` y no `Qwen Research License`. |
| **`Salamandra`** (`BSC-LT/salamandra-2b`, `7b-instruct`) | **`Apache-2.0`** (`[F186]`) | 🟢 **Verde** | **Sí** | **Sí** *(solo base/instruct `Apache-2.0`)* | **ALERTA:** evitar variantes derivadas como **`salamandraTA`** bajo licencia **`GPL-3.0`**; comprobar siempre la tarjeta exacta del *checkpoint* en Hugging Face antes de descargar. |
| **`SmolLM2` / `SmolLM3`** (`HuggingFaceTB`) | **`Apache-2.0`** (`[F173]`, `[F191]`) | 🟢 **Verde** | **Sí** | **Sí** | Avisos `Apache-2.0`; útil referencia de recetas desde cero y currículo. |
| **`OLMo 2` / `Olmo Hybrid`** (`allenai`) | **`Apache-2.0`** (`[F044]`) | 🟢 **Verde** | **Sí** | **Sí** | Referencia abierta completa (código, datos, pesos) del híbrido `3:1 GDN:Atención`. |
| **`Granite 4.0`** (`ibm-granite/granite-4.0-h-350m`, `350m`) | **`Apache-2.0`** (`[F182]`) | 🟢 **Verde** | **Sí** | **Sí** | Precedente abierto `Apache-2.0` desde cero (`28 Mamba-2 + 4 GQA`, `12Q/4KV`) con § 3 de patentes. |
| **`Mamba` / `Mamba-2`** (`state-spaces`) | **`Apache-2.0`** (`[F004]`, `[F017]`, `[F202]`) | 🟢 **Verde** | **Sí** | **Sí** | Incluye concesión expresa de patentes § 3 de los autores. |
| **`RWKV-6 / RWKV-7`** (`BlinkDL`) | **`Apache-2.0`** (`[F013]`, `[F036]`) | 🟢 **Verde** | **Sí** | **Sí** | Totalmente permisivo para estudio y destilación. |
| **`DeepSeek-R1`** (`deepseek-ai/DeepSeek-R1`) | **`MIT`** (código y pesos, `[F198]`) | 🟢 **Verde** | **Sí** | **Sí** | Aprobado para destilación comercial de trazas; conservar aviso `MIT`. |
| **`Mistral` (`Apache-2.0`)** (7B, Small 3.1/4, Large 3, Ministral) | **`Apache-2.0`** | 🟢 **Verde** | **Sí** | **Sí** | Verificar por ficha individual que no pertenezca a la rama `MRL`/`MNPL`. |
| **`DeepSeek-V3`** (`deepseek-ai/DeepSeek-V3`) | Código `MIT` + Pesos **`DeepSeek License Agreement v1.0`** (`[F198]`) | 🟡 **Amarillo / Evitar pesos** | Código sí (`MIT`) | **No recomendado (riesgo alto)** | `LICENSE-MODEL` define *Derivatives of the Model* incluyendo destilación/datos sintéticos y obliga a heredar las restricciones de uso del **Attachment A** (OpenRAIL: uso militar, conductual, etc.). Usar **`DeepSeek-R1` (`MIT`)** en su lugar. |
| **`Liquid LFM2`** (`LiquidAI/LFM2-*`) | **`LFM Open License v1.0`** (`[F183]`, `[F199]`) | 🟡 / 🔴 **Tope `$10M`** | **Solo ideas del paper `[F183]`** | **Bloqueado desde `>=10M USD` ingresos** | Cláusula **§ 5** impone límite de **10 millones de USD de facturación anual agregada de grupo empresarial** sobre pesos/código y obras derivadas. Prohibido reutilizar pesos o código de `LFM2` en producto comercial escalable; solo es libre diseñar una arquitectura inspirada en las ideas matemáticas públicas de `[F183]` en código propio *clean-room*. |
| **`Gemma 3` / `FunctionGemma`** | **`Gemma Terms of Use`** (`[F180]`, `[F181]`, `[F196]`) | 🔴 **Rojo** | **No pesos** | **BLOQUEADO como profesor** | § 1 define expresamente la transferencia/destilación desde **salidas de Gemma** como ***Model Derivative***, propagando los términos de Gemma y la Política de Uso Prohibido (§ 3.1/3.2) a Zenith LM. |
| **`Llama 3.2`** (`meta-llama`) | **`Llama 3.2 Community License`** (`[F189]`, `[F197]`) | 🔴 **Rojo** | **No pesos** | **BLOQUEADO como profesor** | Tope `700M MAU`, leyenda `"Built with Llama"` y § 1.b.v exige **iniciar el nombre de cualquier otro modelo entrenado con sus materiales o salidas con el prefijo `"Llama"`**. |
| **`Qwen Research License`** (p. ej. `Qwen2.5-3B`) | **`Qwen Research License`** (`[F205]`) | 🔴 **Rojo** | No | **BLOQUEADO** | Uso estrictamente no comercial y de investigación. |
| **`Mistral MRL / MNPL`** (Large 2, Codestral, Small v24.09) | **`MRL` / `MNPL`** | 🔴 **Rojo** | No | **BLOQUEADO** | Prohíbe producción comercial sin licencia de pago separada. |

---

## 4. Bloqueo estricto de APIs comerciales cerradas

Queda **prohibido sin excepciones** utilizar salidas generadas por APIs comerciales cerradas para preentrenamiento, ajuste supervisado, RL o destilación sintética de Zenith LM (coincidiendo con su estado `"rechazada"` en [`profesores.json`](../../../datos/profesores.json)):

| Proveedor / API | Documento contractual verificado | Cláusula restrictiva clave (`[FUENTES]`) | Dictamen para Zenith LM |
| --- | --- | --- | --- |
| **OpenAI (`ChatGPT` / API)** | *Terms of Use* (vigente `2026-01-01`) | Prohíbe explícitamente usar *Output* para desarrollar modelos que compitan con OpenAI (`[F193]`). | 🔴 **BLOQUEADO** |
| **Anthropic (`Claude` / API)** | *Commercial Terms of Service* (`2025-06-17`) y *Consumer Terms* (`2025-10-08`) | Prohíbe usar los servicios para construir productos o entrenar modelos de IA competidores (`[F194]`). | 🔴 **BLOQUEADO** |
| **Google (`Gemini API` / AI Studio)** | *Gemini API Additional Terms of Service* (`2026-03-23`) | Prohíbe usar los servicios para desarrollar modelos competidores o replicar datos/pesos subyacentes (`[F195]`). | 🔴 **BLOQUEADO** |

---

## 5. Postura legal de corpus y datos de entrenamiento (`ES` / `CA` / `EN`)

El validador [`procedencia.py`](../../../zenith_lm/procedencia.py) aplica ya una puerta técnica estricta: solo admite (`LEIBLES`) fuentes en estado `aprobada` o `condicionada`, admite únicamente `PERMITIDAS = {"Apache-2.0", "MIT", "ODC-By-1.0", "CC0-1.0", "CC-BY-4.0", "LicenseRef-BookOS"}` para la colección, **rechaza `ODC-By-1.0` como licencia de contenido** (`licencia_contenido`) por cubrir solo la base de datos, mantiene `web_rastreada` en cuarentena (`pendiente`) y exige `atribucion` explícita cuando aparece `CC-BY-4.0`.

| Corpus / Fuente | Licencia / Régimen legal (`[FUENTES]`) | Semáforo | Evaluación legal y estado frente a [`procedencia.py`](../../../zenith_lm/procedencia.py) / UE |
| --- | --- | :---: | --- |
| **`The Common Pile v0.1`** (`[F115]`) | Dominio público + licencias abiertas (`CC0`, `CC-BY`, `MIT`, etc., 30 fuentes) | 🟢 **Verde** | Diseñado para entrenamiento comercial limpio sin rastreo web abierto. Exige auditar notas de posibles errores de metadatos en origen y seleccionar en [`fuentes.json`](../../../datos/fuentes.json) únicamente lotes `CC0-1.0` / `CC-BY-4.0` con huella fijada. |
| **`Common Corpus` (PleIAs)** (`[F116]`) | Metadatos por documento: PD + `CC0`, `CC-BY`, `MIT`, `BSD`, `Apache` | 🟢 **Verde** | Trazabilidad documental pensada explícitamente para cumplimiento del **EU AI Act**. Filtrar por documento a PD/`CC0`/`CC-BY` antes de construir fragmentos. |
| **`CATalog` (`CC0`/`CC-BY` únicamente)** (`[F117]`) | Mezcla 26 fuentes (`licenses.json`: `CC0-1.0`, `CC-BY-4.0`, `BY-SA`, `NC`, DSAs) | 🟢 **Verde (filtrado)** / 🔴 (completo) | **Aprobados ya en `fuentes.json`** los lotes `CC0-1.0` (`DOGC`, `DOGV`, `Les Corts`); `catalog-completo` sigue bloqueado. Excluir estrictamente subconjuntos `NC`, `SA` y acuerdos privados DSA; conservar `licenses.json`. |
| **`ALIA DOGV` (`gplsi/alia_dogv`)** (`[F118]`) | **`CC-BY-4.0`** (colección y contenido) | 🟢 **Verde (condicionada)** | Ya admitido como `condicionada` en [`fuentes.json`](../../../datos/fuentes.json); obliga a conservar el crédito de atribución a GPLSI/CENID/Universidad de Alicante en la documentación/aviso del modelo. |
| **`EuroParl`** (`[F208]`) | Aviso legal oficial del Parlamento Europeo | 🟢 **Verde (filtrado)** | Reutilización comercial permitida atribuyendo fuente UE (`© European Union – Source: European Parliament` + enlace), excluyendo elementos marcados `© External source`. |
| **`The Stack v2`** (`[F121]`) | Código con metadatos SWHID + `opt-out-v2` | 🟢 **Verde (filtrado)** | Admitir exclusivamente repositorios bajo `MIT`/`Apache-2.0`/`BSD` verificados por SWHID, respetar lista de *opt-out* y evitar emisión literal sin atribución de bloques largos. |
| **Fuentes propias BookOS** (`LicenseRef-BookOS`) | Licencia propietaria BookOS ([`LICENSE`](../../../../LICENSE)) | 🟢 **Verde (tras curación)** | Hoy en `pendiente` en `fuentes.json` hasta deduplicar, actualizar esquema de herramientas y excluir familias de evaluación (`ZenithBench`). |
| **`FineWeb-Edu` / `FineWeb-2` (`[F119]`, `[F120]`) / `DCLM` (`[F122]`) / `HPLT v2.0` (`[F125]`)** | `ODC-By 1.0` (BD) o empaquetado `CC0` sobre **rastreo web** (Common Crawl / archivo web) | 🟡 **Amarillo (riesgo regulatorio UE y `procedencia.py`)** | `ODC-By 1.0` solo licencia la base de datos compilada, **no otorga licencia sobre las páginas web de terceros**. Su uso comercial en Europa requiere ampararse en la excepción de **TDM de la Directiva (UE) 2019/790 Art. 4 (`[F206]`)**, lo cual exige: **(1)** acceso lícito, **(2)** respeto estricto a las reservas de derechos legibles por máquina (**Art. 4(3) *opt-outs*** tanto en `robots.txt` como exclusiones posteriores publicadas por el mantenedor) y **(3)** publicación del resumen de contenido de entrenamiento exigido por el **EU AI Act**. En [`procedencia.py`](../../../zenith_lm/procedencia.py) siguen bloqueados por `tipo="web_rastreada"` salvo cambio explícito de política aprobado por dirección/legal. |
| **`OPUS`** (`[F208]`) | Mezcla por subcorpus (`CC0`, `CC-BY`, `-SA`, **`-NC`**) | 🟡 / 🔴 **Filtrado estricto** | Prohibido ingerir `OPUS` en bloque: descartar todo subcorpus `-NC` (no comercial) y `-SA`, y separar sus scripts `GPLv3`. |
| **`Wikipedia` (`CC-BY-SA-4.0`)** (`[F207]`) | **`CC-BY-SA-4.0`** | 🔴 **Rojo por política conservadora** | Riesgo jurídico no resuelto de que pesos propietarios entrenados sobre `CC-BY-SA` o regurgitaciones literales activen la cláusula *Share-Alike* (obligación de liberar obra derivada bajo la misma licencia) más dificultad práctica de atribución (`BY`). Mantener **excluida** tal como fija [`fuentes.json`](../../../datos/fuentes.json) salvo dictamen jurídico expreso en contra. |
| **`Nemotron-CC`** (`[F123]`) | Términos personalizados NVIDIA | 🔴 **Rojo** | Condiciona/restringe distribución propietaria frente a corpus abiertos limpios (`Common Pile` / `Common Corpus`). |
| **`ArchWiki` (`GFDL`), `MDN` (`CC-BY-SA`), `Fedora Docs` (`CC-BY-SA`), `Pro Git` (`CC-BY-NC-SA`)** | Copyleft / No comercial | 🔴 **Rojo** | Rechazados explícitamente en [`fuentes.json`](../../../datos/fuentes.json) y bloqueados por `procedencia.py`. |

---

## 6. Riesgos de patentes, Libertad de Operación (FTO) y gobernanza interna de BookOS

### 6.1 Evidencia sobre patentes y asimetría de protecciones (`[F200]`, `[F202]`, `[F209]`)

1. **SSMs, atención lineal y FlashAttention:** hasta la fecha de verificación (`2026-12-15`) no se identificaron patentes bloqueantes públicas litigadas que impidan implementaciones *clean-room* de Mamba/Mamba-2, RWKV-6/7 o FlashAttention. No obstante, existe una **asimetría de cobertura defensiva**: `state-spaces/mamba` y `BlinkDL/RWKV-LM` (`Apache-2.0` § 3) conceden licencia expresa de las patentes de sus autores sobre el código aportado, mientras `fla` (`MIT`), `flash-attn` (`BSD-3`), `Liger-Kernel` (`BSD-2`) y `llama.cpp` (`MIT`) no ofrecen concesión expresa de patentes.
2. **Exclusión explícita en `apple/ml-cross-entropy` (`[F200]`):** la cláusula de Apple retiene de forma expresa cualquier derecho de patente sobre obras derivadas o productos que incorporen su software. **Mitigación absoluta:** no incorporar ni enlazar ese repositorio; usar `Liger-Kernel` (`BSD-2`) o kernel Triton propio basado únicamente en la matemática pública de `[F145]`.
3. **Carteras activas de patentes en MoE y cuantización (`[F209]`):** empresas como Google LLC, Microsoft, Meta y NVIDIA mantienen carteras activas y solicitudes publicadas sobre **enrutamiento/balanceo de *Mixture-of-Experts*** y **cuantización de baja precisión / manejo de valores atípicos** (p. ej. `US20230419079A1` y `US20250200277A1` de Google en `[F209]`). Las licencias OSS (`MIT`, `BSD`, `Apache-2.0`) **únicamente licencian patentes titularidad de los autores del código, nunca patentes de terceros**. Si Zenith LM adopta en el futuro MoE o esquemas propietarios de cuantización extrema para distribución comercial a gran escala, es indispensable **vigilancia de Libertad de Operación (FTO)** previa al lanzamiento comercial en EE. UU. y la UE. (Nota adicional: el descarte técnico de MoE en `125M–400M` reduce también exposición innecesaria a patentes de enrutamiento disperso en la fase actual).

### 6.2 Controles de gobernanza e higiene IP dentro del ecosistema BookOS

1. **Separación de licencias entre `zenith-inference` y `Zenith LM`:** tal como advierte [`ciclo-0-1/INFORME.md`](../../mediciones/ciclo-0-1/INFORME.md#L421-L422), el servicio externo `zenith-inference` declara licencia `MIT` heredada de Aster mientras `Zenith LM` y `BookOS` son propietarios (`LicenseRef-BookOS`, [`LICENSE`](../../../../LICENSE)). Si `zenith-inference` va a alojar extensiones nativas o algoritmos propietarios críticos de BookOS, debe decidirse explícitamente antes de su publicación si el binario/código del motor permanece bajo `MIT` o pasa a licencia propietaria (manteniendo intactos los avisos `MIT`/`Apache-2.0` de dependencias de terceros).
2. **Deuda previa de higiene de distribución detectada en Ciclo 0 ([`01-auditoria.md`](../../01-auditoria.md#L13)):** antes de cualquier empaquetado comercial de BookOS sigue pendiente auditar la procedencia de los dos archivos ZIP de tonos de terceros (`191.805.212` bytes) y limpiar artefactos rastreados (`target/`, `.pyc`).
3. **Archivo `NOTICE` y trazabilidad obligatoria en distribución:** cada modelo exportado y binario distribuido de BookOS debe generar automáticamente un archivo de avisos con: (a) todas las atribuciones `CC-BY-4.0` y UE (`ALIA DOGV`, `CATalog CC-BY`, `The Unix Shell`, `EuroParl` cuando proceda) extraídas por [`procedencia.py`](../../../zenith_lm/procedencia.py), (b) los avisos `Apache-2.0`, `MIT` y `BSD-2/3` de `tokenizers`, `Liger-Kernel`, `llama.cpp`, `OpenVINO`/`ONNX Runtime`/`Burn`/`Candle`, y (c) el registro inmutable SHA-256 de cada lote de datos y de cada sesión sintética con profesores `Apache-2.0`/`MIT` (`Qwen3`, `Salamandra`, `DeepSeek-R1`).
