# Auditoría legal y de propiedad intelectual — Ciclo 2.1

**Esto no es asesoramiento jurídico.** Recoge lo que dicen los textos leídos el 2026-12-16 y separa cinco clases: **PE** prohibición expresa · **OC** obligación de cumplimiento · **RC** restricción contractual · **IJ** incertidumbre jurídica · **DCP** decisión conservadora del proyecto. Un texto leído en bruto (fichero `LICENSE`) pesa más que un resumen del extractor web. Zenith LM se trata como **propietario, de código cerrado, con pesos entrenados desde cero**.

## 1. Lo que no se pudo verificar

- **EUR-Lex bloquea clientes automáticos**. La Directiva 2019/790 se leyó en el DOUE L 130 espejado por el BOE (arts. 3 y 4, texto español). El **Reglamento 2024/1689** (AI Act) **no se verificó en EUR-Lex**: los arts. 51, 53 y 111(3) se leyeron en un sitio no oficial. El art. 113, el considerando 98 y las directrices de la Comisión sobre GPAI **no se verificaron**.
- Tampoco se verificaron: condiciones de reutilización de DOGC, DOGV y Les Corts en sus sedes originales; Wikimedia Terms of Use; OSCAR; OPUS/EuroParl; subconjuntos de Common Pile; ToS de la API de DeepSeek; la AUP de Llama 3.2; la transposición española de la Directiva (RDL 24/2021); los Business Terms de OpenAI.
- El texto de los ToS de consumo de Anthropic llegó como resumen: la expresión «build or train AI models» no es literal.

## 2. Qué impide usar respuestas de ChatGPT, Claude o Gemini como corpus

Los tres proveedores reconocen que el usuario posee la salida. La barrera es una **cláusula de no competencia**, no una prohibición general de entrenar:

| Proveedor (versión) | Cláusula | Clase |
|---|---|---|
| OpenAI Terms of Use («Updated: January 16, 2026») | «Using Output to develop models that compete with OpenAI» | PE condicionada a «competir» |
| Anthropic Commercial Terms (D.4, efectivo 2025-06-17) | prohíbe acceder «to build a competing product or service, including to train competing AI models» | PE condicionada |
| Anthropic Consumer Terms (efectivo 2025-10-08, §3) | desarrollar productos o servicios que compitan | PE condicionada (resumen) |
| Gemini API Additional Terms (efectivo 2026-03-23) | «You may not use the Services to develop models that compete with the Services» | PE condicionada |

Si Zenith LM «compite» es una valoración jurídica incierta (**IJ**): un modelo local de 125M–400M dentro de un producto de escritorio dudosamente compite con un LLM general, pero Zenith LM es un modelo de lenguaje de propósito general. Con esa duda, el estado `rechazada` es una **DCP correcta**. El texto del repositorio («prohibido sin excepciones») sobredimensiona la cláusula. Uso solo como evaluador sin que sus salidas entren en los pesos: no encaja con claridad en «develop models» (IJ; no recomendado sin revisar el texto).

## 3. Modelos profesores y pesos

| Recurso | Licencia leída | Restricción concreta | Clase | ¿Compatible con distribución propietaria? |
|---|---|---|---|---|
| Gemma (ToU, modificado 2026-04-01) | Términos + PUP | Destilar o entrenar con datos sintéticos de Gemma hace de tu modelo un *Model Derivative*, pero «Outputs are not deemed Model Derivatives». §3.1: copia del acuerdo, trasladar las restricciones por contrato, marcar cambios, Notice. §3.2: Google puede restringir el uso «remotely or otherwise». La PUP no menciona entrenar otros modelos | RC | Condicionado: el modelo hereda restricciones |
| Llama 3.2 (2024-09-25) | Community License + AUP | Entrenar con los materiales «or any outputs or results» obliga a que el nombre empiece por «Llama» y a «Built with Llama». El umbral de 700M MAU es irrelevante para BookOS | OC + marca | Condicionado (efecto de marca) |
| DeepSeek-V3 (LICENSE-MODEL v1.0) | Licencia propia + Attachment A | La destilación y los datos sintéticos crean un *Derivative*; las restricciones de uso del Attachment A deben trasladarse | RC | Condicionado |
| DeepSeek-R1 | MIT en la tarjeta | Sin restricción en la tarjeta; los destilados Qwen/Llama conservan su licencia base. ToS de la API: **NV** | — | Sí (pesos) |
| LFM2 (LFM Open License v1.0) | Propia | Umbral de 10 M USD de ingresos con afiliadas (§1 «or more» frente a §5(b) «exceeds»). No define *outputs* ni destilación | RC + IJ | Condicionado a ingresos |
| Qwen3.5-4B/9B, Salamandra 7B Instruct, Granite 4.0-h-350m | `apache-2.0` en metadatos de HF | Ninguna cláusula sobre salidas | sin restricción en tarjeta | Sí para los pesos; las salidas son IJ |
| Qwen2.5-3B | Qwen Research License (2024-09-19) | Uso comercial exige licencia | RC | No |

**Apache-2.0 o MIT sobre los pesos no cubre las salidas ni lo memorizado** (Salamandra se preentrenó con web rastreada). Los candidatos permisivos pueden usarse como profesores solo tras fijar revisión y SHA-256, filtrar reproducción literal y poner `salidas_autorizadas: true` (hoy `false`, correcto).

## 4. Corpus

| Recurso | Lo que dice | Clase | Decisión |
|---|---|---|---|
| Wikipedia / Wikimedia (CC BY-SA 4.0) | La condición SA se activa al compartir *Adapted Material*. El texto no menciona entrenamiento. Argumentos a favor del contagio: los pesos como obra derivada o la regurgitación como copia adaptada. En contra: el art. 4 de la Directiva exime la copia de entrenamiento, los pesos no contienen copias identificables, SA solo actúa al compartir material adaptado. Sin jurisprudencia verificada | IJ + OC (atribución) | Mantener excluida (DCP). Reversible con dictamen letrado |
| CATalog | «No tiene licencia unificada». CC0 para DOGC, DOGV, Les Corts, Parlament, BOUA; CC-BY-4.0 para TDX y MaCoCu; CC-BY-SA para Wikipedia y CaWac; **CC-BY-NC-ND** para IB3, Vilaweb, Nació Digital y ACN. La etiqueta CC0 de OSCAR y Crawling populars describe el empaquetado, no el texto subyacente | RC / IJ | Solo DOGC/DOGV/Les Corts, como hoy. Falta la regla que impida admitir «CC0 de contenedor» en subconjuntos rastreados (A5-8) |
| ALIA DOGV | CC-BY-4.0, con atribución BibTeX | OC | Sí; aviso en NOTICE |
| FineWeb-2, HPLT 2.0 | `odc-by` o `cc0` solo del empaquetado: el texto no es de ellos; el usuario responde de la Directiva | IJ + OC | Seguir bloqueados (`web_rastreada`) |
| Common Corpus | Datos «uncopyrighted or freely licensed», con campo `license` por documento | OC | Filtrar y registrar por documento |
| Common Pile / Pressbooks | Mezcla CC BY-SA | IJ | Filtrar por licencia de cada documento |
| The Unix Shell (Carpentries) | CC BY 4.0 | OC | Sí, con atribución |
| OPUS / EuroParl | **NV** | IJ | Leer el aviso legal antes de usar |

## 5. Unión Europea

- **Directiva 2019/790.** El art. 3 se limita a organismos de investigación y patrimonio cultural. El **art. 4 aplica a cualquiera con acceso legítimo** (también a una empresa comercial) salvo que el titular lo reserve «de manera adecuada, como medios de lectura mecánica» en contenido en línea (OC). Qué cuenta como lectura mecánica (robots.txt, metadatos, TDMRep) es **IJ**: la Directiva no lo define. Guardar prueba del opt-out por URL y fecha es una buena práctica (DCP), no una obligación literal.
- **AI Act.** Las obligaciones de proveedores de modelos de propósito general (art. 53(1): política de derechos de autor y resumen del contenido de entrenamiento) no se eximen para pesos propietarios. Un modelo de 125M–400M con ~2–20B tokens queda unos **cuatro órdenes por debajo** de 10²³ FLOP (6·N·D ≈ 5·10¹⁸ para 400M con 20B tokens; cálculo propio), pero que sea o no GPAI es **IJ** y depende de las directrices (**NV**). El uso en un sistema integrado puede traer otras obligaciones, no analizadas.

## 6. Patentes

| Patente | Titular y estado | Alcance de la reivindicación 1 | Relevancia |
|---|---|---|---|
| US20230419079A1 → US12067476B2 | **Google**, concedida (prioridad 2016, expira ~2037) | MoE disperso con subsistema de compuerta | Solo si se adopta MoE (descartado a 125M–400M) |
| US20250200277A1 | **Huawei** (no Google), solicitud pendiente, prioridad 2023-12-19 | Conversión de coma flotante a coma fija dinámica con recorte | Cuantización con recorte propia |

Ninguna afecta a un Transformer denso. No hay libertad de operación acreditada: antes de un lanzamiento comercial con MoE o cuantización propia, búsqueda profesional de FTO.

## 7. Dependencias

Liger-Kernel BSD-2 · flash-linear-attention MIT · mamba Apache-2.0 · causal-conv1d BSD-3 · Triton, bitsandbytes, ONNX Runtime, llama.cpp/ggml MIT · tokenizers y OpenVINO Apache-2.0 · multilingual-e5-small MIT. Todas permiten distribución propietaria cumpliendo avisos (OC). **Apple ml-cross-entropy:** la `LICENSE` leída completa concede licencia para «use, reproduce, modify and redistribute… source and/or binary forms» y solo excluye patentes. La afirmación del repositorio de que está prohibida su redistribución es **incorrecta**. Usar Liger-Kernel en su lugar sigue siendo prudente (DCP): falta concesión de patentes y la palabra «personal» es ambigua.

## 8. Revisión de las conclusiones de Antigravity

| Conclusión | Veredicto |
|---|---|
| Wikipedia excluida | Decisión correcta como DCP; incompleta al presentar el contagio SA sin contraargumentos |
| Gemma «BLOQUEADO» | Correcto que la destilación crea derivado; exagerado el bloqueo (es RC con herencia) y faltan las obligaciones de §3.1 y la restricción remota |
| Llama | Correcto en prefijo y atribución; el MAU no es motivo; numeración «1.b.v» sin confirmar (la página muestra 1.b.i) |
| DeepSeek V3 frente a R1 | Correcto y confirmado; faltan los ToS de la API |
| LFM2 | Umbral correcto; falta la ambigüedad «or more»/«exceeds» y el alcance de *Derivative Work* |
| «Profesores permisivos» | Incompleto: Apache/MIT no autorizan por sí las salidas |
| Apple CCE | Incorrecto en el texto citado |
| F209 | Incorrecto en titularidad y estado |

## 9. Hallazgos

| ID | Gr. | Hallazgo | Corrección | Resolución | Fase |
|---|---|---|---|---|---|
| A5-8 | **P1** | Subconjuntos web de CATalog etiquetados CC0 (Colossal OSCAR, OSCAR, Crawling populars) pueden eludir la puerta `web_rastreada` si algún día se admiten por «CC0» | Regla en `procedencia.py` o ADR-004: la licencia del contenedor no sustituye a la del contenido en origen web | Test que rechaza `licencia_contenido` nula en origen web | Corpus |
| A5-9 | **P1** | F209 atribuye a Google una patente de Huawei y no distingue concedida de pendiente | Reescribir F209 con titular, estado y alcance | Tabla de patentes corregida; FTO profesional antes de MoE o cuantización con recorte | Cuantización / MoE |
| A5-1 | P2 | «Prohibido sin excepciones» no refleja la cláusula de no competencia; fecha de F193 y URL de F195 desactualizadas | Reformular como PE condicionada + DCP | El texto cita la cláusula literal | Sintético |
| A5-2 | P2 | Gemma presentada como bloqueo; es RC con herencia | Reclasificar | Cláusula citada en la tabla | Profesores |
| A5-3 | P2 | Llama: el motivo real es marca y atribución | Reclasificar; quitar el MAU como motivo | Tabla corregida | Profesores |
| A5-4 | P2 | «Permisivo» no equivale a salidas autorizadas | `salidas_autorizadas: true` solo con revisión y SHA fijados y filtro de reproducción | Fichas completas | Sintético |
| A5-6 | P2 | Wikipedia: contagio SA presentado cercano a hecho | Etiquetar «IJ + DCP» con ambos argumentos | Nota de política | Corpus |
| A5-7 | P2 | Cita errónea de la licencia de Apple CCE (F200) | Reclasificar a condicionado/IJ | Cita correcta | Kernels |
| A5-10 | P2 | AI Act y Directiva sin fuente primaria en el repo | Copia local del DOUE; citar arts. 51(2), 53, 111(3), 113 | Nota con artículos y FLOP; letrado decide si es GPAI | Antes de distribuir |
| A5-5 | P3 | LFM2: matiz «or more»/«exceeds» y *Derivative Work* | Citar §1/§5(b) | Tabla revisada | Profesores |
| A5-11 | P3 | NOTICE incompleto (Triton, PyTorch, bitsandbytes, atribución de Carpentries) | Generarlo desde `procedencia.py` y un manifiesto de dependencias | NOTICE completo | Distribución |

**Ningún hallazgo legal es P0.** El estado actual del repo (solo DOGC/DOGV/Les Corts, ALIA DOGV y The Unix Shell; profesores en cuarentena; APIs rechazadas) es conservador y no infringe nada de lo leído.
