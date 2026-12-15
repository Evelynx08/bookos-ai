# 04. Entrenamiento, procedencia y cómputo

## Orden de entrenamiento

1. Preparar datos ES/CA/EN por lotes licenciados, con deduplicación dentro y entre lenguas antes de partir el corpus. Retener familias semánticas completas y fuentes de evaluación fuera de todo entrenamiento. Medir bytes, tokens, proporciones por idioma y cobertura del dominio. Normalizar a NFC el texto general del corpus y conservar el Unicode exacto en rutas, JSON y ejemplos que deban copiarse literalmente.
2. Entrenar el BPE con muestras equilibradas, registrar versiones y huellas, y medir fertilidad por idioma y exactitud de ida y vuelta. Probar 24K/32K/49K. Mantener el mismo tokenizador en la comparación de arquitecturas.
3. Tras autorización de cómputo y dependencias, portar el grafo a PyTorch y validar logits y gradientes en pequeños ejemplos. Calibrar 10 minutos en la RTX 4060 con BF16 o FP16 según el soporte efectivo, acumulación de gradientes y recomputación de activaciones. Medir tokens/s y memoria pico durante una actualización real, con la cabeza de vocabulario incluida.
4. Preentrenar pesos propios con objetivo causal. Comparar un control desde cero y la posibilidad de destilar secuencias con profesores aprobados. Usar controles pareados con iguales datos y tokens. Para el ajuste supervisado trilingüe, aumentar herramientas nuevas, argumentos tipados, órdenes múltiples, casos ambiguos y abstención, y verificar salidas con un ejecutor simulado de test que no accione el escritorio.
5. Validar FP16 y cuantización por separado. Reutilizar primero PTQ de llama.cpp, y probar entrenamiento consciente de cuantización solo si PTQ empeora herramientas, abstención o copiado literal. QLoRA sirve para adaptar una base congelada, y el preentrenamiento de pesos propios requiere actualizar todos los parámetros. [QLoRA](https://arxiv.org/abs/2305.14314)

Empezar por acciones acota el objetivo. Google declara que FunctionGemma, de 270M, pasó de 58 % a 85 % tras afinar en su propio banco Mobile Actions. SmolLM2-135M se entrenó con dos billones de tokens para su uso general. Un 125M con entre 2 y 10 mil millones de tokens debe juzgarse por las órdenes de BookOS. [FunctionGemma](https://blog.google/innovation-and-ai/technology/developers-tools/functiongemma/) · [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)

## Adquisición y autorización

El manifiesto separa la licencia de colección de los derechos del contenido. Para admitir una entrada, el validador exige evidencia fechada, revisión inmutable mediante commit o SHA-256, atribución cuando cualquiera de las licencias es CC BY 4.0 y ausencia de verificaciones pendientes. Para cada lote adquirido queda cotejar los archivos con la revisión y registrar la procedencia por documento, el alcance, las exclusiones y la atribución que acompañará el corpus. Cada fuente queda en uno de cuatro estados: `aprobada`, `condicionada` (conforme, con una obligación como la atribución CC BY 4.0, que `procedencia.obligaciones` registra), `pendiente` (cuarentena: hay duda sobre los derechos —licencia sin declarar, lote sin verificar o web rastreada— y puede resolverse con evidencia), o `rechazada` (licencia declarada e incompatible, como CC BY-SA, o sin evidencia, revisión o atribución que la sostengan). Dudar no es rechazar: BookOS, LexBOE, PG-19, PressBooks y CATalog completo quedan en `pendiente` y no se leen hasta que se resuelva la duda. El pipeline de datos solo lee las dos primeras: `procedencia.exigir_leible` lanza `PermissionError` con las demás. [Política](../zenith_lm/procedencia.py) · [Manifiesto](../datos/fuentes.json) · [ODC-By §2](https://opendatacommons.org/licenses/by/1-0/)

- Priorizar ejemplos propios escritos para cada idioma, manuales propios autorizados y subconjuntos concretos con licencia compatible. Los lotes de CATalog mezclan fuentes CC0, BY, BY-SA, NC-ND y acuerdos particulares. Evaluar por separado las fuentes CC0 declaradas, como DOGC, DOGV y Les Corts, antes de admitir un lote. [CATalog](https://huggingface.co/datasets/projecte-aina/CATalog)
- FineWeb-2 parte de contenido no inglés extraído de Common Crawl. ODC-By cubre la base en sus términos. Los documentos ES y CA quedan pendientes de cobertura de derechos. Cualquier corpus EN rastreado exige el mismo criterio por lote y fuente. [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/main/README.md) · [ODC-By](https://opendatacommons.org/licenses/by/1-0/)
- Wikipedia queda fuera mediante la política conservadora de este ciclo. La licencia declarada del texto es CC BY-SA 4.0 en los términos aplicables. La admisión requeriría una decisión separada documentada. [Términos Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)
- Salamandra y Qwen3 son candidatos para destilación local de secuencias una vez validadas sus licencias, su revisión y los datos de entrada. Las fichas publican Apache-2.0. Una KL directa entre logits top-k presupone vocabulario y posiciones alineados. ULD se evaluaría como experimento con tokenizadores distintos. Mantener fuera del entrenamiento las conversaciones de usuario, audio personal, la huella de voz y el banco de evaluación. [Salamandra](https://huggingface.co/BSC-LT/salamandra-7b) · [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) · [ULD](https://arxiv.org/abs/2402.12030v3)

### Inventario para estimar la mezcla

`Apta` indica compatibilidad declarada de la fuente y el alcance seleccionado según el manifiesto. El volumen utilizable se certifica después de adquirir y limpiar el lote. Para dimensionar las fuentes con recuento de palabras uso 1,3–1,8 tokens por palabra como supuesto inicial. Ninguna de estas cifras se midió con ZenithTok.

| Fuente | Idioma | Licencia declarada, colección / contenido | Volumen bruto y orden de magnitud | Estado |
| --- | --- | --- | --- | --- |
| Órdenes BookOS | ES | BookOS / BookOS | 12.672.176 bytes en disco, 4.000 filas y 3.046 peticiones distintas con la normalización actual. Los textos de usuario suman 141.958 bytes UTF-8. | Procedencia del generador comprobada. Bloqueada hasta deduplicar, actualizar el contrato y excluir familias de evaluación. [Cotejo](mediciones/seguimiento-ciclo-0.md#corpus) |
| CATalog DOGC | CA | CC0 / CC0 | 70,51 M palabras → ≈92–127 M tokens. | Apta en ese lote. [CATalog](https://huggingface.co/datasets/projecte-aina/CATalog#licensing-information) |
| CATalog DOGV | CA | CC0 / CC0 | 76,48 M palabras → ≈99–138 M tokens. | Apta en ese lote. [CATalog](https://huggingface.co/datasets/projecte-aina/CATalog#licensing-information) |
| CATalog Les Corts | CA | CC0 / CC0 | 26,88 M palabras → ≈35–48 M tokens. | Apta en ese lote. [CATalog](https://huggingface.co/datasets/projecte-aina/CATalog#licensing-information) |
| ALIA DOGV, solo español | ES | CC BY 4.0 / CC BY 4.0 | Dos JSONL de 6.878.933.000 y 130.392.023 bytes, según los metadatos cotejados en el traspaso. En conjunto, 7,01 GB de textos anonimizados en ES y VA. El visor parcial abarca los primeros 5 GB y muestra 679.950 filas. La primera ronda obtuvo 343.346 filas ES en esa vista parcial. | Falta medir el total de filas y el volumen ES tras filtrar y agrupar por signatura con CATalog. [Revisión del lote](https://huggingface.co/datasets/gplsi/alia_dogv/commit/6b061023d4a7e1493321e25045ad6372d903ff83) · [Visor y licencia](https://huggingface.co/datasets/gplsi/alia_dogv) |
| LexBOE | ES | CC BY 4.0 / pendiente | 58.453 filas. A 150–500 tokens de texto por fila serían ≈9–29 M tokens antes de excluir particiones. | Fuera hasta acreditar el alcance de los textos y anexos. [LexBOE](https://huggingface.co/datasets/BSC-LT/LexBOE) |
| The Unix Shell, prosa | EN | CC BY 4.0 / CC BY 4.0 | 154.922 bytes brutos en los siete episodios de la edición 2023.05 según el cotejo del traspaso. A 3–5 bytes por token, ≈31–52 mil tokens brutos. | Única fuente EN apta, con alcance limitado a la prosa didáctica. Pendiente medir el texto filtrado. [Licencia en la revisión fijada](https://raw.githubusercontent.com/swcarpentry/shell-novice/a50591f0a6519cf3d45f0c3ce155248dd4bbe648/LICENSE.md) |
| PressBooks bruto | EN | Mixta / por documento | 1,5 GB de texto UTF-8. A 3–5 bytes por token, ≈300–500 M tokens del total sin filtrar. | Excluida hasta delimitar y acreditar un subconjunto CC BY 4.0. [Common Pile](https://huggingface.co/datasets/common-pile/pressbooks#dataset-statistics) |
| PG-19 | EN | Apache-2.0 / por obra y territorio | 1.973 M tokens de entrenamiento publicados con el recuento original. | Excluida hasta verificar permisos por edición, traducción y territorio. [PG-19](https://github.com/google-deepmind/pg19#dataset-statistics) · [Project Gutenberg](https://www.gutenberg.org/policy/terms_of_use.html) |
| FineWeb-2, CATalog completo y Wikipedia | ES/CA; CA; ES/CA/EN | ODC-By / por página; mixta; CC BY-SA 4.0 | 0 tokens presupuestados en los tres casos. | Fuera de la mezcla por derechos sin acreditar o excluidos por política. [Manifiesto](../datos/fuentes.json) |

La ficha de CATalog confirma 173.872.079 palabras entre los tres lotes CA. El supuesto de 1,3–1,8 tokens por palabra da ≈226–313 M tokens brutos de registro institucional. Faltan ≈87–174 M tokens CA incluso antes de limpiar. En EN, The Unix Shell es la única fuente apta del manifiesto. Siete episodios suman 154.922 bytes brutos, unos 31–52 mil tokens al estimar 3–5 bytes por token, frente a los 400 M del piloto por idioma. La prosa inglesa utilizable será un subconjunto de ese material. En ES queda por medir el subconjunto de ALIA DOGV. El volumen utilizable para los 2.000 M tokens del piloto requiere filtrar y deduplicar por lengua con licencia acreditada. Las 4.000 filas de BookOS se reservan para ajuste supervisado tras su revisión. Los créditos y las condiciones se conservan por edición del DOGV. [Cotejo de fichas y revisiones](mediciones/seguimiento-ciclo-0.md#corpus)

Para autorizar el control 125m desde cero propongo **2.000 M de tokens únicos utilizables**, con al menos **400 M por idioma** y mayoría de material distinto de boletines y actas en cada lengua. Son unos 16 tokens por parámetro, del orden de magnitud del presupuesto conjunto de datos y parámetros que estudia Chinchilla. La cobertura mínima por lengua y género evita que la pérdida media quede dominada por el registro institucional o el idioma mayoritario. El piloto aún debe pasar BPB y ZenithBench. Duplicados y relleno quedan fuera del recuento. Por debajo, entrenar el especialista con ejemplos licenciados y destilación autorizada por secuencias sobre una inicialización propia, junto a un control supervisado con los mismos datos, presupuesto y tokenizador. Si falta autorización para el profesor, usar el control supervisado y mantener Qwen3 como referencia externa. [Chinchilla](https://arxiv.org/abs/2203.15556)

## Estimación de requisitos

La estimación `6·P·T` cubre las multiplicaciones densas de un modelo de `P` parámetros entrenado con `T` tokens. Los 3–8 TFLOP/s son una hipótesis de rendimiento útil equivalente al 10–26 % de los ≈30,2 TFLOP/s teóricos en BF16 denso con acumulación FP32. La cifra se deriva de 24 SM a 2,46 GHz por 512 FLOP por ciclo y SM, obtenidos de la tasa BF16/FP32 de la RTX 4090 en el apéndice A de Ada (165,2 TFLOP/s, 128 SM a 2,52 GHz). Los 60,5 TFLOP/s corresponden al modo BF16 con dispersidad 2:4. La tasa efectiva se calibrará con el optimizador, las activaciones y el contexto previstos. [Chinchilla](https://arxiv.org/abs/2203.15556) · [RTX 4060](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/) · [NVIDIA, arquitectura Ada](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)

| Escenario | Tokens | FLOP aprox. | Días a 8–3 TFLOP/s |
| --- | ---: | ---: | ---: |
| 125m | 2 mil millones | 1.501e+18 | 2.2–5.8 |
| 125m | 10 mil millones | 7.505e+18 | 10.9–29.0 |
| 400m | 8 mil millones | 1.893e+19 | 27.4–73.0 |
| 1.2B (hipótesis) | 24 mil millones | 1.728e+20 | 250.0–666.7 |

La tabla excluye evaluación, E/S y reanudaciones. A 2K, contar solo los pares causales añade idealmente `6·capas·dim_Q·(contexto+1)` FLOP por token en las dos multiplicaciones de atención y sus gradientes. Para el 125m son ≈212 M frente a 750 M en `6·P`. La recomputación completa de bloques puede añadir otra pasada por sus multiplicaciones. Como referencia, repetir una pasada de todas las multiplicaciones densas elevaría su término de `6·P` a `8·P`. Son costes analíticos. La estimación operativa se reemplaza por `T / tokens_por_segundo` observados durante la calibración, con la recomputación elegida.

El subtotal siguiente presupone microlote 1 a 2.048 tokens, una activación residual BF16 guardada por bloque y una matriz materializada de logits FP32 de vocabulario 32.768. Una matriz BF16 de logits ocupa 128 MiB. Si la función de pérdida retiene ambas copias, ocupa 384 MiB. Quedan activaciones internas, gradientes de activaciones, temporales, memoria del escritorio y del runtime. El ensayo debe medir su pico durante una actualización real. [Presupuesto de memoria](03-zenith-lm.md)

| Escenario | Pesos, gradientes y momentos FP32 | Residuales BF16 guardados | Logits FP32 | Subtotal | Margen en 8 GiB antes de temporales |
| --- | ---: | ---: | ---: | ---: | ---: |
| 125m | 1,86 GiB | 67,5 MiB | 256 MiB | 2,18 GiB | 5,82 GiB |
| 400m | 5,88 GiB | 128 MiB | 256 MiB | 6,25 GiB | 1,75 GiB |
| ≈1,2B (hipótesis) | 17,81 GiB | 192 MiB | 256 MiB | 18,25 GiB | −10,25 GiB |

El escenario de 1,2B usa geometría analítica de 32 bloques, dimensión 1.536, 24/8 cabezas Q/KV de 64 y FFN de 6.400. Da 1.195.480.576 parámetros con la fórmula de GQA. La cifra redonda de 1.200 M se usa en la estimación de FLOP. Para 400m, comparar recomputación y pérdida por bloques si se agota el margen de la RTX 4060. Para la actualización completa de 1,2B, 8 GiB obligan a evaluar offload o cómputo externo autorizado. Los 32 GB de RAM permiten preparar lotes y ensayar offload, cuyo coste de transferencia queda por medir.

## Presupuesto del pipeline PyTorch (Ciclo 1)

Es una **estimación** calculada por `zenith_lm.configuracion.presupuesto_entrenamiento`, con todos los tensores en FP32 y sin contar el contexto CUDA, el caché de asignaciones ni la fragmentación. El estado son 16 bytes por parámetro: pesos, gradientes y los dos momentos de AdamW. Las activaciones cuentan los tensores que el backward conserva por bloque (`_activaciones_por_token_y_capa`); con recomputación solo se guarda la entrada de cada bloque y se rehace un bloque cada vez. Los logits se calculan por trozos de 1.024 tokens y se recomputan en el backward, así que solo hay un trozo y su gradiente vivos. La prueba `Presupuesto` coteja esta tabla con el código.

| Modelo | Parámetros | Pesos + gradientes + AdamW MiB | Activaciones 1×2048 sin recomputar MiB | Activaciones 1×2048 recomputando MiB | Logits por trozo MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 125m | 125081664 | 1908.59 | 2970.00 | 234.00 | 256.00 |
| 400m | 394335232 | 6017.08 | 5632.00 | 432.00 | 256.00 |

Sin recomputar, el 125m a microlote 1 y 2.048 tokens sumaría ≈5,0 GiB y no dejaría margen en 8 GiB; recomputando, ≈2,3 GiB. Esa diferencia es lo que se mide en la calibración de la RTX 4060, no un resultado. Qué está medido y qué no consta en [`mediciones/ciclo-1/ESTADO.md`](mediciones/ciclo-1/ESTADO.md).

La medición CPU del 125M hizo dos actualizaciones por escenario con entradas aleatorias, FP32 y microlote 1. Cada escenario arrancó un proceso independiente, porque `VmHWM` solo crece durante la vida del proceso. El subtotal analítico describe tensores y el pico medido incluye bibliotecas y temporales del proceso. [Registro de memoria CPU](mediciones/ciclo-1/memoria-cpu.json)

| Contexto | Recomputa | Subtotal analítico MiB | Pico RSS CPU MiB |
| ---: | --- | ---: | ---: |
| 256 | Sí | 2.193,85 | 2.473 |
| 256 | — | 2.535,85 | 2.826 |
| 1.024 | Sí | 2.281,60 | 2.622 |
| 1.024 | — | 3.649,60 | 4.156 |

El script admite `--cuda` para repetir esos cuatro escenarios con picos de memoria asignada y reservada. La medición CUDA y la calibración de 10 minutos a contexto de producción se registrarán en el equipo con RTX 4060. [Script](mediciones/ciclo-1/medir_memoria.py) · [Protocolo](09-protocolo-ciclo-2.md)
