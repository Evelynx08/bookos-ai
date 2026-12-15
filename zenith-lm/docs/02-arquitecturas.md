# 02. Comparación de arquitecturas

| Variante | Coste con contexto L | Qué aporta y qué falta medir |
| --- | --- | --- |
| Atención global MHA | Prefill cuadrático por capa. La caché KV y la atención al decodificar crecen con L. | Recuperación explícita de tokens previos. Cada cabeza almacena su K y V. Útil como referencia matemática y peor caso de memoria. [Attention Is All You Need](https://papers.nips.cc/paper/7181-attention-is-all-you-need) |
| Transformer global GQA | La caché KV se reduce en el factor cabezas Q / cabezas KV frente a MHA. La atención del prefill conserva complejidad cuadrática. | Qwen3 demuestra el grafo y llama.cpp aporta una implementación CPU/GPU reutilizable. FlashAttention reduce tráfico de memoria conservando la atención exacta y el coste asintótico en FLOP. La ventaja de latencia depende del dispositivo. [GQA](https://arxiv.org/abs/2305.13245) · [Qwen3](https://arxiv.org/abs/2505.09388) · [FlashAttention-2](https://arxiv.org/abs/2307.08691) |
| Ventana deslizante, SWA | Por capa, O(L·W) en prefill con un kernel local y caché acotada a W cuando se implementa un búfer circular. | Combinar capas globales permite recuperar información fuera de la ventana. Añade una variable de diseño y el ahorro real depende de cómo el runtime asigna caché. Es un control útil en la ablación a contexto largo. [Mistral 7B](https://arxiv.org/abs/2310.06825) |
| RNN/SSM selectiva, Mamba-2 | Estado independiente de L. El algoritmo paralelo del entrenamiento tiene coste lineal en L para dimensiones fijas. | Menos lectura de historial al decodificar. Comprime información en el estado, lo que cambia la recuperación de hechos exactos. El rendimiento publicado depende de kernels especializados. [Mamba](https://arxiv.org/abs/2312.00752) · [Mamba-2](https://arxiv.org/abs/2405.21060) |
| Gated DeltaNet | Memoria recurrente O(H·dₖ·dᵥ) por capa, más cola de convolución. En entrenamiento se pueden procesar bloques en paralelo dentro de cada tramo. | Aprende a olvidar y a corregir el valor asociado a una clave. La estabilidad numérica y los kernels a baja precisión deben validarse en el hardware objetivo. [Gated Delta Networks](https://arxiv.org/abs/2412.06464) |
| Híbrido GDN 3:1 con GQA global | Combina el estado fijo de GDN con la caché creciente de las capas globales. | Olmo Hybrid aporta comparaciones a 1B y 7B y mantiene una capa global por cada tres recurrentes. Esa evidencia motiva una ablación, con una escala y un dominio distintos a 125M trilingüe para BookOS. [Olmo Hybrid](https://arxiv.org/abs/2604.03444) · [Experimentos de Ai2](https://allenai.org/blog/olmohybrid) |

El candidato híbrido sigue la formulación de Qwen3.5 para que el ensayo pueda aprovechar el runtime existente. El cálculo usa un estado con cabezas de valor, proyectores de claves y cola de convolución de anchura 4. El soporte efectivo de Vulkan para la configuración elegida se debe certificar junto con la equivalencia de pasos recurrentes frente al cálculo por bloques. [Qwen3.5 en Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

El cálculo usa la geometría del 125m (30 capas, dimensión 576, 9 cabezas Q, 3 KV y cabeza de 64). Para conservar 30 capas, el escenario híbrido repite siete veces el bloque 3 GDN + 1 GQA y cierra con 1 GDN + 1 GQA. Es una aproximación 22/8; todavía falta igualar el número de parámetros para la ablación. Por capa GDN se presupuestan 9 cabezas de valor, 3 de clave, estado `9·64·64` y tres posiciones de cola de convolución sobre `(2·3+9)·64` canales. Ambos usan FP32 y suman 3.497.472 bytes para 22 capas. Cada capa GQA almacena `2·3·64·L` valores FP16 para un contexto de `L` tokens. [Cálculo](../zenith_lm/configuracion.py)

| Contexto | GQA, KV FP16 | Híbrido, KV FP16 + estado GDN FP32 | Ahorro |
| --- | ---: | ---: | ---: |
| 2.048 | 45 MiB | 15,34 MiB | 65,92 % |
| 32.768 | 720 MiB | 195,34 MiB | 72,87 % |

El ahorro absoluto pasa de 29,66 a 524,66 MiB. A 2K, GQA permite usar el grafo instalado y verificar los logits de un GGUF propio. El híbrido exige validar otro grafo, sus kernels y la posible pérdida de recuperación. El cálculo de caché excluye espacio de trabajo, alineación y pesos. El presupuesto de escalado incluye activaciones y logits, con 18,25 GiB de subtotal para actualizar un GQA de ≈1,2B con AdamW FP32 a 2K. [Presupuesto](04-entrenamiento-y-datos.md#estimación-de-requisitos)

## Comparación reproducible

1. Fijar particiones, mezcla, presupuesto de tokens, optimizador, vocabulario y ventana de evaluación. Igualar parámetros con ajuste de anchura del FFN y declarar cualquier diferencia residual.
2. Ejecutar tres semillas por arquitectura en la RTX 4060 con el mismo presupuesto. Reportar bits por byte sobre texto retenido ES/CA/EN, calidad de herramientas y recuperación en 2K, 8K y 32K. Así se detectan pérdidas de recuperación que una buena pérdida media puede ocultar. [Lost in the Middle](https://arxiv.org/abs/2307.03172)
3. Repetir inferencia fría y caliente en BookOS/Arc y RTX 4060. Medir memoria real, primer token, prefill, tokens por segundo, latencias p50/p90/p95 y energía por orden. Seleccionar GDN cuando su ventaja sobrepase la dispersión entre semillas y se conserve la latencia necesaria en BookOS.
