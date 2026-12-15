# ADR-001. Transformer GQA como control

Aceptada para el ciclo 0.

Adoptamos RMSNorm previa, GQA, QK-norm, RoPE y SwiGLU, con una única matriz para embeddings y salida. La compatibilidad con el grafo qwen3 permite comprobar con llama.cpp la inferencia de pesos propios sin asumir el coste de un runtime específico. A 2K, el KV FP16 del candidato 125m ocupa 45 MiB antes del espacio de trabajo. El escenario híbrido ahorraría 29,66 MiB en caché y requeriría verificar otro grafo. Reservamos la primera calibración a 125m y 400m. La actualización completa de ≈1,2B excede los 8 GiB con los pesos, gradientes y momentos FP32 solos. [Paridad en CPU](../mediciones/libllama.json) · [Presupuesto](../04-entrenamiento-y-datos.md#estimación-de-requisitos)

Consideramos MHA por simplicidad y SWA por su caché acotada. MHA multiplica la caché por tres en la configuración 125m. SWA merece una ablación cuando la ventana corta sea relevante y requiere medir recuperación. [Comparación](../02-arquitecturas.md) · [Memoria](../03-zenith-lm.md)
