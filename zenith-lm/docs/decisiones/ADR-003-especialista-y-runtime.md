# ADR-003. Especialista de acciones y reutilización de Aster

Aceptada para los primeros pilotos.

El 125m se dimensiona para acciones trilingües con contexto inicial de 2K. 400m se ensaya si la curva de escalado lo justifica. La alternativa de partir de 1,2B eleva el coste estimado a un orden incompatible con la máquina inicial. El ajuste LoRA de Qwen3 se conserva como control de producción.

Exportamos GGUF y reutilizamos Aster para supervisión, caché e inferencia. Un daemon específico duplicaría funciones ya integradas. La selección por artefacto conserva una vía explícita para volver al modelo anterior. [Presupuesto](../04-entrenamiento-y-datos.md) · [Integración](../05-integracion.md)
