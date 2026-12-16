# ADR-006. Brazos factoriales por separado y comparación a parámetros iguales

Aceptada para el cribado del Ciclo 2.2. No sustituye a ADR-001 ni a ADR-002: C0 sigue siendo el control y no se elige ganador sin resultados.

C1 junta SWA, NoPE en las capas globales y Canon; si C1 gana no se sabría por cuál. Cada factor se implementa como brazo propio sobre C0 (C0+Canon, C0+NoPE-global, C0+SWA), más C1 con los tres y C5 (convolución con puertas y atención, con y sin Canon). Todos viven en `ConfigZenith` con campos cuyo valor por defecto es C0, de modo que C0 conserva exactamente sus operaciones (diferencia 0,0 en logits, pérdida y gradientes frente a una captura previa) y la paridad GQA con llama.cpp.

Los brazos se comparan a igual número de parámetros: `d_ff` es múltiplo de 8 (con 64 no siempre cabe en ±0,5 %) y se elige midiendo la pendiente del recuento, no suponiéndola. Canon sale casi gratis (−0,4 % a −1,6 % de `d_ff`); C5 obliga a −9 % a −14 %. SWA y NoPE no cambian el recuento.

Las variantes no se exportan a GGUF ni tienen referencia NumPy de producción: el exportador `qwen3`, `referencia.py`, `memoria()` y `presupuesto_entrenamiento()` lanzan un error ante una variante, porque una cifra o un archivo que no corresponde al modelo entrenado es peor que no tenerlo. El criterio de despliegue de cada candidato (handoff §8) sigue pendiente.

Límites declarados: la SWA usa máscara densa y no ahorra FLOP; los sitios B y D de Canon, su inicialización y la proporción de C5 (1 de cada 3 capas es atención) son decisiones propias, no verificadas con los artículos originales; C2 y C3 no tienen módulo. [Tabla y pruebas](../10-iso-parametro.md)
