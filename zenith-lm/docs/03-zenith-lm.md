# 03. Diseño de Zenith LM

El candidato de partida es un Transformer decoder causal denso. Cada bloque aplica RMSNorm previa, atención GQA con QK-norm y RoPE, y un FFN SwiGLU. Las dos ramas son residuales. La RMSNorm de salida proyecta con la matriz de embeddings de entrada, que se guarda una sola vez. Zenith usa el grafo `qwen3` de llama.cpp, con tokenizador y pesos bajo su control. El preset 125m comparte la geometría de bloques de SmolLM2-135M (576/30/9/3/1536) y usa QK-norm y un vocabulario de partida de 32K frente a los 49.152 de SmolLM2. SmolLM2 sirve de control de tamaño y se evaluaría como referencia externa con su propia tokenización. [Informe Qwen3](https://arxiv.org/abs/2505.09388) · [Configuración SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json) · [Implementación](../zenith_lm/referencia.py)

| Preset | Dimensión | Capas | Cabezas Q/KV | Dim. cabeza | FFN | Vocabulario | Contexto inicial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 125m | 576 | 30 | 9/3 | 64 | 1536 | 32768 | 2048 |
| 400m | 1024 | 32 | 16/4 | 64 | 2816 | 32768 | 2048 |

Los parámetros incluyen embeddings, normalizaciones y proyecciones sin sesgos. Con `d` de dimensión residual, `q` y `k` de anchura total Q y KV, `h` por cabeza, `f` de FFN, `L` capas y `V` vocabulario, el recuento es `V·d + d + L·(2·d·q + 2·d·k + 2·h + 2·d + 3·d·f)`. El oráculo NumPy permite comparar logits, prefijos, pasos incrementales y causalidad. Para las pruebas del grafo se inicializan pesos con una semilla y una escala dependiente de la proyección. La inicialización para entrenamiento se validará con curvas de pérdida y gradiente.

Con el modelo de tres capas de la suite, secuencia completa y decodificación incremental difieren como máximo en `5,33 × 10⁻¹⁵` en FP64 y `2,92 × 10⁻⁶` en FP32. Al cambiar un token, los logits anteriores tienen diferencia exactamente cero en ambos casos. [Prueba del oráculo](../tests/test_modelo.py)

| Modelo | Parámetros | FP32 MiB | FP16 MiB | INT4 ideal MiB | KV 2K MiB | KV 32K MiB | AdamW GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 125m | 125081664 | 477.15 | 238.57 | 59.64 | 45.00 | 720.00 | 1.86 |
| 400m | 394335232 | 1504.27 | 752.13 | 188.03 | 64.00 | 1024.00 | 5.88 |
| Qwen3-1.7B | 1720574976 | 6563.47 | 3281.74 | 820.43 | 224.00 | 3584.00 | 25.64 |

La KV ocupa `2·B·L·C·H_KV·d_h` bytes por sesión, con `B=2` en FP16 y `C` tokens. INT4 ideal solo multiplica parámetros por medio byte. GGUF cuantizado añade escalas y tensores en otras precisiones. AdamW FP32 suma pesos, gradientes y dos momentos FP32 (16 bytes por parámetro). Activaciones, CUDA, búferes y temporales del optimizador requieren margen. Las cifras de Qwen3 son nominales y proceden de su configuración publicada. [Configuración Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) · [Cálculo](../zenith_lm/configuracion.py)

## Tokenizador y artefactos

BPE ByteLevel con los 256 bytes del alfabeto base y 32 IDs reservados. El pretokenizador implementa el patrón `qwen2` que interpreta GGUF en llama.cpp. Separa dígitos individuales. El texto de interfaz conserva sus bytes de entrada, incluidas las secuencias Unicode descompuestas en nombres de archivo. El cargador verifica SHA-256 y restablece el modo de Tokenizers que trata los delimitadores especiales del contenido como texto. La huella comprueba integridad entre archivos y requiere una fuente de confianza para verificar autenticidad. [Tokenizador](../zenith_lm/tokenizador.py) · [llama.cpp 39febd2ad](https://github.com/ggml-org/llama.cpp/blob/39febd2ad/src/llama-vocab.cpp)

La evidencia CPU compara los 3.072 logits de ocho prefijos con `libllama` del motor instalado. El error absoluto máximo es `2,265 × 10⁻⁶`. Coinciden los 10.152 IDs de 396 textos, incluidas las 387 frases del banco y muestras con NFD, emoji, controles literales, espacios y cifras. El GGUF FP32 de verificación pesa 552.960 bytes para 135.712 parámetros. El pico RSS del proceso completo fue de unos 66 MiB. [Medición](mediciones/libllama.json) · [Reproducción](mediciones/reproducir_cpu.py) · [Especificación GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)

Por HTTP, llama-server devuelve las 384 log-probabilidades previas al muestreo de cada uno de esos ocho prefijos, con error absoluto máximo de `3,815 × 10⁻⁶` frente al oráculo. En dos, el token codicioso acaba en `0xC3`, el primer byte de un carácter de dos, y el servidor descarta su registro. La prueba fuerza entonces un carácter completo con `logit_bias`. En los otros seis, las probabilidades son idénticas bit a bit con y sin sesgo. [Registro HTTP](mediciones/http.json) · [Prueba](../tests/test_exportacion.py)

## Escalado

32K de vocabulario es el punto inicial. Se ensayarán 24K, 32K y 49K en corpus idénticos y UTF-8 retenido. Se ponderarán cobertura, fertilidad, bytes por token, compresión de órdenes de BookOS y el coste de los embeddings. A la anchura del 125m, añadir 16.384 entradas supone 9.437.184 parámetros. El contexto objetivo se incrementa tras constatar recuperación, memoria y latencia. El preset 400m prepara la comparación de escala, y 1,2B queda como escenario de presupuesto.
