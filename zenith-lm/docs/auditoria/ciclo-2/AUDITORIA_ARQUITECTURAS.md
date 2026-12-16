# Auditoría de arquitecturas — Ciclo 2.1

No se elige ninguna arquitectura ganadora: no hay resultados experimentales. **GQA (C0) se mantiene como control.** Los cálculos están en `AUDITORIA_MATEMATICA.md`. Clase de evidencia: **D** directa, desde cero a ≤500M · **S** a escala superior · **H** hipótesis · **NV** no verificado.

## 1. Qué existe realmente en el repositorio

| Componente | Estado verificado | Qué falta para ser entrenable |
|---|---|---|
| Transformer GQA denso (`modelo.py`) | `nn.Module` completo, con `repeat_interleave`, QK-norm, RoPE y SwiGLU. Las pruebas pasan (97 en total) | Nada para C0. `enable_gqa=True` es idéntico (diferencia 0,0) |
| `gdn_recurrente`, `gdn_wy` (`ablacion.py`) | Funciones NumPy/Torch sin proyecciones, convolución causal, puerta de salida ni normalización. Verificadas con 4 pruebas | Módulo `nn.Module`, kernel (`fla` o propio), inicialización, caché de estado, exportación |
| `atencion_ventana` (SWA) | Función con máscara densa: no ahorra FLOP ni memoria | Ventana nativa y caché circular |
| Mamba-2, RWKV-7, Hymba, Canon | No existen en el repo | Todo |
| Presets 125M y 400M | Existen | Presets híbridos y tabla iso-parámetro |

Una función matemática aislada **no** es una arquitectura entrenable. Esta distinción corrige lecturas optimistas de la tabla de estado.

## 2. Evaluación de C0–C6

| Cand. | Evidencia | Kernels | Cambio en `modelo.py` | Riesgo a 5–30M | Veredicto |
|---|---|---|---|---|---|
| **C0** GQA | D (MobileLLM, SmolLM2) | Ninguno | Mínimo | Referencia | Control. Conservar 30L/576d **y** 16L/768d |
| **C1** SWA + RNoPE + Canon | SWA: S, y Gemma está destilado. Canon: S (1,3B/100B tokens). NoPE: S | Ventana nativa para ahorrar de verdad; conv1d causal | Pequeño | Bajo. Con contexto 2K el efecto de SWA es mínimo y puede ser neutral | Implementable ya; **separar los tres factores** (A2-2) |
| **C2** GDN 3:1 | S (1,3B/100B); 400M/15B `NV`. Híbridos del artículo: GDN+SWA y GDN+Mamba-2, **no** GDN+GQA global | `fla` (Triton) o kernel propio. `ablacion.py` es solo referencia | Grande | Medio-alto: el mezclador pesa 1,9× el de GQA en 16L/768d (2,98M frente a 1,57M) y hay pocos tokens | Evidencia insuficiente a 5–15M. Brazo de prueba a 30M o más |
| **C3** Mamba-2 + GQA | D/S: Mamba-2 a 130M/370M con 300B tokens | `mamba-ssm` (CUDA/Triton) | Grande | Medio-alto; falla en recuerdo asociativo sin regla delta | Control de la familia SSM, no ganador a priori |
| **C4** Hymba | D en 125M/350M, pero con 1T/250B tokens | Doble despacho, meta-tokens, KV compartido | Muy grande | Alto: la ingeniería supera el beneficio medible a 125M | **Riesgo desproporcionado ahora; posponer** |
| **C5** estilo LFM2 (convolución con puertas + GQA) | H (solo hay artículo, sin pesos) | Ninguno | Pequeño-medio | Medio: depende de 6 capas GQA para todo el recuerdo largo | Barato de probar; buen candidato a 30M |
| **C6** ablaciones (ReLU², Derf, SVFormer, MLA) | ReLU² D parcial; Derf H; SVFormer es un trueque; MLA a 400M descartado con razón | Ninguno | Pequeño por componente | Bajo-medio | Ablaciones una a una sobre el ganador |

**Qué merece combinarse:** Canon aislado sobre GQA, y SWA sobre GQA, son los dos cambios más baratos y no necesitan kernels. **Qué requiere kernels propios:** C2, C3, C4. **Qué podría perder calidad a escala reducida:** C2 y C3 (mezclador caro frente a pocos tokens) y cualquier ahorro de KV (irrelevante a 2K de contexto: el KV de C0 en 16L es 32 MiB).

## 3. Hallazgos

| ID | Gr. | Hallazgo | Corrección | Resolución | Fase |
|---|---|---|---|---|---|
| A2-1 | **P1** | La tabla iso-parámetro de C2–C5 es falsa: d_ff debe bajar entre −12,5 % y −37,5 % (detalle en `AUDITORIA_MATEMATICA.md` §4) | Tabla de diseño por candidato con recuento por componente | Test de conteo por candidato | Antes de implementar C2–C5 |
| A2-2 | **P1** | C1 agrupa SWA+RNoPE+Canon y C2 agrupa GDN+RNoPE+Canon: no hay brazo C0+Canon ni C0+NoPE. Si ganan no se sabe por qué; va contra «GQA es el control» | Brazos adicionales baratos: C0+Canon, C0+NoPE-global, C0+SWA solo; C2 sin Canon | Matriz factorial mínima en el plan (3 brazos a 30M, 3 semillas) | Plan experimental |
| A2-9 | P2 | «Canon ≈30 % menos de tokens»: el resumen da 1,3B/100B tokens y no menciona esa cifra | Rebajar a hipótesis | Cita con tabla y escala | Informe |
| A2-10 | P2 | GDN «demostrado SLM <500M»: solo parcial | Reetiquetar C2 como hipótesis | Fuente exacta | Informe |
| A2-11 | P2 | SVFormer presentado como mejor ratio; es un compromiso | Medir pérdida a 30M | Resultado medido | Plan |
| A2-13 | P2 | A ~10M con V=32K los pilotos casi no distinguen mezcladores: el 53–59 % son embeddings | Comparar a ≥30M, o V reducido, o parámetros no-embedding; medir embeddings factorizados (E=d/2) en vez de descartarlos por argumento | Pilotos con IC reportado y ≥3 semillas | Plan |
| A2-16 | P3 | Evidencia «demostrada» que usa 100B–3T tokens frente a 2–20B de Zenith | Columna «tokens de la evidencia» | Matriz con tokens | Informe |

## 4. Alternativas omitidas que merecen sitio

1. **Canon sobre GQA denso** (A2-2): el factor que más se atribuye a C1/C2, sin aislar.
2. **GDN o Mamba-2 con SWA en lugar de GQA global**: es lo que prueba el artículo de GDN.
3. **RWKV-7** como brazo recurrente: existe a 0,19B–0,4B pero con 3,1T tokens, y llama.cpp ya lo soporta.
4. **KV compartido entre capas (CLA)** frente a MLA, para recortar KV con un cambio mínimo.
5. **Embeddings factorizados** E=d/2 a ≤30M: medir, no descartar con argumento teórico.
6. **MobileLLM-LS** (compartir bloque adyacente): coste bajo.

## 5. Profundo frente a equilibrado (125M)

30L/576d y 16L/768d tienen +0,62 % de parámetros totales pero −5,2 % en no-embedding y −5,9 % en FLOP/token. La literatura (Bian et al., ICML 2025, citado por Antigravity) apunta a un efecto de latencia secuencial que **no se verificó aquí**. Se mantienen las dos formas como brazos de C0; la elección se decide con la medición de tokens/s, calidad y latencia de decodificación en el hardware de destino.

## 6. Inferencia y Zenith Inference

llama.cpp (rama principal, `src/llama-arch.cpp`) incluye `qwen3`, `qwen3next`, `qwen35`, `mamba2`, `rwkv7`, `jamba`, `falcon-h1`, `granitehybrid`, `nemotron_h`, `lfm2` y `kimi-linear`. **No hay una arquitectura GDN genérica**: GDN solo aparece dentro de los híbridos de topología fija `qwen3next` y `qwen35`. Zenith Inference **no tiene motor propio**: supervisa un `llama-server` externo (`39febd2ad`). `exportar_gguf.py` solo emite `qwen3`.

- A4-12 (P2): un GDN propio solo corre si su GGUF reproduce el esquema de tensores y el grafo de `qwen3next`/`qwen35`, o si se añade una arquitectura a llama.cpp (hparams, tensores, grafo, kernel de la regla delta para CPU y Vulkan, estado recurrente en la caché): del orden de miles de líneas de C++ más el mantenimiento de un fork [E]. Un backend nativo en Zenith Inference sigue siendo una opción válida **si el beneficio medido lo justifica**; se documenta su coste, no se descarta.
- **Criterio de despliegue por candidato** (nuevo): (i) arquitectura upstream sí/no; (ii) conversión a GGUF y paridad de logits en 20 tokens; (iii) coste estimado de backend. Ningún candidato «no upstream» pasa al entrenamiento de 125M sin una decisión explícita de mantener un fork o un backend nativo.

## 7. Capacidades de BookOS

Ninguna arquitectura puede evaluarse por pérdida de validación solamente. En preentrenamiento se miden **ZB-LM** (bits por byte) y **ZB-Long** (aguja, con contexto de entrenamiento ≤2K) más las sintéticas de recuerdo (MQAR, copia, aguja). **ZB-Tool, ZB-Safety y abstención requieren postentrenamiento**: un modelo base de 30M no sigue instrucciones y esas puntuaciones no discriminan arquitecturas. El modelo propone acciones; Zenith Assistant mantiene permisos, validación y ejecución, y esa frontera no cambia con la arquitectura.
