# Handoff para Codex — Ciclo 2.2

Instrucciones concretas derivadas de la auditoría independiente. Los IDs remiten a `REGISTRO_HALLAZGOS.md`. **Obligatorio** = bloquea la fase indicada; *opcional* = mejora sin bloquear. Autorizaciones por fase en `VEREDICTO.md`. **No elegir arquitectura ganadora sin resultados experimentales.**

## 0. Reglas generales

- Sin dependencias nuevas sin autorización explícita (afecta a `sentencepiece`, `age`/`gpg` y `fla`/`mamba-ssm`, que solo se instalan en el entorno de la pista B tras autorización).
- Cada paso debe compilar y pasar la suite (`unittest discover -s zenith-lm/tests`, hoy 97 pruebas, 3 omitidas) antes del siguiente.
- No modificar ADR históricos ni los documentos de Antigravity: un cambio de decisión va en un ADR nuevo.
- Modificar `modelo.py` sin romper la paridad GQA de C0 (el error actual es ≈2,3e-6 en 3.072 logits frente a llama.cpp).

## 1. Orden de implementación

| # | Paso | Cierra | Obligatorio |
|---|---|---|---|
| 1 | Tabla de diseño iso-parámetro por candidato y recuento independiente | A2-1 | Sí |
| 2 | Inicialización por tipo de tensor con error ante nombre desconocido | A2-7 | Sí |
| 3 | C0 con `enable_gqa=True` como opción (misma salida; diferencia 0,0) y pruebas de paridad | — | Opcional |
| 4 | Brazos baratos sin kernels: Canon sobre C0, NoPE-global, SWA nativa (C1 por factores), C5 | A2-2, A2-8 | Sí (para el cribado) |
| 5 | Calibración CUDA (EXP-C1, C2, C3) | A4-1, A4-2, A4-10 | Sí |
| 6 | Cambios de entrenamiento y Colab (§3) | A4-3 a A4-11 | Sí, antes de usar Colab |
| 7 | Corpus, partición y tokenizador (§4) | A3-1 a A3-8 | Sí, antes del cribado |
| 8 | Nivel −1 (`PLAN_EXPERIMENTAL_OPTIMIZADO.md`) | — | Tras 5–7 |
| 9 | C2 (GDN) y C3 (Mamba-2) con kernels | A2-5, A2-6 | Solo si el plan los incluye tras el Nivel −1 |

## 2. Candidatos autorizados

| Candidato | Prototipo | Cribado | Notas |
|---|---|---|---|
| C0 GQA (30L/576d y 16L/768d) | Sí | Sí | Control. Siempre promovido |
| C0+Canon, C0+NoPE-global, C0+SWA | Sí | Sí | Brazos factoriales (A2-2) |
| C1 SWA+RNoPE+Canon | Sí | Sí | Tras los factoriales |
| C5 convolución con puertas + GQA | Sí | Sí | Barato; sin kernels |
| C2 GDN 3:1 | Sí (con `ablacion.py` y FP32) | Solo en el brazo de 24 h o a 30M | Kernel `fla` en la pista B únicamente |
| C3 Mamba-2 + GQA | Sí | Control de familia en 24 h | Fijar `expand` (A2-4) |
| C4 Hymba | **No** | **No** | Riesgo desproporcionado (ver `AUDITORIA_ARQUITECTURAS.md` §2) |
| C6 (ReLU², Derf, SVFormer, MLA) | Ablaciones | Sobre el ganador | MLA descartado a 400M |
| Embeddings factorizados (E=d/2), KV compartido (CLA), MobileLLM-LS, RWKV-7 | Opcional | Opcional | Medir en vez de descartar por argumento |

## 3. Entrenamiento, Colab y calibración (obligatorio salvo indicación)

### 3.1 Cambios por archivo

| Archivo | Cambio |
|---|---|
| `zenith_lm/entorno.py` | `perfil_hardware()`: nombre, capacidad, `vram_mib`, soporte bf16, nº de dispositivos. Recomienda `precision` (bf16 si sm≥8.0 y `is_bf16_supported`; si no, fp16) y `micro_lote` máximo a partir de `presupuesto_entrenamiento` con 15 % de VRAM libre de margen (`torch.cuda.mem_get_info`). No presupone ninguna GPU |
| `zenith_lm/entrenamiento.py` | (1) `precision="auto"` y `micro_lote="auto"`; la configuración guarda `lote_global` y deriva `acumulacion = lote_global // micro_lote` (exige divisibilidad). (2) `restaurar` compara `lote_global`, no `micro_lote`/`acumulacion`, y registra `{"evento":"cambio_microlote"}`. (3) Cambio de `precision` solo con `--cambiar-precision`: GradScaler a 65.536 si el destino es fp16, se descarta si es bf16. (4) `--cada-minutos N` además de `cada_punto_control`. (5) SIGTERM/SIGINT guardan y salen; fichero `FIN_SESION` comprobado cada paso. (6) `OutOfMemoryError` en el primer paso: mitad de micro-lote y reintento sin cambiar el lote global. (7) `metricas.jsonl` registra dispositivo, precisión y micro-lote por segmento. (8) `fused` se fija desde la configuración, no desde el punto de control; `rng.cuda` pasa a informativo y se comprueba `len` antes de `set_rng_state_all` |
| `zenith_lm/punto_control.py` | `fsync` del directorio; `verificar_copia(origen, destino)` que recalcula SHA-256 en destino; `guardar(..., espejo=ruta)` copia con nombre temporal y renombra tras verificar; guardar versión de torch como informativa. *Opcional (requiere autorización)*: cifrado en reposo fuera del camino de `torch.load` |
| `zenith_lm/lotes.py` | Manifiesto `datos.sha256` verificado al copiar a disco local; en cada arranque, comprobar tamaño más huella del índice y recalcular completo solo al copiar o con `--verificar-datos` (A4-9) |
| `colab/zenith_colab.ipynb` | Flujo: copiar código y datos a `/content` verificando SHA-256 → entrenar en local → espejo a Drive **en cada checkpoint** → celda de reanudación que elige el último punto válido de Drive. Drive en lectura/escritura **solo** para `ZENITH_DRIVE/salida` (carpeta privada, sin compartir). Sin `timeout` que mate: se usan `--cada-minutos` y `--hasta` por tiempo. Eliminar el requisito fijo de CUDA 13.2 (A4-6). Mostrar `perfil_hardware`. Sin secretos; el código se sube a mano a Drive privado, **sin clonar repositorios públicos**. Borrar `/content` al final |
| `configs/colab-t4-125m.json` | Rutas relativas a `{ZENITH_DATOS}` resueltas por el cuaderno; `precision: "auto"` (A4-5) |
| `requisitos/cuda.txt` | Documentar la tabla Turing/Ampere/Ada↔rueda tras verificarla, incluido sm_75 (A4-6) |
| `tests/test_colab.py` | Añadir las pruebas de §6 y comprobar `readonly`, `cu132` y la ruta de salida (A6-4) |

### 3.2 Calibración CUDA (EXP-C1, C2, C3)

Especificación y criterios en `PLAN_EXPERIMENTAL_OPTIMIZADO.md` §2. Se ejecuta con datos sintéticos y **no necesita corpus**. Entregables: tokens/s y MFU (de modelo y de hardware) por geometría, `vram_reservada_pico_mib` de 400M, tabla de sensores y σ de semillas. Hasta tener esos números, ninguna cifra de horas se cita como plan.

### 3.3 Escenario «PC → Colab → PC»

1. **PC (4060, bf16)**: fijar `lote_global` (p. ej. 32 muestras × 2.048); entrenar pasos 0–P1 con checkpoint cada 50; copiar `punto-P1`, su `.sha256`, `datos.sha256` y `config.json` a la carpeta privada de Drive.
2. **Colab (GPU desconocida)**: `perfil_hardware` decide `precision` y `micro_lote`; copiar y verificar datos; `restaurar` acepta el cambio de micro-lote (y de precisión con la bandera) y lo registra; entrenar P1–P2 con espejo a Drive; al recibir `FIN_SESION` o SIGTERM, guardar y espejar.
3. **PC**: descargar, `punto_control.cargar` verifica la huella; continuar. Si Colab usó fp16, nuevo cambio de precisión con la bandera.
4. Criterio: `muestras`, `huella_datos` y los contadores por fuente son idénticos a una ejecución continua; la pérdida de validación en P2 queda dentro de 2×SE respecto a una ejecución continua con otra semilla. **Se declara que el resultado no es bit a bit.** Para comparar arquitecturas, un brazo se ejecuta entero en una sola plataforma.

## 4. Corpus, procedencia y tokenizador (obligatorio antes del cribado)

| Tarea | Archivos | Criterio |
|---|---|---|
| Lector Parquet/zstd en el canal | `zenith_data/canal.py` | Lee un fragmento de Common Pile |
| Registrar lote inglés (Common Pile, CC0/CC-BY por documento, revisión inmutable) | `datos/fuentes.json` | ≥0,3B tokens EN únicos (A3-1) |
| Registrar `catalog-tdx-ca`, `catalog-boua-ca`, `catalog-parlament-ca` y trocear documentos largos | `datos/fuentes.json`, `zenith_data/filtros.py:455` | ≥400M tokens CA para el piloto; `muy_largo` <1 % (A3-2, A3-4) |
| Partición por familia o signatura | `zenith_data/canal.py` | 0 pares traducidos cruzando train/val (A3-5) |
| Excluir ZB-LM retenido del entrenamiento | `zenith_data/contaminacion.py` | Barrido contra el texto retenido |
| Regla «licencia de contenedor ≠ licencia de contenido» | `zenith_lm/procedencia.py` o ADR-004 | Test que rechaza `licencia_contenido` nula en origen web (A5-8) |
| Medir idioma y semántico en 5.000 documentos reales por idioma y género | `zenith_bench/`, `zenith_data/semantico.py` | Rechazo ≤0,5 %, ms/documento (A3-8) |
| Tokenizador: corregir el patrón, mapa explícito de variantes de la ela geminada, V único, muestra por bytes, medir fertilidad y bits por byte | `zenith_lm/tokenizador.py`, `tests/` | Tabla de regresión de `AUDITORIA_CORPUS_TOKENIZADOR.md` §4 en `tests/` (A3-6, A3-7) |
| Instalar `tokenizers` en `.venv` | `requisitos/` | `.venv/bin/python -I -c "import tokenizers"` OK (A3-12) |

Cambiar el pretokenizador exige comprobar la paridad con llama.cpp (el perfil `qwen2` está en el GGUF) antes de aceptar el cambio.

## 5. Pruebas matemáticas y de paridad

Tolerancias: FP64 abs ≤1e-12 · FP32 frente a FP64 abs ≤2e-6 (≤4e-6 si T>512) · BF16/FP16 frente a FP32 rel ≤2e-2 en logits (**calibrar**, no medido). Referencia independiente en NumPy FP64 con bucle explícito.

| Candidato | Pruebas obligatorias |
|---|---|
| Todos | Conteo de parámetros por `formas()` frente a fórmula independiente (exacto); cada tensor en exactamente una regla de inicialización; causalidad (cambiar un token futuro no altera los pasados); invarianza al lote; prefill+decode con caché igual al forward completo (FP32 ≤1e-5); BF16 sin NaN a 2K con puertas extremas |
| C0 | `enable_gqa` frente a `repeat_interleave`; paridad con `referencia.py`; `gradcheck` FP64 en capa pequeña |
| C0+Canon, C1 | SWA: W≥T igual a global, W=1 igual a v propio, sufijo con caché circular con T>W. NoPE: sin RoPE en capas globales y con RoPE en locales. Canon: convolución causal k=4 en flujo (cola de 3) igual a la completa; `gradcheck` |
| C2 | Recurrente frente a WY (bloques 1, 3, 7, T y no divisor) en FP64 y FP32; `gradcheck` FP64 con `log_alpha=−1000`, β∈{0,1} y estado inicial; contrato explícito (norma L2 de k, β∈[0,1], `log_alpha` ≤0); convolución, puerta y norma de salida frente a NumPy; prefill WY seguido de decodificación recurrente; estado en FP32 aunque el modelo vaya en BF16; paridad de kernel `fla` frente a la referencia FP32 en GPU |
| C3 | SSD por bloques frente a recurrente frente a NumPy; `gradcheck`; paridad de `mamba-ssm`; tamaño de estado igual a la fórmula con `expand` declarado |
| C5 | Convolución con puertas frente a NumPy; flujo k=3/4; `gradcheck` |
| C6 | ReLU²: derivada y paridad; MLA: absorción matricial ≤1e-5 FP32; SVFormer: V₁ residual solo desde la capa 1 y KV contado; Derf frente a la fórmula del artículo |

Añadir además a `test_ablacion.py`: gradientes con puerta −1000 y β∈{0,1}, bloque no divisor y estado inicial con gradiente (A2-17).

## 6. Pruebas de regresión y de aceptación híbridas

a) **Micro-lote** (CPU, fp32, 12 pasos): continuo con `mb=4, acc=2` frente a 6 pasos y reanudación con `mb=2, acc=4`. Mismas muestras (`consumidos_por_fuente` y `muestras`) y pérdidas/pesos con atol≈1e-5.
b) **Dispositivo** (con GPU): 6 pasos en CPU y reanudar en CUDA fp32, y al revés; `huella_datos` y `muestras` idénticos; pérdida con la tolerancia de `AUDITORIA_EFICIENCIA.md` §3.3.
c) **Precisión**: bf16→fp16 con `--cambiar-precision` continúa (GradScaler a 65.536, 0 pasos NaN, evento registrado); sin la bandera, rechazo.
d) **Corte**: SIGKILL simulado tras `os.replace(pesos)` y antes de la huella: `ultimo()` devuelve el anterior y la reanudación coincide con la ejecución continua.
e) **Espejo Drive**: destino con escritura parcial rechazado por `verificar_copia`; copia correcta con SHA-256 de extremo a extremo.
f) **Fin de sesión**: SIGTERM durante el entrenamiento deja un punto válido en <30 s.
g) **Cuaderno**: con `MONTAR_DRIVE=False` y la configuración por defecto, la celda 3 no lanza `FileNotFoundError` por una ruta de Drive.
Regresión: la suite completa (97 pruebas) pasa tras cada paso, y la paridad GQA frente a llama.cpp no empeora.

## 7. Criterios de aceptación globales

1. Los seis ítems (a–g) y las pruebas de §5 de los candidatos implementados pasan.
2. EXP-C1 publicado (tokens/s, MFU de modelo y de hardware, VRAM pico incluida la de 400M) y EXP-C3 con σ medido.
3. Tabla iso-parámetro por candidato con tolerancia ±0,5 % total y ±1 % no-embedding.
4. Corpus: ≥0,3B tokens únicos por idioma tras `Canal`; partición sin pares traducidos cruzados; tokenizador y V fijados con tabla de fertilidad medida.
5. Cada candidato con el criterio de despliegue (§8).

## 8. Criterio de despliegue por candidato (A4-12)

(i) ¿arquitectura upstream en llama.cpp? (ii) conversión a GGUF y paridad de logits en 20 tokens contra la referencia; (iii) coste estimado de backend. `exportar_gguf.py` emite `qwen3` con FP32: C2, C3 o RWKV-7 necesitan su propio exportador o un backend nativo en Zenith Inference. Un candidato sin soporte upstream **no pasa a 125M sin una decisión explícita** de mantener un fork o un backend nativo.

## 9. Restricciones legales

- Solo se admiten las fuentes con puerta de licencia hoy (DOGC, DOGV, Les Corts, ALIA DOGV, The Unix Shell) más las que cumplan la regla de A5-8. Wikipedia sigue excluida (decisión conservadora, reversible con dictamen).
- Respuestas de ChatGPT, Claude o Gemini **no** entran como corpus. Los profesores con Apache/MIT (Qwen3.5-4B/9B, Salamandra 7B, Granite) permanecen `pendiente` hasta fijar revisión y SHA-256 y filtrar reproducción literal; `salidas_autorizadas` sigue `false`.
- Liger-Kernel (BSD-2) en lugar de Apple CCE. Antes de MoE o cuantización con recorte propia: búsqueda profesional de libertad de operación.
- Generar `NOTICE` completo antes de cualquier distribución (A5-11).

## 10. Presupuesto experimental

`PLAN_EXPERIMENTAL_OPTIMIZADO.md`: calibración de 0,5–1 h, y Nivel −1 de **6, 12 o 24 h** según σ medido y MFU. No se acepta ningún número de horas del plan de Antigravity.

## 11. Bloqueos pendientes

| Bloqueo | Impide |
|---|---|
| A3-1 (P0), A3-2, A3-5, A3-6, A3-7 | Cribado y todo lo posterior |
| A2-1, A2-2 | Cribado de híbridos |
| A4-3, A4-4 | Uso de Colab |
| A4-2 | Entrenamiento de 400M en la 4060 |
| A5-8, A5-9, A5-10 | Ingesta de subconjuntos web, MoE/cuantización con recorte, distribución |

## 12. Condiciones de escalado

- **15M–30M**: cribado concluido, tasa de acierto del Nivel −1 registrada, σ medido, corpus ≥0,3B por idioma.
- **125M**: Nivel 0 concluido, MFU medida, corpus ≥2B tokens con mezcla justificada por brazos, brazo ganador con criterio de despliegue resuelto.
- **400M**: pico reservado ≤7,0 GiB medido en la 4060, o ejecución en L4/A100.
- **Definitivo**: fuera de este handoff.

## 13. Qué no hacer todavía

- No iniciar ningún entrenamiento de 125M, 400M ni definitivo.
- No cambiar V del vocabulario final ni el pretokenizador en producción sin medir (`PLAN` G2).
- No descargar FineWeb-2, HPLT ni CATalog completo.
- No retirar `repeat_interleave` de la ruta de producción sin paridad.
- No implementar C4 (Hymba).
- No usar NFKC global en la normalización.
- No presentar J/token ni J/respuesta correcta sin las mediciones de EXP-C2.
- No fusionar la pista A (arquitectura pura) con resultados de kernels.

## 14. Optimizaciones opcionales

`enable_gqa=True`, `torch.compile`, Liger-Kernel (BSD-2), 8-bit AdamW, escritura de Parquet desde `Canal`, cifrado de checkpoints (requiere autorización), cuantización INT8/INT4 en el exportador (hoy no existe y no se ha medido su pérdida).
