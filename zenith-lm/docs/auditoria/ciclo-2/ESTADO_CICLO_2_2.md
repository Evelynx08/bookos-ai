# Estado del Ciclo 2.2 — registro de los 63 hallazgos

Fecha de corte: 2026-12-16. Complementa `REGISTRO_HALLAZGOS.md` (que mantiene el texto original de la auditoría 2.1 y no se reescribe).

## Qué se pudo y qué no se pudo hacer en esta ronda

**Bloqueo de entorno.** En esta sesión no interactiva, `python`, `pytest` y `git` piden aprobación y nadie puede concederla; la ronda 1 se detuvo por lo mismo. Consecuencia: **no se ha ejecutado nada ni se ha modificado ningún archivo de código** (`zenith_lm/`, `zenith_data/`, `tests/`, `colab/`, `configs/`). No se tocan los cambios que afectan a inicialización, reanudación o precisión sin poder correr la suite: sería no poder distinguir una regresión de un acierto. No se usaron subagentes para esquivar la restricción, porque heredan la misma política.

**Hecho (solo documentación, sin ejecución):**
- `ERRATAS.md`: correcciones vigentes a los documentos de Antigravity, con la fuente de cada una.
- Este registro con estado por hallazgo.

**Única evidencia de ejecución disponible** (registrada por el arnés sobre el árbol **sin modificar**, no producida por esta ronda): `zenith-lm/.venv/bin/python -m pytest -v --tb=short` → 284 pasan, 1 omitida (`test_humo_cuda`: no hay GPU), 395 subpruebas, 98,67 s. El arnés lo marca como verificación incompleta por esa omisión. Ronda 0 midió además en `zenith-lm/tests`: 97 OK, 3 omitidas en 31 s, y 14 errores de importación si falta `PYTHONPATH=zenith-lm:assistant`. Esta máquina no tiene GPU ni `llama-server`: la calibración CUDA y la paridad HTTP siguen sin poder ejecutarse.

## Conciliación (ronda 3, 2026-12-16): el commit `49a23c9` sí tocó código

La sección anterior dice que no se modificó ningún archivo de código; eso describe la ronda 2, no el árbol actual. El commit `49a23c9` («improvement») cambió 14 archivos: 3 de documentación, 7 de código (`zenith_lm/`, `zenith_data/`) y 4 de pruebas. Esta ronda tampoco pudo ejecutar `python` (se pide aprobación y la sesión no es interactiva), así que **nada de lo que sigue está verificado por ejecución**; solo se leyó el diff.

Leído en el diff de `modelo.py` y `ablacion.py`:
- **A2-5:** `_entradas_gdn` valida claves normalizadas en L2 (con tolerancia por dtype), `beta` en [0, 1] y `log_alpha` ≤ 0 antes de `gdn_recurrente` y `gdn_wy`.
- **A2-6 (parcial):** ambas rutas promueven a FP32 (FP64 si hay entradas FP64) y desactivan autocast; el estado se promueve igual. Falta la prueba de tolerancia en BF16 real.
- **A2-7 (solo C0):** `reiniciar()` clasifica cada tensor como unitario, normal o proyección residual y lanza `ValueError` si el conjunto de pesos no coincide con el esperado. Las reglas están escritas para los tensores de C0 (`attn_*`, `ffn_*`); **cualquier variante con tensores nuevos hace fallar `reiniciar()` hasta que se añadan sus reglas**, lo cual es el comportamiento buscado, pero obliga a que A2-2 las declare.

Archivos tocados cuyo contenido **no se ha revisado en esta ronda** (no se da ningún hallazgo por cerrado): `entrenamiento.py` y `punto_control.py` (A4-3, A4-4), `canal.py` y `filtros.py` (A3-4, A3-5), `procedencia.py` (A5-8), y las pruebas `test_ablacion.py`, `test_pytorch.py`, `test_zenith_data.py`, `test_procedencia.py`. Los estados de las tablas de abajo siguen siendo los de la ronda 2 hasta que se ejecute la suite sobre `HEAD`.

**A2-1 y A2-2 siguen `Abierto-impl`.** El diseño aprobado (plan de la ronda 1) fija: `d_ff` múltiplo de 8 (con múltiplos de 64 no se alcanza ±0,5 %), tabla para XS, S y las dos geometrías de 125M, mezcladores dimensionados para recortar `d_ff` ≲ 13 %, y brazos de 12 h C0, C0+Canon, C0+RNoPE-SWA, C1 y C5. No se escribió código porque sin ejecución no se puede comprobar la paridad bit a bit de C0, que es la condición de aceptación.

**Línea base medida sobre `HEAD` (`49a23c9`)**, registrada por el arnés (`.git/studio-handoffs/…/1-tests.txt`), no por una ejecución directa de esta ronda: `PYTHONPATH=zenith-lm:assistant ASTER_LLAMA_SERVER=… zenith-lm/.venv/bin/python -m pytest --deselect=…::test_humo_cuda` → **292 pasan, 1 deseleccionada (`test_humo_cuda`, CUDA pendiente), 66,87 s**. Sustituye a la cifra de 284 de arriba, que es anterior al parche. Esto confirma que el parche de A2-5/6/7 no rompe la suite, pero no prueba la tolerancia en BF16 ni la paridad de logits de C0 (no se ha capturado ninguna referencia bit a bit). En las rondas 1 a 3 `python` se denegó por requerir aprobación en una sesión no interactiva; A2-1 y A2-2 siguen sin código por ese motivo, no por diseño.

## Leyenda de estado

- **Errata**: corregido en `ERRATAS.md`; el documento original queda intacto. La corrección procede de la auditoría 2.1, no de una consulta nueva.
- **Documentado**: ya resuelto en documentación según el propio registro 2.1; no se ha reverificado en esta ronda.
- **Abierto-impl**: requiere código y pruebas; no iniciado por el bloqueo de ejecución.
- **Abierto-ext**: requiere datos, GPU, autorización o un tercero (indicado).
- **Abierto-doc**: trabajo documental que necesita leer fuentes primarias no consultadas en esta ronda.

## P0 (1)

| ID | Estado | Nota |
|---|---|---|
| A3-1 | Abierto-ext | Falta la autorización de descarga del lote EN de Common Pile y confirmar que `jsonl.gz` trae licencia por documento. El lector `jsonl.gz` ya existe en `canal.leer_jsonl_gz` (según el plan de ronda 0, no reverificado aquí) |

## P1 (15)

| ID | Estado | Nota |
|---|---|---|
| A2-1 | Abierto-impl | Tabla iso-parámetro y prueba de conteo ±0,5 %. Evidencia del problema en `AUDITORIA_MATEMATICA.md` §4 |
| A2-2 | Abierto-impl | Brazos C0+Canon, C0+NoPE-global, C0+SWA, C5 |
| A3-2 | Abierto-ext | Autorización para TDX, BOUA y Parlament; medir con el tokenizador final |
| A3-3 | Errata | Cifras de Common Corpus marcadas como hipótesis sin respaldo |
| A3-4 | Abierto-impl | `filtros.py:455` (`max_caracteres=200_000`): segmentar antes de deduplicar |
| A3-5 | Abierto-impl | Partición por familia o signatura y barrido de ZB-LM retenido |
| A3-6 | Abierto-impl | Mapa explícito de ela geminada en `filtros.normalizar`, patrón `qwen2` se mantiene; tabla de regresión |
| A3-7 | Abierto-ext | Necesita corpus real para fertilidad y bits por byte |
| A3-8 | Abierto-ext | Medir en 5.000 documentos reales por idioma y género |
| A4-1 | Abierto-ext | EXP-C1 en la RTX 4060; hasta entonces ninguna cifra de horas se cita como plan |
| A4-2 | Abierto-ext | `vram_reservada_pico_mib` de 400M en la 4060 |
| A4-3 | Abierto-impl | Identidad por `lote_global`, `--cambiar-precision`; hay que invertir `test_pytorch.py:454` |
| A4-4 | Abierto-impl | Espejo verificado a Drive, `--cada-minutos`, `FIN_SESION`/SIGTERM |
| A5-8 | Abierto-impl | Regla «licencia de contenedor ≠ de contenido» en `procedencia.py` con prueba |
| A5-9 | Errata | F209 corregida (Huawei, pendiente). **No cerrado del todo**: el criterio exige además FTO profesional antes de MoE o cuantización con recorte |

## P2 (31)

| ID | Estado | Nota |
|---|---|---|
| A1-1 | Errata | F069 → `2404.12224` |
| A1-2 | Abierto-doc | Una fila por publicación; solo se anotó el recuento en `ERRATAS.md` |
| A2-3 | Documentado | `PLAN_EXPERIMENTAL_OPTIMIZADO.md` línea 37 fija iso-tokens como brazo primario |
| A2-4 | Abierto-doc | Declarar `expand` en la tabla de estado de Mamba-2 |
| A2-5 | Abierto-impl | Aserciones del contrato de GDN en el `nn.Module` |
| A2-6 | Abierto-impl | Núcleo de `solve_triangular` en FP32 |
| A2-7 | Abierto-impl | Inicialización por tipo con error ante nombre desconocido |
| A2-8 | Abierto-impl | SWA nativa (hoy máscara densa) |
| A2-9 | Errata | Canon «≈30 %» rebajado a hipótesis |
| A2-10 | Errata | C2 reetiquetado como hipótesis |
| A2-11 | Errata | SVFormer es un trueque; falta medir la pérdida a 30M |
| A2-12 | Abierto-ext | Experimentos a 30M y 125M con AdamW afinado |
| A2-13 | Abierto-ext | Pilotos ≥30M o V reducido, ≥3 semillas |
| A3-10 | Abierto-ext | Docs/s medidos en piloto |
| A3-12 | Abierto-ext | Instalar `tokenizers==0.23.3` en `.venv`; ya figura en `requisitos/`, pendiente de confirmación expresa |
| A3-13 | Abierto-ext | Medir solapamiento de ALIA DOGV `va` |
| A4-5 | Abierto-impl | Rutas del cuaderno parametrizadas, prueba g |
| A4-6 | Abierto-impl | Tabla capacidad→rueda; quitar la regla fija CUDA ≥13.2 |
| A4-7 | Abierto-doc | Cubierto por el Nivel −1 de `PLAN_EXPERIMENTAL_OPTIMIZADO.md`; pendiente de ejecutar |
| A4-8 | Abierto-ext | EXP-C1 por GPU |
| A4-9 | Abierto-impl | Manifiesto `datos.sha256`; rehash solo al copiar |
| A4-10 | Abierto-ext | EXP-C2 (sensores de energía) |
| A4-11 | Abierto-ext | Prueba b necesita GPU |
| A4-12 | Abierto-doc | Criterio de despliegue por candidato; paridad de logits necesita `llama-server` |
| A5-1 | Errata | Cláusula de no competencia (PE condicionada + DCP) |
| A5-2 | Errata | Gemma reclasificada como RC con herencia |
| A5-3 | Errata | Llama: marca y atribución, no MAU |
| A5-4 | Abierto-doc | Fichas de profesores con revisión y SHA fijados; `salidas_autorizadas` sigue `false` |
| A5-6 | Errata | Wikipedia: IJ + DCP |
| A5-7 | Errata | Cita de Apple CCE corregida |
| A5-10 | Abierto-ext | Copia local del DOUE: EUR-Lex bloquea clientes automáticos |

## P3 (16)

| ID | Estado | Nota |
|---|---|---|
| A1-3 | Abierto-doc | F141, F177, F163 y F193: faltan URLs vigentes |
| A2-14 | Abierto-doc | Observación, sin acción |
| A2-15 | Abierto-doc | Observación sobre `estado_gdn` |
| A2-16 | Errata | Gemma 3 270M fuera de la evidencia desde cero; columna de tokens por fuente pendiente |
| A2-17 | Abierto-impl | Pruebas de gradiente con puerta −1000, β∈{0,1}, bloque no divisor |
| A3-14 | Abierto-doc | Filtrar CC BY-SA de Common Pile y Pressbooks por documento |
| A3-15 | Abierto-doc | Ficha sintética: Apache en ficha frente a `salidas_autorizadas: false` |
| A4-13 | Abierto-doc | Tabla de picos mezcla FP8 denso y disperso |
| A4-14 | Abierto-impl | `fsync` del directorio tras `os.replace` |
| A5-5 | Errata | Matiz «or more»/«exceeds» |
| A5-11 | Abierto-doc | NOTICE completo antes de distribuir |
| A6-1 | Errata | GradScaler solo con fp16 |
| A6-2 | Errata | Recuento de pruebas actualizado con la evidencia del arnés |
| A6-3 | Errata | Misma fuente con dos nombres; `procedencia.evaluar()` sin verificar |
| A6-4 | Abierto-impl | `test_colab.py` debe cubrir `readonly`, `cu132` y la ruta de salida |
| A6-5 | Errata | Ruta de `zenith-inference` |

## Totales

| Estado | P0 | P1 | P2 | P3 | Total |
|---|---:|---:|---:|---:|---:|
| Errata | 0 | 2 (A3-3, A5-9 parcial) | 9 | 6 | 17 |
| Documentado | 0 | 0 | 1 | 0 | 1 |
| Abierto-impl | 0 | 8 | 7 | 3 | 18 |
| Abierto-ext | 1 | 5 | 9 | 0 | 15 |
| Abierto-doc | 0 | 0 | 5 | 7 | 12 |
| **Total** | 1 | 15 | 31 | 16 | **63** |

(Los conteos son de las tablas de arriba; N-1 se añade aparte como hallazgo nuevo, también abierto-impl.)

## Criterios de finalización: estado real

- **P0 y P1 resueltos o con bloqueo justificado: NO.** El P0 y 13 de los 15 P1 siguen abiertos (A3-3 y A5-9 tienen solo corrección documental; A5-9 conserva la condición de FTO). Los bloqueos externos (el P0 y 5 P1: datos sin autorizar, GPU ausente) están justificados; los 8 P1 `Abierto-impl` **no** lo están: dependen únicamente del bloqueo de ejecución de esta sesión.
- **Pruebas ejecutadas y registradas:** solo la línea base sobre el árbol sin modificar.
- **Validación independiente:** el diff de código de esta ronda es nulo, pero el commit `49a23c9` sí trae código sin ejecutar. Revisado por lectura en la ronda 3: `_entradas_gdn` (`ablacion.py:7-17`) y `reiniciar()` (`modelo.py:74-103`) hacen lo que dice la Conciliación; nada de ello está probado por ejecución.

## Para retomar

1. Conceder `python`/`pytest` con `PYTHONPATH=zenith-lm:assistant` (y `git diff`), o ejecutar la suite en el arnés tras cada cambio.
2. Orden previsto: ejecutar la suite sobre `HEAD` (A2-5/6/7 ya tienen parche para C0, falta confirmarlo) → A2-1/A2-2 → A4-3 (invertir `test_pytorch.py:454`) y A4-4 → A3-4, A3-5, A3-6, A5-8 → resto de P2 implementables.
3. Autorizaciones que siguen pendientes: descarga de Common Pile EN, TDX, BOUA y Parlament; sesión en la RTX 4060 para EXP-C1/C3 y `test_humo_cuda`; instalar `tokenizers==0.23.3`.
