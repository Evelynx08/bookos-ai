# Estado del Ciclo 2.2 — registro de los 63 hallazgos

Fecha de corte: 2026-12-16. Complementa `REGISTRO_HALLAZGOS.md` (que mantiene el texto original de la auditoría 2.1 y no se reescribe).

## Qué se pudo y qué no se pudo hacer en esta ronda

**Bloqueo de entorno.** En esta sesión no interactiva, `python`, `pytest` y `git` piden aprobación y nadie puede concederla; la ronda 1 se detuvo por lo mismo. Consecuencia: **no se ha ejecutado nada ni se ha modificado ningún archivo de código** (`zenith_lm/`, `zenith_data/`, `tests/`, `colab/`, `configs/`). No se tocan los cambios que afectan a inicialización, reanudación o precisión sin poder correr la suite: sería no poder distinguir una regresión de un acierto. No se usaron subagentes para esquivar la restricción, porque heredan la misma política.

**Hecho (solo documentación, sin ejecución):**
- `ERRATAS.md`: correcciones vigentes a los documentos de Antigravity, con la fuente de cada una.
- Este registro con estado por hallazgo.

**Única evidencia de ejecución disponible** (registrada por el arnés sobre el árbol **sin modificar**, no producida por esta ronda): `zenith-lm/.venv/bin/python -m pytest -v --tb=short` → 284 pasan, 1 omitida (`test_humo_cuda`: no hay GPU), 395 subpruebas, 98,67 s. El arnés lo marca como verificación incompleta por esa omisión. Ronda 0 midió además en `zenith-lm/tests`: 97 OK, 3 omitidas en 31 s, y 14 errores de importación si falta `PYTHONPATH=zenith-lm:assistant`. Esta máquina no tiene GPU ni `llama-server`: la calibración CUDA y la paridad HTTP siguen sin poder ejecutarse.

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
- **Validación independiente:** no hay diff de código que revisar.

## Para retomar

1. Conceder `python`/`pytest` con `PYTHONPATH=zenith-lm:assistant` (y `git diff`), o ejecutar la suite en el arnés tras cada cambio.
2. Orden previsto: A2-7 → A2-1/A2-2 → A4-3 (invertir `test_pytorch.py:454`) y A4-4 → A3-4, A3-5, A3-6, A5-8 → resto de P2 implementables.
3. Autorizaciones que siguen pendientes: descarga de Common Pile EN, TDX, BOUA y Parlament; sesión en la RTX 4060 para EXP-C1/C3 y `test_humo_cuda`; instalar `tokenizers==0.23.3`.
