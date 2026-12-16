# Auditoría de corpus y tokenizador — Ciclo 2.1

Rótulos: **[M]** medido aquí · **[F]** leído hoy en una ficha oficial · **[D]** declarado en la documentación del repo, sin verificar · **[E]** estimación. **No se descargó ningún corpus.** No se consultaron HPLT, CulturaX, EuroParl, Cosmopedia, Stack v2, FinePDFs ni DCLM: sus cifras siguen siendo hipótesis.

## 1. Bloqueo principal: no hay inglés

| ID | Gr. | Hallazgo |
|---|---|---|
| **A3-1** | **P0** (cribado y piloto) | El inglés legible es **10.797 bytes ≈ 2.430 tokens** (`carpentries-shell-en`) [D, coherente con 1.929+501 tokens]. El cribado necesita 0,3–1B tokens y la puerta del piloto, 0,4B: son entre 123.000 y 411.000 épocas sobre ese texto. Con 10,8 KiB el modelo memoriza y los bits por byte en inglés no miden generalización |

No impide implementar prototipos ni calibrar la GPU con datos sintéticos. **Sí impide cualquier cribado de 6–24 h y cualquier entrenamiento con bits por byte trilingües válidos** hasta contar con ≥0,3B de inglés limpio. Corrección: registrar un lote de Common Pile (CC0 o CC-BY por documento, revisión inmutable) y añadir lector Parquet/zstd al canal, que hoy solo lee `jsonl`, `jsonl.gz` y texto. Criterio: ≥0,3B tokens de inglés únicos por `Canal` con informe `por_estado_y_motivo`. La descarga y el lector son trabajo de Codex.

## 2. Disponibilidad, volumen y procedencia

| Fuente | Verificación [F] | Utilidad |
|---|---|---|
| CATalog | 17,45B palabras, 34,3M filas, 70 GB; **sin licencia unificada**; las cifras de la documentación coinciden con la ficha | CA. Institucional (DOGC+DOGV+Corts+BOUA+Parlament) + TDX = 520,99M palabras |
| ALIA DOGV | **679.950 filas en total** (la documentación dice «en los primeros 5 GB»); idiomas `es` y `va`; CC-BY-4.0 | ES; el valenciano (`va`) se descarta hoy aunque es catalán |
| FineWeb-2 | spa_Latn 261,5B palabras; cat_Latn 8,35B palabras; `odc-by` | Web; bloqueado por procedencia |
| Common Corpus | 2,27T tokens; ES «>10B»; **el catalán no aparece**; los desgloses de la documentación (ES 46,5B, EN 968,8B, CA <9,4B) **no están en la ficha** | EN y ES; CA sin respaldo |
| Common Pile / Comma | 8 TB, 30 fuentes; incluye Wikimedia y Pressbooks (con CC BY-SA) | EN; filtrar por licencia por documento |
| LexBOE | 58.453 filas, ES jurídico, CC-BY-4.0; la ficha advierte «no para producción sin validaciones» | ES especializado |

### Viabilidad por idioma [E; 1,3–1,8 tokens/palabra, supuesto de la documentación]

| Idioma | Obtenible hoy (aprobado) | Con el Nivel 1 de fuentes completo |
|---|---|---|
| EN | ~2.430 tokens | Muy grande, pero no descargado ni con lector |
| CA | 173,9M palabras = **226–313M tokens**, 100 % boletín | + BOUA, Parlament, TDX = **0,68–0,94B** antes de deduplicar |
| ES | ALIA DOGV, ~0,5–1B [E, sin medir] | Common Corpus ES, FineWeb-2 |

### Mezcla 33/33/33

El catalán único (0,68–0,94B) fija el techo. Con 33 % de catalán se llega a 4 épocas en 4,1–11,3B de tokens totales; si la depuración retiene la mitad, a 10B el catalán supera 7 épocas. Con 15 % de catalán, 20B totales dan 3–4,4 épocas (6–9 si retiene la mitad). Conclusión:
- **33/33/33 solo es viable hasta ~1–2B tokens totales** (cribado).
- **Ninguna mezcla se puede demostrar óptima con lo medido.** Las mezclas (40/40/20, 45/40/15, 33/33/33 con sintético) son brazos del cribado de 30M, no supuestos.
- La repetición de un único registro (boletín o tesis) probablemente daña antes de las 4 épocas citadas.
- El catalán sintético como remedio (20–80B según la documentación) es hipótesis sin corpus ni medición; además depende de autorizar profesores.

## 3. Hallazgos de corpus

| ID | Gr. | Hallazgo | Corrección | Resolución |
|---|---|---|---|---|
| A3-2 | **P1** | La puerta de 400M de catalán no se cumple con lo aprobado (226–313M). Solo se cumple si entra TDX (323,6M palabras), y TDX puede quedar descartada por longitud (A3-4). BOUA, Parlament y TDX no están en `fuentes.json` | Registrar `catalog-tdx-ca` (CC-BY, atribución), `catalog-boua-ca`, `catalog-parlament-ca`; trocear documentos largos; medir tokens CA con el tokenizador final | ≥400M tokens CA únicos tras `Canal`, con tabla de procedencia por género |
| A3-3 | **P1** | Cifras de Common Corpus sin respaldo en la ficha | Citar la fuente exacta o marcar hipótesis | Cada cifra con URL y fecha |
| A3-4 | **P1** | `filtros.py:455` rechaza como `muy_largo` todo documento de más de 200.000 caracteres, sin trocearlo. Probablemente descarta tesis TDX y libros; no medido | Segmentar por párrafos o capítulos antes de deduplicar | Tasa de `muy_largo` <1 % en una muestra de 1.000 documentos TDX |
| A3-5 | **P1** | La partición de validación es por hash de documento. Las traducciones ES/CA de DOGV caen a ambos lados, así que los bits por byte de validación salen optimistas. Los textos retenidos de ZB-LM no están protegidos por `Detector`, que solo cubre las 297 frases de `banco()` | Partición por clave de familia o signatura; excluir de entrenamiento lo que tenga vecino semántico o léxico en la validación de ZB-LM | 0 pares traducidos cruzando train/val en una muestra auditada |
| A3-8 | **P1** | El identificador de idioma y el detector semántico solo se validaron con frases de 14–200 caracteres. Con 8,3 % de FP por tramo, un documento de 20 tramos independientes se rechazaría ~82 % de las veces [cálculo]. Coste de 2B tokens ≈ 8 días de un núcleo [E] | Medir tasa de rechazo y ms/documento en 5.000 documentos reales por idioma y género; prefiltro léxico antes de E5 | Rechazo semántico ≤0,5 % en corpus real y coste documentado |
| A3-10 | P2 | Deduplicación solo de documento completo (exacta + MinHash 128 perm., 16×8, umbral 0,8, SQLite). Falta párrafo/línea (plantillas DOGV/DOGC), subcadena, cruce de idiomas y medida de rendimiento; no hay barrido contra benchmarks públicos | Ver §5 | Docs/s medidos y tasa de eliminación por fuente en 100 MB |
| A3-13 | P2 | ALIA DOGV: recuento mal descrito; se descarta `va` sin cuantificar el solapamiento con CATalog | Medir el solapamiento antes de decidir | Informe |
| A3-14 | P3 | Common Pile y Pressbooks incluyen CC BY-SA | Filtrar por licencia de cada documento | Procedencia por documento |
| A3-15 | P3 | Profesores sintéticos: Apache-2.0 en la ficha, `salidas_autorizadas: false` en el repo | Ver `AUDITORIA_LEGAL.md` | — |

## 4. Tokenizador

`PATRON_ROMANCE` **no existe en el repositorio**: solo en `HANDOFF_CODEX.md` y `TOKENIZACION_MULTILINGUE.md`. El código usa el patrón `qwen2`. Se reprodujo la propuesta con `tokenizers 0.23.3`:

| Cadena | qwen2 | `PATRON_ROMANCE` (documento) | Veredicto |
|---|---|---|---|
| `l'arbre`, `d’or` | `l`, `'arbre` | `l'`, `arbre` | Confirmado |
| `col·legi` (U+00B7) | partido | un pretoken | Confirmado |
| `col⋅legi` (U+22C5) | partido | partido | **No cubierto**; NFC no lo toca |
| `col·legi` (U+0387) | partido | partido | NFC lo lleva a U+00B7 solo si el corpus pasa por `normalizar` |
| `colŀlegi` (U+0140) | una palabra | una palabra | Dos grafías del mismo lema; NFKC lo mapea, NFC no |
| `col.legi` (ASCII) | partido | partido | Variante habitual sin teclado catalán |
| `qu'és` | `qu`, `'és` | `qu`, `'`, `és` | **Fallo**: `qu'` no está en la clase `[ldnsmt]` |
| `'llibre` | `'ll`, `ibre` | igual | Fallo heredado de qwen2 |
| `¿Por`, `¡Hola` | pegado | separado | Confirmado |
| `/home/usuari/informe_col·legi.ods` | 6 pretokens | 10 (**+67 %**) | La documentación dice que «preserva» rutas |
| `my_var_name snake_case --on-active=3s` | 11 | 15 (**+36 %**) | Regresión en identificadores, el dominio de BookOS |

En la prosa de `paralelas.tsv` (99 frases, ~580 palabras por idioma) ROMANCE da **más** pretokens por palabra (CA 1,229→1,251; EN 1,217→1,231): su ventaja es de identidad léxica, no de longitud. La propuesta no aporta ninguna medida de fertilidad real.

| ID | Gr. | Hallazgo | Corrección | Resolución |
|---|---|---|---|---|
| A3-6 | **P1** | El patrón propuesto tiene fallos reproducidos (`qu'`, `'ll`, variantes de ela geminada) y empeora código y rutas | Añadir `qu` a la clase proclítica; decidir el tratamiento de `_`, `/`, `.` para no inflar JSON y Bash; normalizar U+22C5, U+0387 y U+0140 a `l·` con **mapa explícito, no NFKC global** (destruye ligaduras, superíndices y ancho completo, y la política conserva Unicode exacto en rutas y JSON) | Tabla de regresión en `tests/` y pretokens/byte en prosa ES/CA/EN, JSON y Bash iguales o mejores que qwen2 en JSON y Bash |
| A3-7 | **P1** | Nada del tokenizador está fijado y con los datos locales (7 KB de paralelo) **no se puede medir fertilidad ni bits por byte** ni comparar BPE, Unigram y bytes a 16K/32K/48K | Fijar antes del cribado: muestra de entrenamiento por bytes (≈1 GB, igual por idioma, 10–20 % código/JSON/Bash), V único, normalización con mapa explícito, métrica de bits por byte, versión y SHA de `tokenizers` | Tabla de fertilidad medida con corpus real |
| A3-12 | P2 | `tokenizers` no está en `zenith-lm/.venv` (solo en `~/.local`); `python -I` falla | Instalar en el entorno | `.venv/bin/python -I -c "import tokenizers"` OK |

**Vocabulario.** A V=32.768 los embeddings son el 15 % de los parámetros a 125M y el 57–59 % a ~10M. Un único V para todas las escalas facilita la destilación y la decodificación especulativa, pero penaliza a los pilotos: el cribado debe usar un V reducido (p. ej. 8.192, con bits por byte como métrica comparable) o comparar por parámetros no-embedding. Qué V adopta el modelo final es **una decisión posterior a la medida**; no se recomienda un valor sin medir. Unigram exigiría `sentencepiece` (dependencia nueva, requiere autorización).

## 5. Deduplicación y contaminación

| Capacidad | Estado | Falta |
|---|---|---|
| Exacta normalizada | Sí (`similitud.huella_exacta`) | Mapa unificado de `·` antes de normalizar |
| Aproximada de documento | Sí, MinHash+LSH. Recall de candidatos a J=0,8 ≈ 94,7 % [cálculo]; el comentario del código dice umbral ≈0,71 | Párrafo/línea, subcadena, escalabilidad y rendimiento medido |
| Entre idiomas / traducciones | **No** (recall 0 por diseño) | SemDeDup con E5 + agrupación por signatura |
| Contaminación exacta / n-gramas | Sí, solo contra `banco()` | Benchmarks públicos trilingües; ZB-LM retenido |
| Contaminación semántica | Sí (E5-small INT8, 9,45 ms/tramo [D]) | Calibrar con `banco()` real y corpus real |
| PII | Regex (correo, teléfono, IP, DNI/NIE) | Sin NER |

## 6. Ciclo 1.1: ¿compromete los experimentos?

Intervalos de confianza al 95 % (Clopper-Pearson, calculados aquí):

| Medida | Valor | IC 95 % |
|---|---|---|
| Confusión cruzada ES/CA/EN | 0/297 | 0–1,2 % |
| Exactitud de idioma (`paralelas`) | 258/297 | 82,5–90,5 % |
| Cobertura ES / CA en frases cortas | 79/99 · 80/99 | 70,5–87,2 % · 71,7–88,0 % |
| Recall semántico | 47/60 | 65,8–87,9 % |
| Precisión semántica | 47/52 | 79,0–96,8 % |
| FP sobre limpios | 5/60 | 2,8–18,4 % |
| Recall de `parafrasis_distante` | 10/15 | 38,4–88,2 % |

- La confusión cruzada es compatible con hasta un 1,2 %: filtrar no mezcla los idiomas. Pero **~20 % de las frases cortas ES/CA se descarta**: sesgo de composición hacia textos largos, no error de contaminación.
- El recall del detector semántico puede dejar escapar hasta un tercio de las fugas. La precisión del 90 % corresponde a una prevalencia del 50 % y no se extrapola a un corpus real.
- **No bloquea el cribado de 15–30M** si (i) el sintético se genera con exclusión estructural por familia, (ii) los corpus naturales son lejanos al dominio del banco y (iii) el recall se informa con su intervalo. **Sí impide afirmar que ZenithBench está descontaminado**: la cota inferior del recall es 66 %.

## 7. Datos sintéticos

Qwen3.5-4B y Salamandra 7B figuran como Apache-2.0 en sus fichas, sin restricciones sobre las salidas. En `profesores.json` siguen `pendiente` con `salidas_autorizadas: false`, correcto. La calidad del catalán de Qwen3.5 no figura en su ficha; Salamandra sí reporta COPA-ca y Flores-ca. Condiciones legales completas en `AUDITORIA_LEGAL.md`.

**El preentrenamiento definitivo no queda autorizado**: el corpus no alcanza los requisitos de volumen (A3-1, A3-2), calidad de partición (A3-5) ni procedencia verificada (A5-8).
