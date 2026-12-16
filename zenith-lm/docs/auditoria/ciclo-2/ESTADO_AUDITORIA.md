# Estado de la auditoría — Ciclo 2.1

**Resultado: APROBADO CON CORRECCIONES** (`VEREDICTO.md`). 63 hallazgos: 1 P0, 15 P1, 31 P2, 16 P3 (`REGISTRO_HALLAZGOS.md`). Fecha de ejecución: 2026-12-16.

## 1. Estado inicial del repositorio

| Elemento | Valor |
|---|---|
| Rama y HEAD | `master`, `11b690d4780f9f830cae784a647c83e19a6e9716` |
| Cambios sin seguir | `zenith-lm/docs/investigacion/` (15 documentos de Antigravity) |
| Ficheros ignorados | `.recursos/`, `.venv/`, `__pycache__/` ya existentes |
| Línea base de pruebas | `unittest discover -s zenith-lm/tests` con `PYTHONDONTWRITEBYTECODE=1`: **97 pruebas, OK, 3 omitidas** en 66 s (2 de `llama-server` sin la variable de entorno, 1 de CUDA) |
| Hardware de la auditoría | Portátil Core Ultra 7 258V, **sin GPU NVIDIA**, torch CPU |

## 2. Estado final y comprobación de integridad

| Comprobación | Resultado |
|---|---|
| HEAD | Sin cambios (`11b690d`) |
| `git status` | Solo `?? zenith-lm/docs/investigacion/` (preexistente) y `?? zenith-lm/docs/auditoria/` (esta auditoría) |
| Ficheros ignorados | Idénticos al estado inicial |
| Documentos de Antigravity | SHA-256 de los 15 ficheros idénticos a los del inicio |
| Código de producción, pruebas, ADR, mediciones, configuraciones, `datos/` | Sin modificar. Cero commits y cero pushes |
| Entrenamientos o descargas masivas | Ninguno |
| Ficheros creados | Los 11 documentos de `zenith-lm/docs/auditoria/ciclo-2/` |

Los resultados intermedios, los scripts de verificación (arXiv, calculadora de parámetros y FLOP, geometrías del Nivel −1, tokenizador) y los informes de los subagentes están en el directorio temporal de la sesión, **fuera del repositorio**. No se conservan como ficheros permanentes. Los resultados que importan están integrados en los documentos.

## 3. Ejecución multiagente real

Subagentes lanzados con la herramienta nativa, **máximo 3 simultáneos**, en dos oleadas. No se usó Opus. Ninguna ejecución se simuló.

| # | Agente | Modelo | Oleada | Tokens (aprox.) | Resultado |
|---|---|---|---|---:|---|
| 1 | Verificación bibliográfica | Haiku | 1 | 92k | 20 filas marcadas clasificadas; 34 URL no arXiv comprobadas; recuento real de publicaciones |
| 2 | Arquitecturas y matemáticas | Sonnet | 1 | 142k | 17 hallazgos A2; scripts propios; 4 pruebas de `ablacion.py` ejecutadas |
| 6 | Integridad del repositorio | Haiku | 1 | 108k | ~45 afirmaciones contrastadas con archivo y línea |
| 3 | Corpus y tokenización | Sonnet | 2 | 167k | 15 hallazgos A3; reproducción de `PATRON_ROMANCE`; intervalos de confianza |
| 4 | Rendimiento, energía e infraestructura | Sonnet | 2 | 164k | 14 hallazgos A4; Nivel −1; sensores medidos en esta máquina |
| 5 | Legal y propiedad intelectual | Sonnet | 2 | 118k | 11 hallazgos A5; ~37 textos primarios leídos |

Total ≈ 790k tokens de subagentes. El coordinador (Sonnet) hizo la Fase 0 sin subagentes, contrastó los hallazgos con los scripts y resolvió las discrepancias: ninguna conclusión se aceptó por consenso entre agentes.

**Trabajo determinista (Fase 0, sin consumo de modelo):** verificación de 175 IDs de arXiv contra la API de arXiv; comprobación de los 437 enlaces Markdown relativos (**0 rotos**, coincide con lo declarado por Antigravity); calculadora independiente de parámetros, FLOP y memoria; línea base de pruebas.

**Límites del método.** Los agentes no leyeron los 15 documentos completos: cada uno recibió solo los que le correspondían, con lectura selectiva. El agente 5 superó por poco el límite de ~35 consultas (unas 37). La lectura de fuentes fue de resumen o HTML, no de PDF completo.

## 4. Discrepancias con la documentación de Antigravity

| Afirmación | Lo verificado |
|---|---|
| «2.292 citas, 210 fuentes primarias» | 210 filas (~250 publicaciones). Las citas no se auditaron. Un enlace erróneo (F069) y varias filas agrupadas |
| «437 enlaces relativos verificados» | Confirmado: 0 rotos |
| «284 pruebas, 1 omisión esperada» | `zenith-lm/tests` da 97 con 3 omitidas. El total de 284 incluye 188 de `assistant/tests`, que no se ejecutaron |
| «Ningún entrenamiento ni código modificado» | Confirmado: `git diff` limpio |
| «~125M, <1 % de ajuste de d_ff» para C2–C5 | Falso: −12,5 % a −37,5 % |
| Presupuestos de 283–5.028 h | La aritmética reproduce; el supuesto de MFU no tiene respaldo |

## 5. Cobertura de los puntos del encargo

| Encargo | Documento |
|---|---|
| Fuentes | `VERIFICACION_FUENTES.md` |
| Matemáticas, parámetros, FLOP y memoria | `AUDITORIA_MATEMATICA.md` |
| Arquitecturas C0–C6, inteligencia por parámetro, BookOS | `AUDITORIA_ARQUITECTURAS.md` |
| Corpus y tokenizador | `AUDITORIA_CORPUS_TOKENIZADOR.md` |
| Energía, hardware, Colab híbrido | `AUDITORIA_EFICIENCIA.md` |
| Licencias, propiedad intelectual, UE | `AUDITORIA_LEGAL.md` |
| Nivel −1 con 6, 12 y 24 h | `PLAN_EXPERIMENTAL_OPTIMIZADO.md` |
| Hallazgos | `REGISTRO_HALLAZGOS.md` |
| Siguiente fase | `HANDOFF_CODEX.md` |
| Decisión por fase | `VEREDICTO.md` |

## 6. Lo que queda fuera y por qué

- Mediciones de GPU, energía y rendimiento: no hay hardware en la máquina de la auditoría.
- Revisión una a una de ~130 filas con cifras de escala y de las publicaciones incrustadas: se priorizó lo que sostiene decisiones.
- Dictamen jurídico: la auditoría solo clasifica lo que dicen los textos leídos.
- Ejecución de `assistant/tests` y de las dos pruebas de paridad HTTP: fuera del alcance o sin la variable de entorno.
