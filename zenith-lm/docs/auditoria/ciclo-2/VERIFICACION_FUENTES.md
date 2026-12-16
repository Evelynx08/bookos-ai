# Verificación de fuentes — Auditoría Ciclo 2.1

Alcance: `docs/investigacion/ciclo-2/FUENTES.md` (210 filas, `F001`–`F210`). Método escalonado: (1) metadatos de todas las filas con enlace arXiv, por script contra la API de arXiv; (2) apertura de las filas no arXiv; (3) lectura de resumen o HTML de las afirmaciones que sostienen decisiones críticas. **No se leyeron los PDF completos**: solo resúmenes y HTML parcial. Lo que no se pudo comprobar figura como `NV` (no verificado).

## 1. Resultado por estrato

| Estrato | Filas | Resultado |
|---|---:|---|
| Enlace arXiv con ID en la columna de enlace | 175 | 155 coinciden (título, primer apellido, fecha). 20 marcadas por el script: 13 agrupan varias publicaciones, 5 tienen autor corporativo (Qwen, Gemma, LFM2, Meta, OLMo), 1 es falso positivo por fecha (F113: arXiv 2023-12 frente a «2024-01», que es la fecha de ICML) y **1 error real (F069)** |
| Sin enlace arXiv | 35 | 30 abren y su título coincide. **F141 da 404**; **F177 apunta a la portada `qwen.ai`**, no a una publicación; **F163 devuelve 403** (bloqueo de robots de Intel, no prueba de rotura; `NV`); F193 muestra «Updated: January 16, 2026» y la fila dice 2026-01-01 |
| Publicaciones incrustadas en filas agrupadas | 24 IDs arXiv + ~19 no arXiv (estimado) | Ningún ID incrustado tiene fila propia, así que **no se verificó su título ni su autor**. Lista en el Anexo A |

**Recuento real.** «210 fuentes» son 210 filas. Con las publicaciones incrustadas son del orden de **250 publicaciones distintas** (estimación; las no arXiv no se contaron una a una). La cifra «2.292 citas» no se auditó.

## 2. Errores confirmados

| ID | Fila | Problema | Corrección |
|---|---|---|---|
| A1-1 | F069 | El enlace `arxiv.org/abs/2404.12217` abre un artículo de óptica de microondas. El título citado («Length Generalization of Causal Transformers without Position Encoding») corresponde a **2404.12224** (consultado en la API de arXiv: publicado 2024-04-18). F069 sostiene la afirmación sobre NoPE en `INTELIGENCIA_POR_PARAMETRO.md:135` y en `INVESTIGACION_ARQUITECTURAS.md`; ambos citan por ID `F069`, así que heredan el error | Corregir el enlace. La afirmación sigue siendo plausible; solo falla el identificador |
| A1-3 | F141, F177, F163, F193 | Ver §1 | Sustituir F141 por una URL vigente; apuntar F177 al informe técnico o a la tarjeta del modelo; reintentar F163 con navegador |

## 3. Fidelidad de las afirmaciones (revisión de fondo)

Se contrastaron con resumen o HTML las afirmaciones que condicionan decisiones. Clasificación: **D** evidencia directa desde cero a ≤500M · **S** escala superior · **H** hipótesis · **NV**.

| Afirmación de Antigravity | Lo que dice la fuente (leída) | Clase | Acción |
|---|---|---|---|
| Canon layers «≈30 % menos de tokens» (arXiv 2512.17351) | El resumen da régimen **1,3B parámetros / 100B tokens**, «razonamiento 2×» y «NoPE iguala a RoPE». **No aparece «~30 %»** en lo leído | S; cifra `NV` | Rebajar a hipótesis y citar la tabla concreta (A2-9) |
| GDN «demostrado en 400M con 15B tokens» | Configuración confirmada: 1,3B, 100B tokens de FineWeb-Edu, contexto 4K. El 400M/15B **no se pudo confirmar**. Sus híbridos son GDN+SWA y GDN+Mamba-2, **no** GDN+GQA global | S; 400M `NV` | Reetiquetar C2 como hipótesis (A2-10) |
| SVFormer como mejora | Reduce ~50 % del KV «con pequeña penalización»: es un trueque | — | Tratarlo como compromiso medible (A2-11) |
| Muon «~2× eficiencia» | Alcance real: matrices 2D ocultas; embeddings, LM head y normas van con AdamW. Escala medida 399M–1,5B sin embeddings. Por debajo de 125M no está medido | S | Experimento con AdamW bien afinado como base (A2-12) |
| CompleteP «+12–34 %» | Relativo a μP, no a la inicialización GPT de Zenith; escalas `NV` en el resumen | S/`NV` | Experimento, no supuesto (A2-12) |
| Gemma 3 270M como evidencia 5:1 desde cero | El propio documento la clasifica como **destilada** en su §8 | Incoherente | Quitar de la evidencia desde cero (A2-16) |
| MobileLLM +2,7 %/+4,3 % (125M/350M); Hymba 125M/350M; RWKV-7 0,19B–2,9B | Confirmados en resumen. Hymba entrena con 1T/250B tokens; RWKV-7 con 3,1T. Muy por encima del presupuesto de Zenith (2–20B) | D en escala, no en presupuesto | Añadir columna «tokens de la evidencia» (A2-16) |
| Mamba-370M «igual a Pythia-1B»; KDA «1,4T tokens»; Olmo Hybrid «−49 %»; Qwen3.5 desde 0,8B | No se pudo confirmar | `NV` | Marcar `NV` hasta leer la fuente |
| Tay et al. 2022 (2207.10551), MAD (2403.17844), Zoology (2312.04927) | Respaldan que el mejor modelo cambia con la escala y que las sintéticas correlacionan, sin garantizar | S | Base del riesgo de descarte prematuro (ver `PLAN_EXPERIMENTAL_OPTIMIZADO.md`) |

## 4. Lo que queda sin auditar

- **~130 filas** con cifras de escala o tokens (lista en el Anexo B) **no se revisaron una a una**. Solo se revisaron las que sostienen C0–C6, Muon, CompleteP y los presupuestos. Esa revisión queda como tarea de Codex solo si alguna de ellas pasa a justificar una decisión (criterio de resolución de A1-2).
- Las 24 publicaciones incrustadas y las ~19 no arXiv de filas agrupadas no tienen título ni autor verificados.
- Las filas de licencias y términos (F193–F209) se comprobaron solo como accesibles; su contenido jurídico se trata en `AUDITORIA_LEGAL.md`.
- Ninguna fuente se dio por válida solo porque el enlace abriera: los 155 «OK» lo son por título, autor y fecha, no por fidelidad de lo que se les atribuye.

| ID | Gr. | Hallazgo | Criterio de resolución |
|---|---|---|---|
| A1-2 | P2 | Las filas agrupadas ocultan ~43 publicaciones sin verificar y el «210» infravalora el recuento | Una fila por publicación en `FUENTES.md`, o tabla anexa con ID, título y fecha verificados |

## Anexo A — IDs arXiv incrustados sin verificar

F131: 2303.09540, 2308.12284, 2311.04850 · F135: 2504.05295 · F137: 2409.11321 · F138: 2302.06675 · F139: 2110.02861, 2403.03507 · F146: 2401.02954, 2405.18392 · F149: 2204.02311, 2309.14322 · F150: 2305.10429, 2407.20177 · F151: 2309.16039, 2401.02415 · F157: 2404.00456 · F160: 2310.11453, 2402.17764, 2410.16144 (la fila atribuye bitnet.cpp a dos IDs distintos) · F161: 2407.11062 · F167: 2310.03003 · F174: 2511.06719 · F192: 2412.19437.

## Anexo B — Filas con cifras de escala pendientes de revisión

F004 F005 F007 F008 F010 F011 F012 F013 F016–F029 F031 F032 F035 F036 F038–F045 F047–F049 F051 F055 F057–F059 F061 F065 F074 F076 F079 F081 F082 F084 F089 F091 F097 F099 F102 F104 F107 F111 F114 F115 F127 F132 F134 F136 F137 F139 F141 F147 F150 F151 F153–F155 F158–F160 F172–F176 F178 F180–F192 (cifras de escala o de dataset; F116/F117/F119–F125 son tamaños de corpus, no de modelo).
