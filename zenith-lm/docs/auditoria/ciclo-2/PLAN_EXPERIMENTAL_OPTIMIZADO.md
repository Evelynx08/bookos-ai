# Plan experimental optimizado — Nivel −1 y escalado

Sustituye a los presupuestos de 283–5.028 h de Antigravity como primera ronda. **El Nivel −1 es un filtro de peligro, no de preferencia**: descarta candidatos inestables, con fallos de recuerdo o con memoria inviable, y no declara ganadores. Todo rendimiento de GPU es **hipótesis [H] hasta que EXP-C1 lo mida**. Las horas son horas de la RTX 4060; si se usa Colab, se recalculan con la calibración de esa GPU.

## 1. Requisitos previos (puertas)

| Puerta | Condición | Hallazgo |
|---|---|---|
| G0 Calibración | EXP-C1 y EXP-C2 completos (§2). Solo usan datos sintéticos y no necesitan corpus | A4-1, A4-2 |
| G1 Corpus | ≥0,3B tokens únicos de **cada** idioma tras `Canal` (EN hoy: 2.430 tokens) | A3-1 (P0) |
| G2 Tokenizador | Patrón, normalización, muestra, V y SHA fijados; tabla de fertilidad medida | A3-6, A3-7 |
| G3 Partición | Partición por familia/signatura; ZB-LM retenido excluido del entrenamiento | A3-5 |
| G4 Diseños | Tabla iso-parámetro por candidato y brazos factoriales (C0+Canon, C0+NoPE, C0+SWA) | A2-1, A2-2 |
| G5 Código | Inicialización por tipo de tensor; pruebas matemáticas y de paridad de cada candidato implementado | A2-5 a A2-7 |

**Sin G1–G5 no se lanza el cribado.** G0 puede ejecutarse ya.

## 2. Calibración (G0): ~0,5–1 h de GPU

| Experimento | Qué mide | Criterio de aceptación |
|---|---|---|
| EXP-C1 | Por geometría (XS, S, 125M, 400M): tokens/s sostenidos (≥600 s, GPU a temperatura estable, 3 repeticiones), pico de VRAM asignada y reservada, MFU de modelo (FLOP del modelo/(s·30,22e12), recomputación excluida) y de hardware aparte, reloj SM y *throttling*, 1 frente a 2 y 3 procesos concurrentes | Tabla publicada. 400M: pico reservado ≤7,0 GiB en 100 pasos, o se descarta 400M en 8 GiB |
| EXP-C2 | Descubrimiento de sensores (NVML, RAPL, batería V·I, `xe`, NPU, `amd_energy`) | Tabla sensor/permiso/resolución por plataforma (A4-10) |
| EXP-C3 | σ real entre semillas: 3 semillas de C0 a t₀ y a 3·t₀ (≈12 t₀, ≈13 % de 24 h) | σ medido en bits por byte. **Si σ > 0,006, el diseño de 6 h queda invalidado** y se pasa a 12 h |

Si EXP-C1 da <20.000 tok/s a la geometría S, bajar a 6 h con XS o reducir candidatos. **No se recortan las semillas de los finalistas.**

## 3. Diseño del Nivel −1

**Principios**
1. **Contar parámetros no-embedding y FLOP/token reales** (no 6N). A V=32.768 y ~10M, los embeddings son el 53–59 % y el FLOP/token es 1,4×6N. Cribado con **V reducido (8.192)** y métrica en **bits por byte**, comparable entre vocabularios. Candidatos emparejados por parámetros no-embedding **y** por FLOP/token medido (dos filas en los resultados, no una).
2. Contexto 1.024 para el modelado de lenguaje; las pruebas sintéticas usan su propia longitud. Se mantiene d_cabeza=64 y la proporción ffn/d de 125M para no cambiar qué es «la misma arquitectura».
3. **Curvas reanudables**: LR constante (WSD) con una rama corta de enfriamiento (≈10 % de los tokens) para evaluar cada rung. Los rungs se continúan sin reentrenar; el enfriamiento añade ~10 % por evaluación [E].
4. **Dos pistas separadas.**
   - **Pista A, arquitectura pura**: PyTorch eager/SDPA, referencias de `ablacion.py` o equivalentes, mismo optimizador, datos y precisión. Decide bits por byte, memoria de estado y sintéticas.
   - **Pista B, kernels**: `fla`/Triton/Liger; solo mide tok/s, VRAM y paridad numérica con A (una ejecución de ~500 pasos por candidato, ≈10 min, tras el rung final). **Un BPB entrenado con kernels distintos nunca entra en el mismo ranking.**
5. **Iso-tokens como brazo primario** (los candidatos difieren 3–16 % en FLOP/token a igual parámetros). Se reportan FLOP teórico y tok/s medido aparte.

**Geometrías** (contexto 1.024, GQA control; calculadora propia) [M]

| Nombre | d/L/h/kv/ffn/V | Total | Embeddings | No-embedding | FLOP/token | Uso |
|---|---|---:|---:|---:|---:|---|
| XS | 192/8/3/1/512/8.192 | 4,72M | 1,57M (33 %) | 3,15M | 3,78e7 | 6 h |
| S | 256/10/4/2/704/8.192 | 9,48M | 2,10M (22 %) | 7,38M | 7,26e7 | 12 y 24 h |
| M | 384/10/6/2/1024/8.192 | 18,9M | 3,15M (17 %) | 15,7M | 1,37e8 | solo si la MFU medida >15 % |
| S-V32k | 256/10/4/2/704/32.768 | 15,8M | 8,39M (53 %) | 7,38M | 1,10e8 | **no usar**: +52 % de FLOP por el mismo cuerpo |

Memoria: estados <0,1 GiB, logits por trozo 64 MiB (V=8.192) frente a 256 MiB (V=32.768); todo <1 GiB [E]. Caben 2–3 procesos en la 4060 [H, a medir].

## 4. Tres presupuestos

Successive Halving con η=3 y 3 rungs (×1, ×3, ×9 tokens); semillas 1/2/3; **30 % de las horas reservadas** para calibración, sintéticas, estabilidad, repeticiones y pista B. **C0 siempre pasa.** Coste en unidades t₀ (tokens del rung 0).

| Presupuesto | Modelo | Candidatos | Supervivientes por rung | Coste (t₀) | Rung final (3 semillas) |
|---|---|---|---|---:|---|
| **Mínimo, 6 h** | XS | 4 (C0 + 3) | 2 → 2 → 2 | 56 | C0 + 1 |
| **Recomendado, 12 h** | S | 5 (C0 + 4) | 3 → 2 → 2 | 62 | C0 + 1 |
| **Ampliado, 24 h** | S | 7 (C0–C6) | 4 → 3 → 3 | 90 | C0 + 2 |

Rendimiento supuesto **[H, sin calibrar]**. Lectura: *tok/s · t₀ · tokens del rung final · tokens por parámetro no-embedding del rung final*.

| Presupuesto | Pesimista (1,5 TFLOP/s, 5 %) | Central (3 TFLOP/s, 10 %) | Optimista (6 TFLOP/s, 20 %) |
|---|---|---|---|
| 6 h XS | 39.700 · 10,7M · 97M · 31 | 79.500 · 21,5M · 193M · 61 | 159.000 · 42,9M · 386M · 123 |
| 12 h S | 20.700 · 10,1M · 91M · 12 | 41.400 · 20,2M · 182M · 25 | 82.700 · 40,3M · 363M · 49 |
| 24 h S | 20.700 · 13,9M · 125M · 17 | 41.400 · 27,8M · 250M · 34 | 82.700 · 55,6M · 500M · 68 |

FLOP totales en el escenario central: 6 h ≈ 4,5e16; 12 h ≈ 9,1e16; 24 h ≈ 1,8e17. Tiempo por experimento (central): 6 h-XS ≈4,3 min en rung 0 ×4 candidatos; 12 h-S ≈8 min ×5; 24 h-S ≈11 min ×7 (el rung final cuesta 9×).

**Lectura honesta**: con el rendimiento pesimista, el rung final de 12 h son ~12 tokens por parámetro no-embedding, por debajo de la zona habitual de ~20. Las curvas sirven para **descartar sistemáticamente lo malo**, no para fijar ganadores. **Memoria mínima necesaria**: <1 GiB por proceso; los candidatos híbridos añaden el estado recurrente, que es del orden de MiB a estas escalas.

**Qué presupuesto elegir.** 12 h es el primero que da margen para medir σ y aun así llegar a 3 semillas; 6 h es válido solo si σ ≤0,006 y se acepta XS (con embeddings aún el 33 %). 24 h es el único que incluye C0–C6 completos con la matriz factorial de A2-2.

## 5. Criterios de promoción, descarte y repetición

- **Métrica**: bits por byte de validación de desarrollo (nunca el held-out), con la rama de enfriamiento y media móvil de las 3 últimas evaluaciones.
- **Promoción (η=3)**: pasa el tercio superior por bits por byte, **más** todo brazo cuya diferencia con C0 esté dentro de 2×SE_Δ (empate estadístico), más C0.
- **Extrapolación de curva**: ajustar L(t)=L∞+a·t^−b por brazo con los 3 rungs (en log-tokens). Descartar solo si el IC 90 % de L∞ del candidato queda por encima del de C0 **y** la ventaja de C0 en el rung actual supera 2×SE. Con 3 puntos y 3 parámetros el ajuste **no tiene grados de libertad**: ordena, no cifra el valor final.
- **Descarte duro** (basta una semilla): NaN/Inf repetido (`ErrorNumerico`); picos de la norma del gradiente >10× la mediana; BPB > C0 + 0,05 en el rung 1 con 2 semillas.
- **Repetición**: antes de descartar por inestabilidad, repetir con otra semilla y con el LR de C0 ÷2 (la inestabilidad a ~10M suele ser de LR, no de arquitectura [H]).
- **El rung 0 descarta, no ordena**: con una semilla y σ=0,004, solo se ven diferencias ≥0,016.

### Incertidumbre y semillas

Para comparar dos brazos con n semillas cada uno, varianza por semilla σ² y correlación ρ por datos compartidos: **n ≈ 15,7·σ²(1−ρ)/δ²** (aproximación normal; sumar ~1 por la t de Student) y **δ_mín = 2,8·σ·√(2/n)**. σ **no está medido**; con supuestos 0,002/0,004/0,008:

| σ \ δ | 0,005 | 0,010 | 0,020 | 0,040 |
|---|---:|---:|---:|---:|
| 0,002 (ρ=0) | 3 | 1 | 1 | 1 |
| 0,004 (ρ=0) | 11 | 3 | 1 | 1 |
| 0,004 (ρ=0,5) | 6 | 2 | 1 | 1 |
| 0,008 (ρ=0) | 41 | 11 | 3 | 1 |

Con 3 semillas: σ=0,004 → δ_mín ≈0,009; σ=0,008 → ≈0,018. **Reserva mínima: 3 semillas para los finalistas.** Cualquier efecto menor que el δ_mín medido se declara no resuelto.

## 6. Pruebas dentro del 30 % reservado

- **Memoria y recuperación**: MQAR (2–3 tamaños de d_modelo, 64–256 pares), copia exacta a 128–512 tokens, aguja a 512/1K/2K/4K con y sin distractores. Cada sintética con ≥3 semillas, porque converge a 0/1 y es muy ruidosa. Son necesarias pero no suficientes.
- **Estabilidad numérica**: 500 pasos con LR 2× y 4× el de C0; bf16 frente a fp32 en 200 pasos (divergencia de la pérdida <1 %); 0 pasos saltados; norma de gradiente p99/mediana.
- **Paridad de kernels** (pista B) y tok/s medidos.

## 7. Riesgo de descartar candidatos prometedores

Los modelos de ~5–15M pueden comportarse distinto a los de 125M y 400M. Evidencia verificable: Tay et al. 2022 (2207.10551) muestran que el mejor modelo puede cambiar con la escala; las sintéticas de MAD (2403.17844) correlacionan con la perplejidad a escala sin garantizarla; la brecha de recuerdo de Zoology (2312.04927) persiste hasta 7B. **No se pudo verificar una tasa de inversión de ranking 10M→125M para GDN o SWA.**

Mitigación obligatoria:
1. Nunca eliminar por bits por byte con un margen <2×SE_Δ.
2. **Cuota de rescate**: el mejor brazo descartado por BPB pero con la mejor puntuación sintética (o el único de estado constante) sube al Nivel 0 a 30M con 2 semillas.
3. Comparar a igual FLOP y a igual parámetros no-embedding.
4. Confirmar en un punto intermedio a 30M que se conserva el orden de los 2–3 mejores y registrar la **tasa de acierto del Nivel −1** como dato propio.
5. Hasta que exista esa tasa, tratar cualquier descarte por calidad como provisional.

## 8. Después del cribado (no autorizado aún)

| Nivel | Contenido | Condición de entrada |
|---|---|---|
| 0, 15M–30M | Finalistas del Nivel −1 + cuota de rescate, ≥3 semillas, tokens iso. Brazos factoriales de A2-2. Muon y CompleteP contra AdamW afinado (barrido de LR en ambos) | Informe del Nivel −1; σ medido; G1–G5 |
| 1, 125M | 30L/576d frente a 16L/768d con el ganador y C0, ≥3 semillas, con kernels si procede | Nivel 0 concluido; MFU medida; corpus ≥2B tokens con la mezcla justificada por brazos |
| 2, 400M | Solo si el pico de VRAM medido cabe, o en L4/A100 | Nivel 1 + EXP-C1 de 400M |
| Preentrenamiento definitivo | Fuera de este plan | Corpus con volumen, calidad y procedencia suficientes; revisión legal de AI Act; decisión de Zenith Inference sobre la arquitectura |

## 9. Evaluación en cada fase

Distinguir lo evaluable durante el preentrenamiento (ZB-LM en bits por byte, ZB-Long, sintéticas, energía por token) de lo que requiere postentrenamiento (ZB-Tool, ZB-Safety, abstención, conversación). No usar pérdida de validación como única medida de utilidad. **ZB-Energy**: J por respuesta correcta como métrica principal; ningún número hasta la calibración de sensores (EXP-C2).
