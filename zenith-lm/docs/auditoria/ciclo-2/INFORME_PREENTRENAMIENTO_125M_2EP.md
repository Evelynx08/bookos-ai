# Informe del preentrenamiento Zenith LM 125M, 2 épocas (A100, Colab)

Fecha: 16–17 dic 2026. Datos de `metricas.jsonl` y `latido.json` copiados por el supervisor a Drive.

## Resultado

| Concepto | Valor |
|---|---|
| Pasos | 18.840 / 18.840 (lote global 32 × 2048 = 65.536 tokens/paso) |
| Tokens procesados | 1.234.698.240 (2 épocas de 617,35 M) |
| Motivo de cierre | `completado`, código 0 (sin tope de tiempo ni parada ordenada) |
| Pasos saltados | 0 |
| Precisión | bf16, micro_lote 8, sin recomputación |
| Velocidad | 50.490–50.500 tokens/s estables (media por tramos de 1.500 pasos) |
| VRAM pico | 20.658 MiB asignada / 20.942 MiB reservada (de 40 GB) |
| RAM pico | 3.923 MiB |
| Norma de gradiente | media 0,27 → 0,33 a lo largo del entrenamiento; máx. 0,75; p99 0,35 |
| Pérdida de entrenamiento | 2,22 (pasos 3.500–5.000) → 1,80 (últimos 500 pasos) |

## Tiempo y consumo

- Arranque 16 dic 21:50 (local), fin 17 dic ~05:10: unas 7 h 19 min de reloj.
- GPU entrenando de verdad: ~7 h 06 min (83 min antes del reinicio de la VM + 343 min después).
- Reinicio de la VM a las 23:13: se perdió el proceso y se reanudó desde el checkpoint del paso 3.500
  (~224 pasos repetidos, unos 29 min de GPU sin entrenar).
- Saldo: 247,52 → 178,39 unidades = **69,1 unidades** (tope autorizado: 110). Tarifa 9,59 u/h.
- El saldo final coincide con parar de gastar a las ~05:10, lo que indica que la GPU se liberó al terminar.

## Validación por idioma (16.384 tokens por idioma y evaluación)

| Paso | en: pérdida (ppl) | es: pérdida (ppl) |
|---|---|---|
| 4.000 | 3,277 (26,5) | 2,101 (8,17) |
| 9.500 (fin época 1) | 3,076 (21,7) | 1,935 (6,93) |
| 14.000 | 2,916 (18,5) | 1,832 (6,24) |
| 18.500 | 2,865 (17,6) | 1,808 (6,10) |

- Catalán: **no evaluado**, el corpus no lo contiene.
- La validación sigue bajando en la época 2 (en −0,21, es −0,13 desde el paso 9.500), pero la pendiente se aplana:
  de 16.000 a 18.500 solo −0,03 (en) y −0,01 (es). Parte del aplanamiento es la caída del lr (coseno a 0,1×).
- No hay evaluación en el paso 18.840: la última es la del 18.500.

## Lo que el informe no puede afirmar

- Las evaluaciones por debajo del paso 4.000 se perdieron: el fichero local de métricas se perdió con el reinicio
  y el supervisor solo copia lo del proceso vivo. La curva de validación empieza en el paso 4.000.
- Cada evaluación usa solo 16.384 tokens por idioma (8 ventanas de 2.048): el ruido entre evaluaciones vecinas es de
  ±0,01–0,02, así que las diferencias pequeñas no valen.
- La pérdida de entrenamiento (1,80, mezcla en+es) queda unos 0,5 por debajo de la media de validación (~2,34).
  Ya era así en el paso 4.000 (época 1), por lo que no parece memorización. Sospecha no verificada: la muestra de
  validación es pequeña y de pocos libros. Para saberlo habría que evaluar con más tokens.
- En la frontera entre épocas (paso 9.420) la pérdida de entrenamiento cae de 2,02 a 1,95, el salto típico de ver
  los datos por segunda vez. La validación no muestra ese salto.
- No se ha generado texto con el modelo ni evaluado en tareas: no se sabe cómo escribe.

## ¿Compensan cuatro épocas?

No se ha ampliado (requiere autorización). Con los datos: dos épocas más costarían otras ~7 h de A100 (~68 unidades,
saldo restante ~110), con ganancia esperada pequeña, porque repetir los mismos 617 M tokens ya aplana la validación.
Más datos únicos aportarían más que más épocas. Si se continúa, habría que reiniciar el horizonte del scheduler
(`--nuevo-horizonte`); esa vía no se ha probado en esta tanda.
