Tanda interrumpida del binario `45a0762e…` (el mismo que quedó instalado en el servicio del usuario a las 15:48).
Referencia 10/10 al primer intento, pero el estrés 6/6 en 413 cuando el preflight 2 compactaba la explícita densa
con 24/24 hechos. Causa: `sin_repetidas` (añadida tras el preflight 2) unía las frases con espacios y destruía los
saltos de línea; además, `frases` aísla «1.» y podía borrarlo como repetido. Se detuvo la tanda para no medir un
defecto ya identificado; la medida válida está en `../zenith-inference-0.2.1/`.
