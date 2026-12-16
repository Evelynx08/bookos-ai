# Veredicto — Auditoría Ciclo 2.1

## Resultado: **APROBADO CON CORRECCIONES**

La investigación de Antigravity es sólida en lo que se pudo contrastar: los presets, los recuentos de parámetros, los costes de KV y estado, las formulaciones de GDN y el estado real del repositorio coinciden con lo documentado. Los problemas están en **cuatro sitios concretos**, ninguno de los cuales invalida el trabajo:

1. **Datos** (P0 + 7 P1): no hay inglés utilizable (10,8 KiB), el catalán aprobado no llega a 400M tokens, la validación se contamina con traducciones y el tokenizador propuesto no existe en el código y tiene fallos reproducidos.
2. **Diseño experimental** (2 P1): la tabla iso-parámetro de C2–C5 es falsa y los candidatos agrupan varios cambios sin aislar.
3. **Presupuestos** (2 P1): las horas descansan en una MFU del 25–45 % sin medida ni referencia, y 400M probablemente no cabe en 8 GiB.
4. **Infraestructura híbrida** (2 P1): hoy no se puede empezar en el PC, continuar en Colab y terminar en el PC.

Hay además dos P1 legales (A5-8, subconjuntos web «CC0» de CATalog; A5-9, patentes mal atribuidas en F209), ninguno P0. No se bloquea el proyecto entero: cada fase tiene su propia autorización.

## Autorizaciones independientes

| Fase | Decisión | Condiciones y motivo |
|---|---|---|
| Implementación de prototipos neuronales | **AUTORIZADA** | Candidatos de `HANDOFF_CODEX.md` §2 (no C4). Antes de ejecutar comparaciones: tabla iso-parámetro (A2-1) e inicialización por tipo (A2-7). Sin cambiar la paridad de C0 |
| Pruebas matemáticas y de paridad | **AUTORIZADA** | Según `HANDOFF_CODEX.md` §5. Es lo primero que debe hacerse |
| Calibración CUDA | **AUTORIZADA** | EXP-C1, C2 y C3, de 0,5 a 1 h de GPU, solo con datos sintéticos; no necesita corpus. Resuelve A4-1, A4-2, A4-10 |
| Cribado arquitectónico de 6–24 h | **NO AUTORIZADA todavía** | Requiere las puertas G1–G5 de `PLAN_EXPERIMENTAL_OPTIMIZADO.md`: ≥0,3B tokens por idioma (A3-1, P0), tokenizador fijado (A3-6, A3-7), partición por familia (A3-5), tabla iso-parámetro y brazos factoriales (A2-1, A2-2) y código con pruebas (A2-5 a A2-7). **Cumplidas, se autoriza por defecto el presupuesto de 12 h**; 6 h solo si σ ≤0,006; 24 h para incluir C0–C6 |
| Entrenamiento experimental de 15M–30M | **NO AUTORIZADO** | Exige el informe del Nivel −1 con la tasa de acierto registrada, σ medido y el corpus por idioma (A3-2 si se usa el piloto de catalán) |
| Entrenamiento experimental de 125M | **NO AUTORIZADO** | Exige Nivel 0 concluido, MFU medida, corpus ≥2B tokens con la mezcla justificada por brazos y criterio de despliegue del ganador resuelto (A4-12) |
| Escalado a 400M | **NO AUTORIZADO** | Pico de VRAM reservado ≤7,0 GiB medido, o ejecución en L4/A100 (A4-2) |
| Preentrenamiento definitivo | **NO AUTORIZADO** | El corpus no alcanza los requisitos de volumen, calidad y procedencia (A3-1, A3-2, A3-5, A5-8); además faltan la revisión legal del AI Act (A5-10) y la decisión sobre el motor de inferencia (A4-12) |

**Uso de Colab**: no autorizado hasta cerrar A4-3 y A4-4. Hasta entonces, cualquier ejecución en Colab es una prueba aislada sin continuidad con el PC.

## Lo que esta auditoría no pudo verificar

- **Nada en CUDA ni en la RTX 4060**: la máquina de la auditoría no tiene GPU. No hay tokens/s, MFU, VRAM ni energía medidos. Las cifras del Nivel −1 son hipótesis hasta EXP-C1.
- **Fidelidad de ~130 filas de fuentes con cifras de escala**, de las 24 publicaciones incrustadas y de ~19 no arXiv (`VERIFICACION_FUENTES.md` §4). Se revisó a fondo lo que sostiene las decisiones críticas.
- **Textos jurídicos primarios**: EUR-Lex bloquea los clientes automáticos; el AI Act se leyó en un sitio no oficial; no se verificaron las condiciones originales de DOGC, DOGV y Les Corts, Wikimedia ni OPUS (`AUDITORIA_LEGAL.md` §1). **Las conclusiones jurídicas son orientativas y no sustituyen a un letrado.**
- **Las dos pruebas de paridad HTTP** con `llama-server` no se ejecutaron (necesitan una variable de entorno que no estaba definida). La suite local dio 97 pruebas correctas con 3 omitidas.
- **La suite de `assistant/tests`** (188 pruebas) no se ejecutó: queda fuera de este alcance.
- Ninguna medición del Ciclo 1.1 se rehízo; solo se recalcularon los intervalos de confianza.

## Qué se descarta explícitamente

No se selecciona ninguna arquitectura ganadora. No se descarta ninguna por evidencia insuficiente salvo **C4 (Hymba)**, por su coste de ingeniería desproporcionado a 125M. C2 y C3 no tienen evidencia a 5–15M y entran como brazos de prueba, no como favoritos.
