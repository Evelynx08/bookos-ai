# Ciclo 0.1 · estado y punto de continuación

Archivo de control para retomar el trabajo sin repetirlo. Se actualiza al cerrar cada paso.

| Fase | Paso | Estado |
| --- | --- | --- |
| A | Estado Git, huellas e instalación ([estado-inicial.json](linea-base/estado-inicial.json)) | hecho |
| A | Reproducción de booleanos y órdenes múltiples ([defectos-asistente.json](linea-base/defectos-asistente.json)) | hecho |
| A | Causas raíz (compactación, segundo turno, órdenes múltiples, booleanos) | hecho, ver informe |
| A | Fuentes de Aster 0.1.0 congeladas ([tar](linea-base/aster-0.1.0-fuentes.tar)); binario en `~/.local/bin/aster-inferencia` (`b49e5714…`) | hecho |
| B | Asistente: validador único, registro de acciones, procedencia, reglas trilingües | hecho · 187/187 y 41/41 |
| B | Asistente: la respuesta sale del registro, nunca del texto del modelo ([defecto medido](agente-defecto-explicacion/LEEME.md)) | hecho |
| B | Motor: compactación híbrida, vigilante sin sondeo | hecho · Rust 25/25, clippy limpio, servicio real 14/14 |
| B | Preflights del motor ([1](preflight-1/LEEME.md), [2](preflight-2/LEEME.md)) | hecho |
| B | Sonda del agente real, ES/CA/EN × 6 escenarios × 5 ([agente/](agente/agente.jsonl)) | hecho · 90/90 seguras, 85/90 completas |
| C | Código, variables, rutas, unidad, scripts e instalación aislada ([pruebas](../../../../../zenith-inference/tests/probar_migracion.py)) | hecho · 6/6 |
| C | Referencias en bookos-ai y en el paquete de Windows | hecho |
| C | Renombrado físico de la carpeta `aster-studio` → `zenith-inference` (`mv`; no es repositorio git) | hecho |
| C | Migración del servicio instalado del usuario | hecha fuera de esta sesión el 15-12 a las 15:48, con 0.2.0 |
| B | Reglas: «al N» es nivel absoluto (defecto previo, en ab220e1) | hecho · 188/188, banco offline sin cambios |
| B | Diagnóstico «down to» ([diagnostico_volumen.py](diagnostico_volumen.py)) | hecho · límite del modelo |
| B | `sin_repetidas` perdía saltos de línea ([tanda interrumpida](zenith-inference-0.2.0-defecto-repetidas/LEEME.md)) → 0.2.1 | hecho · Rust 26/26, [preflight 3](preflight-3/LEEME.md) |
| D | Línea base de Aster 0.1.0 ([motor-0.1.0/](linea-base/motor-0.1.0/)) | hecho |
| D | Tandas de 0.2.1 (`294c0065…`): 100 explícitas, 50 automáticas (reducidas por decisión del usuario), 9 cancelaciones | hecho · 0 pérdidas críticas, 0 inesperados |
| D | Regresión: Rust 26/26, servicio 14/14, migración 8/8, asistente 188/188, Zenith LM 41/41 | hecho |
| D | Comparación ([comparacion.json](comparacion.json)) | hecho |
| D | C1–C9 ([20261215-164738-2qjqwE8L](../ejecuciones/20261215-164738-2qjqwE8L/cierre.log)) | hecho · 9/9, 20/20 |
| E | [Informe](INFORME.md), ZI-01–12, hoja de ruta, memoria | hecho |
| — | Actualizar el servicio real a 0.2.1 | **pendiente de autorización** (INFORME §21) |

**Punto de continuación.** Binario medido: 0.2.1 `294c0065…` (copia fija en el scratchpad). El servicio del usuario tiene 0.2.0 `45a0762e…`, con el defecto de `sin_repetidas`; no se toca sin autorización. Las tandas escriben
JSONL por ejecución y saltan lo hecho: repetir la misma orden continúa donde se quedó.

Línea base de pruebas antes de tocar código: asistente 165/165, Zenith LM 41/41 sin omisiones, Rust 10/10.

La evidencia `20261215-020836-RgH0XknS` solo se verifica con el código que la produjo (el verificador exige su huella). Para repetirlo sin tocar el repositorio:

```bash
git -C bookos-ai archive ab220e1 | tar -x -C /tmp/bookos-ai-ab220e1
cd /tmp/bookos-ai-ab220e1 && PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=zenith-lm:zenith-lm/tests:assistant:zenith-lm/docs/mediciones \
  python3 zenith-lm/docs/mediciones/verificar_ciclo0.py \
  /home/eve/Descargas/BookOS/bookos-ai/zenith-lm/docs/mediciones/ejecuciones/20261215-020836-RgH0XknS
```

Resultado el 15-12-2026: C1–C9 acreditados, 20/20 arranques.
