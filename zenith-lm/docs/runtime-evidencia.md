# Evidencia local de Zenith Inference y BookOS

Complementa [Integración con BookOS](05-integracion.md) y el protocolo de
[ZenithBench](07-zenithbench.md). No arranca servidores, descarga modelos,
modifica servicios, habla con D-Bus ni cambia la sesión. Resume solo el JSON
local que se le entrega; **no mide por sí mismo**. El componente `inference/`
de este repositorio es el predictor de batería, no Zenith Inference.

Desde la raíz del repositorio:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm python3 -m unittest discover -s zenith-lm/tests -p test_runtime_evidencia.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm python3 -m zenith_lm.runtime_evidencia medicion-local.json > resumen-local.json
```

## Recogida, sin modificar la instalación

1. **Fijar el ensayo** (5.3–5.4). Comparar en el mismo equipo, versión del
   controlador, contexto, concurrencia, alimentación, brillo, refresco, red,
   perfil de energía y temperatura inicial. Usar corpus de prueba privado,
   ES/EN, independiente del entrenamiento. Guardar hashes de GGUF, binario,
   tokenizador y carga/configuración; anotar el dispositivo **observado en el
   motor**, no inferirlo de la opción solicitada. CPU y GPU/NPU son ensayos
   separados; no contar un fallback CPU como Vulkan, y no confundir resultados
   de Zenith‑1.7B con 125M.
2. **Recoger al menos 20 solicitudes exitosas por fase y métrica** como umbral
   descriptivo de este informe, no intervalo de confianza ni criterio de
   lanzamiento. Intercalar base/candidato, conservar también errores y
   cancelaciones. `frio` significa inicio nuevo; declarar si la caché de páginas
   era caliente/desconocida, sin vaciarla con privilegios. `caliente`: modelo en
   memoria; `post_ttl`: volver a pedir solo tras observar que el motor descargó el
   contexto. Medir UI→acuse, ASR si se usa, primer token y decisión final por
   separado, respecto del mismo inicio para los tiempos acumulados, en ms.
   Un acuse rápido no significa una respuesta rápida. p50/p90/p95 por rango más
   cercano; solo de éxitos, con recuento separado de fallos. El objetivo UI de
   100 ms es un indicador, no una aprobación del producto.
3. **Memoria y energía**. Registrar máximos observados por intento al muestrear
   procesos definidos, con RSS y PSS separados. No sumarlos entre sí ni sumar
   memoria GPU compartida como si fuera VRAM dedicada. Con permiso de lectura,
   `/proc/PID/smaps_rollup` puede aportar RSS/PSS; si no está accesible se omite.
   Tomar trazas de reposo y actividad con el mismo sensor, ámbito y condiciones;
   eje temporal relativo iniciado en 0, muestras monotónicas `[segundos, vatios]`.
   En batería, convertir `power_now` de µW a W si esa es la unidad del sensor,
   comprobar que descarga, no usar carga o voltaje como sustituto. Conservar
   la cadencia y configurar `max_hueco_s`; un hueco excesivo invalida la traza,
   no se interpola. Integración trapezoidal y resta de la potencia media de
   reposo por la duración activa. Un incremento negativo/cero no demuestra
   ahorro: repite si la magnitud cae en el ruido. J/orden exitosa incluye el
   coste de los fallos en su ventana. Si no hay sensor, omitir `potencia`; no
   rellenar ceros. Repetir varios ensayos independientes para informar dispersión.
4. **Prueba de despliegue (7.1/7.4)** en una sesión de prueba con alias y copia
   de configuración separados, sin sustituir el servicio del usuario ni
   desplegarlo en el arranque. Usar ejecutor simulado, sin escrituras ni
   acciones reales. Verificar los casos del campo `humo` con registros locales
   que no incluyan prompts, credenciales ni transcripciones: modo optativo
   apagado por defecto, carga del GGUF verificado, cancelación previa a la acción
   (cero despachos), salida alternativa sin motor, recuperación del alias/GGUF
   anterior y sesión de escritorio que sigue funcionando. Una prueba de API
   local no demuestra instalación nativa ni rutas de audio, UI o energía.
   Si el motor no está disponible, marcar `pendiente`, no simular un éxito.

## Esquema JSON v1

Todos los campos del ejemplo son ficticios. `hardware_declarado` indica
procedencia declarada por quien realizó el ensayo; las huellas son identidad,
no autenticación. `fixture` nunca puede acreditar hardware u objetivo UI.
El campo `humo` se puede omitir; cada caso confirmado necesita una referencia
opaca de evidencia. No guardar datos personales ni rutas privadas.

```json
{
  "version": 1,
  "origen": "fixture",
  "artefactos": {
    "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "gguf_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    "motor_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    "tokenizador_sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
    "carga_sha256": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
    "cuantizacion": "Q4_K_M"
  },
  "entorno": {
    "equipo": "etiqueta local", "os": "Linux", "kernel": "revisión", "cpu": "modelo",
    "dispositivo": "GPU resuelta", "driver": "revisión",
    "backend_solicitado": "Vulkan", "backend_observado": "Vulkan",
    "alimentacion": "bateria", "perfil_energia": "balanceado",
    "contexto_tokens": 2048, "hilos": 4, "ttl_s": 30,
    "condicion_frio": "proceso nuevo; page cache desconocida",
    "condicion_reposo": "misma sesión, brillo, red y temperatura inicial",
    "ambito_memoria": "motor_y_asistente", "brillo_pct": 35, "refresco_hz": 60
  },
  "peticiones": [
    {
      "id": "ensayo-1", "fase": "caliente", "estado": "ok",
      "ui_ms": 60, "primer_token_ms": 240, "decision_ms": 520,
      "memoria": {"rss_bytes": 200000000, "pss_bytes": 160000000}
    }
  ],
  "potencia": {
    "ambito": "sistema_bateria", "sensor": "BAT/power_now", "max_hueco_s": 2,
    "reposo": [[0, 2], [1, 2]], "activo": [[0, 3], [1, 4]],
    "ordenes_activas": ["ensayo-1"]
  },
  "humo": {"desactivado_por_defecto": {"estado": "pendiente"}}
}
```

- `peticiones[].estado`: `ok`, `error` o `cancelada`; un éxito exige
  `decision_ms`. `ui_ms`, `asr_ms`, `primer_token_ms` y `memoria` son opcionales.
  Memoria puede incluir `gpu_dedicada_bytes` o `gpu_compartida_bytes` si se midieron.
- `ambito_memoria`: `motor`, `motor_y_asistente` o `sesion`.
  `potencia.ambito`: `sistema_bateria`, `sistema_enchufe`, `cpu_paquete` o `gpu`.
  No comparar ámbitos distintos. Una ventana activa solo admite órdenes de
  una fase; `ordenes_activas` incluye también intentos cancelados/fallidos.
- Casos de `humo`: `desactivado_por_defecto`, `carga_revision_verificada`,
  `cancelacion_sin_despacho`, `fallback_sin_motor`, `retorno_alias_previo`,
  `sesion_sigue_operativa`. Estados `ok`, `fallo`, `pendiente`. Un caso completado
  lleva una etiqueta `evidencia` que permite cotejar sus registros. El script
  solo comprueba que la etiqueta existe y es válida, no abre esos registros.
- Un éxito del analizador indica datos coherentes, no que un resultado sea bueno
  ni que se haya hecho una instalación. La etapa 6.2 experimental no se evalúa
  aquí. Y aunque todo el humo conste como completado, queda revisar las evidencias
  y medir la calidad, seguridad y usabilidad con el GGUF final en los equipos
  objetivo. Esta sonda nunca aprueba una publicación ni toca las rutas de
  recuperación de BookOS.
