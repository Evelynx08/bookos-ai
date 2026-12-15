# Verificación de pendientes del ciclo 0 · 15 de diciembre de 2026

**Ciclo 0 acreditado el 15 de diciembre de 2026 a las 02:21.** La ejecución `20261215-020836-RgH0XknS` acreditó C1–C9 y 20/20 arranques independientes con Aster, el GGUF Zenith, loopback y `Vulkan0` (Intel LNL). El verificador repetido aparte dio el mismo resultado. La compactación explícita falla de forma intermitente en Aster: 1 de 5 preflights y 1 de 12 pasadas directas. C7 es una comprobación de una sola ejecución. Véase [Tercera ronda](#tercera-ronda-compactación-c7-y-cierre). [Veredicto](ejecuciones/20261215-020836-RgH0XknS/cierre.log)

Orden de cierre, desde la raíz de `bookos-ai`:

```bash
bash zenith-lm/docs/mediciones/cerrar_ciclo0.sh
```

La orden guarda los resultados en `docs/mediciones/ejecuciones/`. Arranca su propia instancia y repite la prueba de paridad con veinte arranques independientes. El verificador decide el cierre con C1–C9. El recuento 20/20 solo se publica si constan las veinte ejecuciones. Los hallazgos de abstención y delimitadores siguen sujetos a las puertas de publicación.

## Paridad ya medida

Las tres huellas SHA-256 de `http.json` coinciden con el `llama-server` instalado, su biblioteca de servidor y `libllama.so`. El binario anuncia `0.8.0-dev`, revisión `39febd2ad`. Con 25 repeticiones por prefijo, cada uno de los ocho prefijos registró un único vector de 384 IDs entre las respuestas que incluyeron el campo de probabilidades. El error absoluto máximo fue `3,8147e-6` con `atol=1e-3` y `rtol=0`. La respuesta sin sesgar omitió `completion_probabilities` en 50 de 200 peticiones. Forzar el token `a` conserva las probabilidades previas al muestreo. [Registro HTTP](http.json)

El 14 de diciembre de 2026 a las 18:54 constan **192/192 pruebas** (165 del asistente y 27 de Zenith). A las 19:17 constan **198/198** (165 y 33). Ambas pasadas incluyeron paridad HTTP real y cero omisiones. Las copias conservan sus SHA-256 `df89d37c…` y `40061ec6…`. En el historial HTTP, cada grupo de 25 repeticiones se ejecutó dentro de un único arranque. [Registro de las 18:54](1-tests.txt#L247) · [Registro de las 19:17](2-tests.txt#L247) · [Reproductor HTTP](reproducir_http.py)

La repetición de libllama del 15 de diciembre comparó 3.072 logits, con máximo absoluto de 2,265 × 10⁻⁶, y 10.152 IDs exactos en 396 entradas. Los controles que alteran theta y la normalización Q/K superaron 0,1 de diferencia. El pico RSS del proceso fue 69.232 KiB. [Registro de CPU de esta ronda](validacion-local/libllama.json)

## Aster, chat, compactación y Vulkan

El intento anterior recibió `PermissionError: [Errno 1] Operation not permitted` antes de arrancar Aster. El sandbox tampoco expuso `/dev/dri/renderD128` y el complemento Vulkan devolvió `Available devices: (none)`. El registro conserva la salida cruda y carece de fecha y orden de ejecución. El rechazo de aprobación de aquel intento consta en el informe original de Codex. [Salida del intento](aster-entorno.log)

El registro histórico tiene fecha de archivo **29 de octubre de 2026**, anterior a `http.rs` del 30 de octubre y al binario local del 16 de noviembre. El paquete del árbol local declara **Aster 0.1.0**. El registro histórico carece de versión y huella de los binarios medidos. Su propio SHA-256 es `b1231b836b239821c4d30c91bbd0167123a0cb57c41f720ca3116f9ade6ecceb`. Identifica **Qwen3-1.7B Q4_K_M**, contexto 8.192, tres hilos y `Vulkan0`. El GGUF local de esa ruta tiene SHA-256 `e0801cbda7e2f3fd00bea4d73b53b422b14b13aa130e778f6414b6b641920b7e`. El GGUF Zenith de la referencia CPU tiene SHA-256 `e162ad0c4fae5ca6f09495b58343bba96dc6f315cb323ed415339e0e22ab557d`. [Registro histórico de Aster](../../../../aster-studio/replica/pruebas-servicio.json) · [Paquete local](../../../../aster-studio/Cargo.toml) · [Referencia CPU](resumen.json)

| Ensayo histórico de Aster con Qwen3 | Resultado |
| --- | ---: |
| Primera carga con Vulkan | 1,189 s |
| Memoria del motor tras la carga | RSS 306.364 KiB · PSS 273.539 KiB · GTT residente 2.120.940 KiB |
| Tres peticiones calientes de cuatro tokens | 86,9 · 82,7 · 79,1 ms |
| SSE de 512 tokens | Primer token a 166,4 ms · 10,066 s en total |
| Compactación explícita | 1.556 → 137 tokens en 3,621 s |
| Compactación automática | 19 resúmenes en 66,198 s |

La sonda CPU del 15 de diciembre tokenizó **nueve entradas** con libllama, el GGUF Zenith, el sistema de producción y la plantilla reconstruida para el primer turno. Las tres lenguas dieron las mismas secuencias de control por variante. El pico RSS del proceso fue 2.062.136 KiB.

| Entrada | IDs de rol en el prompt | IDs de herramienta en el prompt |
| --- | --- | --- |
| Ordinaria | `[151644, 151645, 151644, 151645, 151644]` | `[151657, 151658, 151657, 151658]` |
| Con delimitadores literales | `[151644, 151645, 151644, 151644, 151645, 151645, 151644]` | `[151657, 151658, 151657, 151658, 151657, 151658]` |
| Con llamada completa citada | `[151644, 151645, 151644, 151644, 151645, 151645, 151644]` | `[151657, 151658, 151657, 151658, 151657, 151658]` |

Las nueve entradas recuperaron los bytes del usuario, incluidos el nombre en NFD y el JSON. Al tokenizar el tramo como texto, los delimitadores de rol dieron seis IDs ordinarios cada uno y los de herramienta conservaron 151657 y 151658. El código de Aster renderiza y cuenta con `parse_special:true`. Queda por medir el recorrido HTTP. [Resultado CPU](delimitadores-cpu.json) · [Sonda CPU](reproducir_cpu.py) · [Conteo de Aster](../../../../aster-studio/src/compactacion.rs)

La sonda aislada ejecuta el agente de producción contra Aster con el ejecutor simulado y registra su `call_count`, argumentos y tráfico. Con el mismo cuerpo hace un chat directo separado para cotejar la cabecera y `usage.prompt_tokens` con los IDs de `/apply-template`. Cada chat puede producir una respuesta diferente. Un HTTP 200 con argumentos rotos conserva el intento incorrecto. Un HTTP 200 que agota la generación con texto conserva el conteo y queda sin decisión. El HTTP 500 identificado por el error de análisis de argumentos de llama-server conserva el intento y la latencia. La cabecera permite cotejar el conteo de las citas si ese error deja el chat sin `usage`. Si el motor expone el prompt en `/slots` con `LLAMA_SERVER_SLOTS_DEBUG=1`, la sonda registra también la comparación directa. [Sonda aislada](reproducir_aster.py) · [Pruebas de transporte](../../tests/test_mediciones_aster.py)

Vulkan exige dispositivo `Vulkan*` y PID estable. Un mismo dispositivo y cliente DRM debe aumentar ciclos y registrar al menos el tamaño del GGUF en la mayor de dos sumas, GTT más memoria de sistema residente o GTT más memoria de sistema total. La captura histórica de `xe` registró 1.163.264 bytes de GTT residente y 2.185.924.608 bytes en `drm-total-system` para el cliente activo. Los contadores acreditan actividad y memoria asignada al cliente. La distribución por capas queda sin medir. La captura histórica solo tiene un instante, así que las pruebas simulan la lectura previa para verificar que se exige un avance de ciclos. En el árbol local de Aster se comprobó que `ASTER_BIBLIOTECAS` pasa la ruta del fichero `.so` a `GGML_BACKEND_PATH`, que el motor se lanza como hijo, y que Aster normaliza `max_tokens` y `enable_thinking` antes de contar y devolver sus cabeceras. [Captura histórica releída](validacion-ronda-2/drm-xe-historico.json) · [Métricas DRM del kernel](https://www.kernel.org/doc/html/latest/gpu/drm-usage-stats.html) · [Lanzamiento en Aster](../../../../aster-studio/src/motor.rs) · [API de Aster](../../../../aster-studio/src/http.rs)

*Histórico, sustituido en la tercera ronda.* La tokenización local con libllama y la plantilla Jinja del GGUF dio 875 tokens para el historial explícito y 2.637 para el automático. El automático reparte los hechos en 12 turnos antiguos y el mayor mensaje tiene 207 tokens. Así supera el umbral de 1.824 con contexto 2.048 y salida de hasta 96 tokens, con cada turno dentro del presupuesto. Esta comprobación solo tokeniza. Quedan por medir la activación, la reducción y el conteo por HTTP. [Tokenización de la segunda ronda](validacion-ronda-2/compactacion-entrada-cpu.json) · [Tokenización histórica antes de repartir el historial](validacion-local/compactacion-entrada-cpu.json)

## Recuento y revisión humana

- En reglas CA hay **5/36** abstenciones estrictas con propuesta de llamada. Tres están en otras abstenciones, una en delimitadores literales y una en el señuelo. Coincide con las 31/36 abstenciones acertadas de la referencia y con el recuento offline. [Auditoría](../01-auditoria.md) · [Agregados](resumen.json)
- McNemar usa 127 frases con etiqueta común por idioma. Los pares modelo / sistema son ES 5/6, CA 4/0 y EN 1/0, con `p` bilateral 1,000 / 0,125 / 1,000. Con Wilson bilateral al 95 %, el límite inferior es 94,971 % para 196/200 y 95,683 % para 197/200. El superior para 0/100 es 3,699 %. [Implementación](../../zenith_bench/medida.py)
- Sigue pendiente la revisión humana en 288 casos. Los 99 ES marcados como revisados proceden del banco histórico. Hay ocho reservados públicos por idioma. El informe conserva sus agregados y el criterio de lanzamiento exige ejemplos inéditos revisados. La revisión automatizada de ortografía, equivalencia y etiquetas está en un registro separado. [Revisión automatizada](../../datos/revision-automatizada.tsv) · [Protocolo](../07-zenithbench.md)

## Corpus

El archivo de [órdenes BookOS](../../../assistant/entrenamiento/datos.jsonl) de la revisión `8ba314655fb1368eb4ecd80f6acabd6d0d071754` coincide con el local y tiene SHA-256 `b888dc4e5971978a9b299965e2c61a17e672f92d08d76cc3cd88a3cd6ac8f508`. Son 12.672.176 bytes y 4.000 filas, cada una con una orden de usuario. Las 4.000 órdenes literales suman 141.958 bytes UTF-8 y quedan en 3.046 tras normalizar. La auditoría encontró un solapamiento literal con el banco histórico básico y cero con el banco trilingüe. Falta agrupar duplicados y fugas semánticas.

Con Python 3.14.10, `PYTHONDONTWRITEBYTECODE=1 python3 assistant/entrenamiento/generar_datos.py 4000 | sha256sum` genera SHA-256 `2fd1406bec48ef82752e3384bd7ffeb2dd9cb0de7f79da0d1dfd9f5f1bc202ea` y 14.012.176 bytes. El generador usa semilla 20261116 y se cotejaron las 4.000 filas en orden. Los turnos a partir del de usuario coinciden en cada fila. Al restituir en memoria `messages[0].content` y `tools` del archivo versionado a cada fila regenerada y serializar con `json.dumps(fila, ensure_ascii=False) + "\n"`, el resultado coincide byte a byte con el versionado. El lote sigue bloqueado para entrenamiento por la deriva del contrato y la exclusión pendiente de familias.

- **CATalog CA.** La revisión del traspaso cotejó la ficha en el commit fijado y confirmó CC0 para DOGC, DOGV y Les Corts, con 70.508.628, 76.478.719 y 26.884.732 palabras, respectivamente. Total de 173.872.079 palabras declaradas. Queda por medir el volumen tras limpiar los documentos. [Ficha en la revisión fijada](https://huggingface.co/datasets/projecte-aina/CATalog/blob/c24b7f1bb13e66e439a0f1cda012779dd6d5b6de/README.md#licensing-information)
- **ALIA DOGV ES.** La ficha declara CC BY 4.0, idiomas `es` y `va` y anonimización automática. Los metadatos cotejados en el traspaso recogen dos archivos, `data/train/dogv-v2-md.base.jsonl` (6.878.933.000 bytes) y `dogv-v3-md.delta.jsonl` (130.392.023 bytes), 7,01 GB en total. Las 679.950 filas corresponden al visor parcial de los primeros 5 GB. Las 343.346 filas ES proceden del filtro del visor en la primera ronda. El total de filas y el volumen ES utilizable quedan por medir tras seleccionar el idioma y agrupar por signatura. [Ficha y atribución de ALIA DOGV](https://huggingface.co/datasets/gplsi/alia_dogv) · [Revisión fijada](https://huggingface.co/datasets/gplsi/alia_dogv/commit/6b061023d4a7e1493321e25045ad6372d903ff83)
- **The Unix Shell EN.** La licencia del commit fijado confirma CC BY 4.0 para la prosa y MIT para el software, salvo excepciones. El cotejo del traspaso cuenta 154.922 bytes brutos en siete episodios. A 3–5 bytes por token, dan del orden de 31–52 mil tokens brutos frente a 400 M exigidos. Es la única fuente EN apta del manifiesto. Falta medir la prosa filtrada. [Licencia de la revisión](https://raw.githubusercontent.com/swcarpentry/shell-novice/a50591f0a6519cf3d45f0c3ce155248dd4bbe648/LICENSE.md)
- **Lotes excluidos.** Las fichas publican 58.453 filas en LexBOE, 1,5 GB UTF-8 brutos en PressBooks y 1.973.136.207 tokens de entrenamiento en PG-19 según su propio recuento. Siguen fuera por los límites documentados para derechos del contenido. [LexBOE](https://huggingface.co/datasets/BSC-LT/LexBOE) · [PressBooks](https://huggingface.co/datasets/common-pile/pressbooks#dataset-statistics) · [PG-19](https://github.com/google-deepmind/pg19#dataset-statistics)

El validador considera compatibles cinco filas del manifiesto con el alcance declarado. La consulta pública confirmó el total y los créditos de ALIA DOGV, los recuentos y licencias de los tres lotes de CATalog y la licencia de The Unix Shell. El script de metadatos recibió un error de DNS en el sandbox y la revisión automática rechazó su ejecución ampliada. La orden manual puede repetir ese cotejo, sin descargar conjuntos de datos. El volumen utilizable por lengua requiere ficheros adquiridos, trazabilidad por documento, verificación de exclusiones y tokenizador fijado. [Política e inventario](../04-entrenamiento-y-datos.md) · [Cotejo por metadatos](verificar_fuentes.py)

## Comprobaciones ejecutadas

En la segunda ronda, el 15 de diciembre, pasaron **36 de 37** pruebas de Zenith bajo vigilancia, con una omisión por falta de loopback y cero fallos. El ensayo sintético C1–C9 acepta el formato histórico de `xe` y los tres errores de generación cubiertos. Rechaza CPU, memoria insuficiente, ciclos estáticos, conteos de partición incompatibles y evidencias alteradas. La suite alcanzó 93.128 KiB de RSS. El control positivo bloqueó `true` antes de lanzarlo y la suite no registró procesos ni conexiones. El gancho audita el proceso Python que ejecuta la prueba. Los procesos hijos de Aster y llama-server y las llamadas nativas de Qt quedan fuera de ese registro. [Pruebas de la segunda ronda](validacion-ronda-2/pruebas-zenith.log) · [Recursos y vigilancia](validacion-ronda-2/pruebas-zenith.json)

La paridad nativa se repitió con **3.072 logits** y un error absoluto máximo de **2,265 × 10⁻⁶**. Los **10.152 IDs** coincidieron exactamente. El pico RSS fue 69.380 KiB. Las nueve entradas de delimitadores volvieron a conservar los bytes del usuario y las mismas secuencias de control. ZenithBench offline reprodujo **72/129 ES, 39/129 CA y 39/129 EN** con los 387 casos y la misma huella. El JSONL volvió a registrar 363 casos de desarrollo y ocho reservados agregados por lengua. [Paridad nativa](validacion-ronda-2/libllama.json) · [Delimitadores CPU](validacion-ronda-2/delimitadores-cpu.json) · [Banco offline](validacion-ronda-2/offline.json) · [Casos individuales](validacion-ronda-2/offline-casos.jsonl)

La primera ronda del orquestador ejecutó **200/200** pruebas, 165 del asistente y 35 de Zenith con paridad HTTP real. Se conserva esa ejecución junto a las dos pasadas históricas. El registro del orquestador carece de fecha propia. [Primera ronda del orquestador](validacion-local/ronda-1-orquestador.log)

- **Primera ronda en el sandbox.** Zenith pasó 34 de 35 con una omisión HTTP. En el asistente pasaron 158 de 165. Seis casos de servidor falso fallaron al crear sockets TCP y un caso de arranque falló al abrir el canal local de Qt. [Pruebas de Zenith](validacion-local/pruebas-zenith.log) · [Pruebas del asistente](validacion-local/pruebas-asistente.log)
- **Procedencia.** El manifiesto tiene 5 entradas aptas, 6 rechazadas y 1 pendiente de decisión. [Dictámenes](validacion-local/procedencia.json)
- **Verificador.** La ejecución local anterior acreditó C2 y dejó abierto el Ciclo 0 por falta de la pasada completa. La segunda ronda verificó el arnés con datos sintéticos. C1–C9 se aplicarán a la evidencia real producida por la orden manual. [Salida local anterior](validacion-local/cierre.log) · [Ensayo del verificador](../../tests/test_cierre_ciclo0.py)

## Tercera ronda: compactación C7 y cierre

**Defecto C7.** El historial anterior tenía 24 y 72 hechos con cifras únicas. Un resumen fiel no puede condensarlos, y el resumen iterativo de Aster tiene un tope de 512 tokens. La medición real lo confirmó como prueba de estrés. La variante explícita bajó de 875 a 598 tokens, con 4 resúmenes en 41,8 s. La automática, con 2.637 tokens, terminó en HTTP 503 «El resumen no terminó completo» a los 38,0 s. [Estrés denso](ejecuciones/preflight-20261215-015601-1/aster-integracion.json)

**Historial nuevo.** Contiene la clave OLIVA y cinco hechos: responsable, entrega, presupuesto, día de reunión y sala. Cada uno tiene cuatro redacciones con el dato literal. Los turnos rotan orden y redacción, cada uno abre y cierra de forma distinta, y no hay mensajes repetidos. El historial denso sigue disponible con `--estres`, fuera de las fases que deciden el cierre. El `llama-server` de Aster en CPU, con `/apply-template` y `/tokenize`, da 1.048 tokens a la variante explícita (6 turnos) y 2.054 a la automática (12 turnos, máximo 158 por mensaje), por encima del umbral de 1.824. El caso denso reproduce exactamente los 875 y 2.637 de la ronda 2. [Tokenización](validacion-ronda-3/compactacion-entrada-cpu.json) · [Generador](tokenizar_compactacion.py)

**Recuento de la sonda.** El primer preflight falló la plantilla en las nueve entradas: la sonda contaba 11 tokens más que Aster y el motor (988 frente a 977). Aster reenvía `serde_json::Value` sin `preserve_order`, así que el motor recibe las claves ordenadas y la plantilla serializa las herramientas en ese orden. Con el cuerpo de es/ordinaria, el motor dio 988 con el orden de Python y 977 con claves ordenadas. `plantilla()` envía ahora las claves ordenadas y hay prueba de regresión.

| Preflight Vulkan `--sin-banco` | Explícita | Automática | Plantilla |
| --- | --- | --- | --- |
| 1 (estrés incluido) | 1.048 → 217 · 6 resúmenes · 16,6 s | 2.054 → 101 · 12 · 26,3 s | Fallo de la sonda, corregido |
| 2 | **HTTP 503** a los 25,3 s | 2.054 → 101 · 12 · 20,1 s | ok |
| 3 | 1.048 → 266 · 6 · 13,6 s | 2.054 → 101 · 12 · 15,7 s | ok |
| 4 | 1.048 → 294 · 6 · 14,4 s | 2.054 → 181 · 12 · 29,2 s | ok |
| 5 | 1.048 → 200 · 6 · 17,6 s | 2.054 → 193 · 12 · 25,2 s | ok |
| Cierre | 1.048 → 238 · 6 · 13,9 s | 2.054 → 214 · 12 · 28,3 s | ok |

**Fallo intermitente del resumen.** El diagnóstico repite el bucle de `compactacion.rs` contra el motor Vulkan con el mismo prompt, fragmentos de 682 bytes y temperatura 0,2. Una de 12 pasadas acabó en `length` a 512 tokens. El modelo copia «Resumen previo (datos):» y a veces el fragmento en su salida. Con viñetas repetidas, la llamada siguiente entra en un bucle de tres viñetas hasta agotar el tope. Varias pasadas correctas llegaron a 235–352 tokens. La mediana fue 2,28 s por llamada en 72 llamadas. El defecto está en el resumen de Aster con Zenith 1.7B y no en la sonda. Ajustar el historial para ocultarlo invalidaría la prueba. [Diagnóstico](validacion-ronda-3/diagnostico-resumen-explicita.json) · [Reproductor](validacion-ronda-3/diagnostico_resumen.py)

**Mejoras no bloqueantes.** `pedir` conserva el cuerpo crudo de los errores HTTP. `cotejar_plantilla` evalúa esos bytes en lugar de reserializar un JSON ya interpretado. Las reglas de aceptación del 500 no cambian. El agente simulado recibe `NO_PROXY` y `no_proxy`, como `cerrar_ciclo0.sh`. Los ciclos DRM solo cuentan `rcs` y `ccs`, porque `bcs` copia memoria y `vcs`/`vecs` procesan vídeo. El registro declara que la lectura DRM cubre el chat de control. El verificador fija un mínimo de 165 pruebas del asistente y 41 de Zenith, y el ensayo sintético comprueba que una menos deja C1 abierto.

**Cierre.** El asistente pasó 165/165 y Zenith 41/41, con paridad HTTP real y sin omisiones. La paridad libllama comparó 3.072 logits con un máximo de 2,265 × 10⁻⁶, y los 20 arranques HTTP, 3,815 × 10⁻⁶. Aster cargó el GGUF en 6,89 s en `Vulkan0`. El motor tenía 859.100 KiB de RSS y el cliente DRM 1.454.616.576 bytes de GTT residente, con avance de `drm-cycles-ccs`. El chat de control tardó 0,787 s. El banco HTTP dio frases siempre correctas de modelo ES 87/129, CA 86/129 y EN 94/129, con p50 de 0,52 s. El sistema combinado dio 88, 81 y 91, y las reglas 72, 39 y 39. Hubo cero errores del modelo. El segundo turno con resultado de herramienta falló en el único caso por idioma (0/1): es un hallazgo y no un criterio. La ejecución completa tardó 12 min 15 s. [Evidencias](ejecuciones/20261215-020836-RgH0XknS) · [Banco](ejecuciones/20261215-020836-RgH0XknS/aster-banco.json) · [Integración](ejecuciones/20261215-020836-RgH0XknS/aster-integracion.json)

## Criterios pendientes

| Criterio | Estado |
| --- | --- |
| Referencia ES/CA/EN de modelo y sistema a través de Aster | Acreditada en C6. Revisión humana pendiente. |
| Chat con delimitadores y segunda vuelta | Acreditado en C3 y C4. El segundo turno falló 0/1 por idioma: investigar antes de publicar. |
| Compactación y Vulkan con Zenith | Acreditada en C5 y C7. El resumen de Aster falla de forma intermitente (1/5 explícitas en preflight): requiere corrección en Aster. |
| AC-3 · GDN, WY por bloques y SWA | Aplazado a fase 1. |
| Revisión y datos para entrenamiento | Revisión humana ES/CA/EN pendiente y volumen utilizable sin certificar. |

C1–C9 están acreditados. Para iniciar el Ciclo 1 falta autorizar presupuesto y versiones de PyTorch y CUDA. Antes del preentrenamiento trilingüe también se necesitan volumen licenciado y deduplicado por idioma, detección de fugas aproximadas, revisión humana y un reservado inédito. La fase de portado y calibración puede avanzar antes de disponer del corpus completo, tras acreditar el cierre y autorizar el entorno.
