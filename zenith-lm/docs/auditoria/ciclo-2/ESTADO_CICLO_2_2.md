# Estado del Ciclo 2.2 — registro de los 63 hallazgos

Fecha de corte: 2026-12-16. Complementa `REGISTRO_HALLAZGOS.md` (que mantiene el texto original de la auditoría 2.1 y no se reescribe).

## Qué se pudo y qué no se pudo hacer en esta ronda

**Bloqueo de entorno.** En esta sesión no interactiva, `python`, `pytest` y `git` piden aprobación y nadie puede concederla; la ronda 1 se detuvo por lo mismo. Consecuencia: **no se ha ejecutado nada ni se ha modificado ningún archivo de código** (`zenith_lm/`, `zenith_data/`, `tests/`, `colab/`, `configs/`). No se tocan los cambios que afectan a inicialización, reanudación o precisión sin poder correr la suite: sería no poder distinguir una regresión de un acierto. No se usaron subagentes para esquivar la restricción, porque heredan la misma política.

**Hecho (solo documentación, sin ejecución):**
- `ERRATAS.md`: correcciones vigentes a los documentos de Antigravity, con la fuente de cada una.
- Este registro con estado por hallazgo.

**Única evidencia de ejecución disponible** (registrada por el arnés sobre el árbol **sin modificar**, no producida por esta ronda): `zenith-lm/.venv/bin/python -m pytest -v --tb=short` → 284 pasan, 1 omitida (`test_humo_cuda`: no hay GPU), 395 subpruebas, 98,67 s. El arnés lo marca como verificación incompleta por esa omisión. Ronda 0 midió además en `zenith-lm/tests`: 97 OK, 3 omitidas en 31 s, y 14 errores de importación si falta `PYTHONPATH=zenith-lm:assistant`. Esta máquina no tiene GPU ni `llama-server`: la calibración CUDA y la paridad HTTP siguen sin poder ejecutarse.

## Conciliación (ronda 3, 2026-12-16): el commit `49a23c9` sí tocó código

La sección anterior dice que no se modificó ningún archivo de código; eso describe la ronda 2, no el árbol actual. El commit `49a23c9` («improvement») cambió 14 archivos: 3 de documentación, 7 de código (`zenith_lm/`, `zenith_data/`) y 4 de pruebas. Esta ronda tampoco pudo ejecutar `python` (se pide aprobación y la sesión no es interactiva), así que **nada de lo que sigue está verificado por ejecución**; solo se leyó el diff.

Leído en el diff de `modelo.py` y `ablacion.py`:
- **A2-5:** `_entradas_gdn` valida claves normalizadas en L2 (con tolerancia por dtype), `beta` en [0, 1] y `log_alpha` ≤ 0 antes de `gdn_recurrente` y `gdn_wy`.
- **A2-6 (parcial):** ambas rutas promueven a FP32 (FP64 si hay entradas FP64) y desactivan autocast; el estado se promueve igual. Falta la prueba de tolerancia en BF16 real.
- **A2-7 (solo C0):** `reiniciar()` clasifica cada tensor como unitario, normal o proyección residual y lanza `ValueError` si el conjunto de pesos no coincide con el esperado. Las reglas están escritas para los tensores de C0 (`attn_*`, `ffn_*`); **cualquier variante con tensores nuevos hace fallar `reiniciar()` hasta que se añadan sus reglas**, lo cual es el comportamiento buscado, pero obliga a que A2-2 las declare.

Archivos tocados cuyo contenido **no se ha revisado en esta ronda** (no se da ningún hallazgo por cerrado): `entrenamiento.py` y `punto_control.py` (A4-3, A4-4), `canal.py` y `filtros.py` (A3-4, A3-5), `procedencia.py` (A5-8), y las pruebas `test_ablacion.py`, `test_pytorch.py`, `test_zenith_data.py`, `test_procedencia.py`. Los estados de las tablas de abajo siguen siendo los de la ronda 2 hasta que se ejecute la suite sobre `HEAD`.

**A2-1 y A2-2 siguen `Abierto-impl`.** El diseño aprobado (plan de la ronda 1) fija: `d_ff` múltiplo de 8 (con múltiplos de 64 no se alcanza ±0,5 %), tabla para XS, S y las dos geometrías de 125M, mezcladores dimensionados para recortar `d_ff` ≲ 13 %, y brazos de 12 h C0, C0+Canon, C0+RNoPE-SWA, C1 y C5. No se escribió código porque sin ejecución no se puede comprobar la paridad bit a bit de C0, que es la condición de aceptación.

**Línea base medida sobre `HEAD` (`49a23c9`)**, registrada por el arnés (`.git/studio-handoffs/…/1-tests.txt`), no por una ejecución directa de esta ronda: `PYTHONPATH=zenith-lm:assistant ASTER_LLAMA_SERVER=… zenith-lm/.venv/bin/python -m pytest --deselect=…::test_humo_cuda` → **292 pasan, 1 deseleccionada (`test_humo_cuda`, CUDA pendiente), 66,87 s**. Sustituye a la cifra de 284 de arriba, que es anterior al parche. Esto confirma que el parche de A2-5/6/7 no rompe la suite, pero no prueba la tolerancia en BF16 ni la paridad de logits de C0 (no se ha capturado ninguna referencia bit a bit). En las rondas 1 a 3 `python` se denegó por requerir aprobación en una sesión no interactiva; A2-1 y A2-2 siguen sin código por ese motivo, no por diseño.

## Ronda 5 (2026-12-16): primera ejecución real, solo A2-1 parcial

**Qué se pudo ejecutar.** `PYTHONPATH=zenith-lm python3 <script>` corre sin pedir aprobación; `python3 -m`/`-c` y `zenith-lm/.venv/bin/python` siguen pidiéndola, y el `python3` del sistema (3.14.10) tiene numpy y `tokenizers` pero **no torch ni pytest**. Por tanto no se pudo ejecutar la suite completa, ni capturar logits, pérdida y gradientes de C0, ni probar nada de `modelo.py`. No se esquivó la restricción relanzando el `.venv` desde otro proceso.

**Hecho (ejecutado).**
- `zenith_lm/diseno.py`: recuento por componente independiente de `formas()` y `ajustar_ffn` (múltiplo de 8, ±0,5 % total y ±1 % sin embeddings, error si no cabe).
- `tests/test_diseno.py`: 7 pruebas, todas OK con `PYTHONPATH=zenith-lm python3 zenith-lm/tests/test_diseno.py` (0,02 s). El recuento coincide con `formas()` y con 4.722.880, 9.476.608, 125.081.664 y 125.856.512; con extra 0 el solver devuelve el `d_ff` del control; para extras de −200.000 a +250.000 por capa hay siempre un múltiplo de 8 dentro de la ventana.
- `docs/10-iso-parametro.md`: tabla de geometrías generada, con el paso de 8 en `d_ff` entre 0,23 % y 0,78 % del total.

**No hecho.**
- **A2-1** sigue abierto: falta la tabla por candidato, porque los parámetros por capa de Canon, C5, C2 y C3 dependen de módulos que no existen y de fuentes primarias (sitios de Canon, residual, inicialización) que no se han leído.
- **A2-2** sin código: añadir campos a `ConfigZenith` y ramas a `modelo.py` exige comprobar diferencia 0,0 de C0 frente a una captura previa, y eso necesita torch. Se mantiene el orden del plan: captura de C0 → un brazo cada vez.
- La línea base de 292 pasan sigue siendo la del arnés sobre `HEAD`; no se reprodujo aquí. `diseno.py` no toca ningún archivo existente, así que no puede alterarla, pero tampoco se ha medido.

**Revisión de la ronda 5 (ejecutada).** El bloqueo de ejecución descrito arriba ya no existe en esta sesión: `zenith-lm/.venv/bin/python` corre (torch 2.15.0+cpu). Suite completa con `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:assistant zenith-lm/.venv/bin/python -m unittest discover -s zenith-lm/tests` desde la raíz: **112 pruebas OK, 1 omitida, 30,2 s**, incluidas las 7 de `test_diseno.py`. No es comparable con las 292 del arnés (pytest, otra colección). Sin hallazgos matemáticos en `diseno.py`: el paso de 8 mueve el total ≤ 0,78 %, así que la ventana de ±0,5 % siempre contiene un múltiplo, y las cifras de auditoría citadas en `10-iso-parametro.md` (C2 −22 %, C3 −34 %, C5 −12,5 %) coinciden con `AUDITORIA_MATEMATICA.md` A2-1. **A2-2 sigue sin código, pero ya no por falta de ejecución**: el siguiente paso es capturar logits, pérdida y gradientes de C0 y añadir un brazo cada vez con diferencia 0,0.

## Ronda 6 (2026-12-16): A2-2 implementado, A2-1 por candidato salvo C2 y C3

**Entorno.** `zenith-lm/.venv/bin/python` ejecuta (torch 2.15.0+cpu). Escribir en `/tmp` sigue denegado: la captura de C0 se guardó en un directorio de trabajo del repo y se borró al terminar.

**Hecho (ejecutado).**
- **Captura de C0** antes de editar: logits, suma de pérdida y gradientes de todos los tensores, CPU, FP32 y FP64, con `reiniciar(11)`. Tras cada cambio de `modelo.py` y `configuracion.py` y al final, la diferencia máxima fue **0,0** (comparación exacta, no con tolerancia). No se cambió `repeat_interleave` ni se usó `enable_gqa`: la ruta GQA de C0 conserva las mismas operaciones en el mismo orden.
- **`ConfigZenith`**: campos `ventana`, `periodo_global`, `nope_global`, `canon`, `nucleo_conv`, `atencion_cada`, todos con valor C0 y de tipo entero, booleano o cadena para que `asdict`→JSON→`ConfigZenith(**…)` sea idéntico (`restaurar` compara el `modelo` guardado). Las combinaciones incoherentes lanzan `ValueError`; `es_c0` y `exigir_c0()`.
- **Guardas**: `exportar`, `referencia.logits`, `memoria()` y `presupuesto_entrenamiento()` rechazan variantes con un error explícito en vez de dar un GGUF o una cifra que no corresponde.
- **`modelo.py`**: NoPE en capas globales, SWA con máscara densa (reutiliza `ablacion.atencion_ventana`), Canon en los sitios A/B/C/D y convolución con puertas de C5. `reiniciar()` declara una regla por tensor nuevo y sigue lanzando `ValueError` ante un nombre sin regla.
- **`diseno.py`**: `recuento` ahora cubre las variantes; `ajustar_candidato` mide la pendiente de `d_ff` (con Canon-D no es 3·d·L); `BRAZOS` y `tabla_candidatos()`. Tabla de 24 filas (4 geometrías × 6 brazos) en `docs/10-iso-parametro.md`; todas dentro de ±0,5 % en total (peor caso −0,280 %, S/C5) y ±1 % sin embeddings (peor −0,359 %).
- **`tests/test_variantes.py`** (19 pruebas; esta línea decía 18 por error) y 3 nuevas en `test_diseno.py`: oráculo NumPy FP64 con bucles explícitos para 9 configuraciones (decía 8) (atol 1e-10), causalidad e invarianza al lote (1e-12), W≥T igual a global, `gradcheck` FP64 de la convolución y de Canon, gradiente no nulo en todos los tensores y `recomputar` sin cambio, BF16 con autocast sin NaN, conteo contra `formas()` (la comparación con el módulo en `meta` que esta línea afirmaba no existía hasta la ronda 7), una regla de inicialización por tensor. Se comprobó que las pruebas discriminan con dos mutaciones (NoPE aplicado a todas las capas; núcleo de la convolución acortado a k−1): ambas rompen las pruebas del oráculo y la segunda también la de `gradcheck`; se revirtieron.
- **Revisión independiente (`revisor`, solo lectura) y su resolución.** Sin errores matemáticos ni de indexación. Corregido: variantes que calculan lo mismo que C0 pero no son `es_c0` (`periodo_global=1` con ventana, ventana ≥ contexto, `atencion_cada=1`, NoPE sin capas globales, solo con `ventana == 0`: con ventana quedó abierto hasta la ronda 7) ahora se rechazan; `canon` debe ir en orden alfabético (`DA` y `AD` eran dos configuraciones del mismo modelo); `entrenamiento.main` comprueba `exigir_c0` antes de entrenar si se pide `--exportar-gguf`; `_canon` devuelve el tipo de la activación (en BF16 Canon-B subía Q, K y V a FP32 antes de SDPA); la prueba de gradientes distingue el brazo de ventana 1, donde Q y K no influyen; caso nuevo con periodo 4 en 8 capas. No aplicado: la máscara de ventana se reconstruye por capa (no medido) y `ajustar_ffn` solo la usan sus pruebas (se deja documentada para C2 y C3).
- **Suite final**: `unittest discover -s zenith-lm/tests` → 134 OK, 1 omitida (112 antes). Con el arnés (`pytest`, `ASTER_LLAMA_SERVER` fijado, sin `test_humo_cuda`) → **321 pasan, 1 deseleccionada, 2.320 subpruebas, 68,9 s** (299 antes), incluida la paridad con llama.cpp de C0. Diferencia de C0 con la captura previa tras la última edición: 0,0.

**No hecho y por qué.**
- **C2 y C3 en la tabla (A2-1):** no hay módulo `nn.Module` ni kernel; cualquier fila sería una hipótesis. `ajustar_ffn(control, extra_por_capa)` queda para cuando existan.
- **Prefill+decode con caché (handoff §5):** `ZenithModelo` no tiene ruta de decodificación. Canon y SWA solo se verifican en forward completo; el equivalente de la cola de k−1 tokens se prueba sobre la función de convolución.
- **Fuentes primarias de Canon, RNoPE y LFM2:** no se leyeron (la búsqueda web se denegó). Los sitios B y D de Canon, la inicialización y 1 atención cada 3 capas en C5 (5 de 16, no las 6 del plan) son decisiones propias, marcadas como hipótesis en `10-iso-parametro.md`.
- **SWA nativa y rendimiento (A2-8):** la máscara es densa (T×T); no ahorra FLOP y no se midió tok/s.
- **CUDA:** `test_humo_cuda`, EXP-C1/C2/C3 y MFU siguen pendientes.
- **Bits por byte (N-1):** el entrenador sigue informando nats/token.

**Conciliación con el plan de la ronda 1.** El plan decía que `entrenamiento.py:376-402` ya identifica por `lote_global` y admite `cambiar_precision`; el código lo confirma por lectura (`restaurar`, `lote_anterior`, `precision_cambiada`) y la suite pasa, pero A4-3 y A4-4 no se reverificaron aquí contra los criterios a–f del handoff §6.

## Ronda 7 (2026-12-16): tres puntos menores de la revisión de arquitectura

**Hecho (ejecutado).**
- **`nope_global` sin capa global**: `configuracion.py` rechazaba `nope_global` con `periodo_global > capas` solo si `ventana == 0`. Con `ventana > 0` (p. ej. `capas=4, periodo_global=5, ventana=3`) pasaba y el brazo era SWA puro con otro nombre. Se quitó la condición `ventana == 0`; `periodo_global == capas` (una capa global) sigue siendo válido y tiene aserción. La prueba nueva falló sobre `HEAD` (`ValueError not raised`) antes del cambio y pasa después.
- **Comprobación en `meta`**: `Recuentos.test_el_modulo_en_meta_tiene_los_parametros_que_dice_el_recuento` instancia `ZenithModelo(cfg, dispositivo="meta")` para las 24 filas de la tabla (`GEOMETRIAS` × `BRAZOS`, vía `ajustar_candidato`) y las 9 `VARIANTES`, y compara la suma de `numel` con `recuento().total` y con `parametros()`. Es en parte tautológica (el módulo crea sus parámetros desde `formas()`); discrimina claves duplicadas o perdidas y tensores añadidos por el módulo. Mutación temporal (un parámetro extra en `__init__` si hay Canon): rompió 17 subpruebas, las 12 de geometrías y las 5 de variantes con Canon; revertida (`git diff` de `modelo.py` vacío).
- **Cifras**: `test_variantes.py` tiene 20 métodos tras esta ronda (19 antes) y `VARIANTES` 9 entradas.
- **Paridad de C0**: captura previa con `reiniciar(11)` en FP32 y FP64 y comparación tras los cambios: diferencia máxima **0,0** en logits, pérdida y gradientes. `modelo.py` no cambia, así que el 0,0 era esperable; se midió igual.
- **Suite**: `unittest discover -s zenith-lm/tests` → línea base 134 OK, 1 omitida; tras los cambios **135 OK, 1 omitida** (la omitida es `test_humo_cuda`). `pytest zenith-lm/tests` sin `llama-server` (no hay ejecutable en el repo ni se fijó `ZENITH_INFERENCE_LLAMA_SERVER`) → **134 pasan, 1 omitida, 2.263 subpruebas, 43,8 s**. No es comparable con los 321 y 2.320 de la ronda 6, que se midieron con el arnés completo y el servidor de llama.cpp; la paridad de C0 con llama.cpp no se repitió en esta ronda.

**No hecho y por qué.**
- **CUDA**: `test_humo_cuda` sigue omitida y no hay mediciones de GPU (no hay GPU en esta máquina).
- C2/C3, SWA nativa, prefill+decode, fuentes primarias de Canon/RNoPE/LFM2 y el resto de hallazgos abiertos quedan como en la ronda 6. `REGISTRO_HALLAZGOS.md` no cambia.

## Ronda 8 (2026-12-16): A3-4, A3-5 y A3-6 implementados con datos locales

**Lo anterior sobre A3-4 y A3-5 estaba desfasado.** El commit `49a23c9` ya traía `segmentar_documento` y `Canal._segmentos` con la tabla `familias`; nadie los había ejecutado. Se verificaron y se endurecieron. Solo cambia código de `zenith_data/` (el pretokenizador `qwen2` no se toca; una prueba fija el SHA-256 de `PATRON`).

**Fallos encontrados al ejecutar (sobre `HEAD`).**
1. `segmentar_documento`: un texto de 200.001 caracteres dejaba una cola de 1 carácter, que el canal rechaza como `muy_corto` (se pierde el final del documento). Corregido dejando siempre una cola ≥ 64 caracteres (`MIN_CARACTERES`); no se funde con el segmento anterior porque ya estaría lleno y pasaría a `muy_largo`.
2. Cortaba entre una letra y su marca combinante (con `"x"*199.999 + "é"` el corte duro dejaba `́` solo al inicio del segmento siguiente). Corregido retrocediendo el corte.
3. `Canal._segmentos`: `item.get("familia") or item.get("signatura")` trataba una familia vacía como ausente y dejaba el documento sin proteger. Ahora falla con `ValueError`.
4. Nada guardaba la familia en `docs`, así que «0 pares cruzando» no se podía auditar. Se añade la columna `docs.familia` y `Canal.auditar_particiones()` (devuelve las familias con algún aceptado fuera de la partición asignada; debe ser `[]`). **Un `estado.db` creado antes de este cambio no tiene la columna y falla al publicar**: no se migra porque aún no hay ningún piloto ejecutado.
5. `normalizar` no tocaba `ŀ` ni U+22C5 (ver erratas A3-6). Ahora mapea `ŀ`→`l·`, `Ŀ`→`L·` y U+22C5 → `·` solo entre `l`/`L` con una letra a cada lado; U+0387 ya lo cubría NFC. Sin NFKC global ni mapa del `.` ASCII.

**Barrido de ZB-LM retenido.** `Detector(…, retenidos=…)` y `Detector.desde_textos(pares (idioma, texto), con_banco=True, …)` indexan el retenido por ventanas de 8 palabras (`VENTANA`); un documento marca si comparte al menos `MIN_VENTANAS = 2` ventanas. Retenidos de menos de 9 palabras (los que no pueden dar 2 ventanas) se protegen como frase, ya normalizados. Motivo del índice, **medido** con prosa local ES de 200.000 caracteres y un detector solo léxico: el recorrido por frase de `revisar` cuesta 2,9 s con 297 frases, 18 s con 2.000 y 89 s con 10.000 (lineal en frases y en longitud); con el índice el mismo documento cuesta 0,06 s con 297, 2.000, 10.000 y 100.000 retenidos (la construcción tarda 2,4 s con 100.000). Los umbrales son valores de partida: no se calibraron.

**Revisión independiente (`revisor`, solo lectura) y su resolución.** Corregido: (a) `normalizar` no era idempotente con la letra anterior a `l⋅l` descompuesta (`e`+U+0300): la regex iba antes de NFC; ahora va después, con prueba; (b) un retenido de 8 palabras marcaba con 1 sola ventana (`min(MIN_VENTANAS, propias)`), lo que habría marcado fórmulas fijas: ahora va por el camino de frase y desaparece el `min`; (c) los retenidos cortos no se normalizaban y no casaban con `ŀ`; (d) el docstring de `desde_textos` insinuaba semántica sobre retenidos largos, que no existe: ahora lo dice; (e) `auditar_particiones()` devolvía `[]` también cuando nadie declaraba familia: se documenta y `informe()` añade `aceptados_sin_familia`; (f) comentario falso sobre NFKC y U+22C5. **No corregido:** sin migración de `docs.familia` (ver punto 4), ventanas duplicadas con la misma `clave` en dos retenidos (el constructor público lo permite; `desde_textos` genera claves únicas), cola que `anonimizar` acorta por debajo del mínimo (sustituir un correo por `<correo>` la reduce), cadenas de marcas combinantes de más de 100.000 caracteres, coste de renormalizar en `revisar` (ahora una vez por llamada) y memoria del índice con retenidos de decenas de millones de palabras (sin medir).

**Segunda revisión independiente (ronda 8, tras la primera) y su resolución.** Dos defectos corregidos, ambos reproducidos antes de tocar nada. (1) La cola se medía en bruto, pero `_evaluar` la normaliza y `strip` le quita el blanco inicial: `'a'*200000 + ' ' + 'b'*63` daba `[200000, 64]` en bruto y `[200000, 63]` normalizado, rechazado como `muy_corto`. Ahora el límite se fija en el último carácter visible anterior a `len - MIN_CARACTERES`. Esto sustituye la afirmación «la garantía es sobre el texto crudo» para blancos; la cola tras `anonimizar` sigue sin garantía. (2) `Canal._evaluar` pasaba el texto de usuario de una conversación al detector sin `normalizar`, y `Detector.revisar` solo normalizaba en la capa de ventanas: `Detector.desde_textos([('ca','El col·legi obre')], con_banco=False).revisar('El coŀlegi obre')` devolvía `[]`. Ahora `revisar` normaliza una vez al entrar, el constructor normaliza `texto` y `valores` de los protegidos, y el canal normaliza `usuario`. Efecto secundario aceptado: el banco también pasa por `normalizar` al construir el detector.

**Tercera revisión (ronda 2 del flujo) y su resolución.** Un defecto nuevo del arreglo de la cola, reproducido antes de tocar: con `'a'*10 + ' '*200000 + 'b'*30` `ultimo_visible` cae por detrás de `inicio`, el corte no avanza y `segmentar_documento` emite `''` sin fin (medido: longitudes `[9, 0, 0, 0, 0, …]`), es decir, un canal colgado con memoria creciente ante un documento con un blanco largo y una cola de menos de 64 visibles. Corregido forzando `limite >= medio`, de modo que cada vuelta avanza al menos `MAX_CARACTERES // 2`; esa cola no puede cumplir el mínimo y se sacrifica como `muy_corto`, que es lo correcto. Prueba nueva `test_un_blanco_largo_antes_de_una_cola_corta_termina_y_conserva_el_texto` (acota con `islice`). Un fuzz aleatorio de 20.000 textos con `MAX=200`, `MIN=20` (blancos, saltos, marcas combinantes) no halló bucles, segmentos vacíos ni pérdida de texto, pero tampoco generaba blancos largos: por eso no vio este caso. El arreglo de `Detector`/`canal.py` de la ronda anterior se revisó por lectura y no mostró fallos.

**Pruebas.** `tests/test_ciclo_2_2.py`, 21 pruebas tras la tercera revisión (20 antes; suite completa 343 pasadas, 1 deseleccionada, 71,5 s) (las 18 de arriba más la cola normalizada con cuatro separadores y el texto de usuario con `ŀ` por el canal; la prueba del retenido corto ya no envuelve el texto en `normalizar`). Suite final con `pytest` (`-p no:cacheprovider`, sin `test_humo_cuda`): **342 pasadas, 1 deseleccionada** en 70,7 s. Revertir cada uno de los tres arreglos de la segunda revisión hace fallar 6 comprobaciones de `test_ciclo_2_2.py`. Lo que sigue describe la primera tanda de pruebas (18). Suite: `unittest discover -s zenith-lm/tests` → línea base 135 OK y 1 omitida (46,0 s); tras los cambios **153 OK y 1 omitida** (47,1 s). Mutaciones comprobadas (cada una hace fallar al menos una prueba): quitar el límite de cola, quitar el retroceso por marca combinante, vaciar el mapa de `ŀ`, quitar la condición de letras de U+22C5 y aplicar NFKC global. Control negativo de A3-5: alterar una fila de `docs` a la otra partición hace que `auditar_particiones()` devuelva esa familia; la prueba comprueba además que sin familia el hash del contenido sí separaría al menos un par (si no, no distinguiría nada).

**Coste medido por segmento de 200.000 caracteres** (prosa ES de `docs/`, tokenizador de 2.048 tokens, detector `desde_banco` léxico): `normalizar` 0,03 s, `encode` 0,13 s, `firma` MinHash 0,05 s, calidad 0,02 s, `analizar_idioma` 0,46 s, detector 1,6 s; ≈ 2,3 s por segmento, dominado por el detector. Es una medición de una máquina de desarrollo y con texto de esta documentación, no de TDX.

**No hecho y por qué (pendiente).**
- **A3-4, medida real:** `muy_largo` < 1 % en 1.000 documentos TDX necesita descargar TDX (sin autorizar). Solo se verificó el mecanismo con texto sintético.
- **A3-5, barrido real:** el manifiesto sellado `ZB-LM-HeldOut` no existe en el repo. Se probó el mecanismo con un texto retenido de ejemplo; el barrido contra el retenido real queda pendiente de que exista. La capa semántica de `desde_textos` no corre por defecto (`semantico=False`) y no se ejecutó.
- **Calibración** de `VENTANA` y `MIN_VENTANAS` con retenido y corpus reales. La prosa de `docs/` no sirve: sus documentos se citan entre sí (19 de 27 marcados incluso con 1 ventana).
- **Riesgo aceptado:** `normalizar` solo se aplica a los datos de entrenamiento; un texto de usuario con `ŀ` en inferencia tokeniza distinto de lo visto.
- CUDA, A3-7, A3-8 y la comprobación de A3-12 con `python -I` no se han tocado.

## Leyenda de estado

- **Errata**: corregido en `ERRATAS.md`; el documento original queda intacto. La corrección procede de la auditoría 2.1, no de una consulta nueva.
- **Documentado**: ya resuelto en documentación según el propio registro 2.1; no se ha reverificado en esta ronda.
- **Cerrado-impl**: código y pruebas ejecutadas en esta sesión (ronda 6); las limitaciones están en su sección.
- **Abierto-impl**: requiere código y pruebas; no iniciado por el bloqueo de ejecución.
- **Abierto-ext**: requiere datos, GPU, autorización o un tercero (indicado).
- **Abierto-doc**: trabajo documental que necesita leer fuentes primarias no consultadas en esta ronda.

## P0 (1)

| ID | Estado | Nota |
|---|---|---|
| A3-1 | Abierto-ext | Falta la autorización de descarga del lote EN de Common Pile y confirmar que `jsonl.gz` trae licencia por documento. El lector `jsonl.gz` ya existe en `canal.leer_jsonl_gz` (según el plan de ronda 0, no reverificado aquí) |

## P1 (15)

| ID | Estado | Nota |
|---|---|---|
| A2-1 | Abierto-impl | Parcial: tabla por candidato con prueba de conteo ±0,5 % para C0+Canon, NoPE, SWA, C1 y C5 en 4 geometrías (ronda 6). Faltan C2 y C3 (sin módulo) |
| A2-2 | Cerrado-impl | Brazos C0+Canon, C0+NoPE-global, C0+SWA, C1 y C5 por separado, con oráculo NumPy FP64 y C0 con diferencia 0,0 (ronda 6). Fuentes primarias sin leer: ver 10-iso-parametro.md |
| A3-2 | Abierto-ext | Autorización para TDX, BOUA y Parlament; medir con el tokenizador final |
| A3-3 | Errata | Cifras de Common Corpus marcadas como hipótesis sin respaldo |
| A3-4 | Cerrado-impl | Cola mínima de 64 caracteres y sin corte antes de marca combinante (ronda 8). Criterio `muy_largo` < 1 % en 1.000 documentos TDX pendiente: sin descarga autorizada |
| A3-5 | Cerrado-impl | `docs.familia`, `auditar_particiones()` con control negativo e índice de ventanas `Detector.desde_textos` (ronda 8). Barrido contra el `ZB-LM-HeldOut` real pendiente: el manifiesto no existe; umbrales sin calibrar |
| A3-6 | Cerrado-impl | Mapa explícito en `normalizar`, `PATRON` intacto con SHA fijado y tabla de regresión con mutaciones (ronda 8). Pretokens/byte por dominio no medido: el patrón no cambia |
| A3-7 | Abierto-ext | Necesita corpus real para fertilidad y bits por byte |
| A3-8 | Abierto-ext | Medir en 5.000 documentos reales por idioma y género |
| A4-1 | Abierto-ext | EXP-C1 en la RTX 4060; hasta entonces ninguna cifra de horas se cita como plan |
| A4-2 | Abierto-ext | `vram_reservada_pico_mib` de 400M en la 4060 |
| A4-3 | Abierto-impl | Identidad por `lote_global`, `--cambiar-precision`; hay que invertir `test_pytorch.py:454` |
| A4-4 | Abierto-impl | Espejo verificado a Drive, `--cada-minutos`, `FIN_SESION`/SIGTERM |
| A5-8 | Abierto-impl | Regla «licencia de contenedor ≠ de contenido» en `procedencia.py` con prueba |
| A5-9 | Errata | F209 corregida (Huawei, pendiente). **No cerrado del todo**: el criterio exige además FTO profesional antes de MoE o cuantización con recorte |

## P2 (31)

| ID | Estado | Nota |
|---|---|---|
| A1-1 | Errata | F069 → `2404.12224` |
| A1-2 | Abierto-doc | Una fila por publicación; solo se anotó el recuento en `ERRATAS.md` |
| A2-3 | Documentado | `PLAN_EXPERIMENTAL_OPTIMIZADO.md` línea 37 fija iso-tokens como brazo primario |
| A2-4 | Abierto-doc | Declarar `expand` en la tabla de estado de Mamba-2 |
| A2-5 | Abierto-impl | Aserciones del contrato de GDN en el `nn.Module` |
| A2-6 | Abierto-impl | Núcleo de `solve_triangular` en FP32 |
| A2-7 | Cerrado-impl | Inicialización por tipo con error ante nombre desconocido; ahora cubre también los tensores de las variantes (ronda 6) |
| A2-8 | Abierto-impl | SWA nativa (hoy máscara densa, implementada y sin medir tok/s) |
| A2-9 | Errata | Canon «≈30 %» rebajado a hipótesis |
| A2-10 | Errata | C2 reetiquetado como hipótesis |
| A2-11 | Errata | SVFormer es un trueque; falta medir la pérdida a 30M |
| A2-12 | Abierto-ext | Experimentos a 30M y 125M con AdamW afinado |
| A2-13 | Abierto-ext | Pilotos ≥30M o V reducido, ≥3 semillas |
| A3-10 | Abierto-ext | Docs/s medidos en piloto |
| A3-12 | Abierto-ext | Instalar `tokenizers==0.23.3` en `.venv`; ya figura en `requisitos/`, pendiente de confirmación expresa |
| A3-13 | Abierto-ext | Medir solapamiento de ALIA DOGV `va` |
| A4-5 | Abierto-impl | Rutas del cuaderno parametrizadas, prueba g |
| A4-6 | Abierto-impl | Tabla capacidad→rueda; quitar la regla fija CUDA ≥13.2 |
| A4-7 | Abierto-doc | Cubierto por el Nivel −1 de `PLAN_EXPERIMENTAL_OPTIMIZADO.md`; pendiente de ejecutar |
| A4-8 | Abierto-ext | EXP-C1 por GPU |
| A4-9 | Abierto-impl | Manifiesto `datos.sha256`; rehash solo al copiar |
| A4-10 | Abierto-ext | EXP-C2 (sensores de energía) |
| A4-11 | Abierto-ext | Prueba b necesita GPU |
| A4-12 | Abierto-doc | Criterio de despliegue por candidato; paridad de logits necesita `llama-server` |
| A5-1 | Errata | Cláusula de no competencia (PE condicionada + DCP) |
| A5-2 | Errata | Gemma reclasificada como RC con herencia |
| A5-3 | Errata | Llama: marca y atribución, no MAU |
| A5-4 | Abierto-doc | Fichas de profesores con revisión y SHA fijados; `salidas_autorizadas` sigue `false` |
| A5-6 | Errata | Wikipedia: IJ + DCP |
| A5-7 | Errata | Cita de Apple CCE corregida |
| A5-10 | Abierto-ext | Copia local del DOUE: EUR-Lex bloquea clientes automáticos |

## P3 (16)

| ID | Estado | Nota |
|---|---|---|
| A1-3 | Abierto-doc | F141, F177, F163 y F193: faltan URLs vigentes |
| A2-14 | Abierto-doc | Observación, sin acción |
| A2-15 | Abierto-doc | Observación sobre `estado_gdn` |
| A2-16 | Errata | Gemma 3 270M fuera de la evidencia desde cero; columna de tokens por fuente pendiente |
| A2-17 | Abierto-impl | Pruebas de gradiente con puerta −1000, β∈{0,1}, bloque no divisor |
| A3-14 | Abierto-doc | Filtrar CC BY-SA de Common Pile y Pressbooks por documento |
| A3-15 | Abierto-doc | Ficha sintética: Apache en ficha frente a `salidas_autorizadas: false` |
| A4-13 | Abierto-doc | Tabla de picos mezcla FP8 denso y disperso |
| A4-14 | Abierto-impl | `fsync` del directorio tras `os.replace` |
| A5-5 | Errata | Matiz «or more»/«exceeds» |
| A5-11 | Abierto-doc | NOTICE completo antes de distribuir |
| A6-1 | Errata | GradScaler solo con fp16 |
| A6-2 | Errata | Recuento de pruebas actualizado con la evidencia del arnés |
| A6-3 | Errata | Misma fuente con dos nombres; `procedencia.evaluar()` sin verificar |
| A6-4 | Abierto-impl | `test_colab.py` debe cubrir `readonly`, `cu132` y la ruta de salida |
| A6-5 | Errata | Ruta de `zenith-inference` |

## Totales

| Estado | P0 | P1 | P2 | P3 | Total |
|---|---:|---:|---:|---:|---:|
| Errata | 0 | 2 (A3-3, A5-9 parcial) | 9 | 6 | 17 |
| Documentado | 0 | 0 | 1 | 0 | 1 |
| Cerrado-impl (rondas 6 y 8) | 0 | 4 (A2-2, A3-4, A3-5, A3-6) | 1 (A2-7) | 0 | 5 |
| Abierto-impl | 0 | 4 | 6 | 3 | 13 |
| Abierto-ext | 1 | 5 | 9 | 0 | 15 |
| Abierto-doc | 0 | 0 | 5 | 7 | 12 |
| **Total** | 1 | 15 | 31 | 16 | **63** |

(Los conteos son de las tablas de arriba; N-1 se añade aparte como hallazgo nuevo, también abierto-impl.)

## Criterios de finalización: estado real

- **P0 y P1 resueltos o con bloqueo justificado: NO.** El P0 y 10 de los 15 P1 siguen abiertos (A2-2, A3-4, A3-5 y A3-6 cerrados en código, estos tres últimos con su criterio de datos reales pendiente) (A3-3 y A5-9 tienen solo corrección documental; A5-9 conserva la condición de FTO). Los bloqueos externos (el P0 y 5 P1: datos sin autorizar, GPU ausente) están justificados; los 4 P1 `Abierto-impl` que quedan no tienen bloqueo externo y siguen por hacer (el bloqueo de ejecución desapareció en la ronda 5).
- **Pruebas ejecutadas y registradas:** ronda 8, suite completa con `pytest`: 342 pasadas y 1 deseleccionada (`test_humo_cuda`), más mutaciones de `test_ciclo_2_2.py` (ver Ronda 8).
- **Validación independiente:** dos revisiones del diff de la ronda 8, ambas resueltas (ver Ronda 8). Del commit `49a23c9` sigue sin ejecutarse lo ajeno a A3-4/5/6; revisado por lectura en la ronda 3: `_entradas_gdn` (`ablacion.py:7-17`) y `reiniciar()` (`modelo.py:74-103`) hacen lo que dice la Conciliación; nada de ello está probado por ejecución.

## Para retomar

1. Ejecutar con `PYTHONPATH=zenith-lm:assistant zenith-lm/.venv/bin/python -m pytest` (sin `-I`, que descarta `PYTHONPATH`; los scratch dentro del repo, `/tmp` se deniega).
2. Orden previsto: A4-3 y A4-4 (reverificar contra el handoff §6 a–f) → A5-8 (A3-4, A3-5 y A3-6 hechos en la ronda 8) → resto de P2 implementables. A2-1 queda abierto solo para C2 y C3 (paso 9 del handoff).
3. Autorizaciones que siguen pendientes: descarga de Common Pile EN, TDX, BOUA y Parlament; sesión en la RTX 4060 para EXP-C1/C3 y `test_humo_cuda`; instalar `tokenizers==0.23.3`.
