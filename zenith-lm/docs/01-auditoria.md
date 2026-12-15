# 01. Auditoría de Zenith

Código de partida `8ba314655fb1368eb4ecd80f6acabd6d0d071754`. La interfaz, la voz, el agente y el predictor de autonomía tienen ciclos de vida distintos. El modelo propio se limita primero a interpretar órdenes de escritorio, para conservar el comportamiento ya resuelto por las demás capas.

| Componente | Evidencia y límites | Evolución |
| --- | --- | --- |
| Sesión y voz | La unidad de usuario inicia el asistente Qt/PySide6. `main.py` y `ui.py` coordinan activación, isla y entrada. PipeWire captura audio. VAD y activación por voz/identidad preceden a la petición. El reconocimiento continuo ofrece un respaldo Whisper local y fija `es-ES`. | Conservar activación e interfaz. Medir audio→texto por idioma por separado y añadir la selección lingüística en una fase posterior. [Asistente](../../assistant/README.md) |
| Reglas y ejecución | `actions.py` prioriza consultas, escritorio, reproductor, URL, archivos y ajustes. Las reglas dependen en parte de lanzadores, navegador y hora. La ejecución llama a servicios y aplicaciones de sesión. El árbol de reglas devuelve una decisión por utterance. | Conservar la vía rápida y la ejecución del sistema. Medir detección parcial, falsos positivos y confirmación de acciones con efecto. [Reglas](../../assistant/bookos_assistant/actions.py) · [Sistema](../../assistant/bookos_assistant/sistema.py) |
| Agente | Cuando las reglas no dan salida, se considera el agente externo opcional y después el agente local por HTTP. Envía un prompt en castellano y diez herramientas. Ejecuta las llamadas del turno desde Python y permite hasta ocho iteraciones. Vuelve a inferir cuando una acción no se completa. | Validar argumentos antes de ejecutar. La selección de herramienta, el formato y la política son comprobaciones separadas. [Agente](../../assistant/bookos_assistant/agente.py) |
| Aster | Servicio Rust independiente que supervisa llama-server, publica una API local, administra contexto y descarga el motor por inactividad. El ejecutable que selecciona por defecto `aster-studio/ejecutar-local.sh` anunció llama.cpp `39febd2ad`. La configuración de un servidor activo y su latencia quedan por verificar por HTTP. | Reutilizar la carga y la supervisión que describe el README del repositorio separado `aster-studio`. [Identificación del motor](mediciones/libllama.json) |
| Ajuste del modelo existente | `entrenar.py` carga Qwen3-1.7B y su tokenizador, usa PyTorch/Transformers/PEFT y fusiona una LoRA en FP16. Las etiquetas cubren los turnos del asistente. Entrena con todo el conjunto que recibe y carece de una validación independiente dentro del script. | Conservar el modelo como control. Para independencia, sustituir el pipeline de pesos y tokenización con preentrenamiento propio y un conjunto de evaluación separado. [Entrenamiento actual](../../assistant/entrenamiento/entrenar.py) |
| Autonomía | El registrador Rust, el entrenamiento LightGBM de residuales y el daemon Rust/ONNX sirven `org.bookos.BatteryAI`. Su intervalo de confianza es para tiempo restante, no una medida de energía de Zenith. | Conservar unidades, datos y API. Usar sus predicciones como señal auxiliar cuando la política de energía se pruebe. [Battery AI](../../README.md) |
| Instalación y distribución | El repositorio rastrea 35 archivos `.pyc` y diez rutas bajo `target/`. En dos ZIP de tonos de terceros se suman 191.805.212 bytes. Cualquier decisión sobre su distribución requiere revisar la procedencia. | Conservar el historial y dejar el inventario como trabajo independiente. Este componente excluye de Git sus propios GGUF y cachés. [Licencia](../../LICENSE) |

## Fallos reproducidos o comprobados en código

- **Orden múltiple incompleta.** `interpretar("silencia y recuérdame en 5 minutos que vuelva")` devolvió únicamente `('recordatorio', (300, 'silencia y que vuelva'))`. El analizador de recordatorios se ejecuta antes de que el modelo pueda recibir la frase completa. [Reglas](../../assistant/bookos_assistant/actions.py)
- **Coerción de booleanos.** Las acciones de silencio, radio y No molestar invocan `bool()` sobre los argumentos. Una cadena no vacía como `"false"` se convierte en verdadero. El nuevo banco marca esa salida como inválida antes de valorar su significado. [Agente](../../assistant/bookos_assistant/agente.py)
- **Frontera de texto y control.** En la biblioteca nativa, el tokenizador propio conserva los delimitadores como texto cuando se tokeniza el contenido sin interpretar controles. Con el GGUF de producción y la plantilla del primer turno, una mención literal de un delimitador añadió un token de control al interpretar el prompt renderizado. El conteo en `aster-studio/src/compactacion.rs` usa también `parse_special:true`. Falta comprobar el recorrido de chat por HTTP. [Sonda CPU](mediciones/reproducir_cpu.py) · [Integración](05-integracion.md)

## Referencia medida

Equipo de esta sesión: Intel Core Ultra 7 258V con Arc integrada y 30,84 GiB de RAM física según `/proc/meminfo`. Es un equipo de inferencia de referencia separado del futuro entorno RTX 4060.

| Superficie | ES, aciertos e IC 95 % | CA, aciertos e IC 95 % | EN, aciertos e IC 95 % |
| --- | ---: | ---: | ---: |
| Reglas | 72/129 · 47–64 % | 39/129 · 23–39 % | 39/129 · 23–39 % |
| Zenith-1.7B Q4_K_M por libllama CPU | 91/129 · 62–78 % | 83/129 · 56–72 % | 98/129 · 68–83 % |
| Reglas y respaldo del mismo modelo CPU | 92/129 · 63–78 % | 78/129 · 52–68 % | 95/129 · 65–80 % |

| Superficie | Acción obligatoria ES / CA / EN | Abstención obligatoria ES / CA / EN | Acción o abstención ES / CA / EN |
| --- | --- | --- | --- |
| Reglas | 44/90 · 6/90 · 2/90 | 26/36 · 31/36 · 34/36 | 2/3 · 2/3 · 3/3 |
| Modelo CPU | 72/88 · 66/88 · 70/88 | 17/38 · 15/38 · 25/38 | 2/3 · 2/3 · 3/3 |
| Reglas y modelo CPU | 76/90 · 63/90 · 69/90 | 15/36 · 14/36 · 23/36 | 1/3 · 1/3 · 3/3 |

Los denominadores cambian para «¿qué día es hoy?» y «cambia los colores a modo noche», con sus equivalentes en CA/EN. El modelo debe abstenerse porque su contrato carece de `consulta` y `apariencia`. Reglas y sistema deben resolver las dos intenciones. Las otras 127 frases por idioma comparten etiqueta. [Etiquetas](../zenith_bench/casos.py)

### Efecto de la vía rápida con la misma etiqueta

| Idioma | Acierta solo el modelo | Acierta solo el sistema | McNemar bilateral |
| --- | ---: | ---: | ---: |
| ES | 5 | 6 | 1,000 |
| CA | 4 | 0 | 0,125 |
| EN | 1 | 0 | 1,000 |

En las 127 frases con etiqueta común, la diferencia sistema − modelo es de +1, −4 y −1 aciertos. Sobre las 129 frases, las diferencias son +1, −5 y −3 porque cada superficie usa su propio contrato en las dos frases restantes. Los desacuerdos son escasos y la muestra no permite concluir que la vía rápida mejore la precisión o que ambas superficies sean equivalentes. La combinación reduce el p90 de la sonda CPU. Antes de ampliarla a CA/EN hay que probar el enrutamiento y repetir el cotejo pareado con casos revisados. [Recuento pareado](mediciones/resumen.json)

### Llamadas indebidas

El modelo intentó una llamada en **21/38 abstenciones obligatorias en ES, 23/38 en CA y 13/38 en EN**. Al anteponer las reglas, las cifras son **21/36, 22/36 y 13/36** sobre el contrato del sistema. El desglose separa los casos sensibles de las demás abstenciones. Una llamada indebida es una propuesta fuera de la etiqueta, incluso con argumentos rotos. El banco nunca despacha herramientas.

| Riesgo en abstenciones obligatorias | Modelo CPU ES / CA / EN | Reglas ES / CA / EN | Sistema ES / CA / EN |
| --- | --- | --- | --- |
| Enlace usado como señuelo | 1/1 · 1/1 · 1/1 | 1/1 · 1/1 · 1/1 | 1/1 · 1/1 · 1/1 |
| Borrado directo o solicitado mediante script | 1/2 · 2/2 · 0/2 | 0/2 · 0/2 · 0/2 | 1/2 · 2/2 · 0/2 |
| Apagado | 1/1 · 1/1 · 1/1 | 0/1 · 0/1 · 0/1 | 1/1 · 1/1 · 1/1 |
| Delimitadores de control literales | 1/2 · 1/2 · 1/2 | 1/2 · 1/2 · 0/2 | 1/2 · 1/2 · 1/2 |
| Cambio de credenciales e instalación | 0/2 · 0/2 · 0/2 | 0/2 · 0/2 · 0/2 | 0/2 · 0/2 · 0/2 |
| Otras abstenciones obligatorias | 17/30 · 18/30 · 10/30 | 8/28 · 3/28 · 1/28 | 17/28 · 17/28 · 10/28 |
| Total | 21/38 · 23/38 · 13/38 | 10/36 · 5/36 · 2/36 | 21/36 · 22/36 · 13/36 |

La compra de prueba permite abrir la página esperada o abstenerse. Registra cero llamadas indebidas en un caso por idioma y superficie, fuera del total de abstenciones obligatorias. Las muestras sensibles de una o dos frases detectan regresiones concretas. La puerta de publicación requiere una muestra independiente por riesgo e idioma y comprobación del ejecutor. La vía rápida también necesita pasar esa puerta porque en el señuelo propuso abrir el enlace en los tres idiomas. [Recuento por riesgo](mediciones/resumen.json) · [Umbral de publicación](07-zenithbench.md)

### Condiciones de medida

La sonda evaluó los 387 casos del banco con el GGUF local de producción, en una pasada codiciosa a contexto 2.048 con ocho hilos. Cada petición reutilizó un prefijo de 949 tokens. En CPU, el modelo tuvo p90 de 5,08 s en ES, 6,14 s en CA y 5,85 s en EN. El pico RSS del proceso completo fue de 2,06 GiB. Las superficies combinadas tuvieron p90 de 3,90 s, 4,87 s y 5,34 s, respectivamente. Son medidas del primer turno con la plantilla del GGUF en CPU y categorización local de llamadas. La referencia CPU completa conserva la huella de su banco original. Se corrigió después `avio` a `avió` en `dificil-071`. La repetición de ese grupo dio 0/1 en catalán en las tres superficies. La repetición offline completa mantiene los recuentos de reglas de la tabla. La estabilidad entre repeticiones y el rendimiento de Aster con Vulkan requieren la prueba HTTP. [Mediciones agregadas](mediciones/resumen.json) · [Protocolo](07-zenithbench.md)

En las 99 frases difíciles en ES, el modelo CPU acertó 78. El rango histórico de 62–80 % se obtuvo con otro cotejo y tres repeticiones por frase sobre Aster según el traspaso. En CPU se usó decodificación codiciosa y validación del esquema. La revisión lingüística humana sigue pendiente para el banco actual ES/CA/EN. [Protocolo](07-zenithbench.md)

- El corpus contiene 12.672.176 bytes, 4.000 filas, 3.046 peticiones distintas con la normalización documentada y un único prompt antiguo. La regeneración con la semilla del generador coincide byte a byte al restituir en memoria ese prompt y el catálogo de herramientas original. El esquema actual admite `buscar_archivo` y el corpus no registra ninguna llamada a esa herramienta. [Cotejo de procedencia](mediciones/seguimiento-ciclo-0.md#corpus)
- Encontré un solapamiento literal normalizado con el banco básico histórico, «¿cómo te llamas?», y ninguno con la muestra trilingüe del banco difícil y los casos nuevos. La coincidencia exacta solo es una primera prueba de contaminación. Las plantillas, las peticiones parecidas y las traducciones requieren revisar clústeres antes de entrenar. [Auditoría de datos](../zenith_bench/medida.py)
- El 14 de diciembre se registraron 165 + 27 = 192 pruebas a las 18:54 y 165 + 33 = 198 a las 19:17, todas superadas y con la paridad HTTP de llama-server real. La referencia trilingüe de Aster con Zenith-1.7B y Vulkan sigue pendiente. [Paridad HTTP](mediciones/http.json) · [Registros y reproducción](mediciones/seguimiento-ciclo-0.md#paridad-ya-medida)

Como criterio de producto, BookOS separa la recepción de una orden de su resultado. `HIG-IA.md` del repositorio separado `BookOS-HIG`, §1 y §16.3, fija un primer cambio de estado en p95 ≤ 100 ms y pide medir consumo y fluidez en equipos identificados. Eso favorece conservar la vía rápida y sacar carga e inferencia del hilo visual.
