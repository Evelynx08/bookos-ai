# Ciclo 1 · Validación local en CPU

## Continuación de los handoffs 1090f0e8e8a445d3aa34bc81d0adcbe7

La línea de partida del handoff acreditó 265 pruebas superadas y una omisión CUDA. Se conservaron el cambio explícito de horizonte, la rotación, la preparación de cuBLAS y la reconstrucción de índices desde SQLite. El trabajo posterior se limitó a `zenith-lm/` y se verificó con el entorno virtual existente.

| Fase | Entrega y evidencia | Alcance comprobado |
| --- | --- | --- |
| F1 | [Mezcla y entrenamiento](../../../tests/test_sintetico.py) · [Memoria](memoria-cpu.json) | Pesos enteros, filtros de idioma, posición cerrada, métricas y consumo por fuente e idioma. Dos actualizaciones aleatorias por escenario del 125M en CPU, sin persistir sus pesos. |
| F2 | [Pruebas del canal](../../../tests/test_zenith_data.py) · [Mediciones](datos.json) | JSONL, JSONL gzip y texto por líneas. Corte, huellas, calidad, cuarentena y duplicados. Idioma 108/297 en los casos paralelos. El filtro pasó de 2/6 a 4/6 fugas detectadas y marcó 0/3 controles limpios. |
| F3 | [Plantilla GGUF](plantilla-gguf.json) | Bytes e IDs idénticos al motor en ES, CA y EN, con máscara de asistente y observación de la gramática PEG de herramientas seleccionada. |
| F4 | [Profesor local](profesor-local.json) · [Política](../../08-profesores-y-sintetico.md) | Simulado y HTTP real con el GGUF propio diminuto. Verificación de huella, cero aceptación del control de salida aleatoria y metadatos de sesión. |
| F5 | [Ensayo sintético](sintetico.json) | 94 conversaciones emitidas. BPE, canal, mezcla, 60 pasos con corte en 30, equivalencia de checkpoints y exportación. La pérdida de entrenamiento bajó de 6,25629 a 3,46653. La validación puntúa objetivos en los tres idiomas. |
| F6 | [Manifiesto evaluado](procedencia-f6.json) · [Fichas docentes](../../../datos/profesores.json) | Tres fuentes aprobadas, dos condicionadas, once en cuarentena y cinco rechazadas. Las candidatas añadidas siguen sin acceso al canal. |
| F7 | [Cuaderno](../../../colab/zenith_colab.ipynb) · [Prueba local](../../../tests/test_colab.py) | Celdas compiladas e inertes por defecto, CLI comprobada, Drive opcional de solo lectura y salida local. La rueda `2.15.0+cu132` figura en el índice para Python 3.11–3.14 en Linux x86_64. [Índice oficial](https://download.pytorch.org/whl/cu132/torch/) |
| F8 | [Protocolo del Ciclo 2](../../09-protocolo-ciclo-2.md) · [Zenith](pruebas-f8-zenith.log) · [Asistente](pruebas-f8-asistente.log) | Regresión completa con el binario local y documentación de las puertas de producto. |

| Criterio | Estado | Evidencia y límite |
| --- | --- | --- |
| ZL1-01 · Pipeline PyTorch | Verificado en CPU | Forward, backward, máscaras, causalidad, acumulación, BF16, recomputación y formato v1. El smoke CUDA requiere otro equipo. [Suite](pruebas-f8-zenith.log) |
| ZL1-02 · Paridad matemática | Verificado | NumPy, 105 diferencias finitas FP64, GGUF y motor local. [Diagnóstico](bloqueantes.json) · [Suite](pruebas-f8-zenith.log) |
| ZL1-03 · Aprendizaje técnico | Verificado | Regla de transición por debajo de 0,05 y descenso en la mezcla con conversaciones. [Regla](bloqueantes.json) · [Mezcla](sintetico.json) |
| ZL1-04 · Puntos de control | Verificado en CPU | Reanudación en procesos independientes, incluida la mezcla. Pesos, momentos de AdamW, consumo, rotación y rechazo de cambios incompatibles. [Suite](pruebas-f8-zenith.log) |
| ZL1-05 · Presupuestos | Medido en CPU, estimado para CUDA | Cuatro escenarios FP32 del 125M. El pico RSS a 1.024 fue 4.156 MiB sin recomputación y 2.622 MiB con ella. [Resultados](memoria-cpu.json) · [Presupuestos](../../04-entrenamiento-y-datos.md) |
| ZL1-06 · Zenith Data | Verificado en pequeño | Lectores en streaming, huellas, recuentos, deduplicación, restauración y fragmentos. Parquet y zstd quedan fuera de los lectores actuales. [Suite](pruebas-f8-zenith.log) |
| ZL1-07 · Política de fuentes | Verificado para el manifiesto | Los nuevos lotes y profesores permanecen en cuarentena hasta acreditar revisión y derechos de uso. [Fuentes](procedencia-f6.json) · [Profesores](../../../datos/profesores.json) |
| ZL1-08 · Profesores | HTTP local verificado, corpus simulado | Se probó llama-server con el GGUF propio, ninguno de los candidatos se ejecutó. [Sesión local](profesor-local.json) · [Sesión simulada](sintetico.json) |
| ZL1-09 · Integridad | Verificado para las pruebas, cobertura parcial de fugas | Partición estable por familia, control previo y posterior, argumentos validados y simulador. La traducción y la paráfrasis distante del control atravesaron el detector. [Medición](datos.json) |
| ZL1-10 · Colab | Validación local del cuaderno | Sintaxis y estado inerte comprobados. Sin ejecución de Colab ni prueba CUDA. [Cuaderno](../../../colab/zenith_colab.ipynb) |
| ZL1-11 · Regresión | Verificado | 274 pruebas superadas y una omisión CUDA. [Zenith](pruebas-f8-zenith.log) · [Asistente](pruebas-f8-asistente.log) |
| ZL1-12 · Protocolo | Documentado | [Ablación, vocabulario y reservado](../../09-protocolo-ciclo-2.md) |

La calibración CUDA, el corpus trilingüe de producto, la revisión humana, la detección de fugas semánticas a distancia y el reservado independiente siguen siendo condiciones previas a los experimentos de producto. No se inició preentrenamiento, no se consumieron unidades de Colab y no se descargaron pesos ni corpus en esta continuación.

## Bloqueantes resueltos

La línea base aislada ejecutó 69 pruebas y reprodujo 106 fallos de aserción, cuatro errores de checkpoints y la omisión CUDA. Las mismas 69 pruebas se ejecutaron después de la corrección con cero fallos, cero errores y una omisión. La pasada final añadió seis controles de la fase 1 y ejecutó 75 pruebas de Zenith con una omisión CUDA. También pasaron las 188 pruebas del asistente. Las dos integraciones GGUF usaron el `llama-server` local y se ejecutaron en ambas pasadas corregidas. [Línea base](pruebas-antes.log) · [69 pruebas](pruebas-bloqueantes.log) · [75 pruebas](pruebas-zenith.log) · [Asistente](pruebas-asistente.log)

### Pérdida y gradientes FP64

La proyección de salida producía logits FP64 y `_suma_ce` los convertía incondicionalmente a FP32. RMS, RoPE, atención y proyección ya mantenían FP64 en este recorrido. La conversión redondeaba la evaluación escalar que se perturbaba en la diferencia finita, mientras que el `backward` de la conversión pasaba el gradiente al tipo original. La precisión de la entropía cruzada y del acumulador sigue ahora el mínimo FP32 y conserva FP64 cuando le llega. El recorrido BF16 mantiene la entropía cruzada en FP32.

Sean `z_i` los logits, `y_i` el objetivo y `M` el conjunto de posiciones cuyo objetivo difiere de `IGNORAR`. Con `N = |M|`, la pérdida media y el gradiente respecto de un logit válido son

```text
L = (1/N) · Σ_i∈M [logsumexp(z_i) − z_i[y_i]]
∂L/∂z_i[j] = (softmax(z_i)[j] − 1[j = y_i]) / N
```

En una posición enmascarada la derivada es cero. La identidad sale de `d logsumexp(z)/d z[j] = exp(z[j])/Σ_k exp(z[k])`. La regla de la cadena da la derivada de cada parámetro, incluidas las dos contribuciones del embedding atado. La suma sobre `M` es aditiva al trocear logits o dividir microlotes. Dividir cada suma parcial por el mismo `N` global reproduce el gradiente de la pérdida completa. Se cotejó además la suma con `logsumexp` y los logits elegidos explícitamente.

Para un parámetro `p`, el cociente `(L(p+h) − L(p−h))/(2h)` cancela los términos pares del desarrollo de Taylor. Si `|L'''| ≤ K` en el intervalo, el término de truncamiento está acotado por `K·h²/6`. Si cada evaluación arrastra un error absoluto de hasta `δ`, su contribución al cociente está acotada por `δ/h`. Con `h = 1e-5`, el redondeo a FP32 podía dominar el cociente. Al reproducir esa conversión fallan las 105 posiciones y el error absoluto máximo es `4,9924e-2`. Conservando FP64 pasan las 105, con un error máximo de `1,3401e-10` y un peor error equivalente al 1,251 % del límite original `1e-6·max(|g_num|, |g_autograd|) + 1e-8`. [Mediciones](bloqueantes.json)

### Aprendizaje sintético

La regla anterior `f(x) = 5x + 3 mod 61` tiene el punto fijo 45. Al trasladar el origen a 45, iterarla equivale a multiplicar por 5, de orden 30. El cociente entre las semillas trasladadas `(29−45)/(1−45)` es 17 módulo 61 y `17³⁰ ≡ −1`. Las semillas pertenecían a dos órbitas disjuntas. Validar medía 30 transiciones de símbolos que nunca habían sido objetivos durante el entrenamiento. Con la misma configuración el control reprodujo una pérdida de validación de 3,53428748 y una pérdida final de entrenamiento de 0,00130796.

La regla `f(x) = 2x + 3 mod 61` tiene el punto fijo 58 y el multiplicador 2 tiene orden 60, pues `2^60 ≡ 1` y los exponentes `60/2`, `60/3` y `60/5` dan `60`, `47` y `9`. Las dos semillas están en la misma órbita, separadas por tres pasos. Las ventanas empiezan a intervalos de 32, así que las fases de inicio quedan en clases distintas módulo `mcd(60, 32) = 4`. El entrenamiento cubre las 60 transiciones evaluadas y ninguna ventana completa de validación coincide con una ventana de entrenamiento. La prueba comprueba ambas propiedades.

Los dos controles usaron etiquetas desplazadas un token, 256 objetivos válidos por paso, 300 pasos, 76.800 objetivos consumidos y cero pasos saltados. AdamW y el recorte fueron iguales. La tasa calentó de `0,0003` a `0,003` durante los primeros 10 pasos y decayó por coseno hasta `0,0003000792` en el último. La evaluación agrupó por idioma y promedió la suma sobre objetivos válidos. La pérdida corregida fue **0,00225235** en los 256 objetivos del control original y **0,00225219** en los 992 de las 31 ventanas de validación. El umbral sigue siendo `0,05`. La evidencia acredita generalización a ventanas nuevas de la misma regla con transiciones conocidas. [Mediciones](bloqueantes.json)

### Puntos de control

Las versiones de PyTorch y NumPy se escriben como `str` nativo. `torch.__version__` era una subclase `TorchVersion`, que el cargador seguro rechaza incluso con la huella SHA-256 correcta. La carga mantiene la comprobación previa de integridad, `map_location="cpu"` y `weights_only=True`. Las pruebas conservan el rechazo de contenido alterado, archivos incompletos y configuraciones incompatibles, y constatan que un archivo antiguo con `TorchVersion` y huella válida sigue rechazándose. No se concedió ningún permiso adicional de deserialización.

La trayectoria de 12 pasos se cotejó con una trayectoria cortada en el paso 6 y retomada en un tercer proceso. En los pasos 6 y 12 coinciden la huella de todos los pesos, los bytes de los dos momentos y del contador de AdamW, sus grupos y los contadores de entrenamiento. El proceso de reanudación conserva también el estado del generador CPU del punto de corte. El horizonte del calendario fue de 12 pasos en ambas trayectorias. [Huellas y procesos](bloqueantes.json) · [Pruebas](pruebas-zenith.log)

## Referencias CPU conservadas para el Ciclo 2

- **GDN y WY.** Coinciden estado y salidas con tres semillas, cinco tamaños de bloque y estado inicial no nulo, en FP64 y FP32. También coinciden los gradientes FP64 de Q/K/V, las dos puertas y el estado inicial. Se verificó el traspaso de estado entre prefill por bloques y continuación recurrente. La prueba que cierra casi del todo una puerta detectó una cancelación FP32 al restar dos prefijos del decaimiento. Se calcula cada intervalo desde su origen. [Referencia GDN de Yang et al.](https://arxiv.org/abs/2412.06464) · [Pruebas](../../../tests/test_ablacion.py)
- **SWA.** Se cotejó con softmax sobre las claves físicamente recortadas dentro de la ventana. Se comprobaron ventana de un token, caché de prefijo y equivalencia con atención causal global cuando la ventana cubre la secuencia. [SWA en Mistral](https://arxiv.org/html/2310.06825#S2) · [Pruebas](../../../tests/test_ablacion.py)
- **ZenithBench.** ZB-LM valida el denominador UTF-8 y la puntuación única de cada token al atravesar ventanas. ZB-Long mide el contexto tokenizado y la posición real de la clave en ES/CA/EN, a 2K, 8K y 32K, para tres posiciones y con comparación exacta. La prueba de recuperación usa un control determinista. Se ejecutó también el banco offline de reglas. [Pruebas de lenguaje](../../../tests/test_banco_lenguaje.py) · [Banco offline](zenithbench-offline.json)
- **Procedencia.** Se volvió a ejecutar el validador del manifiesto. Clasificó tres fuentes aprobadas, dos condicionadas, seis en cuarentena y una rechazada. Se midió The Unix Shell en la revisión fijada. De 154.922 bytes brutos quedaron 10.797 bytes de prosa inglesa en 46 párrafos tras excluir conservadoramente bloques de código, marcado y párrafos que fallaron los filtros. El BPE provisional dio 1.929 tokens en seis episodios de entrenamiento y 501 en el séptimo episodio, retenido para validación. El vocabulario efectivo de 1.676 IDs no permite decidir entre 24K, 32K y 49K. El informe conserva las huellas por episodio y la atribución de la prosa filtrada de The Carpentries bajo CC BY 4.0. El volumen utilizable para el piloto trilingüe, la revisión humana y un reservado independiente siguen pendientes. [Manifiesto evaluado](procedencia.json) · [Medición inglesa](prosa-shell.json) · [Licencia original](https://raw.githubusercontent.com/swcarpentry/shell-novice/a50591f0a6519cf3d45f0c3ce155248dd4bbe648/LICENSE.md)

### Equivalencia de la referencia GDN

Con el estado traspuesto respecto a la convención del artículo, sean `α_i = exp(log_alpha_i)`, `A_i = ∏_{t≤i} α_t` y `D_ij = ∏_{j<t≤i} α_t` para `j≤i`. La recurrencia decae primero el estado y le suma una escritura de rango uno `k_i r_iᵀ`, con `r_i = β_i(v_i − k_iᵀ α_i S_{i−1})`. Al desplegarla en un bloque se obtiene

```text
S_i = A_i S_0 + Σ_{j≤i} D_ij k_j r_jᵀ
r_i + Σ_{j<i} β_i D_ij (k_iᵀ k_j) r_j = β_i(v_i − A_i k_iᵀ S_0)
```

La segunda ecuación es un sistema triangular inferior de diagonal unidad con solución única. Sustituir su solución en la primera, leer con `q_iᵀ` y pasar `S_final` al bloque siguiente reproduce la trayectoria recurrente por inducción. Es una referencia densa del núcleo. El ensamblaje del híbrido, sus proyecciones y convoluciones, y sus kernels de acelerador siguen pendientes. [Referencia GDN](https://arxiv.org/abs/2412.06464) · [Implementación](../../../zenith_lm/ablacion.py)

## Fronteras de la validación previa a la continuación

- **Ciclo 2.** Calibración en RTX 4060 y ablación de arquitecturas y vocabularios con corpus real, tres semillas, BPB y recuperación. Este intérprete es PyTorch `2.15.0+cpu` y no detecta CUDA. La comparación exige además lotes trilingües preparados y una medición de latencia en Arc.
- **Especialista y escalado.** Los pesos 125M/400M entrenados, la selección por calidad y las mediciones del modelo de producto dependen de las puertas de datos y cómputo.
- **Integración y especialización.** Quedan la prueba de pesos de producto en los dos equipos, la evaluación de anclas del runtime Zenith Inference y los criterios de especialización ligados a resultados de producto.

## Reproducción

Desde la raíz de `bookos-ai`, con PyTorch `2.15.0+cpu` instalado y sockets de loopback habilitados para las pruebas de integración.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=zenith-lm:zenith-lm/tests:assistant
export NO_PROXY=127.0.0.1,::1 no_proxy=127.0.0.1,::1
export ZENITH_INFERENCE_LLAMA_SERVER="$HOME/.local/opt/ollama-upstream/lib/ollama/llama-server"
zenith-lm/.venv/bin/python -m unittest discover -s zenith-lm/tests -v
zenith-lm/.venv/bin/python -m unittest discover -s assistant/tests -v
zenith-lm/.venv/bin/python zenith-lm/docs/mediciones/ciclo-1/medir_bloqueantes.py
zenith-lm/.venv/bin/python zenith-lm/docs/mediciones/ciclo-1/medir_memoria.py
zenith-lm/.venv/bin/python zenith-lm/docs/mediciones/ciclo-1/medir_datos.py
zenith-lm/.venv/bin/python -m zenith_lm.procedencia zenith-lm/datos/fuentes.json
zenith-lm/.venv/bin/python -m zenith_bench --modo offline
```

Para repetir la medición inglesa, el repositorio Git local de The Unix Shell debe contener el commit `a50591f0a6519cf3d45f0c3ce155248dd4bbe648`.

```bash
zenith-lm/.venv/bin/python zenith-lm/docs/mediciones/ciclo-1/medir_prosa_shell.py RUTA_AL_REPOSITORIO
```
