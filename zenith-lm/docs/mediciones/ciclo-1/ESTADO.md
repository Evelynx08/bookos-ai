# Ciclo 1 · Validación local en CPU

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

## Fase 1 · Avance comprobado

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

## Pendientes que siguen condicionando el ciclo

- **Fase 1.** Calibración en RTX 4060 y ablación de arquitecturas y vocabularios con corpus real, tres semillas, BPB y recuperación. Este intérprete es PyTorch `2.15.0+cpu` y no detecta CUDA. La fase exige además lotes trilingües preparados y una medición de latencia en Arc.
- **Fases 2 y 3.** El recorrido diminuto ya prueba entrenamiento, reanudación y exportación. Los pesos 125M/400M entrenados, la selección por calidad y las mediciones del modelo de producto siguen pendientes por el alcance y las puertas de datos y cómputo. El trabajo se hizo sin Colab y sin modelos profesores.
- **Fases 4 y 5.** Las pruebas actuales validan la integración local del GGUF diminuto y la regresión del asistente. Quedan la prueba de pesos de producto en los dos equipos, la evaluación de anclas del runtime Zenith Inference y los criterios de especialización ligados a resultados de producto.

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
zenith-lm/.venv/bin/python -m zenith_lm.procedencia zenith-lm/datos/fuentes.json
zenith-lm/.venv/bin/python -m zenith_bench --modo offline
```

Para repetir la medición inglesa, el repositorio Git local de The Unix Shell debe contener el commit `a50591f0a6519cf3d45f0c3ce155248dd4bbe648`.

```bash
zenith-lm/.venv/bin/python zenith-lm/docs/mediciones/ciclo-1/medir_prosa_shell.py RUTA_AL_REPOSITORIO
```
