# 06. Hoja de ruta y criterios de paso

| Fase | Entrega | Criterio de paso |
| --- | --- | --- |
| 0. Base verificable | Auditoría, modelo de referencia, BPE, GGUF, política de datos y ZenithBench. | Hay evidencia de paridad nativa y HTTP, regresión histórica sin omisiones y referencia trilingüe en CPU. Quedan por medir en una pasada aislada el banco por Aster, el chat con delimitadores y la compactación con Vulkan para Zenith. [Seguimiento](mediciones/seguimiento-ciclo-0.md) |
| 1. Entrenamiento y Zenith Data | Pipeline GQA en PyTorch, fragmentos, mezcla, profesores locales, sintético verificable, GGUF y preparación de Colab. | Pruebas diminutas de extremo a extremo y regresión de Zenith y del asistente. [Criterios y evidencia](mediciones/ciclo-1/ESTADO.md) |
| 2. Selección de arquitectura | Calibración en RTX 4060 y ablación GQA/GDN/WY, con SWA como control. Selección de vocabulario y mezcla por idioma. | BPB y recuperación por longitud en tres semillas. GDN avanza si gana fuera de la dispersión y mantiene latencia en Arc. [Protocolo](09-protocolo-ciclo-2.md) |
| Especialista 125m | Preentrenamiento pequeño y ajuste de acciones trilingüe. Comparación desde cero y con destilación autorizada por secuencias. PTQ y prueba de carga en Zenith Inference de una revisión firmada. | En un conjunto nuevo revisado, fijar antes el margen de no inferioridad y estimar un intervalo para la diferencia pareada contra Qwen3. Exigir mejoras observadas en memoria y latencia y superar el umbral [ZB-Safety](07-zenithbench.md). |
| Escalado condicionado | Probar 400m si la curva de 125m se satura. Preparar un escenario de cómputo para 1,2B únicamente con autorización. | Ganancia verificable por coste y por idioma. Conservar 125m si llega al objetivo de producto con menor energía y memoria. |
| Integración | Zenith Inference en modalidad optativa con reversión, políticas de ejecución, estados de UI, cancelación, y ASR/reglas ES/CA/EN. | Pruebas de BookOS en los dos equipos, con rutas de error, navegación asistida, tiempos de interfaz y política de energía. Evaluar de nuevo cada versión cuantizada distribuida. |
| Especialización | Ampliar capacidades, idiomas y longitud a partir de resultados y derechos de datos disponibles. | Una necesidad medida justifica nuevos tamaños o MoE. Registrar nuevo presupuesto y contrastar con el modelo denso vigente. |

El conjunto reservado de este ciclo tiene ocho intenciones nuevas por idioma. Sirve para comprobar el protocolo y carece de tamaño para una puerta de publicación. Con 200 frases independientes y un IC bilateral de Wilson del 95 %, 197 aciertos dejan el límite inferior en 95,68 %. Con 196 queda en 94,97 %. El tamaño para no inferioridad se calcula con el margen y la frecuencia de desacuerdos del piloto. McNemar bilateral examina la asimetría de desacuerdos. La no inferioridad requiere su propio intervalo pareado y margen. [Estadística implementada](../zenith_bench/medida.py)

El preentrenamiento de producto requiere presupuesto, entorno CUDA validado, lotes licenciados y revisión lingüística del banco. El Ciclo 1 mide actualizaciones sintéticas acotadas en CPU y prueba el recorrido con pesos diminutos.

## Estado del ciclo 0 frente al primer borrador

| Criterio | Resultado | Motivo |
| --- | --- | --- |
| AC-1 · Regresión del asistente | 165/165 en las pasadas completas | Las ejecuciones del 14 de diciembre sumaron 192/192 y 198/198, sin omisiones. La primera ronda del orquestador sumó 200/200 con la misma suite del asistente. [Primera pasada](mediciones/1-tests.txt#L247) · [Segunda pasada](mediciones/2-tests.txt#L247) · [Primera ronda del orquestador](mediciones/validacion-local/ronda-1-orquestador.log#L247) |
| AC-2 · Pruebas nuevas | 27/27, 33/33 y 35/35 en las pasadas completas | Las tres incluyeron llama-server real. En la segunda ronda pasaron 36 de 37 bajo vigilancia, con la integración HTTP omitida en el sandbox. En la tercera ronda pasaron 41/41 con paridad HTTP real, y C1 exige ese mínimo sin omisiones. [Cierre](mediciones/ejecuciones/20261215-020836-RgH0XknS/pruebas-zenith.json) [Primera ronda del orquestador](mediciones/validacion-local/ronda-1-orquestador.log#L291) · [Segunda ronda](mediciones/validacion-ronda-2/pruebas-zenith.json) |
| AC-3 · Exactitud matemática | GQA verificado, referencias CPU para la ablación | Causalidad, paridad secuencia/incremental y paridad nativa de GQA están verificadas. La recurrencia GDN, WY por bloques y SWA tienen referencias CPU. La ablación queda para el Ciclo 2. |
| AC-4 · BPE real | Cumplido con la especificación vigente | Objetivo 32.768 y 32 IDs de control. Ida y vuelta byte a byte, incluidos NFD y delimitadores literales, y validación de SHA-256. El vocabulario definitivo se decide por BPB. |
| AC-5 · Política de fuentes | Cumplido para el manifiesto | Cinco lotes cumplen la política para el alcance declarado. El corpus de órdenes existente queda bloqueado hasta deduplicar y excluir la evaluación. Falta adquirir e inspeccionar cada lote externo. |
| AC-6 · ZenithBench offline | Cumplido | Banco trilingüe con auditoría y dimensionamiento. La referencia CPU del modelo y la superficie HTTP del despliegue son mediciones distintas. |
| AC-7 · Tablas reproducibles | Cumplido | Los presets 125m y 400m sustituyen los cuatro tamaños iniciales. La prueba de documentación coteja los valores publicados con el módulo de configuración. |
| AC-8 · Documentación y decisiones | Cumplido con la estructura vigente | Los documentos de la base cubren los ocho entregables iniciales. Hay cinco ADR y un manifiesto bajo `zenith-lm/`. ZB-Long dispone de una sonda con control determinista para la ablación. |

## Estado del ciclo 0.1

Aster pasa a llamarse **Zenith Inference** (0.2.1). La compactación es híbrida (lo verificable, literal; el modelo
solo condensa conversación antigua) y el agente valida tipos exactos, sigue cada acción y responde desde su registro.
Criterios ZI-01 a ZI-11 acreditados con evidencia en Vulkan; ZI-12 (125M/400M) queda prevista, no demostrada, hasta
tener modelos entrenados. C1–C9 se repitieron con las rutas nuevas: acreditados, 20/20 arranques.
[Informe](mediciones/ciclo-0-1/INFORME.md) · [Estado](mediciones/ciclo-0-1/ESTADO.md)

Entrada al Ciclo 1 sin cambios en el GGUF ni entrenamiento. Pendientes que pasan al Ciclo 1: anclas deterministas
para días y horas con un conjunto de evaluación nuevo, corpus por idioma (sobre todo inglés), fugas semánticas,
revisión lingüística humana y conjunto reservado independiente.
