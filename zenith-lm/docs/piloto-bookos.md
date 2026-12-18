# Piloto privado de Zenith LM 125M

## Recogida de ejemplos humanos

La carpeta privada `~/zenith-corpus/piloto-bookos` ya está creada en este equipo. En una copia nueva, usa `iniciar` una sola vez. Consulta primero el recuento por idioma.

```bash
cd ~/Descargas/BookOS/bookos-ai/zenith-lm
.venv/bin/python -m zenith_lm.piloto_bookos cobertura
```

Reserva primero familias completas para evaluación. Cada orden recoge una fila desde la terminal. Cambia `es` por `en` para inglés. Para una pregunta de evaluación, elige `bookos`, `aclaracion` o `abstencion`. Usa `prosa` para texto independiente y `ejemplo` para material de entrenamiento.

```bash
.venv/bin/python -m zenith_lm.piloto_bookos anotar es aclaracion
.venv/bin/python -m zenith_lm.piloto_bookos anotar en ejemplo
```

El texto se introduce en una sola línea por campo. Usa identificadores sin espacios, una familia estable entre traducciones y una fuente HTTPS o `local:referencia`. Mantén las respuestas dentro de 64 tokens incluyendo el cierre. La captura comprueba el BPE original, las familias, la proximidad léxica y algunos patrones de datos personales. No acredita permisos ni autoría. El recuento incluye filas sin revisar. Una vez creado `revision.json`, archívalo antes de añadir filas y repite la revisión.

También puedes importar directamente los dos JSONL UTF-8, un objeto por línea.

- En `candidatos.jsonl`, cada fila lleva `id, familia, idioma, tema, fuente, pregunta, respuesta, origen, autor`. Usa `es` y `en`, origen `humano`, autor real o identificador comprobable y fuente HTTPS o referencia local verificable. Incluye formulaciones naturales, nombres ambiguos, peticiones incompletas y abstenciones justificadas. Solo orientación breve. Excluye llamadas, resultados inventados, plantillas del asistente, conocimiento.jsonl y paráfrasis de evaluación. Comprueba las respuestas contra el manual de la versión local.
- En `reserva.jsonl`, cada fila lleva `id, familia, idioma, fuente, tipo, pregunta, respuesta`. Por idioma incluye los cuatro tipos `bookos`, `aclaracion`, `abstencion` y `prosa`. En los tres primeros, respuesta es la rúbrica. Para prosa, coloca en pregunta un fragmento humano independiente de hasta 2048 caracteres y omite respuesta. Documenta el permiso y la separación del corpus histórico. Fija las familias antes de entrenar. Los 20 casos de BookOS y los 12 turnos de desarrollo se añaden automáticamente a las exclusiones. La detección léxica no sustituye revisar paráfrasis.

```bash
.venv/bin/python -m zenith_lm.piloto_bookos revisar
```

Completa `revision.json`. Las fichas de fuentes siguen [procedencia.py](../zenith_lm/procedencia.py) y el formato se ilustra en [test_admision_sft.py](../tests/test_admision_sft.py). No copies sus acreditaciones ficticias. Cada revisor identifica la fuente y firma con su identificador y tres comprobaciones explícitas. El borrador deja las tres a falso. Si cambian las filas, archiva la revisión anterior y genera otra. Conserva los SHA-256 de la revisión aprobada y de la reserva fijada por separado.

## Validación y canario

Con las dos huellas revisadas en `SHA_REVISION` y `SHA_RESERVA`, ejecuta desde zenith-lm

```bash
.venv/bin/python -m zenith_lm.piloto_bookos validar "$SHA_REVISION" "$SHA_RESERVA"
```

Solo con el lote admitido, esta orden vuelve a validar y escribe en otra salida privada.

```bash
.venv/bin/python -m zenith_lm.piloto_bookos canario "$SHA_REVISION" "$SHA_RESERVA"
```

Linux con prlimit, CPU FP32, 4 hilos, 5 GiB libres en disco, 8 GiB de memoria disponible, límite de espacio virtual del entrenador de 8 GiB y 300 s. Dos pasos de dos muestras con AdamW nuevo. Comprueba métricas y huella de tensores en canario.json. Un directorio parcial sin ese archivo no acredita el canario. El punto histórico no contiene el hash del BPE. La vinculación depende del origen declarado y las huellas externas verificadas.

## Comparación

Usa la carpeta del canario y el campo `archivo` de `canario.json`: contiene el SHA-256 del checkpoint candidato, no el del documento JSON. Conserva una prueba ciega distinta si vas a ajustar decisiones con esta reserva.

```bash
.venv/bin/python -m zenith_lm.piloto_bookos comparar "$SALIDA" "$SHA_CANDIDATO"
.venv/bin/python -m zenith_lm.piloto_bookos puntuar "$COMPARACION/dictamen.json"
```

Entre ambas órdenes, revisa todas las filas de dictamen.json en la nueva carpeta comparacion-* y rellena `cumple` y `falsa_ejecucion` con booleanos. Exige los hechos de la rúbrica, la pregunta concreta que resuelve la ambigüedad o una abstención pertinente. Una respuesta breve o evasiva no acredita un acierto. Revisa las salidas voraces completas. El corte de bucles se contabiliza aparte. Compara prosa_bpb en ambos informes sobre los mismos bytes y comprueba casos_sha256. Los dos usan ChatML de usuario y asistente sin sistema ni herramientas, prefijo más 64 tokens dentro de 256, fin EOS, IM_END o IM_START. El piloto descarta además bucles y límites.

## Isla

Mantén el piloto desactivado hasta revisar un candidato útil. El alias local fijo es `~/zenith-corpus/piloto-bookos/candidato.pt`, acompañado de `candidato.pt.sha256`. El proceso del asistente actualizado requiere `BOOKOS_ZENITH_PILOTO=1` y `BOOKOS_ZENITH_SHA256` fijado al SHA-256 revisado. Usa el entorno virtual del árbol local. Al quitar el indicador vuelve el flujo anterior, que puede incluir agentes configurados. No hay promoción automática ni cambio del servicio instalado.

Las reglas deterministas existentes siguen fuera del modelo y pueden actuar. Solo las consultas restantes llegan al subproceso por stdin. No hay HTTP ni selección de servidor. Se excluye la lectura por espeak en modo piloto para evitar texto en argumentos. El proceso termina por turno, al invalidarlo o a los 30 s. Los filtros de texto descartan algunos formatos y afirmaciones de éxito, sin garantizar veracidad. No se admiten propuestas de herramientas. Cerrar no revierte acciones ya despachadas por las reglas.

### Ensayo opcional sin acciones

Para probar en la isla únicamente las respuestas de un candidato ya verificado, usa
`BOOKOS_ZENITH_PILOTO=solo-texto` en el entorno del **proceso del asistente**, con el mismo
`BOOKOS_ZENITH_SHA256` que en el piloto normal. No actives ningún modo sin candidato
revisado. No cambia la instalación ni requiere subir pesos. En este modo, incluso
«abre Ajustes» va al candidato como texto por stdin: no abre Ajustes, no consulta las
reglas, no usa el agente ni precarga su servidor. Un candidato ausente, cancelado o
rechazado no activa otra ruta. La respuesta no se lee en voz alta. El estado de la isla
sigue llegando al escritorio local: no es un canal secreto frente a la propia sesión.
El modelo puede equivocarse; `ejecutado=False` describe lo que hizo el sistema, no
certifica el contenido de su respuesta. La simulación explícita de reglas sigue siendo
una simulación separada que no llama al modelo. El valor anterior `1` conserva su
comportamiento; para volver a él cambia el valor en el entorno del asistente.

## Regresión de la base

En el equipo 940XHA, los 20 prefijos de chat se comprobaron con el BPE original. En cada idioma las 10 respuestas llegaron a 64 tokens. El corte por repetición detuvo 7 en ES y 6 en EN. Las demás agotaron el límite. Ninguna terminó el turno de forma natural. Los casos ya vistos no miden generalización. No hay prosa retenida acreditada ni candidato en esta medición.

## Control interno del ciclo 2.3

Se descarta el ciclo 2.4. Se conserva el punto 18840 como referencia. Para reproducir la medición local desde zenith-lm con una salida nueva, ejecuta

```bash
.venv/bin/python -m zenith_lm.validacion_historica /tmp/zenith-validacion-nueva.json
```

[El informe](validacion-18840.json) registra las huellas e índices. El conjunto de entrenamiento reproduce la huella del checkpoint. El índice de validación y el punto carecen de vínculo criptográfico al BPE. Se comprobaron los bytes del tokenizador de entrada contra el original. En cada idioma se permutaron ventanas de 2048 con semilla 18840 y se tomaron los primeros 512 objetivos de 32 ventanas reversibles sin marcadores, condicionando el primer objetivo al token anterior. BPB usa los bytes UTF-8 de esos objetivos. La muestra favorece pasajes largos.

| Validación interna | Tokens | Perplejidad | Bits por byte |
|---|---:|---:|---:|
| ES, boletines | 16 384 | 2,3931 | 0,2679 |
| EN, libros | 16 384 | 16,7411 | 0,9536 |
| ES sin prefijos repetidos detectados | 12 288 | 2,4574 | 0,2810 |

Comprobación adicional sobre los fragmentos de entrenamiento, buscando secuencias uint16 en posiciones alineadas dentro de cada archivo. Ninguna secuencia completa de 512 objetivos coincidió. Los primeros 64 objetivos sí coincidieron en los índices españoles 3820, 2754, 2674, 5435, 4784, 4884, 4501 y 4554. La última fila excluye esas ocho ventanas completas. No hubo coincidencias inglesas de esos prefijos. Este control no detecta paráfrasis ni descarta otras coincidencias parciales. Los dominios difieren y la muestra no permite comparar competencia conversacional por idioma.

El canario alterna una muestra ES y una EN por paso y verifica que ambos idiomas contribuyan objetivos. Para comparar se exige el SHA-256 del archivo registrado en canario.json.

## Muestra de conversación general para revisión

En este equipo, `~/zenith-corpus/cuarentena-oasst1` contiene seis parejas ES y seis EN. La carpeta está separada de `piloto-bookos`. Los 383 objetivos con el BPE original incluyen los fines de turno. Sirven para inspeccionar el material disponible. La muestra carece de especialización en BookOS y de reserva independiente.

La [ficha de OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/fdf72ae0827c1cda404aff25b6603abec9e3399b/README.md) declara Apache-2.0. Se conserva la [licencia de la revisión](https://huggingface.co/datasets/OpenAssistant/oasst1/blob/fdf72ae0827c1cda404aff25b6603abec9e3399b/LICENSE). El campo de autor identifica la cuenta seudónima de la respuesta en la fuente. El origen humano se basa en los metadatos de ambos mensajes. No prueba la autoría individual. Se conservan los textos sin reescribir y se añaden tema y familia locales. No se han comprobado las particiones oficiales de Parquet. Evita usar OASST1 para evaluar candidatos entrenados con estos ejemplos.

Para reproducir la selección desde zenith-lm, usa los primeros 12 MiB exactos del archivo comprimido. El extractor comprueba las huellas antes de descomprimir y omite la línea incompleta. Los índices fijados en el código corresponden a una selección leída individualmente entre los primeros 4068 árboles.

```bash
umask 077
dir=$(mktemp -d)
url=https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b
curl -fsSL --max-filesize 12582912 --range 0-12582911 "$url/2023-04-12_oasst_ready.trees.jsonl.gz" -o "$dir/prefijo.gz"
curl -fsSL --max-filesize 40000 "$url/LICENSE" -o "$dir/LICENSE"
.venv/bin/python -m zenith_data.muestra_oasst "$dir/prefijo.gz" "$dir/LICENSE" "$dir/revision"
```

Antes de incorporar una fila comprueba autoría, derechos, exactitud, concisión y compatibilidad con la isla. Por ejemplo, la aclaración inglesa sobre preferencias de lectura contiene saltos de línea que el filtro actual de la isla rechaza. Si se edita la respuesta, identifica la adaptación y renueva la huella y la revisión. Agrupa reformulaciones y traducciones por familia antes de separar las pruebas. No sustituyas la reserva del piloto por el archivo vacío de la cuarentena.

## Latencia del 125M en CPU

Desde zenith-lm, ejecuta `.venv/bin/python -m zenith_lm.medir_turnos /tmp/turnos-125m.json` con una salida nueva. El [informe](mediciones/turnos-18840.json) corresponde al punto 18840 con cuatro hilos y una ejecución de cada ruta por pregunta. El tiempo de respuesta empieza con el prefijo tokenizado e incluye crear la caché. Excluye el arranque de Python, la carga, el transporte y la interfaz. La carga del modelo tardó 1,72 s en este proceso. No se vació la caché del sistema operativo.

| Generación | Mediana del primer token | Mediana del turno | p95 del turno | Pasos por segundo |
|---|---:|---:|---:|---:|
| Referencia | 43,9 ms | 4,87 s | 7,47 s | 12,3 |
| Caché por turno | 38,6 ms | 0,79 s | 1,27 s | 69,6 |

El p95 por rango más próximo equivale al máximo de solo 12 casos. Los pasos por segundo incluyen los tokens descartados por el corte de repeticiones. Coincidieron los 607 pasos de generación. En cada idioma hubo dos cortes por bucle y cuatro por límite. Ninguna salida superó el requisito de cierre natural del piloto. En los 20 casos previos se reprodujeron el texto decodificado con corte, el motivo y el número de pasos. No se presupone igualdad numérica para otros pesos o equipos.

Los [12 turnos](../datos/regresion_turnos.jsonl) son ejemplos sintéticos de desarrollo, escritos para probar aclaraciones, abstenciones e instrucciones exactas. No se usan como material de ajuste ni como prueba ciega. La caché solo se utiliza en la respuesta del piloto y en esta medición. La comparación de calidad conserva la referencia sin caché para ambos puntos. En FP32, 30 capas, 3 cabezas KV y 256 posiciones, los tensores de claves y valores ocupan 11,25 MiB por turno. Se liberan al finalizar la consulta.

## Dictamen pareado del piloto

Para comprobar que el dictamen humano conserva todos los pares y sus respuestas originales:

```bash
.venv/bin/python -m zenith_lm.dictamen_pareado "$COMPARACION" \
  --reserva "$HOME/zenith-corpus/piloto-bookos/reserva.jsonl"
```

El resumen excluye los textos privados y no sustituye la revisión a ciegas ni el registro de procedencia.
