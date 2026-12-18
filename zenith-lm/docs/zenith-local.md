# Zenith local: comparar bucles y consultar BookOS

En tu portátil, si conservas las rutas originales y el entorno virtual local:

```bash
cd "$HOME/Descargas/BookOS/bookos-ai"
bash zenith-lm/zenith-local.sh
```

Ese comando toma `~/Descargas/punto-00018840.pt`,
`~/zenith-corpus/salida/tok/tokenizer.json` y el reservado BookOS
`~/Descargas/zenith-bookos-v1/casos-evaluacion.jsonl`. Usa
`zenith-lm/.venv/bin/python`; ajusta con `--punto`, `--tokenizador`, `--casos`
o `--python` si cambian las rutas. Hace falta descomprimir el kit si solo
tienes su ZIP. Los archivos `.sha256` originales deben estar al lado del
punto y el tokenizador. No inventes la huella ni uses un tokenizador parecido:
un BPE del mismo tamaño no garantiza los mismos tokens.

- Para validar **solo rutas y formato de las huellas** sin cargar pesos ni
  crear informes: `bash zenith-lm/zenith-local.sh --comprobar`. Cuando
  compares de verdad, el evaluador verifica las huellas contra los bytes.
- El informe privado `decodificacion-bookos.json` compara los mismos pesos y
  entradas en CPU con generación voraz base y con protección de bucles. Una
  generación más corta puede indicar un corte, no una respuesta correcta.
  Revisa calidad por caso. El comando no entrena, no cambia los pesos ni
  ejecuta herramientas. Empieza con 64 tokens y 4 hilos; para una comprobación
  rápida del recorrido usa `--nuevos 8 --hilos 1`, sin interpretarla como
  medición representativa de bucles o calidad.
- `--casos-neutrales /ruta/al/reservado.jsonl` añade una **segunda** evaluación
  general, con salida `evaluacion-neutral.json`. Usa material neutral ya
  preparado y comprobado, ajeno tanto al entrenamiento como al reservado
  BookOS. No se inventa ni descarga ese conjunto; si no lo eliges, se omite.
- Cada intento de evaluación crea una carpeta privada distinta bajo
  `${XDG_STATE_HOME:-$HOME/.local/state}/zenith/evaluaciones/` (cambiable con
  `--salidas`). Las rutas aparecen en la terminal. Si una pasada falla, el
  comando termina con error y no sustituye informes anteriores. Los informes
  pueden contener las preguntas y respuestas; no los subas ni compartas
  inadvertidamente.
- Para una respuesta documental, no hace falta el checkpoint, el BPE ni el
  reservado de evaluación. Lee `conocimiento.jsonl` del kit descargado y cita
  la revisión que contiene. No inspecciona el BookOS de tu equipo:

```bash
bash zenith-lm/zenith-local.sh consulta '¿Cómo compruebo las pantallas que detecta BookOS?'
```

Opciones para esta vía: `--conocimiento`, `--idioma es|en`, `--revision`
y `--python`, antes de la pregunta. Ambos subcomandos funcionan desde cualquier
directorio si invocas el script por ruta absoluta. No uses sudo ni se necesita Colab.
