# Reconocimiento continuo local integrado en Zenith

Fecha: 30 de octubre de 2026. Motor: Nemotron 3.5 ASR Streaming 0.6B int8,
exportación de 560 ms del 11 de junio de 2026. Runtime: sherpa-onnx 1.13.8,
la versión fijada por OpenWhispr 1.11.0 en su revisión
`b9e9ebefac4b961456c269164a93ddfdd53438b9`.

## Integración

Se reutilizan el motor y la exportación local que integra OpenWhispr, sin
añadir su aplicación Electron. La instalación del runtime es privada y el
modelo se verifica con la SHA-256 publicada por el distribuidor:
`c6bf5e0df765f9d5b43bc9e0536d4b4b3e7d40bdf5ecf13e45f134c51c05ae3a`.

La captura PCM sigue funcionando con PipeWire a 16 kHz mono. Cada bloque nuevo
alimenta al VAD y se encola para un hilo de reconocimiento separado. Una
inferencia lenta no detiene la captura ni renueva artificialmente el plazo de
silencio. El modelo permanece cargado y cada turno utiliza su propio flujo;
los turnos no comparten audio ni texto.

Los parciales actualizan el título de la isla manteniendo su fase de escucha
o de burbuja minimizada. Al finalizar se muestra «Confirmando…» y se procesa
el audio pendiente, incluido el relleno final de la exportación. Solo el
resultado confirmado llega al intérprete de órdenes. Cancelar invalida el
turno y detiene el consumo de audio del reconocedor.

Whisper small sigue precargado: se usa si el motor continuo falla, agota su
plazo de cierre o devuelve texto vacío. Si se cancela el turno, no se inicia
el respaldo. Los WAV temporales conservan las muestras para ese caso y se
borran al terminar. Las trazas no incluyen las palabras reconocidas.

Se fijan castellano `es-ES`, CPU y cuatro hilos. El encoder declara 128 bandas
de características y se configura esa dimensión explícitamente. No se está
utilizando la iGPU para este motor. La licencia de los pesos Nemotron es
OpenMDW-1.1; no se confunde con la licencia MIT de la aplicación OpenWhispr.

## Resultados medidos

Audio reproducido en tiempo real por un proceso sintético que sustituye a
PipeWire, VAD y reconocedores reales; acciones finales simuladas. No se ha
abierto el micrófono del usuario ni se han cambiado brillo o preferencias.

| Muestra | Primer parcial desde el inicio del audio | Fin de la voz → cierre | Fin de la voz → resultado simulado |
| --- | ---: | ---: | ---: |
| «No molestar», espeak-ng | Ninguno; entra Whisper | 0,808 s | 2,066 s |
| «Brillo», espeak-ng | Ninguno; entra Whisper | 0,783 s | 1,981 s |
| Castellano incluido con el modelo | 1,277 s | 0,709 s | 0,825 s |

Con el mismo audio y Whisper como único motor, la muestra distribuida tardó
1,704 s desde el final de voz; las órdenes cortas tardaron 2,159 y 1,829 s.
Son ensayos individuales, con variación del temporizador y de la carga del
equipo: no constituyen percentiles ni una comparación general de precisión.
Los resultados originales se conservan en `mediciones-continuo-2026-10-30.json`.

En la muestra distribuida con el modelo, las inferencias consumieron 0,713 s
durante 5,88 s de captura y el cierre del reconocedor tardó 0,113 s. No hubo
una cola creciente. Esa muestra no constituye una evaluación de precisión
con la voz del usuario.

Las cinco frases espeak del corpus previo devolvieron vacío en la prueba
directa del modelo. La misma salida vacía se reprodujo con el ejecutable
nativo oficial de sherpa, por lo que no se disimuló como un error del enlace
Python. El respaldo conserva el comportamiento anterior para esos casos,
con un pequeño coste adicional de cierre.

## Preparación y configuración

`python3 preparar-voz.py` prepara los paquetes fijados en
`requirements-streaming.txt`, el modelo y `~/.config/bookos-assistant/voz.env`.
Solo descarga durante esa preparación explícita. El servicio no descarga
paquetes o modelos mientras escucha. El archivo de entorno selecciona:

```ini
BOOKOS_MOTOR_VOZ=nemotron
BOOKOS_MODELO_VOZ=/home/eve/.local/share/bookos-assistant/modelos/nemotron-3.5
BOOKOS_RUNTIME_VOZ=/home/eve/.local/share/bookos-assistant/runtime-voz/1.13.8
```

El instalador de usuario no requiere administración. El servicio distribuido
lee este archivo opcional; la unidad antigua de esta máquina recibe la misma
línea mediante su ajuste de usuario. Para volver a Whisper, se cambia el
primer valor a `whisper` y se reinicia `bookos-assistant.service`.

## Verificación y límites

Las **75 pruebas** pasan sobre los archivos finales del proyecto y la unidad
systemd pasa `systemd-analyze --user verify`. El cliente `--background`
conecta a la misma instancia sin iniciar otra captura. El servicio está
activo con `BOOKOS_MOTOR_VOZ=nemotron` y el runtime privado cargado.

La precarga real del servicio tardó 1,949 s para Nemotron y 3,311 s en total,
incluyendo Whisper de respaldo y VAD. Con ambos modelos preparados se midió
RSS de 1601508 KiB, aproximadamente **1,53 GiB**. Es más memoria que los
~609 MiB del servicio anterior: se conserva el segundo modelo para que un
fallo del motor continuo no obligue a cargar Whisper después de hablar.


Las pruebas comprueban texto provisional antes del cierre, consumo ordenado
de todas las muestras, relleno final, aislamiento de turnos, cancelación,
fallos y respaldo, y que una inferencia bloqueada no frena el VAD. También
comprueban que publicar parciales no ejecuta acciones ni reabre una burbuja
minimizada.

Se renderizaron y revisaron las vistas de la isla sin texto y con texto de
escucha en los temas claro y oscuro mediante el ejemplo nativo `actividad`.
La publicación real por D-Bus se comprobó con el identificador permitido
`com.bookos.assistant`. La captura del portal no mostró la píldora en esta
sesión, por lo que esa captura no se presenta como verificación visual del
texto en el escritorio activo. No se cambió su diseño ni su configuración.

Queda validar precisión y sensación de pausa con voz natural, acentos,
micrófono y ruido reales. No se promete que Nemotron reconozca mejor que
Whisper para cualquier voz. Sigue siendo necesario cerrar la frase antes de
ejecutar una orden, porque una corrección o una negación cambia su sentido.

El emisor antiguo instalado en `/usr/bin/bookos-assistant` sigue sin conocer
`--mantener`/`--soltar`: actualizarlo requiere administración. La pulsación
normal y la detección automática usan el servicio actualizado. No se ha
recompilado ni reiniciado el compositor en esta integración.

## Referencias

- [Registro de motores de OpenWhispr](https://github.com/OpenWhispr/openwhispr/blob/b9e9ebefac4b961456c269164a93ddfdd53438b9/src/models/modelRegistryData.json).
- [Versión de sherpa que fija OpenWhispr](https://github.com/OpenWhispr/openwhispr/blob/b9e9ebefac4b961456c269164a93ddfdd53438b9/scripts/download-sherpa-onnx.js).
- [API de reconocimiento continuo de sherpa 1.13.8](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/sherpa-onnx/python/sherpa_onnx/online_recognizer.py).
- [Modelo y licencia originales de NVIDIA](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b).
