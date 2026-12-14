# Transcripción durante la escucha y evaluación de OpenWhispr

Evaluación del 30 de octubre de 2026. Se consultó OpenWhispr 1.11.0,
revisión `b9e9ebefac4b961456c269164a93ddfdd53438b9`, mediante documentación y
fuentes públicas. No se ejecutó OpenWhispr, no se descargaron modelos y no se
instalaron dependencias. El servicio activo de Zenith no se ha modificado.

## Respuesta para Zenith

Sí puede escuchar y transcribir a la vez. Actualmente `Grabador` recoge PCM y
calcula VAD durante la captura, pero `isla._terminar_frase()` solo llama a
`transcribir()` después de detenerla. Por tanto, el segundo de reconocimiento
medido anteriormente queda entero después de la frase.

La arquitectura propuesta conserva dos consumidores del audio: VAD para
cerrar la frase y ASR continuo para producir texto provisional. Al finalizar,
se vacían las muestras pendientes, se confirma el texto y entonces se ejecuta
la orden. El texto provisional no debe disparar acciones: «abre Firefox, no,
abre los ajustes» puede cambiar la intención antes de terminar.

Whisper puede aproximar este comportamiento repitiendo inferencias sobre
ventanas solapadas. Eso requiere estabilizar y deduplicar los resultados;
no reutiliza automáticamente toda la inferencia anterior. Repetir una
transcripción que tarda ~1 s cada 200 ms podría acumular trabajo y retrasar el
resultado final. El ejemplo oficial de [whisper.cpp streaming](https://github.com/ggml-org/whisper.cpp/tree/master/examples/stream)
es precisamente una implementación con ventanas; no basta con arrancarlo en
otro hilo para convertir Whisper en un modelo de streaming nativo.

## Qué aporta OpenWhispr

OpenWhispr es una aplicación de escritorio Electron/React para dictado,
agente y notas, con [código MIT](https://github.com/OpenWhispr/openwhispr/blob/b9e9ebefac4b961456c269164a93ddfdd53438b9/LICENSE).
Sus motores locales principales son whisper.cpp y sherpa-onnx; no es un nuevo
modelo acústico por sí mismo. [Descripción oficial](https://github.com/OpenWhispr/openwhispr).

| Ruta | Castellano | Transcripción durante la captura | Interés para Zenith |
| --- | --- | --- | --- |
| Whisper mediante whisper.cpp | Sí, con modelo multilingüe | Ventanas e inferencias repetidas; acelerar con Vulkan no lo convierte en streaming nativo | Alternativa para medir uso de la iGPU Intel |
| Nemotron Speech Streaming EN 0.6B | No | Nativo | No sirve como opción principal en castellano |
| Nemotron 3.5 ASR Streaming 0.6B, ONNX int8 | Sí | Nativo; estado del reconocedor durante la sesión | Primer candidato de evaluación para reducir la espera final |
| Parakeet TDT v3 y Orukeet locales | Sí | El registro los trata como offline | Comparación posterior de precisión y velocidad, sin asumir streaming |

El [registro de modelos](https://github.com/OpenWhispr/openwhispr/blob/b9e9ebefac4b961456c269164a93ddfdd53438b9/src/models/modelRegistryData.json)
marca Nemotron 3.5 como `runtime: online`, incluye `es` y anuncia ~650 MB para
su exportación int8. Parakeet v3 carece de ese indicador y Orukeet lleva
`runtime: offline`. Son los datos de esta revisión concreta, no una garantía
para cualquier versión o exportación del modelo.

La [documentación local](https://docs.openwhispr.com/guides/local-models)
explica que Nemotron decodifica mientras se dicta y confirma al detenerse sin
una segunda pasada completa. El código lo respalda: el
[servidor sherpa](https://github.com/OpenWhispr/openwhispr/blob/b9e9ebefac4b961456c269164a93ddfdd53438b9/src/helpers/parakeetWsServer.js)
crea una sesión online y finaliza enviando la cola pendiente. Esa exportación
usa bloques del modelo de 560 ms y relleno final de 0,6 s de audio, que no
significa necesariamente una espera de 0,6 s de reloj: falta medir su coste.

La opción [Whisper local con GPU](https://github.com/OpenWhispr/openwhispr/blob/b9e9ebefac4b961456c269164a93ddfdd53438b9/LOCAL_WHISPER_SETUP.md)
admite Vulkan para Intel/AMD. Es una alternativa real a estudiar para esta
Arc, pero no se ha probado su rendimiento frente a faster-whisper CPU en este
equipo. Tampoco se debe asumir que sherpa-onnx utilizará esa misma ruta Vulkan.

El documento [Orukeet streaming](https://github.com/OpenWhispr/openwhispr/blob/b9e9ebefac4b961456c269164a93ddfdd53438b9/docs/orukeet-streaming.md)
describe otra ruta, de nube. Su transporte durante la grabación no demuestra
que el Orukeet local sea un modelo de streaming nativo.

## Recomendación

Conservar Zenith y probar primero Nemotron 3.5 int8 mediante un reconocedor
sherpa-onnx persistente, alimentado por el PCM actual y separado del VAD. Así
se evalúa la mejora que interesa —adelantar reconocimiento durante la frase—
sin incorporar el escritorio Electron de OpenWhispr. Sherpa-onnx tiene
[interfaces C y Rust](https://github.com/k2-fsa/sherpa-onnx), compatibles con
el objetivo posterior de un servicio propio en Rust.

Si ese ensayo no mejora la precisión o no procesa el audio más rápido que
su llegada, se mantiene Whisper actual. Whisper.cpp con Vulkan sería la
comparación siguiente para esta iGPU. La elección de un nuevo motor debe
basarse en el tiempo desde la última voz hasta el resultado final y en las
órdenes interpretadas correctamente, no solo en la primera palabra visible.

El objetivo es solapar parte del ~1,07 s de transcripción medido antes con la
captura. Seguirán existiendo el detector de fin de voz (~0,7 s configurados),
el vaciado final y el tiempo de acción. No se promete una latencia final
antes de ejecutar el ensayo.

## Lo que falta para la comparación ejecutable

No están disponibles en PATH `whisper-server`, `whisper-cli` ni el servidor
online de sherpa; tampoco está instalado el módulo Python `sherpa_onnx` ni
existe la caché habitual de modelos Whisper de OpenWhispr. Tener ONNX Runtime
instalado no equivale a disponer del decodificador completo de sherpa.

El ensayo requiere añadir el runtime y descargar la exportación del modelo
(~650 MB según el registro, más el runtime). Debe incluir voz natural, pausas,
ruido, nombres propios, negaciones y correcciones; medir tiempo final, error
de órdenes, CPU, memoria, consumo y ausencia de cola creciente durante una
frase larga. Las pruebas actuales de Zenith no validan este motor nuevo.

Las licencias del programa y de los pesos son independientes. El registro
identifica Orukeet con CC-BY-SA-4.0 y la
[ficha oficial de Nemotron 3.5](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
identifica sus pesos con OpenMDW-1.1. No se presupone MIT para los pesos por
estar integrados en una aplicación MIT.
