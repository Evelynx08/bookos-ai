# Revisión de latencia de Zenith — 30 de octubre de 2026

El servicio activo usa el proyecto `bookos-ai/assistant`, Whisper `small` en
CPU y Aster en `localhost:1235`. Se revisaron captura, fin de frase,
transcripción, interpretación de órdenes y puesta en marcha. No se leyó código
descompilado ni se instaló ninguna dependencia o modelo.

## Qué explicaba la espera

El usuario observaba 4–5 s hasta detectar silencio, unos 3 s transcribiendo y
unos 2 s ejecutando. Es una observación de uso, no una medida instrumentada de
esta sesión.

- El detector anterior releía los últimos 3200 bytes de un WAV en crecimiento.
  Si no había llegado audio nuevo, contaba otra vez el mismo bloque de voz.
  La reproducción con un archivo inmóvil confirmó este fallo; una simulación
  con tres segundos de bloque repetido terminó a los cuatro segundos. No se
  midió cuántos bloques retenía PipeWire con el micrófono real.
- El RMS trataba cualquier ruido superior a 700 como voz. El VAD de Whisper
  solo se aplicaba después de finalizar la grabación; sus dos segundos de
  silencio predeterminados no explicaban el retraso previo de la interfaz.
- `Grabador.detener()` esperaba el cierre del proceso en el hilo de interfaz,
  con un límite anterior de tres segundos, antes de publicar «Transcribiendo».
- Whisper se cargaba tras acabar la primera frase. Su fallback podía probar
  seis temperaturas para una frase dudosa, aunque no llegara a recuperarla.
- La instancia activa era una copia antigua en `/usr`, cuyo agente apuntaba
  al puerto 1234. Ese puerto rechazaba conexiones; Aster estaba en el 1235.
- «Abre los ajustes» se interpretaba como aplicación `los`, y «Abre Firefox.»
  conservaba el punto final. Estos eran errores del parser, no del modelo.

## Cambios aplicados

1. PipeWire entrega PCM mono de 16 bits a 16 kHz por stdout, con latencia
   solicitada de 40 ms. Un hilo consume muestras nuevas y calcula niveles.
2. Silero ya incluido en `faster-whisper` detecta voz durante la captura. Una
   cola entrega a Qt únicamente bloques nuevos. El cierre usa 700 ms sin voz
   y un temporizador de 100 ms. El modo de mantener la tecla conserva sus
   pausas hasta soltarla, con un límite de un minuto.
3. Cierre y transcripción suceden en segundo plano. Las publicaciones D-Bus
   son asíncronas. Una captura que termina inesperadamente se rechaza, incluso
   si ya había entregado suficientes muestras para construir un WAV.
4. Whisper se precarga al arrancar el servicio. Conserva `small`, CPU int8,
   cuatro hilos y `beam_size=5`. Usa temperatura cero y no genera marcas de
   tiempo. Una confianza media ponderada por tokens inferior a −1 pide
   repetir la orden. No hay descarga automática de modelos.
5. Se corrigen artículos, descriptor «navegador» y puntuación final de las
   órdenes. El lanzador del proyecto respeta `BOOKOS_ASSISTANT_LIB` antes de
   las instalaciones del sistema.
6. Aster admite `POST /api/load`: carga el modelo sin generar texto y respeta
   su TTL. Zenith lo pide al empezar a escuchar para solapar la carga con la
   frase. `BOOKOS_LLM_PRELOAD=0` evita esta reserva si se prefiere ahorrar RAM.
7. Cada turno usa un directorio temporal privado. Se borra al terminar el
   reconocimiento o al cancelar. Las trazas registran duraciones y confianza,
   sin palabras reconocidas ni audio.

## Mediciones

Equipo de esta sesión con iGPU Intel, driver `xe`, backend de Aster
`Vulkan0`. Python 3.14, faster-whisper 1.2.1 y CTranslate2 4.8.4. Las muestras
de voz se sintetizaron con espeak-ng y se remuestrearon a 16 kHz; no son voz
humana ni una evaluación de tasa de error de palabras.

| Prueba | Resultado | Qué se ejecutó |
| --- | ---: | --- |
| Modelo de voz preparado en el servicio activo | 1,118 s | Carga real desde la caché, durante el arranque |
| Silero, bloques de 40/100 ms | mediana 1,85–1,88 ms; p95 <1,96 ms | ONNX real, audio sintético |
| Cola del VAD después del último sonido de voz | 19–99 ms | Dos frases sintéticas |
| Ruido blanco y tono de 160 Hz, RMS 500/1000; silencio | 0 bloques marcados como voz | 40 y 100 ms por bloque; ambiente controlado |
| Fin del sonido → cierre, «no molestar» | 0,814 s | PCM enviado en tiempo real, temporizador Qt y Silero reales |
| Fin del sonido → cierre, «brillo» | 0,766 s | Misma cadena |
| Cierre del grabador sintético | 0,004 s | Proceso Python que emite PCM, no captura de micrófono |
| Transcripción nueva de esas dos frases | 1,071 / 1,065 s | Whisper real con cinco alternativas |
| Fin del sonido → resultado de acción simulada | 1,892 / 1,838 s | Cadena completa; no se cambió brillo ni No molestar |
| Aster, carga en frío | 1,362 s | `POST /api/load` real |
| Aster, modelo ya cargado | 0,001 s | `POST /api/load` real |
| Agente con herramienta y confirmación | 1,374 s | Aster real, apertura de Firefox simulada |
| Primera llamada del agente / confirmación | 0,937 / 0,433 s | Modelo ya cargado; incluye sus peticiones HTTP |

Comparación de perfiles STT sobre el mismo corpus sintético:

| Perfil | Mediana | Observación |
| --- | ---: | --- |
| small int8, cuatro hilos, beam 5, configuración anterior | 1,176 s | Diez transcripciones; una frase difícil llega a ~4 s |
| beam 1, cuatro hilos | 1,041 s | Confunde «no molestar» con «normalizar»; descartado |
| beam 1, ocho hilos | 1,690 s | Seis transcripciones; no mejora en esta máquina |
| beam 5, cuatro hilos, temperatura 0, sin timestamps | 1,049 s | Diez transcripciones; la frase dudosa ahora se rechaza |

La frase difícil del navegador no se recuperaba con seis temperaturas. El
perfil nuevo evita gastar esos reintentos y rechaza su baja confianza. No
demuestra que temperatura cero mejore la precisión con voz natural.

Memoria después de la precarga, sin captura activa:

| Componente | Memoria observada |
| --- | ---: |
| Zenith con Whisper small preparado | RSS 623632 KiB, ~609 MiB |
| Supervisor Aster | RSS 4492 KiB, ~4,4 MiB |
| Proceso del backend de Aster después de inferir | RSS 329140 KiB, ~321 MiB |
| Reserva del backend declarada por el driver xe | `drm-total-system` 2134692 KiB, ~2,04 GiB; GTT 1136 KiB |

La memoria de GPU es memoria del sistema compartida en esta iGPU. Los
contadores del driver y el RSS no deben sumarse como si fueran partidas
independientes. La precarga del agente puede reservar su modelo aunque la
orden acabe resolviéndose por una regla local; el TTL de Aster es de 300 s.

## Validación y estado de instalación

Las 59 pruebas de Zenith pasan sobre los archivos finales. Cubren PCM
fragmentado, cola consumida una vez, WAV exacto, cancelación con recogida de
un proceso real, errores de captura, VAD, rechazo por confianza, cierre fuera
del hilo de interfaz, respuestas de turnos cancelados, parser, prioridad del
lanzador y flujos de herramientas con servidores HTTP de prueba.

Aster pasa sus diez pruebas, `cargo fmt --check` y Clippy con advertencias
como errores. Se compiló un binario release sin red y se activó. También se
comprobó una llamada D-Bus asíncrona real de solo lectura.

El servicio `bookos-assistant.service` está habilitado para la sesión BookOS.
Su ajuste de usuario está en
`~/.config/systemd/user/bookos-assistant.service.d/20-codigo-local.conf` y
ejecuta `python3 -m bookos_assistant.main --background` desde el proyecto. La
instancia antigua identificada se cerró sin interrumpir una captura.

La copia global de `/usr/bin/bookos-assistant` y su biblioteca siguen siendo
antiguas: requieren permisos de administración. El atajo de pulsación normal
envía el mismo `toggle` que entiende el servicio nuevo, pero el emisor antiguo
no conoce `--mantener`/`--soltar`. Para completar esos gestos debe actualizarse
el paquete global; no se sustituyó ni se reinició el compositor.

## Fuera de esta validación

- Voz natural, acentos, distancia al micrófono, ventiladores y pausas reales.
  Los 700 ms necesitan validación de uso; no garantizan ausencia de cortes.
- Tiempo real de salida de `pw-record`: el ensayo completo sustituye la fuente
  de audio por un proceso sintético. La latencia solicitada de 40 ms tampoco
  es una medida del retardo físico del micrófono.
- Arranque visible de aplicaciones y acciones del sistema: se simularon para
  no abrir ventanas ni cambiar preferencias durante las pruebas. Su tiempo
  no está incluido en los ~1,85 s de la cadena sintética.
- Whisper en GPU: sigue en CPU. No se ha comparado un modelo equivalente con
  OpenVINO sobre esta Arc; Aster sí utiliza Vulkan para el modelo de acciones.
- Cancelar invalida las respuestas de turnos anteriores, pero no interrumpe
  una petición HTTP o una herramienta que ya se esté ejecutando. Ese límite
  previo no se ha ampliado en esta revisión de latencia.

Los resultados numéricos se conservan en
`mediciones-zenith-2026-10-30.json`. Los scripts y muestras sintéticas de esta
sesión están en `/tmp/zenith-audio-*` y
`/tmp/zenith-revision-20261030/medir-cadena.py`; se perderán al limpiar `/tmp`.
Las copias previas a la aplicación están en
`/tmp/zenith-revision-20261030/original`.
