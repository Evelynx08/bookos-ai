# Zenith, el asistente de BookOS

Primera integración de voz y acciones para la sesión BookOS. Una pulsación de
`Meta+Alt+A` abre el panel y empieza a grabar; la siguiente detiene el audio,
lo transcribe y ejecuta la orden admitida. Se puede anteponer su nombre
(«Zenith, …»; también vale lo que Whisper oiga, «cenit»).

## Nombre personal y activación con tu voz

La configuración está en **Ajustes → Asistente de voz**. El primer `Meta+Alt+A`
lleva allí, igual que `bookos-assistant --configurar`, porque este proceso no
abre ventanas. Pregunta cómo quieres llamarlo (Zenith, Jarvis, Paco, GPT u otro
nombre) y registra tu voz diciendo la llamada tres veces («Oye Paco», «Okey
Paco», «Oye Paco»). Como en Siri o Voice Match, el perfil compara las mismas
palabras que oirá al escuchar. Cada toma comprueba que coincide con las demás y
que el reconocedor entiende el nombre; se puede repetir cualquiera o cancelar.

El interruptor **Activar por voz** habilita la escucha en segundo plano. Solo
se enciende al pulsarlo y con un perfil válido. Acepta «Oye Paco, abre Firefox»
y «Okey Paco, abre Firefox», usando tu nombre elegido. También puedes decir solo
«Oye Paco»: abre la isla y espera hasta seis segundos para la petición, cuya voz
se vuelve a verificar. Sin el interruptor, el atajo sigue funcionando.

El asistente es el dueño del perfil. Ajustes habla con él por el bus de sesión
(`org.bookos.Assistant`, `/org/bookos/Assistant`): cada método devuelve el estado
en JSON, y la señal `StateChanged` avisa de los cambios. Para mirarlo a mano:

```bash
busctl --user call org.bookos.Assistant /org/bookos/Assistant org.bookos.Assistant GetState
```

La configuración prepara **TiTaNet Small de NVIDIA**, exportado a ONNX por
sherpa (40,3 MB, huella SHA-256 fijada). Reutiliza sherpa-onnx 1.13.8 y, si
falta, instala esa dependencia opcional en el directorio privado de runtimes
del asistente. No cambia los paquetes globales ni descarga Nemotron para
esta función. Hace falta conexión durante esa preparación inicial; después,
el modelo y la verificación funcionan sin conexión.

El perfil vive en `~/.config/bookos-assistant/identidad.json`, con permisos
0600. Contiene el nombre y tres vectores de voz, no las grabaciones. Respeta
`XDG_CONFIG_HOME` y `XDG_DATA_HOME`. El audio temporal de registro y
transcripción se borra al terminar cada trabajo, también si falla.

La espera usa Silero para delimitar frases y verifica la voz de la llamada (sus
primeros 1,8 s) **antes** de transcribirla con Whisper (o con
`BOOKOS_STT_COMMAND`, si se ha configurado). La llamada debe estar al principio
y contener el nombre completo: mencionar al asistente dentro de una conversación
no activa una orden. La petición que llega en los seis segundos siguientes a una
llamada verificada no se vuelve a verificar, y las órdenes del atajo tampoco:
pulsar la tecla ya dice que estás delante.

La escucha se pausa durante la configuración, los turnos manuales, la
ejecución y la respuesta hablada. No quita el silencio del micrófono: al
silenciarlo se cierra la captura de fondo, con sondeo de un segundo. La
espera conserva como máximo una frase de doce segundos, un preámbulo de
300 ms y una frase pendiente de reconocimiento; descarta conversaciones
largas en vez de dividirlas en posibles órdenes.

Esta primera versión usa reconocimiento de frases, no un detector ligero
de palabras de activación. Espera 700 ms de silencio para procesar la llamada;
su consumo y latencia con el micrófono real están pendientes de medir.
La verificación es probabilística, no distingue una grabación de tu voz de
tu voz en directo. Hace falta validar sus errores con tu voz, el micrófono
y otras personas antes de considerarla fiable en tu entorno.

Pruebas y procedencia: [validación de identidad y activación](docs/activacion-personal-2026-11-05.md).
Tras instalar estos cambios hay que reiniciar `bookos-assistant.service` para
que el servicio publique `org.bookos.Assistant`.

## Qué sabe hacer

| Orden | Cómo lo hace |
| --- | --- |
| «Sube / baja el brillo», «brillo al 50», «brillo al máximo» | `SetBrightness` de logind. No baja del 5 %: a 0 no se vería para volver a subirlo |
| «Activa / quita el no molestar» | `org.bookos.Desktop.SetDoNotDisturb` del compositor |
| «Recuérdame llamar a mamá en 10 minutos», «…a las 17:30» | Temporizador transitorio de `systemd-run --user` y `notify-send`. No sobrevive a cerrar la sesión |
| «Abre Firefox», «entra en YouTube», una URL | Como antes |

El nombre interno sigue siendo `bookos-assistant` (servicio, socket, instalador):
cambiarlo rompería las instalaciones existentes sin aportar nada.

## Agente con modelo local (opcional)

Si ninguna regla reconoce la orden, Zenith la pasa a un modelo con tool calling
servido por Zenith Inference (antes Aster) o cualquier servidor compatible con OpenAI. Además de las
acciones de arriba, el modelo puede cambiar el volumen o silenciarlo, encender
y apagar wifi, bluetooth y modo avión (`nmcli`, `bluetoothctl`) y elegir el
perfil de energía (`powerprofilesctl`). Sin servidor todo funciona como antes.

```bash
BOOKOS_LLM_URL=http://127.0.0.1:1235/v1   # por defecto
BOOKOS_LLM_MODEL=...                      # por defecto, el primero que liste /models
BOOKOS_LLM_PRELOAD=0                      # opcional: evita precargar el modelo al empezar a hablar
```

- **Privacidad.** Zenith no consulta internet. No busca ni lee páginas: lo que
  dices no sale del equipo. «Abre la web de Apple» abre `https://www.apple.com`
  en tu navegador con la dirección que conoce el modelo; si se equivoca, lo ves
  tú en la pestaña, no lo descarga él.
- **Lo que hace el modelo, lo comprueba el programa.** Cada llamada se valida
  contra su esquema antes de ejecutarse: tipos exactos (`"false"` no es un
  booleano), argumentos obligatorios y valores permitidos. Las acciones válidas
  de un mensaje estructurado se ejecutan una vez cada una. No se actúa si el
  modelo mezcla texto y llamadas en un mismo mensaje. El modelo puede corregir
  argumentos inválidos de la misma herramienta una vez, solo si aún no se ha
  despachado ninguna acción. El resultado de un ejecutor se comunica al usuario,
  no al modelo: si falla, no se reintenta automáticamente.
- **Simulación local.** Para ver qué regla reconocería una orden sin ejecutarla,
  usa `PYTHONPATH=assistant python3 -m bookos_assistant.simular "pon el volumen al 40"`
  desde la raíz. No consulta motores ni agentes externos, no lee el estado que
  consultaría la acción y no crea recordatorios, abre aplicaciones ni cambia
  ajustes. No evalúa cómo interpretaría la orden el modelo.
- **Banco de pruebas.** `evaluar_modelo.py <url/v1>` mide la primera llamada a
  herramienta sobre órdenes fijas, sin ejecutar ninguna acción.

## Desarrollo

```bash
cd assistant
PYTHONPATH=. python3 -m bookos_assistant.main
```

También acepta texto. Esta ruta permite probar las acciones aunque todavía no
haya un motor de voz instalado.

El reconocimiento usa `faster-whisper` con el modelo `small` por defecto. Se
puede sustituir sin cambiar la interfaz:

```bash
BOOKOS_STT_COMMAND='mi-stt --archivo {audio}' ./bookos-assistant
```

El comando debe escribir únicamente la transcripción en stdout. Para conectar
un modelo de acciones externo, `BOOKOS_AGENT_COMMAND` recibe `{texto}` y debe
devolver JSON con `{"tipo":"url","valor":"https://..."}`,
`{"tipo":"aplicacion","valor":"firefox"}` o `{"mensaje":"..."}`.

Las acciones integradas no ejecutan texto como shell. Admiten aplicaciones
instaladas, URL HTTP/HTTPS y destinos conocidos como la instancia genérica del
Institut Cendrassos.

PipeWire elige automáticamente la fuente marcada como predeterminada. Si está
silenciada, el asistente la activa con WirePlumber. Para
cambiar qué entrada es la predeterminada:

```bash
wpctl status
wpctl set-default ID_DE_LA_FUENTE
```

En una instalación de desarrollo, el motor local se instala con:

```bash
python3 -m pip install --user faster-whisper
```

El modelo configurado con `BOOKOS_WHISPER_MODEL` debe existir como directorio
local o en la caché de Hugging Face. Zenith no descarga modelos al arrancar.
La precarga de Whisper sucede en segundo plano al iniciar el servicio, para
evitar cargarlo después de terminar de hablar.

## Latencia de voz

El reconocimiento continuo local utiliza **Nemotron 3.5 ASR Streaming int8 y
sherpa-onnx 1.13.8**, el motor integrado por OpenWhispr. La isla recibe texto
provisional mientras se habla. Al cerrar la frase, Zenith vacía el audio
pendiente, confirma el resultado y entonces ejecuta la orden; un parcial
nunca inicia una acción. Captura, VAD y reconocimiento trabajan separados.

Para prepararlo en una instalación de usuario:

```bash
python3 preparar-voz.py
systemctl --user restart bookos-assistant.service
```

Esto añade el runtime a `~/.local/share/bookos-assistant/runtime-voz/1.13.8`,
descarga y verifica el modelo (475 MB comprimidos), y escribe
`~/.config/bookos-assistant/voz.env`. No modifica los paquetes globales de
Python. También acepta `--archivo-modelo RUTA` para reutilizar el archivo
oficial ya descargado: se verifica la misma SHA-256.

El servicio lee ese archivo mediante `EnvironmentFile`; una instalación
antigua del servicio debe actualizarse para leerlo. En desarrollo se pueden
definir directamente `BOOKOS_MOTOR_VOZ=nemotron`, `BOOKOS_MODELO_VOZ` y
`BOOKOS_RUNTIME_VOZ`. El idioma del flujo está fijado a `es-ES`. Para volver al
reconocedor anterior, cambia `BOOKOS_MOTOR_VOZ=whisper` y reinicia el servicio.
`BOOKOS_STT_COMMAND` conserva prioridad sobre ambos motores.

Whisper se mantiene preparado como respaldo si Nemotron falla o devuelve
vacío. Este respaldo consume memoria adicional y puede añadir otra pasada de
reconocimiento. Las pruebas sintéticas cortas necesitaron ese respaldo; no se
presupone una mejora de precisión o latencia para todas las voces.

Detalles y medidas: [integración del reconocimiento continuo](docs/reconocimiento-continuo-2026-10-30.md).

La captura recibe PCM de PipeWire en memoria, con latencia solicitada de 40 ms.
Silero, incluido en `faster-whisper`, distingue voz de ruido durante la captura.
Solo los bloques nuevos renuevan el plazo: tras 700 ms sin voz se cierra la
frase. Mantener la tecla pulsada permite pausas hasta soltarla, con un máximo
de un minuto. El cierre y la transcripción se ejecutan fuera del hilo de la
interfaz. Los WAV de cada turno tienen un directorio privado y se borran al
terminar, incluso cuando falla el reconocimiento.

Whisper conserva `small`, CPU int8, cuatro hilos y cinco alternativas. Se evita
el fallback de seis temperaturas: una transcripción con confianza media
ponderada inferior a -1 pide repetir la orden. Esto reduce los reintentos de
audio dudoso; su precisión con voz natural todavía necesita validación.

Al comenzar a escuchar, Zenith pide a Zenith Inference `POST /api/load` en segundo
plano. Así solapa la carga del modelo con la frase. Puede cargar el modelo
aunque la orden termine resolviéndose por una regla local; el motor aplica su TTL
de inactividad. `BOOKOS_LLM_PRELOAD=0` desactiva esta precarga.

Las trazas separan detección de fin de voz, cierre de captura, transcripción,
pasos del agente y acción, sin escribir el audio ni las palabras reconocidas:

```bash
journalctl --user -u bookos-assistant.service -f
```

Mediciones y límites de las pruebas: [informe de rendimiento](docs/rendimiento-zenith-2026-10-30.md).

## Instalación

```bash
sudo ./install.sh
systemctl --user enable --now bookos-assistant.service
```

El servicio queda oculto hasta que lo activa el atajo del compositor. El motor
de voz es opcional para arrancar; sin él, la entrada escrita sigue funcionando.
La elección entre respuesta por texto o voz se conserva entre sesiones.
