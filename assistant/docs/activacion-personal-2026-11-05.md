# Nombre y activación con perfil de voz

La primera apertura manual lleva a Ajustes → Asistente de voz, que pregunta el
nombre y registra tres frases. El servicio no abre ventanas ni empieza a capturar
sin haber completado el registro y pulsado el interruptor. Esa misma página
permite cambiar el nombre, repetir el registro y apagar la escucha de fondo.

## Implementación

- La interfaz vive en BookOS-Settings (`pages/asistente.js`), con sus tokens y
  su navegación. Aquí queda la máquina de estados (`configuracion.py`), publicada
  en D-Bus: Ajustes pinta el JSON que devuelve. Si Ajustes muere a mitad de una
  toma, el asistente lo ve en el bus, cierra el micrófono y reanuda la escucha.
- El perfil contiene tres vectores normalizados de 192 componentes y la
  identidad del modelo. Se guarda con sustitución atómica y permisos 0600.
  Un perfil dañado no activa la escucha ni permite saltarse la configuración.
- Modelo: `nemo_en_titanet_small.onnx`, 40.257.283 bytes. SHA-256:
  `ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e`.
  La huella coincide con `checksum.txt` de la publicación oficial de sherpa.
- El instalador inicial reutiliza sherpa-onnx 1.13.8. Si falta, lo prepara en
  el directorio de runtimes del asistente; no modifica los paquetes globales.
  Las siguientes aperturas no necesitan red si el modelo ya está preparado.
- Silero delimita frases. La captura de espera no acumula el PCM en
  `Grabador`, no inicia Nemotron y no acumula niveles para la interfaz.
- Se verifica el hablante antes de transcribir. Whisper segmentado permite
  elegir el nombre sin entrenar un detector nuevo por cada nombre. También
  se respeta `BOOKOS_STT_COMMAND` cuando se ha configurado un motor externo.
- Solo se acepta una llamada al principio, con límites de palabra y nombre
  completo. Admite «Oye», «Okey», «Okay», «Ok» y «Hola» (Whisper oyó «Hola» por
  «Oye» con la voz de la usuaria), variantes de Zenith y letras
  separadas de GPT. No se usa coincidencia difusa para despertar.
- El nombre elegido se pasa a Whisper como vocabulario (`hotwords`), sin
  añadirle una llamada como prefijo. En ocho frases sintéticas con espeak-ng,
  esto permitió detectar las ocho llamadas a Zenith, Jarvis, Paco y GPT,
  frente a cuatro sin ese vocabulario. Es una prueba de reconocimiento del
  nombre: algunas peticiones posteriores se transcribieron mal. Otras seis
  frases sintéticas, con menciones o llamadas a nombres distintos, no
  activaron órdenes.
- Una llamada sola abre seis segundos para una petición cuya voz también
  debe verificarse. Las órdenes largas comprueban por separado sus extremos.
- Pausar o cancelar invalida los resultados anteriores, aunque terminen
  después. La escucha se pausa durante registro, turnos manuales, ejecución
  y salida hablada. Silenciar el micrófono cierra la captura de fondo; el
  sondeo tarda como máximo un segundo cuando no hay inferencia en curso.

## Modelo real: resultados y elección

Se probaron los modelos oficiales WeSpeaker ResNet34 LM, CAMPPlus y TiTaNet
Small con las grabaciones públicas de Fangjun, Leijun y Liudehua, sin abrir
el micrófono del usuario. No se eligió el modelo por pruebas con vectores
simulados.

WeSpeaker con el umbral genérico 0,6 aceptó grabaciones ajenas. CAMPPlus
también mezcló hablantes en estas muestras. TiTaNet fue el modelo que los
separó de forma consistente: en 21 comparaciones de vectores completos,
la similitud propia estuvo entre 0,7194 y 0,8420, y la ajena entre 0,0868 y
0,3421. Se mantiene 0,6 como umbral de coincidencia. Es una comprobación
pequeña con audio público, no una estimación de tasas de error en castellano.

**Revisión del 2026-11-06.** Con la voz y el micrófono reales, las frases de
escucha (1,7–2,1 s) puntuaron 0,34–0,61 y solo pasó una de nueve. Con las mismas
muestras públicas cortadas en ventanas de 1,8 s, 0,6 aceptaba el 57 % de la voz
propia; 0,45 acepta el 96 % y ninguna ajena (máximo ajeno 0,38). La escucha usa
ahora 0,45 (`UMBRAL_ESCUCHA`); el registro sigue exigiendo 0,6 entre tomas largas.
Añadir 1 s de silencio con ruido de habitación solo bajó la mediana de 0,55 a
0,52, y un perfil hecho con ventanas cortas no mejoró. El margen frente a voces
ajenas es pequeño y se midió con solo tres hablantes.

Después, el registro pasó a ser de la propia llamada (perfil versión 2), como
Siri y Voice Match: tres tomas cortas de «Oye/Okey nombre», verificando solo los
primeros 1,8 s de cada frase escuchada. La petición tras una llamada verificada
y las órdenes del atajo ya no se verifican. Un perfil de versión 1 pide volver a
registrar. No hay muestras públicas de una misma frase repetida, así que la
mejora de puntuación no se ha medido antes de probarla con la voz real.

La comprobación final usa **las mismas funciones de producción** que registran
y verifican la voz, incluyendo la comprobación de extremos de órdenes largas:

| Perfil de referencia | Muestras de prueba | Resultado |
| --- | --- | --- |
| Fangjun, tres grabaciones de registro | Dos grabaciones distintas de Fangjun | Dos aceptadas |
| El mismo perfil | Tres grabaciones de Leijun | Tres rechazadas |
| El mismo perfil | Dos grabaciones de Liudehua | Dos rechazadas |

El JSON de esa ejecución está en
[`mediciones-identidad-2026-11-05.json`](mediciones-identidad-2026-11-05.json).
Las latencias son únicamente de verificación de un PCM ya disponible;
excluyen captura, silencio de cierre, carga del modelo y transcripción.

Para reproducir la prueba con las muestras públicas descargadas:

```bash
cd assistant
python3 comprobar-identidad.py \
  --modelo /ruta/nemo_en_titanet_small.onnx \
  --muestras /ruta/muestras-publicas
```

Si se usa el runtime privado, hay que proporcionar `BOOKOS_RUNTIME_VOZ` con
la misma ruta configurada para el servicio. El script no descarga archivos,
no abre el micrófono y termina con código distinto de cero si una decisión
no coincide con la identidad esperada.

## Validación y límites

Se ejecutan pruebas automáticas de nombres, perfiles inválidos, persistencia,
voz ajena, cambio de hablante, cancelación durante reconocimiento, límites
del búfer, limpieza de temporales y registro inicial. La batería contiene 142
pruebas y pasa completa. También se comprueban la compilación a bytecode de
Python y la sintaxis del instalador con `bash -n`; el proyecto no tiene linter
ni formateador de Python configurados.

El flujo completo se probó además por D-Bus y desde la página de Ajustes, sobre
un bus privado y con los modelos reales (TiTaNet y Whisper `small`). El audio es
de `espeak-ng`, entregado a ritmo real por un `pw-record` sustituto, sin abrir el
micrófono: silencio, micrófono silenciado, frase corta, otro nombre, voz ajena,
tres tomas válidas, repetir una toma, guardar, activar, cambiar el nombre y
cancelar. Con la escucha activa y un perfil de esa voz, de cuatro frases solo se
ejecutó la llamada correcta con la voz registrada; una voz ajena con la llamada
correcta, una mención sin llamada y una llamada a otro nombre no hicieron nada.

No se han registrado la voz ni el micrófono del usuario. Quedan por medir
consumo de espera, activaciones falsas, rechazos, nombres poco habituales,
distancia, ruido y latencia de extremo a extremo en BookOS. La espera es
reconocimiento de frases tras 700 ms de silencio, no detección instantánea
con un modelo ligero de palabras de activación. Una grabación de la voz
registrada puede superar el filtro: no hay detección de reproducción ni de
voz sintética. La transcripción del entorno no llega al ejecutor sin llamada
y verificación aceptadas.

## Fuentes

- [Modelo, muestras y SHA-256 oficiales](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models).
- [Ejemplo de extracción de vectores con la API de sherpa 1.13.8](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/python-api-examples/speaker-identification.py).
- HIG local: `BookOS-HIG/BookOS-HIG.md` y `BookOS-HIG/AI-DESIGN-SYSTEM.md`.
