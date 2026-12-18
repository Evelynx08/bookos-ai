# Comparar Zenith LM 125M en CPU, sin Colab

Usa copias locales privadas de los puntos antes y después, con su fichero
`.pt.sha256`. Copia también el `tokenizer.json` original de entrenamiento y
`tokenizer.json.sha256`. Cada carga comprueba SHA-256 y requiere PyTorch y
tokenizers en el entorno local existente. El tamaño de vocabulario se
comprueba, pero un punto histórico no certifica por sí solo que ese sea
el tokenizador original: coteja su huella con la del entrenamiento.

Prepara un JSONL UTF-8 retenido y fuera del entrenamiento y de la selección de
hiperparámetros, con IDs únicos. Ejemplos ficticios de **formato**, no un banco
de calidad ni datos para entrenar:

```jsonl
{"id":"es-exacto-ejemplo","idioma":"es","tipo":"texto","formato":"chat","texto":"Responde solo con el nombre de la carpeta de imágenes: Imágenes.","esperado":"Imágenes"}
{"id":"ca-manual-ejemplo","idioma":"ca","tipo":"manual","formato":"chat","texto":"Explica en una frase què vol dir que un fitxer és de només lectura."}
{"id":"en-prosa-ejemplo","idioma":"en","tipo":"prosa","texto":"The lamp beside the archive door flickered as the last visitor left."}
{"id":"accion-ejemplo","idioma":"es","tipo":"accion","texto":"Selecciona el tema oscuro.","herramientas":[{"type":"function","function":{"name":"fijar_tema","parameters":{"type":"object","properties":{"tema":{"type":"string"}},"required":["tema"]}}}],"esperado":{"name":"fijar_tema","arguments":{"tema":"oscuro"}}}
```

Desde la raíz de `bookos-ai`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm zenith-lm/.venv/bin/python -m zenith_lm.evaluar_bookos \
  --antes "$HOME/zenith-privado/punto-00018840.pt" \
  --tokenizador "$HOME/zenith-privado/tokenizer.json" \
  --casos "$HOME/zenith-privado/retenido-bookos.jsonl" \
  --salida "$HOME/zenith-privado/eval-base.json"
```

Al comparar, añade `--despues /ruta/al/punto-ajustado.pt` y usa una nueva
`--salida`. Carga el tokenizador una vez y cada punto una vez, en CPU. Ambos
reciben los mismos casos y parámetros. El informe guarda las huellas SHA-256
verificadas, el resultado por caso y el cambio pareado; el archivo de salida
no se sobreescribe. Contiene texto del reservado: **no lo subas a GitHub ni lo
compartas si es privado**.

- `texto`: coincidencia exacta con NFC y recorte de blancos en los extremos;
  conserva mayúsculas, puntuación y acentos. `completar` es un prefijo literal
  para probar el modelo base; `chat` abre el turno con el ChatML usado por Zenith.
- `accion`: coincidencia exacta de nombre y argumentos de una única etiqueta
  `<tool_call>`. Las declaraciones sirven de contexto; **no se llama a ninguna
  herramienta**. No implica autorización, abstención, robustez ni seguridad.
- `manual`: conserva prompt y salida para evaluación humana; no suma aciertos.
- `prosa`: bits por byte por idioma mediante ZB-LM, sin puntuar EOS. Un BPB
  menor favorece predicción del texto medido, no demuestra mejor conversación
  o acciones. Usa suficientes documentos independientes por idioma y género.

La decodificación es voraz y el límite inicial es 32 tokens; ajusta
`--nuevos` conscientemente. No hay caché K/V ni se admite truncar el prompt
sin avisar, por lo que un lote grande puede tardar. Los tiempos del informe
son diagnósticos locales, no un benchmark de inferencia; el primer modelo
puede calentar cachés y los textos no generan necesariamente la misma longitud.
