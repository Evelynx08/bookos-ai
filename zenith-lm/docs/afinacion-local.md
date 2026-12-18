# Afinar Zenith desde los pesos locales

Este paso cambia los pesos; no es recuperar documentación ni continuar la
tanda anterior de preentrenamiento. Prepara un SFT independiente, con
respuestas humanas originales o profesores admitidos conforme a la política,
separa el reservado antes de tokenizar, y no reutilices las preguntas finales
para ajustar hiperparámetros. Una máscara binaria no prueba que las
respuestas sean válidas ni limpia contaminación: revisa los datos.

Prepara un JSON de entrenamiento local nuevo, por ejemplo (ajusta rutas,
presupuesto, contexto y hardware):

```json
{
  "sft": true,
  "modelo": "125m",
  "datos": "/ruta/privada/corpus/bookos/entrenamiento",
  "datos_validacion": "/ruta/privada/corpus/bookos/validacion",
  "salida": "/ruta/privada/sft-bookos-canario-nuevo",
  "tokenizador": "/ruta/privada/tokenizer.json",
  "contexto": 256,
  "micro_lote": 1,
  "lote_global": 4,
  "pasos": 30,
  "calentamiento": 3,
  "lr": 0.00002,
  "cada_punto_control": 10,
  "cada_evaluacion": 10,
  "conservar_puntos": 3,
  "hilos": 4,
  "dispositivo": "cpu"
}
```

Los índices de entrenamiento y validación deben registrar
`tokenizador_sha256`, con archivos `.tok` y `.msk` verificados y corpus
`bookos` o `instrucciones`. Empieza con un canario pequeño y tiempos reales;
los valores de ejemplo no constituyen una receta de calidad. La salida
debe ser un directorio nuevo. No uses un espejo compartido para pesos
privados.

Guarda juntos el punto base y su `.pt.sha256`, el tokenizador original y su
`tokenizer.json.sha256`. El argumento de huella debe venir del registro
original, no de un tokenizador nuevo con el mismo vocabulario. Si el punto
histórico no guardó esa huella, tu declaración vincula el origen; no se
puede inferir por el tamaño del vocabulario.

```bash
PYTHONPATH=zenith-lm zenith-lm/.venv/bin/python -m zenith_lm.entrenamiento \
  --config /ruta/privada/sft-bookos.json \
  --iniciar-desde /ruta/privada/punto-00018840.pt \
  --sha256-tokenizador-base "$SHA_ORIGINAL" --hasta 2
```

La primera ejecución copia exclusivamente los pesos verificados, confirma
configuración, nombres, dimensiones y tensores CPU FP32 finitos, empieza
en paso 0 con AdamW y muestreo nuevos y registra las huellas de origen.
`--hasta 2` sólo corta el canario; no cambia el horizonte. Para
continuar **este SFT**, conserva el mismo JSON y usa `--reanudar` sin
`--iniciar-desde` ni la huella de origen. No puede reanudar un punto de
preentrenamiento por esa vía. Una validación fallida puede dejar un
directorio nuevo vacío; inspecciona el error antes de probar otra ruta.

Usa el evaluador local con los mismos casos independientes y
`--antes base.pt --despues sft.pt`. No confundas menor pérdida de SFT con
mejor conversación: comprueba también generalización, exactitud de BookOS,
abstención y pérdida fuera de dominio, sin despachar acciones.
