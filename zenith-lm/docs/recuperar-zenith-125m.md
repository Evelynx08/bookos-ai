# Zenith 125M: corregir la repetición y consultar BookOS sin reentrenar

Este es un parche incremental sobre el parche ES/EN y el de hoja de ruta. Aplícalo encima de los dos, no sobre un árbol limpio en su lugar. No añade pesos, no sube datos y no ejecuta acciones de BookOS.

## Un comando en tu portátil

Descarga `zenith-reparacion-125m.patch` en Descargas y ejecuta:

```bash
cd "$HOME/Descargas/BookOS/bookos-ai" &&
parche="$HOME/Descargas/zenith-reparacion-125m.patch" &&
git apply --check "$parche" &&
git apply "$parche" &&
bash zenith-lm/zenith-local.sh evaluar
```

El comando usa las rutas de los pesos, el tokenizador y el ZIP ya descomprimido en tu portátil. Cada ejecución deja su propio `decodificacion-bookos.json` y muestra dónde quedó. En las siguientes pasadas ejecuta solo `bash zenith-lm/zenith-local.sh evaluar`, sin reaplicar el parche. Comparte el JSON, no el checkpoint.

Para probar la consulta de documentación sin cargar el 125M:

```bash
bash zenith-lm/zenith-local.sh consulta '¿Qué material trae BookOS por defecto?'
```

La consulta abre solo `conocimiento.jsonl`, no las preguntas reservadas. Funciona sin Internet; los enlaces permiten revisar la evidencia cuando tengas conexión. Es un prototipo local de lectura, no una integración con la interfaz gráfica.

Para preparar prosa humana retenida, sigue [diagnostico-neutral.md](diagnostico-neutral.md). Cuando tengas el archivo, `bash zenith-lm/zenith-local.sh evaluar --casos-neutrales RUTA/casos-neutrales.jsonl` añade un informe separado.

## Qué medimos

La prueba original del paso 18.840 probó 20 preguntas de BookOS, 10 en español y 10 en inglés. Usó completado, selección voraz y el mismo tope de 64 tokens. Los 20 casos alcanzaron el tope; en la revisión, ninguno dio una respuesta útil. Por ejemplo, ante una pregunta sobre la configuración de Cristal, el texto derivó en «Record: 100%». El informe no asignó puntuaciones automáticas a estas preguntas y no incluyó prosa de validación.

Esto da una referencia para comparar. El formato de pregunta no prueba lo que el 125M sabe sobre prosa general, y un cambio de decodificación no cambia lo que los pesos saben. Para preguntas de BookOS, la consulta local muestra una referencia fijada a un commit o admite no tener datos. Esa respuesta viene de documentación, no de los pesos; no es una lectura de tu sesión ni una orden para modificarla.

## Cómo decidir el siguiente paso

- Compara la misma pregunta, checkpoint, tokenizador y límite con y sin protección contra repetición. Una salida más corta no cuenta como acierto. Revisa primero si responde a la pregunta, y luego si la respuesta es correcta y se apoya en una fuente. Mantén fuera del ajuste las 20 preguntas y sus notas.
- Mide aparte la prosa española e inglesa que no estuvo en el entrenamiento. Conserva los mismos documentos y el mismo contexto entre checkpoints. La perplejidad solo es comparable con el mismo tokenizador; usa bits por byte sobre el mismo texto para comparar tokenizadores.
- No repetiría otras dos épocas con el mismo corpus antes de ver esos resultados. Para aprender a seguir instrucciones, el paso siguiente es un ajuste pequeño con material humano propio o autorizado, separado de las preguntas de evaluación. Las fichas asistidas que usa la consulta no son datos de entrenamiento.

El código se valida localmente con pesos de prueba o sin pesos. La calidad del 125M real tras el cambio solo se puede verificar con su informe nuevo. No sobrescribas el informe anterior.
