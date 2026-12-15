# Zenith LM

Base experimental de un modelo de acciones para BookOS. El Transformer, sus dimensiones, el BPE y los pesos de prueba se generan en este componente. GGUF permite verificar los artefactos con llama.cpp, el motor de Aster. Los pesos inicializados sirven para verificar inferencia y exportación. La calidad como asistente se evaluará con pesos entrenados.

## Ejecutar desde la raíz de bookos-ai

NumPy y Hugging Face Tokenizers son las bibliotecas usadas por la referencia y el BPE. La comprobación de este ciclo usó NumPy 2.5.3 y Tokenizers 0.23.3 ya instalados. Las pruebas usan `unittest`.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm python3 -m zenith_lm.configuracion
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm python3 -m zenith_lm.procedencia zenith-lm/datos/fuentes.json
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:assistant python3 -m zenith_bench --modo offline
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=assistant python3 -m unittest discover -s assistant/tests -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:assistant python3 -m unittest discover -s zenith-lm/tests -v
```

Para usar el motor real, define `ZENITH_INFERENCE_LLAMA_SERVER` (antes `ASTER_LLAMA_SERVER`, que sigue valiendo) con la ruta del ejecutable usado por Zenith Inference y repite la última orden. La prueba crea un GGUF pequeño en un temporal y arranca un servidor independiente en un puerto libre. ZenithBench HTTP consulta un servidor de loopback ya disponible y evalúa decisiones sin invocar herramientas.

La prueba con el motor real pide las probabilidades de cada prefijo con y sin `logit_bias`. llama-server `39febd2ad` omite `completion_probabilities` cuando el único token generado deja un carácter UTF-8 a medias ([incidencia 31451](https://github.com/ggml-org/llama.cpp/issues/31451)), y forzar el token `a` conserva el registro. Para repetir la comparación y guardar lo observado:

```bash
ZENITH_INFERENCE_LLAMA_SERVER="$HOME/.local/opt/ollama-upstream/lib/ollama/llama-server" \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:zenith-lm/tests python3 \
  zenith-lm/docs/mediciones/reproducir_http.py > /tmp/zenith-http.json
```

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:assistant python3 -m zenith_bench \
  --modo http --base http://127.0.0.1:1235/v1 --modelo zenith-1.7b --repeticiones 3 \
  --resultados-herramienta --commit "$(git rev-parse HEAD)" \
  --out /tmp/zenithbench-aster.json --evidencias /tmp/zenithbench-aster.jsonl
```

La [sonda CPU](docs/mediciones/reproducir_cpu.py) permite repetir la paridad con el `libllama.so` del equipo de referencia. Puede medir el GGUF local con `--gguf`. Ese ensayo usa una pasada codiciosa y el primer turno de la plantilla del GGUF.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:zenith-lm/tests:assistant python3 \
  zenith-lm/docs/mediciones/reproducir_cpu.py "$HOME/.local/opt/ollama-upstream/lib/ollama"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:zenith-lm/tests:assistant python3 \
  zenith-lm/docs/mediciones/reproducir_cpu.py "$HOME/.local/opt/ollama-upstream/lib/ollama" \
  --gguf "$HOME/.local/share/aster/modelos/zenith-1.7b-Q4_K_M.gguf" \
  --hilos 8 --commit "$(git rev-parse HEAD)" > /tmp/zenith-1.7b-cpu.json

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:assistant python3 -m zenith_bench \
  --modo offline --commit "$(git rev-parse HEAD)" --out /tmp/zenith-reglas.json
```

La sonda de paridad prueba la biblioteca directamente en CPU. Para cotejar que el binario de Aster local resuelve esa biblioteca, ejecuta `llama-server --version` y `ldd` con el binario configurado, y compara sus huellas con el registro.

Para reproducir el control de nueve entradas ES/CA/EN, añade `--solo-delimitadores` a la orden de CPU con `--gguf`. Esa opción usa el tokenizador de libllama, separa los IDs de rol y herramienta y evita generar respuestas.

Para acreditar el cierre del Ciclo 0 desde una terminal normal, con loopback y Vulkan disponibles:

```bash
bash zenith-lm/docs/mediciones/cerrar_ciclo0.sh
```

La sonda arranca una instancia aislada. El agente llama a Zenith Inference (antes Aster) con un ejecutor simulado y registra sus despachos. El banco guarda agregados y evidencia individual para desarrollo. `--cpu` sirve de control explícito y deja pendiente el criterio Vulkan. La orden de cierre fija tres repeticiones por frase y verifica la carpeta de evidencias.

```bash
motor_zenith="$HOME/.local/opt/ollama-upstream/lib/ollama"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=zenith-lm:assistant python3 \
  zenith-lm/docs/mediciones/reproducir_aster.py \
  --zenith-inference ../zenith-inference/target/release/zenith-inference --motor "$motor_zenith/llama-server" \
  --gguf "$HOME/.local/share/zenith-inference/modelos/zenith-1.7b-Q4_K_M.gguf" \
  --vulkan "$motor_zenith/vulkan/libggml-vulkan.so" --commit "$(git rev-parse HEAD)" \
  --salida zenith-lm/docs/mediciones/ensayo-aster
```

## Documentación

1. [Auditoría y referencia de partida](docs/01-auditoria.md)
2. [Comparación de arquitecturas](docs/02-arquitecturas.md)
3. [Diseño y memoria](docs/03-zenith-lm.md)
4. [Entrenamiento, datos y cómputo](docs/04-entrenamiento-y-datos.md)
5. [Integración con BookOS](docs/05-integracion.md)
6. [Hoja de ruta](docs/06-hoja-de-ruta.md)
7. [Protocolo ZenithBench](docs/07-zenithbench.md)
8. [Profesores locales y sintético](docs/08-profesores-y-sintetico.md)
9. [Protocolo del Ciclo 2](docs/09-protocolo-ciclo-2.md)

## Ciclo 1 con el entorno virtual existente

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=zenith-lm:zenith-lm/tests:assistant
export ZENITH_INFERENCE_LLAMA_SERVER="$HOME/.local/opt/ollama-upstream/lib/ollama/llama-server"
zenith-lm/.venv/bin/python -m zenith_lm.entorno
zenith-lm/.venv/bin/python -m unittest discover -s zenith-lm/tests -v
zenith-lm/.venv/bin/python -m unittest discover -s assistant/tests -v
zenith-lm/.venv/bin/python -m unittest -v test_sintetico
zenith-lm/.venv/bin/python zenith-lm/docs/mediciones/ciclo-1/medir_datos.py
zenith-lm/.venv/bin/python -m zenith_lm.procedencia zenith-lm/datos/fuentes.json
```

`datos` en la configuración puede ser un directorio con `indice.json` o una lista de objetos con `ruta` al directorio, `peso` entero y un filtro opcional `idiomas`. La posición global del checkpoint determina dónde retoma cada fuente. Usa `--hasta` para cortar manteniendo el horizonte original y `--reanudar` para retomar. `--nuevo-horizonte` autoriza y registra un cambio del calendario. `conservar_puntos` permite limitar los checkpoints del directorio de salida.

El [cuaderno de Colab](colab/zenith_colab.ipynb) está preparado para la ejecución posterior. El [estado del Ciclo 1](docs/mediciones/ciclo-1/ESTADO.md) reúne evidencias, comandos de medición y límites.

[Paridad del GGUF en CPU](docs/mediciones/libllama.json) · [Paridad por HTTP](docs/mediciones/http.json) · [Referencia trilingüe agregada](docs/mediciones/resumen.json) · [Seguimiento del ciclo 0](docs/mediciones/seguimiento-ciclo-0.md)
