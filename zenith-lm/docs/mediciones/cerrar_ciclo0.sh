#!/usr/bin/env bash
set -euo pipefail

mediciones_zenith="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$mediciones_zenith/../../.."
motor_zenith="$HOME/.local/opt/ollama-upstream/lib/ollama"
inferencia_zenith="${ZENITH_INFERENCE_BINARIO:-../zenith-inference/target/release/zenith-inference}"
# Tras migrar, el GGUF está en la carpeta nueva (mismo archivo, enlace duro); antes, en la de Aster.
gguf_zenith="$HOME/.local/share/zenith-inference/modelos/zenith-1.7b-Q4_K_M.gguf"
if [[ ! -e "$gguf_zenith" ]]; then
  gguf_zenith="$HOME/.local/share/aster/modelos/zenith-1.7b-Q4_K_M.gguf"
fi
vulkan_zenith="$motor_zenith/vulkan/libggml-vulkan.so"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=zenith-lm:zenith-lm/tests:assistant
export ZENITH_INFERENCE_LLAMA_SERVER="$motor_zenith/llama-server"
export NO_PROXY=127.0.0.1,::1
export no_proxy="$NO_PROXY"
test -x "$ZENITH_INFERENCE_LLAMA_SERVER"
test -x "$inferencia_zenith"
test -r "$gguf_zenith"
test -r "$vulkan_zenith"
python3 -c 'import numpy, tokenizers; import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); s.close()'
revision_zenith="$(git rev-parse HEAD)"
mkdir -p "$mediciones_zenith/ejecuciones"
salida_zenith="$(mktemp -d "$mediciones_zenith/ejecuciones/$(date +%Y%m%d-%H%M%S)-XXXXXXXX")"
printf 'Evidencias en %s\n' "$salida_zenith"

estado_zenith=0
python3 "$mediciones_zenith/registrar_pruebas.py" "$salida_zenith" || estado_zenith=1
TMPDIR="$salida_zenith" python3 "$mediciones_zenith/reproducir_cpu.py" "$motor_zenith" --commit "$revision_zenith" \
  > "$salida_zenith/libllama.json" 2> "$salida_zenith/libllama.log" || estado_zenith=1
python3 "$mediciones_zenith/reproducir_cpu.py" "$motor_zenith" --gguf "$gguf_zenith" \
  --solo-delimitadores --commit "$revision_zenith" \
  > "$salida_zenith/delimitadores-cpu.json" 2> "$salida_zenith/delimitadores-cpu.log" || estado_zenith=1
mkdir "$salida_zenith/arranques-http"
for arranque_zenith in {01..20}; do
  TMPDIR="$salida_zenith" python3 "$mediciones_zenith/reproducir_http.py" --repeticiones 1 \
    > "$salida_zenith/arranques-http/$arranque_zenith.json" \
    2> "$salida_zenith/arranques-http/$arranque_zenith.log" || true
done
python3 "$mediciones_zenith/reproducir_aster.py" \
  --zenith-inference "$inferencia_zenith" --motor "$ZENITH_INFERENCE_LLAMA_SERVER" --gguf "$gguf_zenith" \
  --vulkan "$vulkan_zenith" --commit "$revision_zenith" --repeticiones 3 --salida "$salida_zenith" \
  2>&1 | tee "$salida_zenith/sonda.log" || estado_zenith=1
python3 "$mediciones_zenith/verificar_fuentes.py" > "$salida_zenith/fuentes.json" || true
python3 "$mediciones_zenith/verificar_ciclo0.py" "$salida_zenith" \
  | tee "$salida_zenith/cierre.log" || estado_zenith=1
exit "$estado_zenith"
