# Zenith LM 125M en CPU y Vulkan

Prueba local del punto 18840 en un 940XHA, Intel Core Ultra 7 258V, gráfica integrada Lunar Lake y Mesa. Se usó directamente libllama con el backend CPU alderlake o Vulkan0. No se levantó un servidor ni se cambió la sesión. Jinja2 forma parte del entorno de PyTorch existente. El arnés comprueba el ABI por la huella de libllama y limita los archivos a las tres conversiones medidas.

## Reproducción

Desde zenith-lm, usa una carpeta privada nueva. El directorio de mediciones contiene el código y los resultados agregados. Conserva los pesos fuera del árbol de Git.

```bash
set -e
umask 077
export PYTHONPATH=.:tests:../assistant:docs/mediciones
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
dir="$HOME/zenith-corpus/ensayo-$(date +%Y%m%d-%H%M%S)"
motor="$HOME/.local/opt/ollama-upstream/lib/ollama"
medir() { .venv/bin/python docs/mediciones/medir_125m.py "$1" "$dir" --formato "$2"; }
medir exportar f32
medir cpu f32
medir vulkan f32
for formato in q8_0 q4_k_m; do
    "$motor/llama-quantize" "$dir/zenith-125m-f32.gguf" "$dir/zenith-125m-$formato.gguf" "$formato" 4
    medir cpu "$formato"
    medir vulkan "$formato"
done
```

## Qué se comprueba

- El exportador exige la arquitectura C0 y comprueba nombres, dimensiones y tensores finitos. Se verifican el punto y el tokenizador por sus SHA-256 externos. El checkpoint original carece de vínculo criptográfico al BPE.
- Se cotejan los 32 controles y la plantilla guardada en GGUF. Se renderiza con Jinja2 y se comparan los IDs de libllama con la tokenización de entrenamiento en las doce consultas y dos sondas con Unicode y delimitadores literales. Esto no valida el renderizador de otro servidor.
- La referencia es PyTorch FP32 sobre el último token de cada prefijo. El umbral para aceptar el GGUF FP32 en CPU es 0,001 de error máximo absoluto en los 393.216 logits y coincidencia de los doce primeros tokens voraces. Se informa de las desviaciones de las otras rutas sin aplicarles esa etiqueta de paridad.
- Se comparan las mismas doce consultas de desarrollo, un turno por consulta, contexto 256, caché KV FP32 limpia por turno, Flash Attention desactivada, sin sistema ni herramientas. Corte a 64 pasos, por repetición o por los IDs 2, 4 y 3. La primera pasada de logits calienta el motor. No hay medición de arranque con caché del disco fría.
- Para Vulkan se exige actividad del propio proceso en DRM, memoria asignada suficiente y aumento de ciclos de cálculo. La memoria gráfica es compartida y no debe sumarse directamente al RSS.
- El portátil estaba cargando y el contador de energía del paquete no era legible. No se estimó gasto energético. No se infiere calidad conversacional de la velocidad o coincidencia de tokens.

## Resultado del 18 de diciembre de 2026

[Informe agregado](125m-local.json). Las tres ejecuciones Vulkan registraron 31/31 capas en el dispositivo Intel 0000:00:02.0. El primer token es la mediana de la generación con el prefijo ya tokenizado. La carga incluye inicializar el motor, abrir el archivo y crear el contexto. El pico RSS del proceso incluye páginas mapeadas. El percentil 95 por rango más próximo equivale al máximo con esta muestra pequeña.

| Motor | GGUF | MiB | Carga s | Primer token ms | Turno mediano s | p95 s | Pasos/s | Pico RSS MiB | Secuencias iguales a CPU FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | FP32 | 478,4 | 0,135 | 83,9 | 1,583 | 1,837 | 37,2 | 576 | 12/12 |
| Vulkan | FP32 | 478,4 | 0,806 | 283,6 | 4,356 | 5,203 | 13,9 | 611 | 12/12 |
| CPU | Q8_0 | 128,1 | 0,096 | 69,3 | 0,588 | 0,762 | 98,7 | 227 | 9/12 |
| Vulkan | Q8_0 | 128,1 | 0,344 | 218,1 | 2,458 | 3,392 | 21,5 | 170 | 9/12 |
| CPU | Q4_K_M mixto | 90,5 | 0,093 | 85,3 | 0,571 | 0,782 | 98,5 | 198 | 7/12 |
| Vulkan | Q4_K_M mixto | 90,5 | 0,278 | 200,2 | 2,619 | 3,372 | 21,4 | 176 | 7/12 |

En FP32 los errores máximos frente a PyTorch fueron 0,0000198 en CPU y 0,01681 en Vulkan. Coincidieron los 607 pasos de generación entre ambos motores nativos. Las salidas con corte de CPU FP32 coincidieron con las doce del [control previo de PyTorch](turnos-18840.json). No se afirma paridad numérica de Vulkan.

Q8_0 en CPU merece la siguiente prueba con pesos afinados. Cambió tres secuencias en español. En Q4_K_M el cuantizador recurrió a tipos alternativos en 180 de 332 tensores porque 576 no es múltiplo de 256. La diferencia de velocidad entre ambas cuantizaciones en CPU es demasiado pequeña para elegir por ella. Las secuencias tienen longitudes distintas por el corte de bucles. La tasa divide los pasos generados, incluidos los descartados, por la suma de tiempos. Ninguna configuración produjo un cierre natural. La elección definitiva requiere repetir la comparación con el candidato y evaluar la utilidad de cada respuesta.
