# Auditoría de eficiencia, energía e infraestructura híbrida — Ciclo 2.1

Rótulos: **[M]** medido o leído en el repositorio o en esta máquina (portátil Core Ultra 7 258V, kernel 7.3.3, sin GPU NVIDIA) · **[V]** verificado en fuente externa · **[E]** estimación · **[H]** hipótesis a validar · **NV** no verificado. **No se midió nada en CUDA.** No se ejecutó ningún entrenamiento.

## 1. Rendimiento y presupuestos

Ver `AUDITORIA_MATEMATICA.md` §3. Resumen: la aritmética de Antigravity reproduce; **el supuesto de MFU (25–45 %) no tiene respaldo**. A4-1 (P1) y A4-2 (P1) se resuelven en la calibración (`PLAN_EXPERIMENTAL_OPTIMIZADO.md`, EXP-C1).

Otras observaciones:
- **A4-8 (P2).** «L4 ≈ 4× más rápida que la 4060» compara picos (121/30,2). La L4 tiene 300 GB/s frente a ~272 GB/s de la 4060 (**NV**: la cifra de 272 sale de 128 bit × 17 Gbps, no verificada), así que en cargas limitadas por ancho de banda la ganancia esperable es mucho menor [E: 1,1–2×].
- **A4-13 (P3).** La tabla de picos mezcla FP8 denso y disperso («242 AI TOPS» = 2×121): irrelevante mientras no se use FP8.
- Los 8 GiB de la 4060 son un límite real: 125M cabe con holgura (~2,4 GiB estimados); 400M está en el borde (A4-2).
- La energía de pared del plan supone 160 W (110 GPU + 50 host) [NV]; el TGP de 115 W es un techo de placa, no un consumo sostenido medido. Los kWh heredan el error de las horas.

## 2. Energía: sensores y limitaciones

Verificado en este portátil [M] y en fuentes [V]:

| Fuente | Hecho | Consecuencia para ZB-Energy |
|---|---|---|
| NVML (GPU) | La potencia es la de «GPU y circuitería asociada», y en Ampere o posterior es una **media de 1 s** [V, vía documentación de cuda-python, no el PDF oficial]. `nvmlDeviceGetTotalEnergyConsumption` existe desde Volta (**NV**). No mide CPU, DRAM ni pared. El «bug de suelo de 50–53 W» de la 4060 **no se pudo verificar** | Integrar el contador de energía en ventanas ≥5–30 s en lugar de muestrear potencia. No restar un reposo NVML sin contrastarlo con vatímetro |
| Intel RAPL (powercap) | Tras CVE-2020-8694, `energy_uj` pasó a lectura solo para root [V]. **[M] aquí: `-r--------` en package-0, core, uncore y dram** | El arnés necesita root, una capacidad o un asistente mínimo con `sudo`; no `chmod` global |
| Dominios RAPL | **[M] package-0, core, uncore y dram; no hay `psys`** | El plan menciona `pp0/pp1/psys`: no existen aquí. Para el sistema entero, batería o vatímetro |
| Batería | **[M] `power_now` no existe en BAT1**; hay `current_now` y `voltage_now` | Calcular P = V·I; resolución y refresco bajos. Bloques ≥60 s y reposo en la misma sesión. Solo vale en descarga |
| Arc 140V (`xe`) | **[M] sin directorio hwmon del dispositivo** | No hay contador de potencia de la iGPU por sysfs; obtenerla por diferencia (el package RAPL incluye la iGPU) o con vatímetro |
| NPU 4 (`intel_vpu`) | **[M]** `/dev/accel/accel0`; solo `power_state` y `runtime_status` | La potencia de la NPU solo se puede estimar por diferencia; declararla «estimación» |
| AMD Ryzen 5 8500G | El repo de `amd_energy` no lista la familia 19h modelo 74h [V]. El estado de RAPL vía powercap en AMD: **NV** | No asumir `amd_energy`. Inspeccionar `/sys/class/powercap` y `/sys/class/hwmon/*/name`; sin contador, vatímetro de pared |

**A4-10 (P2).** Antes de definir métricas, rellenar en EXP-C2 una tabla «sensor / permiso / resolución» por plataforma con un script de descubrimiento que falle de forma explícita si falta un sensor. Sustituir `power_now` por V·I.

**Definiciones** (cada cifra con tres etiquetas: componente, sistema, estimación):
- **J/token** = (E de la ventana − P_reposo·t)/tokens, prefill y decodificación por separado.
- **J/petición** = energía de la petición completa, incluido el tiempo hasta el primer token.
- **J/respuesta correcta** = energía total del lote / respuestas que pasan el verificador, **incluidos los reintentos fallidos**. Es la métrica principal: una cuantización agresiva puede bajar J/token y subir los fallos.
- **Residencia** = potencia con el modelo cargado en reposo × TTL; **carga/descarga** = energía de recarga (arranque en frío con `mmap` frente a caliente) y punto de equilibrio del TTL.
- Tiempo hasta el primer token con y sin el modelo en la caché de páginas; INT8 e INT4 con los mismos prompts.
- Cada cifra: ≥5 repeticiones, mediana e IQR, temperatura y perfil de energía fijados.

**Nada de esto está medido hoy.** No se estiman J/token ni J/respuesta correcta de ningún dispositivo en este documento.

## 3. Infraestructura híbrida PC ↔ Colab

### 3.1 Lo que el código ya garantiza [M]

- **Datos**: `MezclaTokens` elige la muestra por posición entera con una permutación de `default_rng([semilla, época])`, independiente de `micro_lote` y del dispositivo.
- **Lote global**: `micro_lote×acumulacion`, normalizado por los objetivos válidos de todo el lote. Cambiar el micro-lote da el mismo gradiente salvo el orden de suma en coma flotante.
- **Sin dropout**: el estado de los generadores aleatorios no influye en la trayectoria; solo la inicialización los usa, con un generador propio.
- **Checkpoint**: pesos, AdamW, GradScaler, estado, RNG de CPU y CUDA, huellas de datos, `weights_only=True`, `map_location="cpu"`, escritura temporal con `fsync` y `os.replace`, huella SHA-256 publicada la última, rotación. La reanudación en otro proceso es bit a bit en CPU (prueba existente).

### 3.2 Defectos que impiden el escenario

| ID | Gr. | Defecto | Evidencia |
|---|---|---|---|
| A4-3 | **P1** | `restaurar()` exige el mismo `micro_lote`, `acumulacion` y `precision`: no se puede reanudar con otro micro-lote ni pasar de bf16 (PC) a fp16 (T4). **El escenario PC→Colab→PC no es ejecutable hoy** | `entrenamiento.py:339-347`; `test_pytorch.py:454` exige el rechazo |
| A4-4 | **P1** | El cuaderno monta Drive en solo lectura, escribe en `/content` (se pierde al desconectar), no tiene checkpoint por tiempo ni manejo de señales, y el `timeout` de `subprocess.run` mata el proceso sin guardar | Celdas 0, 1 y 3 |
| A4-5 | P2 | `colab-t4-125m.json` apunta datos y tokenizador a `/content/drive/...`; con `MONTAR_DRIVE=False` por defecto la celda 3 lanza `FileNotFoundError`. La celda 0 dice que Drive es opcional | Config y celda 3 |
| A4-6 | P2 | La celda 2 exige «CUDA Version ≥ 13.2» según `nvidia-smi` y la rueda `cu132`. `nvidia-smi` informa de la versión máxima que admite el controlador, así que la regla puede rechazar sesiones válidas; la compatibilidad de la rueda con sm_75 (T4) es **NV** | Celda 2; `requisitos/cuda.txt` |
| A4-9 | P2 | Cada arranque vuelve a calcular el hash de todos los fragmentos (`verificar=True`): con ~40 GB desde Drive son minutos u horas por sesión [E] | `lotes.py:78-101` |
| A4-11 | P2 | Restaurar entre CPU y CUDA, o con otro número de GPU, no está probado. `set_rng_state_all` falla con otro número de dispositivos y `fused=True` queda en `param_groups` | `entrenamiento.py: restaurar` |
| A4-14 | P3 | Falta `fsync` del directorio tras `os.replace`; sobre el sistema FUSE de Drive la atomicidad es **NV** | `punto_control.py` |
| A6-4 | P3 | `test_colab.py` solo comprueba que el cuaderno compila y está inerte; no cubre `readonly`, `cu132` ni la ruta de salida | `tests/test_colab.py:12-29` |

### 3.3 Reproducibilidad entre plataformas

- **Bit a bit**: CPU con el mismo torch, NumPy y número de hilos. La selección de muestras es idéntica mientras NumPy genere la misma permutación (`huella_muestras` lo detecta).
- **No bit a bit**: CPU frente a CUDA; T4 frente a 4060 frente a A100; bf16 frente a fp16; otro micro-lote (orden de suma); otro `trozo_perdida`; otra versión de torch.
- Tolerancias propuestas [H], a medir: fp32 en la misma plataforma con otro micro-lote |ΔL| ≤1e-5 relativo por paso; CPU↔CUDA fp32 ≤1e-4 en 10 pasos; bf16↔fp16, comparar curvas (bits por byte final dentro de 2×SE entre semillas), nunca pesos. **Un brazo de una comparación entre arquitecturas no cambia de plataforma a mitad de curva.**

### 3.4 Colab: unidades y sesiones

- Oficial [V, FAQ]: las unidades se asignan por mes en planes de pago pero **no se publican cantidad ni tasas**; los tipos de GPU «varían con el tiempo»; sesión máxima de 12 h en gratuito y hasta 24 h en Pro+; cierre por inactividad; Drive requiere reautorizar en cada sesión. T4, L4 y A100 **no se mencionan en el FAQ**: no se puede presuponer ninguna.
- Tasas de terceros (no oficiales, 2026-03): T4 ≈1,19 unidades/h, L4 ≈1,71, A100-40 ≈5,40 [V débil]; otra fuente da T4 1,15 y L4 1,94. No se calcula coste en unidades con precisión: todo escala con la MFU, que no está medida.
- Un checkpoint de 125M pesa ~1,5 GiB y uno de 400M ~4,7 GiB [E]. Medir el tiempo de espejo a Drive y ajustar para que no supere ~3 % de la sesión; espejar 400M solo cada 30–60 min.

### 3.5 Protección de la propiedad

Carpeta de Drive privada y sin enlaces compartidos; sin datos de usuario en Drive (solo corpus autorizado y sintético); código subido a mano a Drive privado, **no clonado de repositorios públicos**; sin secretos en el cuaderno; borrar `/content` al terminar; el historial de ejecución de Colab conserva el texto de las celdas. Cifrado de checkpoints en reposo: **opcional y requiere una dependencia nueva (`age` o `gpg`): necesita autorización explícita**.

Mejoras exactas por archivo y pruebas de aceptación: `HANDOFF_CODEX.md` §3 y §6.

## 4. Compatibilidad con runtimes

Ver `AUDITORIA_ARQUITECTURAS.md` §6 (A4-12, P2): GDN no tiene arquitectura genérica en llama.cpp, y `exportar_gguf.py` solo emite `qwen3` con FP32. Mamba-2 y RWKV-7 tendrían soporte upstream con tensores propios, no reutilizables por el exportador actual.

## 5. Capacidades del hardware objetivo

NPU Intel y cuantización INT8/INT4 **no se auditan en profundidad**: no existe ninguna medición ni ruta de exportación cuantizada en el repo (el GGUF actual es FP32). Se diseña la calibración, pero cualquier conclusión sobre NPU, Arc 140V, Ryzen 5 8500G o cuantización sería inventada hoy.
