# Eficiencia de Inferencia Local, Cuantización `<500M` y Eficiencia Energética Real — Zenith LM (Ciclo 2)

> **Alcance y disciplina epistémica:** Este documento evalúa la inferencia local de **Zenith LM** (`15M`, `30M`, `125M` y `400M`) sobre CPU, GPU integrada/discreta y NPU, integra el diseño de independencia arquitectónica en **Zenith Inference** (Rust) y sitúa la **eficiencia energética real** como criterio primario de selección arquitectónica y de despliegue.
>
> Etiquetas obligatorias en todo el documento:
> - **`[Publicado]`**: resultado empírico, algoritmo o especificación oficial verificada en [FUENTES.md](FUENTES.md) (`[F001]`–`[F210]`).
> - **`[Estimación analítica]`**: cálculo *roofline*, fórmula de memoria de estado/caché KV o equilibrio energético derivado de parámetros verificados.
> - **`[Medido localmente]`**: cifras reales registradas en el equipo **Galaxy Book5 Pro (`Core Ultra 7 258V` / `Arc 140V` Vulkan / CPU)** durante los Ciclos 0, 0.1 y 1 ([`ciclo-0-1/INFORME.md`](../../mediciones/ciclo-0-1/INFORME.md), [`01-auditoria.md`](../../01-auditoria.md), [`libllama.json`](../../mediciones/libllama.json)).
> - **`[Pendiente de medir localmente]`**: mediciones aún no realizadas en las tres plataformas objetivo (`RTX 4060`, `Ryzen 5 8500G`, `Core Ultra 7 258V` con `Zenith 125M/400M` y telemetría eléctrica `ZB-Energy`).

---

## 1. Modelo *Roofline* de inferencia para `15M–400M`: carga, *prefill* y decodificación

### 1.1 Carga `mmap` fría frente a `page cache` caliente y *offload* a GPU/NPU

El supervisor externo **Zenith Inference** (`0.2.1`, escrito en Rust, sucesor de Aster) gestiona `llama-server` con carga por `mmap`, descarga por inactividad (TTL) y compactación híbrida ([`05-integracion.md`](../../05-integracion.md), [`ciclo-0-1/INFORME.md`](../../mediciones/ciclo-0-1/INFORME.md)). Nota de código local: la carpeta [`inference/`](../../../../inference/Cargo.toml) dentro de `bookos-ai` corresponde al demonio `bookos-battery-predict` (`org.bookos.BatteryAI`), distinto del motor LLM externo `../zenith-inference`.

1. **Carga `mmap` fría en CPU (`[Publicado]` / `[Estimación analítica]`)**: `mmap` enlaza páginas virtuales del GGUF en `~1–5 ms` sin lectura anticipada completa; las lecturas reales ocurren de forma perezosa mediante fallos de página durante la primera pasada de *prefill*. Para un modelo `125M–400M` cuantizado a `Q4_K_M`/`Q8_0` (`~76,6–425 MB`), la lectura secuencial desde NVMe PCIe 4.0 requiere **`~15–60 ms`** en condiciones no cifradas (`[Pendiente de medir localmente]` sobre raíz cifrada/discos reales).
2. **`page cache` caliente en CPU tras TTL (`[Estimación analítica]`)**: al descargar el proceso tras vencer el TTL, las páginas limpias del GGUF permanecen en la caché de páginas de Linux mientras no exista presión de RAM. Al reactivar, los fallos suaves (*soft page faults*) resuelven desde DRAM a velocidad de bus en **`<5–15 ms`** sin E/S de disco y con coste de residencia eléctrico prácticamente nulo (`~0 W`).
3. **Ruptura de la carga perezosa en *offload* GPU/NPU (`[Publicado]` + `[Medido localmente]`)**: al descargar capas a VRAM discreta (`-ngl` en CUDA) o compilar/transferir a iGPU/NPU (Vulkan GTT o IR OpenVINO en búferes DMA), el motor debe leer todo el modelo de inmediato y compilar/cargar grafos y *shaders*. En la única medición local disponible en **Intel Core Ultra 7 258V (`Arc 140V` Vulkan0)** con **`Zenith-1.7B Q4_K_M`** (`1.107.408.736` bytes, contexto `2048`), la carga completa del modelo tardó **`4,61 s`** (`4,50 s` en Aster `0.1.0`), con `851 MB` de RSS del motor y `1,47 GB` de GTT asignada (`[Medido localmente]`, [`ciclo-0-1/INFORME.md`](../../mediciones/ciclo-0-1/INFORME.md#L297-L316)). En `125M` (`~76,6 MB` en `Q4_K_M`, `~14×` menor que `1.7B`) la transferencia se reducirá drásticamente, pero los tiempos reales de compilación de *pipelines* Vulkan/OpenVINO siguen `[Pendiente de medir localmente]`.

### 1.2 *Prefill* (`TTFT`, limitado por cómputo) frente a decodificación (limitada por ancho de banda)

Según el marco *roofline* formal de Yuan et al. (`[F152]`, `[Publicado]`):

- **Intensidad aritmética $I = \text{FLOPs}/\text{Byte}$ (`[Estimación analítica]`):**
  - **Decodificación ($B=1$, autorregresiva):** cada token generado ejecuta $\approx 2 N_{\text{activos}}$ FLOPs y lee de memoria los pesos cuantizados ($N_{\text{activos}} \cdot b_w / 8$ bytes) más la caché KV o estado recurrente. Despreciando temporalmente la KV en contexto corto, $I_{\text{decode}} \approx 16 / b_w$: **`1,0` FLOP/byte** en `FP16` ($b_w=16$), **`1,88` FLOP/byte** en `Q8_0` ($8{,}5$ bpw) y **`3,27` FLOP/byte** en `Q4_K_M` ($4{,}9$ bpw).
  - ***Prefill* ($B=1$, prompt de $P$ tokens, tiempo al primer token `TTFT`):** al reutilizar los pesos cargados sobre $P$ tokens simultáneos, $I_{\text{prefill}} \approx P \cdot (16 / b_w)$ (para $P=512$ en `Q4_K_M`, $I \approx 1.670$ FLOP/byte). Para una petición BookOS con ~`949` tokens de prefijo del sistema ([`01-auditoria.md`](../../01-auditoria.md#L67)), el *prefill* entra claramente en régimen **limitado por cómputo** en GPU/NPU/SIMD, mientras la decodificación cae muy por debajo del punto de cresta (*ridge point*), quedando **estrangulada por ancho de banda de memoria** (o por latencia de descuantización/kernels en CPU).
- **Puntos de cresta hardware ($I_{\text{ridge}} = \text{Pico OP/s} / \text{Ancho de banda}$):**
  - **RTX 4060 (`[F140]`):** `272 GB/s`; `60,45 TFLOPS` FP16 acum. FP16 (`30,22` acum. FP32) / `~121 TOPS` INT8 denso $\Rightarrow I_{\text{ridge}} \approx 111\text{–}222$ FLOP/byte FP16 (`~445` OP/byte INT8).
  - **Intel Core Ultra 7 258V (`[F163]`):** `136,5 GB/s` LPDDR5X-8533; `Arc 140V` (`64 TOPS` INT8) $\Rightarrow I_{\text{ridge}} \approx 469$ OP/byte; `NPU 4` (`47 TOPS` INT8) $\Rightarrow I_{\text{ridge}} \approx 344$ OP/byte.
  - **AMD Ryzen 5 8500G (`[F164]`):** `83,2 GB/s` DDR5-5200; `Radeon 740M` (4 CUs RDNA 3) $\Rightarrow I_{\text{ridge}}$ bajo en FP32 (`~7–17` FLOP/byte), aunque en CPU/iGPU el cuello real en SLM incluye descuantización SIMD/shader.

### 1.3 Efecto de residencia en caché L2/L3 (`15M–30M`) frente a ancho de banda (`125M–400M`) y techos teóricos

Un hallazgo arquitectónico fundamental en `<500M` es la **ruptura de régimen de caché** entre los pilotos (`15M–30M`) y los modelos objetivo (`125M–400M`):

- **Regímenes de caché (`[Estimación analítica]` a partir de especificaciones `[F140]`, `[F163]`, `[F164]`):**
  - **`15M`** (`Q4_K_M ≈ 9,2 MB`, `Q8_0 ≈ 15,9 MB`): cabe íntegramente en la **L2 de `24 MB` de la RTX 4060** (tanto Q4 como Q8), en la **L3 de `16 MB` (+ `6 MB` L2) del Ryzen 5 8500G**, y en `Q4_K_M` dentro de la **L3 de `12 MB` del Core Ultra 7 258V**. La decodificación abandona el bus DRAM/GDDR6 y pasa a estar acotada por ancho de banda L2/L3 y latencia de lanzamiento de kernels.
  - **`30M`** (`Q4_K_M ≈ 18,4 MB`, `Q8_0 ≈ 31,9 MB`): en `Q4_K_M` **todavía reside en la L2 de `24 MB` de la RTX 4060**, pero **desborda la L3 de `12 MB` (`258V`) y `16 MB` (`8500G`)**, cayendo al bus DRAM en CPU/APU.
  - **`125M`** (`Q4_K_M ≈ 76,6 MB`, `Q8_0 ≈ 132,8 MB`) y **`400M`** (`Q4_K_M ≈ 245,0 MB`, `Q8_0 ≈ 425,0 MB`): superan todas las jerarquías SRAM de las tres plataformas y quedan **estrictamente limitados por el ancho de banda de memoria externa (GDDR6 / LPDDR5X / DDR5)** más latencia secuencial por capa (`[F049]`: la relación profundidad/anchura altera hasta **`3,5×`** la latencia a igualdad de parámetros).

La tabla siguiente recoge los **techos teóricos *roofline* ($B=1$, contexto corto, 65 % de utilización efectiva de ancho de banda)** calculados en el dossier del Ciclo 2 (`[Estimación analítica]` — **NO son velocidades medidas en runtime**; en decodificación unitaria real `B=1` sobre GGUF, el lanzamiento de kernels, la lectura de KV y la descuantización suelen situar el rendimiento efectivo entre el `15 %` y el `45 %` del techo puro de bus):

| Modelo | Tamaño estimado (`Q4_K_M` / `Q8_0` / `ParetoQ-3b`) | RTX 4060 (`272 GB/s`, $\Delta P=104\text{ W}$) Techo `Q4` / `Q8` | Core Ultra 7 258V (`136,5 GB/s`, $\Delta P=25\text{ W}$) Techo `Q4` / `Q8` | Ryzen 5 8500G (`83,2 GB/s`, $\Delta P=53\text{ W}$) Techo `Q4` / `Q8` | Régimen dominante |
| --- | --- | --- | --- | --- | --- |
| **`15M`** | `9,2` / `15,9` / `~6,0 MB` | `~19.244` / `~11.093 tok/s` (`~0,005` / `~0,009 J/tok`) | `~9.657` / `~5.567 tok/s` (`~0,003` / `~0,004 J/tok`) | `~5.886` / `~3.393 tok/s` (`~0,009` / `~0,016 J/tok`) | **Residente en L2/L3** (`Q4` en las 3; latencia de lanzamiento/CPU). |
| **`30M`** | `18,4` / `31,9` / `~12,0 MB` | `~9.622` / `~5.547 tok/s` (`~0,011` / `~0,019 J/tok`) | `~4.829` / `~2.784 tok/s` (`~0,005` / `~0,009 J/tok`) | `~2.943` / `~1.697 tok/s` (`~0,018` / `~0,031 J/tok`) | **L2 en RTX 4060**; **bus DRAM** en `258V`/`8500G`. |
| **`125M`** | `76,6` / `132,8` / `~50,0 MB` | `~2.309` / `~1.331 tok/s` (`~0,045` / `~0,078 J/tok`) | `~1.159` / `~668 tok/s` (`~0,022` / `~0,037 J/tok`) | `~706` / `~407 tok/s` (`~0,075` / `~0,130 J/tok`) | **Ancho de banda VRAM/DRAM** + nº de capas (`30L` vs `16L`, `[F049]`). |
| **`400M`** | `245,0` / `425,0` / `~160,0 MB` | `~722` / `~416 tok/s` (`~0,144` / `~0,250 J/tok`) | `~362` / `~209 tok/s` (`~0,069` / `~0,120 J/tok`) | `~221` / `~127 tok/s` (`~0,240` / `~0,417 J/tok`) | **Ancho de banda VRAM/DRAM**; sensible a profundidad. |

> **Anclaje real medido localmente (`[Medido localmente]`):** con **`Zenith-1.7B Q4_K_M`** (`~1.056 MiB`) en **Core Ultra 7 258V (`Arc 140V` Vulkan0)**, `Zenith Inference 0.2.1` midió **`67,0 tok/s`** en generación p50, **`17,3 ms`** de primer token p50, **`47 / 49 / 535 ms`** en chat corto p50/p95/p99 y **`857 / 868 ms`** p50/p95 en orden completa del agente (`~24 %` del techo teórico de banda de `~280 tok/s` para 1,1 GB a 136,5 GB/s×0,65), frente a **`5,08–6,14 s`** p90 y `2,06 GiB` RSS en CPU ([`ciclo-0-1/INFORME.md`](../../mediciones/ciclo-0-1/INFORME.md), [`01-auditoria.md`](../../01-auditoria.md)). Todos los modelos `125M/400M` siguen `[Pendiente de medir localmente]`.

---

## 2. Memoria de caché KV, SWA, MLA (punto de cruce) y estados recurrentes (`125M` y `400M`)

Las cifras siguientes se verifican exactamente a partir de [`ConfigZenith`](../../../zenith_lm/configuracion.py) (`[Estimación analítica]`):
- **GQA**: $2 \cdot b_{kv} \cdot L \cdot C \cdot H_{kv} \cdot d_h$, donde $b_{kv} = 2\text{ B}$ (`f16`), $\frac{34}{32} = 1{,}0625\text{ B}$ (`q8_0` en bloques de 32), $\frac{18}{32} = 0{,}5625\text{ B}$ (`q4_0` en bloques de 32).
- **SWA `5:1` ($W=512$)**: solo las capas globales acumulan contexto $C$; las capas locales usan búfer circular acotado a $\min(C, 512)$. Split entero: `25 SWA + 5 Global` en `30L`, `14 SWA + 2 Global` en `16L` (`13:3` da `12,5 / 30,5 / 102,5 MiB`) y `27 SWA + 5 Global` en `32L`.
- **Híbrido `GDN 3:1` / `Mamba-2 3:1` / `RWKV-7`**: estado recurrente $O(1)$ en FP32 (`ConfigZenith.estado_gdn`: $4 \cdot L_{\text{gdn}} \cdot (H_q d_h^2 + 3(2H_{kv}+H_q)d_h)$) más caché KV `f16` de las capas globales restantes. Nota de trazabilidad: el dossier usa $L_{\text{glob}} = \lfloor L/4 \rfloor$ (`23 GDN + 7 GQA` en `30L` $\Rightarrow$ `st = 3,5 MiB`), mientras [`02-arquitecturas.md`](../../02-arquitecturas.md#L14-L19) usó `22 GDN + 8 GQA` (`15,34 / 195,34 MiB` a 2K/32K); ambos casos se muestran con claridad.
- **MLA (`[F015]`, `[F040]`, `[F033]`)**: guarda $c^{KV}$ ($d_c = d/2$) + clave RoPE desacoplada ($d_r = 32$) en `f16` = $2 \cdot (d_c + d_r)$ bytes/token/capa.

### 2.1 Tabla exacta de memoria de caché/estado por sesión (MiB) a `2K`, `8K` y `32K`

| Geometría Zenith LM | Contexto $C$ | `GQA f16` | `GQA q8_0` | `GQA q4_0` | `SWA 5:1` (`W=512`) | `GDN 3:1` (estado + KV) | `Mamba-2 3:1` (estado + KV) | `RWKV-7` puro (`f32`/`f16`) / `3:1` | `MLA` todas (`d_c=d/2, d_r=32`) | `SWA 5:1 + MLA global` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`125m_actual`** (`30L`, `d=576`, `9Q/3KV`) *(23:7 / 22:8 en GDN)* | `2.048` | `45,0` | `23,9` | `12,7` | `16,9` | **`14,0`** (`st=3,5`) *(o `15,3`)* | `17,3` (`st=6,8`) | `4,2`/`2,1` / `14,7` | `37,5` | `15,6` |
| | `8.192` | `180,0` | `95,6` | `50,6` | **`39,4`** | `45,5` (`st=3,5`) *(o `51,3`)* | `48,8` (`st=6,8`) | `4,2`/`2,1` / `46,2` | `150,0` | **`34,4`** |
| | `32.768` | `720,0` | `382,5` | `202,5` | **`129,4`** | `171,5` (`st=3,5`) *(o `195,3`)* | `174,8` (`st=6,8`) | `4,2`/`2,1` / `172,2` | `600,0` | **`109,4`** |
| **`125m_balanced`** (`16L`, `d=768`, `12Q/4KV`) *(14:2 SWA; 12:4 GDN)* | `2.048` | `32,0` | `17,0` | `9,0` | **`11,0`** | **`10,4`** (`st=2,4`) | `12,7` (`st=4,7`) | `3,0`/`1,5` / `10,2` | `26,0` | **`10,2`** |
| | `8.192` | `128,0` | `68,0` | `36,0` | **`23,0`** | `34,4` (`st=2,4`) | `36,7` (`st=4,7`) | `3,0`/`1,5` / `34,2` | `104,0` | **`20,0`** |
| | `32.768` | `512,0` | `272,0` | `144,0` | **`71,0`** | `130,4` (`st=2,4`) | `132,7` (`st=4,7`) | `3,0`/`1,5` / `130,2` | `416,0` | **`59,0`** |
| **`400m_actual`** (`32L`, `d=1024`, `16Q/4KV`) *(27:5 SWA; 24:8 GDN)* | `2.048` | `64,0` | `34,0` | `18,0` | **`23,5`** | **`22,4`** (`st=6,4`) | `28,6` (`st=12,6`) | `8,0`/`4,0` / `22,0` | **`68,0`** *(> GQA!)* | `24,1` |
| | `8.192` | `256,0` | `136,0` | `72,0` | **`53,5`** | `70,4` (`st=6,4`) | `76,6` (`st=12,6`) | `8,0`/`4,0` / `70,0` | **`272,0`** *(> GQA!)* | `56,0` |
| | `32.768` | `1.024,0` | `544,0` | `288,0` | **`173,5`** | `262,4` (`st=6,4`) | `268,6` (`st=12,6`) | `8,0`/`4,0` / `262,0` | **`1.088,0`** *(> GQA!)* | `183,5` |

### 2.2 Conclusiones técnicas sobre KV, cuantización de caché y el punto de cruce de MLA a `400M`

1. **Punto de cruce de `MLA` en `400M` (`[Estimación analítica]` sobre `[F015]`, `[F040]`):** en `DeepSeek-V2` (`[F015]`), `MLA` comprime MHA (`128` cabezas) a `512 + 64 = 576` elementos. Sin embargo, **`GQA-4` en `400m_actual` (`4 KV × 64`) ya almacena solo $2 \times 4 \times 64 = \mathbf{512\text{ elementos/token/capa}}$**. Si se aplica `MLA` a rango medio ($d_c = d/2 = 512$ siguiendo a Mehta et al. `[F040]` + $d_r = 32$), **MLA almacena `544` elementos (`+6,25 %`, `68,0 MiB` vs `64,0 MiB` a 2K; `1.088 MiB` vs `1.024 MiB` a 32K) y empeora frente a GQA-4**. Para que `MLA` reduzca KV a `400M`, exige $d_c + d_r < 2 H_{kv} d_h$ (p. ej. $d_c \le 256$, lo cual en `400M` arriesga cuello de botella de rango si el modelo sustituye GQA en todas las capas).
2. **`SWA 5:1` (`W=512`) supera a `GDN 3:1` a `8K–32K` sin estado matricial complejo:** en `125m_balanced` a `32K`, `SWA 5:1` baja la KV a **`71,0 MiB`** (`-86,1 %` frente a `512 MiB`), y en `400m_actual` baja de `1.024 MiB` a **`173,5 MiB`** (`-83,1 %`), superando al híbrido `GDN 3:1` (`262,4 MiB`) porque el `GDN 3:1` deja `8` capas globales en vez de `5` y carga `6,4 MiB` fijos de estado FP32. Además, `SWA` en `llama.cpp` mantiene búfer circular nativo sin requerir kernels recurrentes de estado matricial.
3. **Cuantización de caché KV (`q8_0` vs `q4_0`, `[Publicado]`, `[F162]`):** activar `-ctk q8_0 -ctv q8_0` recorta `~47 %` la KV (`45,0 -> 23,9 MiB` en `125m_actual` @ 2K; `1.024 -> 544 MiB` en `400m_actual` @ 32K) con impacto prácticamente nulo (`+0,0` a `+0,1 %` PPL). En cambio, `q4_0` (`-72 %`) añade `+0,5 %` a `+1,1 %+` de perplejidad, exige FlashAttention (`-fa on`) para cuantizar `V` y conlleva riesgo elevado de corromper recuperación exacta de argumentos y rutas en `ZB-Long` y `ZB-Tool`.

---

## 3. Cuantización específica para modelos `<500M` (PTQ frente a QAT)

### 3.1 Por qué la cuantización post-entrenamiento (PTQ) degrada desproporcionadamente a `<500M`

La literatura empírica demuestra que las recetas estándar de PTQ (`4-bit` o menos) validadas en `>=7B` **no son directamente extrapolables por debajo de `500M`**:

- **Leyes de escalado de Dettmers & Zettlemoyer (`[F153]`, `[Publicado]`, `[Demostrado SLM <500M]`):** evaluando modelos desde `125M` hasta `176B`, muestran que `4-bit` es el punto óptimo de bits totales, pero al caer a `3-bit` los modelos de `125M–350M` sufren una pérdida de capacidad abrupta e irrecuperable por redondeo de pesos.
- **Evaluación sistemática de PTQ desde `125M` (`Li et al. [F154]`, `[Publicado]`, `[Demostrado SLM <500M]`):** al aplicar `GPTQ`, `AWQ` y `SmoothQuant` entre `125M–350M` y `180B`, los modelos pequeños (`125M/350M`) carecen de redundancia paramétrica, degradan más bruscamente a `4-bit` y **su perplejidad media oculta colapsos severos en tareas de razonamiento y diálogo**.
- **`SLMQuant` (`[F155]`, `[Publicado]`, `[Demostrado SLM <500M]`):** primer banco dedicado específicamente a SLM (`SmolLM-135M`, `Qwen2.5-0.5B`) probando `SmoothQuant`, `OmniQuant` y `SpinQuant` (`[F157]`):
  - **`W8A8` (8 bits):** prácticamente sin pérdida (**`<0,5 %` caída de exactitud**).
  - **`W4A8` (4-bit pesos, 8-bit activaciones):** **precipicio severo** en MMLU, ARC, PIQA y HellaSwag; métodos diseñados para LLMs grandes como `OmniQuant` colapsan numéricamente (disparando PPL a cientos/miles), mientras las rotaciones ortogonales de **`SpinQuant` / `QuaRot` (`[F157]`)** suavizan valores atípicos pero tampoco alcanzan la paridad de 8 bits.
- **Explicación física por Relación Señal-Ruido (`SNR`, Zhou et al. `[F156]`, `[Publicado]`):** a diferencia de modelos `>7B` dominados por *outliers* aislados en activaciones, en `<500M` el error de cuantización de pesos se combina con una menor señal intrínseca por capa y **se amplifica a lo largo de la corriente residual**, degradando la SNR en las capas finales.
- **Comportamiento esperado de formatos GGUF en `125M–400M` (`[Publicado]` tendencias / `[Pendiente de medir localmente]` en Zenith):**
  - **`Q8_0` (`~8,5 bpw`):** línea base de fidelidad virtualmente idéntica a `FP16` ($\Delta\text{PPL} \approx +0{,}00\text{–}0{,}02$).
  - **`Q6_K` (`~6,6 bpw`):** reserva segura si `Q4_K_M` altera JSON o llamadas de herramientas.
  - **`Q4_K_M` (`~4,9 bpw`) e `IQ4_XS` (`~4,25–4,5 bpw` con `imatrix`):** utilizables en GQA modernos (`SmolLM2-360M`, `Qwen2.5-0.5B`) con `~1–3 %` subida de PPL, pero requieren verificación obligatoria sobre `ZB-Tool`, `ZB-Safety` y copia literal de rutas.
  - **`Q4_0` (`~4,5 bpw`), `Q3_K` (`~3,4–3,5 bpw`) y `Q2_K` (`~2,6 bpw`):** `Q4_0` es inferior a `Q4_K_M`; **`Q3_K` y `Q2_K` sufren colapso catastrófico por PTQ en `<500M`** (bucles repetitivos, JSON roto) y deben quedar prohibidos sin QAT.

### 3.2 QAT y modelos nativos de baja precisión (`ParetoQ`, `Spectra`, `BitNet b1.58`, `EfficientQAT`, `TorchAO`)

| Técnica / Estudio | Escala probada | Resultados verificados (`[Publicado]`) | Viabilidad e implicación para Zenith `125M–400M` |
| --- | --- | --- | --- |
| **`ParetoQ` (`[F158]`, NeurIPS 2025)** | `[Demostrado SLM <500M]` (`MobileLLM-125M`, `350M`, `600M`) | Marco QAT unificado (`1 / 1.58 / 2 / 3 / 4` bits) con *Stretched Elastic Quantizer*. En `125M` (media 8 tareas / PPL): BF16 **`48,5 / 15,1`** vs **4-bit QAT `48,7 / 14,1`** (¡supera a BF16!) vs 3-bit `47,9 / 15,0` vs 2-bit `47,1 / 18,2` vs 1,58-bit `46,5 / 20,0`. En `350M`: BF16 **`54,8 / 10,5`** vs **4-bit `55,0 / 10,3`** vs 3-bit `54,7 / 10,9` vs 2-bit `52,8 / 12,5`. Transición de fase entre 2 y 3 bits; **2–3 bits marcan la frontera Pareto tamaño–exactitud**. | **Prioridad alta:** **QAT de 4 bits (o 3 bits)** en fase final `WSD` protege `ZB-Tool`/`ZB-Safety` superando la pérdida de PTQ; **2-bit QAT** es la única vía viable hacia `<50 MB` sin colapso. |
| **`Spectra` (`[F159]`)** | `[Demostrado SLM <500M]` (`54` modelos `99M–3.9B`, `300B` tokens) | Compara `FloatLM` (FP16), `QuantLM` (PTQ) y `TriLM` (ternario nativo `1.58-bit`). Demuestra que **por debajo de `~1B` (`99M–390M`), `FP16` supera sistemáticamente al ternario nativo**, y el punto de cruce ternario emerge cerca de `1B–3.9B`. | **Descarta entrenar `125M–400M` en ternario puro 1.58-bit desde cero** cuando prima la inteligencia por parámetro. |
| **`BitNet b1.58` / `bitnet.cpp` (`[F160]`)** | `[Demostrado >1B]` (`700M–3B+`) y kernels CPU | Kernels `I2_S`, `TL1` (ARM LUT 2-trit) y `TL2` (x86 LUT 3-trit/5-bit): **`2,37–6,17×`** velocidad y **`-71,9%` a `-82,2%`** energía en CPU x86 (`1,37–5,07×` y `-55,4%` a `-70,0%` en ARM) frente a FP16 `llama.cpp`. | **Limitaciones `<500M`:** pérdida frente a 3–4 bit QAT (`51,4` vs `55,0` en `350M`, `[F158]`), sobrecoste de cuantización `absmax` por token con dimensiones estrechas y **ausencia de kernels ternarios nativos en Vulkan iGPU (`Arc 140V`, `Radeon 740M`) o NPU 4**. |
| **`EfficientQAT` + `Gemma 3 TorchAO QAT` (`[F161]`)** | `[Demostrado >1B]` (`TorchAO` aplicable a SLM) | `EfficientQAT` reduce el coste de QAT separando entrenamiento por bloques (Block-AP) y ajuste de paso (E2E-QP). `Gemma 3 QAT` con `TorchAO` (`INT4` STE) recorta `~3×` memoria manteniendo precisión casi BF16. | **Ruta recomendada de producto:** evaluar primero `Q8_0` y `Q4_K_M` (`imatrix`) en `llama.cpp`; si `Q4_K_M` degrada herramientas o copiado literal en `125M`, aplicar **QAT INT4 (`TorchAO` / `ParetoQ`)** en el tramo final de ajuste supervisado. |

---

## 4. Runtimes, backends hardware e independencia arquitectónica en Rust

### 4.1 Ecosistema actual de `llama.cpp / ggml` (`[F162]`) frente a motores alternativos (`[F203]`)

El binario `llama-server` actual de BookOS corresponde a la revisión histórica `39febd2ad` limitada en Zenith al grafo `qwen3`. Sin embargo, **`llama.cpp` *upstream* actual (`[F162]`, `[Publicado]`)** ofrece cobertura directa y madura para prácticamente todas las arquitecturas híbridas modernas:

- **Grafos soportados en `llama.cpp` *upstream*:** `GQA` + `SWA` (búfer circular `--swa-full`), `Gated DeltaNet` (`qwen35.cpp`, `GATED_DELTA_NET` / `fused_gdn_ch` en CPU, CUDA, Metal y Vulkan), `Mamba` y `Mamba-2` puros e híbridos (`llama_memory_recurrent`), `RWKV-6` y `RWKV-7`, `MLA` (`deepseek2.cpp`), `LFM2`, `Granite Hybrid` (Mamba-2 + GQA), `MoE`, y tipos ternarios `TQ1_0` / `TQ2_0` (`~1,69` / `~2,06 bpw`).
- **Backends hardware en `llama.cpp` (`ggml`):**
  - **x86-64 (`ggml-cpu`):** `AVX2`, `AVX-512`, `AVX-VNNI`, `AVX512-VNNI`, `AMX`.
  - **ARM64 (`ggml-cpu`):** `NEON`, `DotProd`, `i8mm`, `SME/SME2`, **Arm KleidiAI** (`-DGGML_CPU_KLEIDIAI=ON`).
  - **GPU / NPU:** `CUDA` (SM 8.9 RTX 4060), **`Vulkan` (`ggml-vulkan`)** (cubre simultáneamente **AMD Radeon 740M RDNA 3**, **Intel Arc 140V Xe2** y NVIDIA), `SYCL`, y **`OpenVINO` (`ggml-openvino`)** (`GGML_OPENVINO_DEVICE=NPU` hacia NPU 4).

Comparativa de motores complementarios para despliegue multi-hardware:

| Motor | Licencia (`[F203]`, `[F162]`) | Hardware objetivo ideal | Fortalezas | Limitaciones para Zenith `15M–400M` |
| --- | --- | --- | --- | --- |
| **`llama.cpp` / `ggml`** | `MIT` | CPU x86/ARM, Vulkan iGPU (AMD+Intel), CUDA, OpenVINO NPU | Ecosistema GGUF único, soporte `mmap`, GDN/Mamba-2/RWKV-7/SWA/MLA nativos, gramáticas/XGrammar (`[F088]`). | Añadir mecanismos inéditos (p. ej. `Canon` + `RNoPE` o híbridos paralelos `Hymba` propios) exige mantener parches en `ggml` o actualizar `llama-server`. |
| **`OpenVINO GenAI`** | `Apache-2.0` (+ § 3) | Intel **Core Ultra (`Arc 140V` y `NPU 4`)** | IR con estado KV, `INT4` simétrico / `NF4`, particionado `NPUW`. | `NPU 4` exige cuantización simétrica INT4/NF4 y formas estáticas acotadas; no cubre AMD Radeon 740M ni NVIDIA RTX 4060. |
| **`ONNX Runtime GenAI`** | `MIT` | CPU, DirectML, QNN, OpenVINO EP | Estándar industrial para clasificadores/embeddings (ya usado en `Zenith Data` `[F210]`). | Soporte pobre para operadores recurrentes nuevos (`GDN`, `RWKV-7`) sin nodos personalizados. |
| **`ExecuTorch`** | `BSD-3-Clause` | Móvil / Edge (`XNNPACK`, Vulkan, QNN, CoreML) | Exportación directa `torch.export()`, soporte nativo de **`ParetoQ` 2-bit / 1.58-bit (`[F158]`)** y `TorchAO INT4`. | Menos maduro en escritorio Linux con iGPUs AMD/Intel que `llama.cpp` Vulkan u OpenVINO. |
| **`MLC-LLM`** | `Apache-2.0` (TVM) | GPUs Vulkan, WebGPU, CUDA, ROCm | Kernels compilados AOT con Apache TVM. | Compilación AOT pesada por forma/arquitectura y ecosistema reducido para híbridos `GDN`/SSM recientes. |

### 4.2 Independencia arquitectónica: desarrollo nativo en Rust dentro de `Zenith Inference`

Dado que **Zenith Inference** (`0.2.1`) ya está escrito en **Rust**, el criterio de independencia arquitectónica del Ciclo 2 descarta quedar atados a las arquitecturas que `llama.cpp 39febd2ad` traiga por defecto. Si la ablación de Ciclo 2 demuestra una ventaja robusta de una arquitectura propia (por ejemplo, `SWA + RNoPE + Canon` o `GDN/Mamba-2 + Canon` o cuantización `ParetoQ 2–3 bit`), existen tres vías en Rust:

1. **Vía pragmática de corto plazo — Actualizar `llama.cpp` + extensión propia de `ggml` tras FFI Rust (`[F162]`):** actualizar el motor de `zenith-inference` desde `39febd2ad` a `llama.cpp` *upstream* habilita inmediatamente `GDN`, `Mamba-2`, `SWA` y `RWKV-7`. Si Zenith añade capas ligeras como convoluciones causales **`Canon` ($k=4$)** (`[F043]`) o **`RNoPE`** (`[F070]`), basta implementar un pequeño operador `ggml` en C/Vulkan/CPU sin reescribir todo el ecosistema de cuantización (`Q4_K_M`/`Q8_0`), `mmap` ni gramáticas estructuradas.
2. **Vía Rust puro `Candle` / `mistral.rs` (`[F203]`):** ofrece ejecución limpia en Rust sobre CPU y CUDA (y soporte GGUF en `mistral.rs`), **pero carece hoy de un backend Vulkan/WGPU maduro para iGPUs AMD Radeon 740M e Intel Arc 140V y carece de soporte NPU**, lo que penalizaría a los dos equipos objetivo de escritorio y portátil sin GPU NVIDIA.
3. **Vía Rust puro estratégica — `Burn` + `CubeCL` (`burn-wgpu`, elegir `Apache-2.0` `[F203]`):** compila *kernels* escritos en Rust (`#[cube]`) hacia **Vulkan, WebGPU, CUDA, ROCm y Metal** desde una única base de código. Es la ruta nativa en Rust más sólida a medio plazo si Zenith LM adopta grafos o kernels inéditos (`ParetoQ` 2–3 bits, híbridos paralelos `Hymba` o `Canon` fusionado) totalmente independientes de `llama.cpp`, asumiendo el coste de ingeniería de implementar cargadores, caché KV paginada/circular y núcleos de descuantización a la altura de `ggml-vulkan`.

---

## 5. Eficiencia Energética Real sobre las tres plataformas de referencia

### 5.1 Especificaciones verificadas de las tres plataformas (`[Publicado]`)

| Especificación oficial | **NVIDIA GeForce RTX 4060 8 GB** (`[F140]`) | **AMD Ryzen 5 8500G** (`[F164]`) | **Intel Core Ultra 7 258V** (`[F163]`) |
| --- | --- | --- | --- |
| **Silicio y nodo** | `AD107-400` (Ada `SM 8.9`), TSMC 4N | **Phoenix 2** (`137 mm²`), TSMC 4nm FinFET | **Lunar Lake**, nodo TSMC N3B (cómputo) |
| **Núcleos CPU / Cómputo** | `3.072` CUDA cores, `96` Tensor cores 4.ª gen (solo GPU) | **`2× Zen 4`** (`4,1/5,0 GHz`) + **`4× Zen 4c`** (`3,3/3,7 GHz`), `6C/12T`, `16 MB` L3 + `6 MB` L2 | **`4P Lion Cove`** (`3,7/4,8 GHz`) + **`4E Skymont`** (`2,2/3,7 GHz`), `8C/8T` (sin HT), `12 MB` L3 |
| **GPU integrada** | N/A (PCIe 4.0 x8 discreta) | **`Radeon 740M`** (`RDNA 3`, `4 CUs` / 256 SPs, hasta `2,8 GHz`, `~0,57–1,43 TFLOPS` FP32) | **`Arc 140V`** (`Xe2`, `8` núcleos Xe2, hasta `1,95 GHz`, **`64 TOPS INT8`**) |
| **NPU dedicada** | No (Tensor Cores en GPU) | **NO tiene NPU Ryzen AI / XDNA** *(el silicio Phoenix 2 omite la XDNA presente en 8600G/8700G)* | **`Intel AI Boost` (`NPU 4`): `47 TOPS INT8`** |
| **Memoria y ancho de banda** | `8 GB GDDR6` (128-bit, 17 Gbps) $\rightarrow$ **`272 GB/s`**, `24 MB` L2 | Doble canal `DDR5-5200` $\rightarrow$ **`83,2 GB/s`** | **`32 GB LPDDR5X-8533`** en paquete (128-bit) $\rightarrow$ **`136,5 GB/s`** |
| **TDP / TGP** | **`115 W` TGP** (`~110 W` carga sostenida) | **`65 W` TDP** (`45–65 W` cTDP) | **`17 W` Base (PBP)** / **`8 W` mín.** / **`37 W` Turbo (MTP)** |
| **Consumo en reposo (`[Publicado]` / `[Pendiente]`)** | **`~10–12 W` reales en pared/PCIe** (`~4–6 W` estado P8 + **`~5–10 W` de penalización PCIe si queda un contexto CUDA abierto**). *Nota: NVML reporta lectura falsa de `~50–53 W`.* | `~10–15 W` paquete (`~22–30 W` escritorio AM5 en pared con ASPM activo). | Sub-vatio a `~2–5 W` SoC en reposo (`[Pendiente de medir localmente]` en el portátil Galaxy Book5 Pro). |

> **Confirmación crítica de hardware (`Ryzen 5 8500G`):** el **Ryzen 5 8500G** emplea el silicio compacto **Phoenix 2** y **carece por completo de NPU Ryzen AI / XDNA** (`[F164]`). Toda inferencia local de BookOS en esa plataforma debe ejecutarse en **CPU (`AVX2`/`AVX-512` ruta de 256 bits) o en la iGPU `Radeon 740M` vía `Vulkan`** (`ggml-vulkan`), sin depender de backends NPU.

### 5.2 Métricas primarias de energía normalizadas por utilidad

Para evaluar **Zenith LM** con rigor científico y evitar optimizar métricas engañosas, la selección de arquitectura y cuantización adopta cuatro métricas energéticas normalizadas:

1. **Energía por token (`J/token` = $\Delta E_{\text{inc}} / N_{\text{tokens}}$) separando *prefill* y *decode* (`[F167]`, `[F168]`, `[F172]`):**
   - *TokenPowerBench* (`[F168]`, `[Publicado]`) demuestra que pasar de `2K` a `10K` tokens de contexto multiplica por **`~3×`** los `J/token` por el peso cuadrático/lineal del *prefill* y la lectura de caché KV. Por ello, arquitecturas híbridas con estado constante (`GDN`/`Mamba-2`) o ventana deslizante (`SWA 5:1`) ahorran energía eléctrica real en sesiones largas de BookOS, no solo MiB.
   - Zähl et al. (`[F172]`, `[Publicado]`) midieron en GPUs de consumo que modelos `0.5B–1.1B` operan alrededor de **`~0,27–0,32 J/token`** y que la **elección de arquitectura por sí sola induce hasta `4,4×` de variación en `J/token`** a igualdad aproximada de parámetros.
2. **Energía por petición completada (`J/petición`) y Energía por respuesta correcta (`J/respuesta correcta` o *Intelligence per Joule*, `[F169]`, `[F170]`):**
   - `[F169]` (`[Publicado]`) demuestra que las estrategias de cómputo en tiempo de prueba como *Chain-of-Thought* extenso o voto mayoritario en SLMs multiplican el consumo energético entre **`130×` y `150×`** por petición.
   - En un asistente de escritorio como BookOS, un modelo `125M` que responde directo en 1 turno (`~20–60` tokens JSON) y se abstiene cuando procede consume **dos órdenes de magnitud menos julios por orden correcta** que un modelo que necesita turnos de corrección, recuperaciones múltiples de compactación o trazas largas de razonamiento. En coherencia con `[F170]`, las ablaciones de Ciclo 2 evaluarán **`J / orden correcta en ZB-Tool+ZB-Safety`** (o `J / resumen válido sin pérdida` en compactación).
3. **Rendimiento por vatio incremental (`tok/s/W = tok/s ÷ (P_activo - P_reposo)`):** aísla la eficiencia del silicio y del kernel descontando el consumo basal del sistema.
4. **Control conjunto DVFS (`EnerInfer` `[F171]`, `[Publicado]`):** ajustar dinámicamente frecuencia de NPU y memoria recorta **`-44 %` el consumo** y eleva **`+38 %` los `tok/J`** manteniendo fluidez interactiva (`>10 tok/s`), línea directa de optimización futura junto a `org.bookos.BatteryAI`.

### 5.3 La paradoja `Arc 140V` frente a `NPU 4` en Intel Core Ultra 7 258V

En Lunar Lake (`[F163]`, `136,5 GB/s` compartidos en paquete), comparar la **iGPU `Arc 140V` (`64 TOPS INT8`)** frente a la **`NPU 4` (`47 TOPS INT8`)** revela una paradoja energética crucial (`[Publicado]` en pruebas OpenVINO en Linux / `[Pendiente de medir localmente]` en Zenith `125M/400M`):

- Aunque `NPU 4` consume menos potencia instantánea (`~8–10 W` menos de pico frente a `Arc 140V`), la decodificación autorregresiva de un LLM está limitada por el **ancho de banda de memoria (`136,5 GB/s`)** y la flexibilidad de operadores.
- `Arc 140V` aprovecha todo el bus LPDDR5X-8533 con mayor paralelismo de memoria y genera tokens considerablemente más rápido (p. ej., `67,0 tok/s` ya medidos localmente en Vulkan con `Zenith-1.7B`), completando la orden y devolviendo el SoC al reposo profundo (`C-states`) mucho antes. Como resultado, **`Arc 140V` suele igualar o superar a `NPU 4` en `J/token` y `J/petición`** para generación interactiva (`chat` / `tool calling` bajo demanda).
- En contraste, **`NPU 4` resulta superior para cargas continuas de baja potencia en segundo plano** (VAD, ASR/Whisper continuo o *embeddings* semánticos periódicos) porque mantiene dormidos tanto los núcleos CPU Lion Cove/Skymont como la iGPU Xe2.

### 5.4 Coste de residencia frente a recarga bajo demanda (equilibrio TTL `τ_be`) e impacto en batería

Mantener un modelo cargado en memoria tiene costes eléctricos radicalmente distintos según el dispositivo de residencia (`[Estimación analítica]` sobre comportamiento `[Publicado]`):

1. **GPU discreta (RTX 4060 8 GB):** mantener un contexto CUDA abierto en VRAM (por ejemplo un servidor `llama-server` con `-ngl` permanente sin descargar) impide que la tarjeta y el enlace PCIe entren en los estados de suspensión profunda (`D3` / ASPM), imponiendo una **penalización de reposo de $\Delta P_{\text{res}} \approx 5\text{–}10\text{ W}$ continuos** sobre el reposo real (`~4–6 W` núcleo P8). Recargar bajo demanda un modelo `125M–400M` (`~77–245 MB` en `Q4_K_M`) desde *page cache* o NVMe requiere $t_{\text{load}} \approx 15\text{–}60\text{ ms}$ con una energía transitoria $E_{\text{reload}} \approx 0{,}2\text{–}2{,}0\text{ J}$. El **punto de equilibrio temporal** resulta:
   $$\tau_{\text{be}} = \frac{E_{\text{reload}}}{\Delta P_{\text{res}}} \approx \frac{0{,}2\text{–}2{,}0\text{ J}}{5\text{–}10\text{ W}} \approx \mathbf{0{,}05\text{–}0{,}4\text{ s}}$$
   **Implicación directa:** dejar un contexto CUDA residente más de **medio segundo** sin peticiones ya gasta más energía que descargar la VRAM tras un TTL corto (p. ej. `30–120 s`). Para asistentes interactivos esporádicos, **descargar el contexto CUDA es obligatorio energéticamente**.
2. **CPU con `mmap` y `page cache` caliente:** mantener el archivo GGUF mapeado o en caché limpia del kernel Linux implica **$\Delta P_{\text{res}} \approx 0\text{ W}$** (DRAM autorrefrescada sin hilos activos ni bloqueo de estados `C-state` de CPU/PCIe; recordar además que en `Zenith Inference 0.2.1` ya se redujo el vigilante en reposo de `137` a `3` cambios de contexto/minuto, aunque allí sin medida eléctrica directa). Por tanto, para un modelo `125M` (`~77 MB`), **CPU `mmap` en caliente + descarga TTL de GPU es energéticamente imbatible en reposo**.
3. **Impacto real en batería (`Wh`):** en una batería típica de portátil Lunar Lake (`~50–65 Wh`), ejecutar **`1.000` órdenes BookOS al día** a `0,5–2,0 J/orden` consume apenas $500\text{–}2.000\text{ J} = \mathbf{0{,}14\text{–}0{,}56\text{ Wh}}$ (**`<1 %` de la batería diaria**). Por el contrario, un único error de software que mantenga `+5 W` activos de fondo (contexto CUDA colgado, NPU/reloj de memoria fijado o sondeo continuo) drena **`5 Wh/h` (`~8–10 %` de batería cada hora)**.

### 5.5 Herramientas de medición energética en Linux y las dos trampas críticas de NVML en RTX 4060

El arnés `ZB-Energy` ([`07-zenithbench.md`](../../07-zenithbench.md), [`05-integracion.md`](../../05-integracion.md)) debe instrumentar cada plataforma con sus sensores nativos y evitar errores sistemáticos documentados en la literatura:

| Plataforma | Sensores Linux nativos y bibliotecas | Protocolo obligatorio y trampas verificadas (`[Publicado]`) |
| --- | --- | --- |
| **Intel Core Ultra 7 258V** | **Intel RAPL** (`/sys/class/powercap/intel-rapl`: `pkg`, `pp0` cores, `pp1` uncore/iGPU `Arc 140V`, `dram`, `psys`) + **batería ACPI** (`/sys/class/power_supply/BAT*/power_now`, $\mu\text{W}$). | Calcular siempre $\Delta E / \Delta t$ restando línea base estable en reposo. En batería (`power_now`), fijar brillo de pantalla, gobernador, perfil de energía (`balanced` vs `performance`), red y temperatura inicial (`[05-integracion.md]`), integrando ventanas continuas para absorber latencia de actualización ACPI. |
| **AMD Ryzen 5 8500G** | **AMD RAPL** (`amd_energy` / `powercap` por núcleo y paquete) + **`amdgpu` `hwmon`** (`/sys/class/drm/card*/device/hwmon/hwmon*/power1_average` en $\mu\text{W}$ para `Radeon 740M` / SoC). | Verificar si `amd_energy` está cargado en el kernel y medir paquete + SoC completos, además de validar en pared con vatímetro externo si la placa base oculta consumo de VRM/DRAM. |
| **NVIDIA RTX 4060 8 GB** | **NVML** (`nvidia-smi` / `nvmlDeviceGetPowerUsage` / `nvmlDeviceGetTotalEnergyConsumption`) + **`Zeus` (`ZeusMonitor`, `[F167]`)** + vatímetro de pared calibrado. | **ADVERTENCIA 1 — Muestreo parcial *box-car* (`Yang et al., SC24 [F165]`):** los sensores NVML promedian ventanas de `100 ms–1 s` con ciclo de trabajo parcial, generando **error `>70 %` en micro-pruebas breves** (como una orden de `125M` que dura `<50 ms`). **Solución:** medir ráfagas continuas de $K$ peticiones durante **`5–30 s` en estado estacionario**, sincronizando `cudaDeviceSynchronize()` y usando `nvmlDeviceGetTotalEnergyConsumption` (mJ acumulados).<br>**ADVERTENCIA 2 — Bug de suelo `~50–53 W` en reposo de RTX 4060 (`[Publicado]`):** la telemetría NVML de muchas RTX 4060 se queda estancada reportando **`~50–53 W` en reposo** cuando la medición física real en pared/PCIe es **`~10–12 W`**. **Nunca restar ni dar por bueno el reposo reportado por NVML en RTX 4060 sin contrastar con medidor de pared.** |
| **Marcos transversales (`Zeus` vs `CodeCarbon`)** | **`ZeusMonitor` (`[F167]`)** frente a **`CodeCarbon` (`[F166]`)**. | **Límite de `CodeCarbon` (`Fischer [F166]`):** cuando recurre a estimaciones por TDP diverge entre **`-60 %` y `+190 %`**, e incluso leyendo RAPL/NVML sin calibración externa presenta hasta **`~40 %` de error** frente a medidores físicos de pared. En `ZB-Energy` usar lectura directa RAPL/NVML/`power_now` + calibración de pared en escritorio, nunca estimaciones por TDP. |

---

## 6. Separación estricta: qué es estimación y qué falta medir localmente (`ZB-Energy`)

| Elemento | Estado actual | Trabajo pendiente en hardware físico |
| --- | --- | --- |
| **Latencia y RSS de `Zenith-1.7B Q4_K_M` en `Arc 140V` Vulkan y CPU** | `[Medido localmente]` (`67,0 tok/s`, `17,3 ms` TTFT, `4,61 s` carga Vulkan0, `851 MB` RSS / `1,47 GB` GTT; `5,08–6,14 s` p90 en CPU). | Repetir las mismas sondas con pesos propios `15M/30M/125M/400M` (`ZI-12`) en `Arc 140V`, `CPU 258V`, `Ryzen 5 8500G` (CPU + `Radeon 740M` Vulkan) y `RTX 4060` (CUDA + Vulkan). |
| **Techos `tok/s` y `J/token` por escala (`15M–400M`)** | `[Estimación analítica]` (*roofline* 65 % BW efectiva; sección §1.3). | Implementar la sonda eléctrica **`ZB-Energy`** sobre RAPL, `amdgpu hwmon`, NVML en ventanas de `5–30 s` + vatímetro de pared y `BAT*/power_now`. |
| **Degradación de `ZB-Tool`/`ZB-Safety` bajo `Q8_0` / `Q4_K_M` / `ParetoQ` 3–4 bit** | `[Publicado]` para modelos ajenos (`SLMQuant`, `ParetoQ`, `Spectra`). | Medir exactamente pérdida de acierto JSON, abstención y recuperación `ZB-Long` en `Zenith 125M/400M` tras cuantizar PTQ frente a QAT INT4 (`TorchAO`). |
| **Paradoja `Arc 140V` vs `NPU 4` y TTL `τ_be` en RTX 4060** | `[Publicado]` en modelos externos / `[Estimación analítica]` $\tau_{\text{be}} \approx 0{,}05\text{–}0{,}4\text{ s}$. | Medir `J/petición` end-to-end (incluyendo carga `mmap`/Vulkan/OpenVINO NPU y descarga TTL) en las tres máquinas de referencia. |
