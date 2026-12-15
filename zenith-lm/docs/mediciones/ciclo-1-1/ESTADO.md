# Ciclo 1.1 · Identificación detallada de idioma y detección semántica local

Continuación directa del [Ciclo 1](../ciclo-1/ESTADO.md) dentro de `zenith-lm/`, manteniendo intactos los artefactos, mediciones y pruebas del Ciclo 1 y conservando todos los textos, representaciones y pesos en local.

## 1. Recurso semántico local y separación de Zenith LM

El codificador auxiliar se integra en [`zenith_data/semantico.py`](../../../zenith_data/semantico.py) y se mantiene separado de `zenith_lm/`: ningún archivo bajo `zenith_lm/` importa `semantico`, `.recursos` ni `onnxruntime` (comprobado en [`test_ciclo_1_1.py`](../../../tests/test_ciclo_1_1.py)).

| Elemento | Valor verificado |
| --- | --- |
| Modelo y revisión | `intfloat/multilingual-e5-small` · `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Licencia declarada | `MIT` |
| Directorio local | `zenith-lm/.recursos/e5-small/` (excluido en [`.gitignore`](../../../.gitignore)) |
| `model_qint8_avx512_vnni.onnx` | `118.346.824` bytes · SHA-256 `dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88` |
| `tokenizer.json` | `17.082.730` bytes · SHA-256 `0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39` |
| Runtime local | `onnxruntime 1.31.1` (`CPUExecutionProvider`) · `tokenizers 0.23.3` |

`CodificadorE5` ejecuta inferencia unitaria (`batch_size=1`) para evitar la deriva observada al rellenar lotes con cuantización dinámica (`0,0165` de diferencia máxima entre lote y unidad), aplica caché LRU acotada (`8.192` entradas), centra cada representación frente a 12 anclas neutras por idioma (`_ANCLAS_REFERENCIA`, disjuntas de `ZenithBench`, `BookOS` y los conjuntos de prueba) y calcula similitud simétrica `query`/`passage` autonormalizada (`sym_lang_self`).

## 2. Separación independiente de conjuntos

Los conjuntos [`conjuntos_idioma.json`](conjuntos_idioma.json) (`sha256`: `c7603627cf71551e0e657523e0ecbfe2593ced267011313ba0ee7b589d62cb31`) y [`conjuntos_contaminacion.json`](conjuntos_contaminacion.json) (`sha256`: `15f263871bd1b464ce8ac6e6f8c191d142c4516af762274874207dc75a95a5a2`) separan las familias temáticas de `ajuste` y `evaluacion`:

- Idioma: `23` familias en `ajuste` (`126` ejemplos) y `26` familias en `evaluacion` (`159` ejemplos).
- Contaminación: `12` familias protegidas en `ajuste` (`72` casos: `36` fugas / `36` limpios) y `15` familias protegidas en `evaluacion` (`120` casos: `60` fugas / `60` limpios).
- Solapamiento de familias entre `ajuste` y `evaluacion`: `0`. Solapamiento de textos normalizados con `banco()`, `CONTROL_FUGAS`, `PROTEGIDOS` o `_ANCLAS_REFERENCIA`: `0`.

La calibración de [`filtros.py`](../../../zenith_data/filtros.py) y de `UMBRAL_SEMANTICO` en [`contaminacion.py`](../../../zenith_data/contaminacion.py) se realizó exclusivamente sobre `ajuste` antes de fijar el código y ejecutar [`evaluar_ciclo_1_1.py`](evaluar_ciclo_1_1.py). Los resultados completos figuran en [`resultados.json`](resultados.json).

## 3. Identificación detallada de idioma (`zenith_data/filtros.py`)

Se conserva `identificar_idioma(texto) -> tuple[str | None, float]` (devuelve `(idioma, margen)` en `monolingue` y `(None, 0.0)` en el resto) y se añade `analizar_idioma(texto) -> ResultadoIdioma` con cuatro estados (`monolingue`, `multilingue`, `ambiguo`, `no_identificable`), tupla de idiomas detectados, margen, puntuaciones por lengua y motivo explícito.

### 3.1 Conjunto de ajuste (`126` ejemplos · `0,1143 ms/texto`)

Exactitud global: **`125/126` (`0,9921`)**. Único error: `aj-es-14` (`es` → `ambiguo` por vocabulario compartido).

| Clase | Total real | Predichos | Precisión | Cobertura | Falsos positivos | Falsos negativos |
| --- | ---: | ---: | --- | --- | --- | --- |
| `es` | 28 | 27 | `27/27` (1,0000) | `27/28` (0,9643) | `0/98` (0,0000) | `1/28` (0,0357) |
| `ca` | 28 | 28 | `28/28` (1,0000) | `28/28` (1,0000) | `0/98` (0,0000) | `0/28` (0,0000) |
| `en` | 28 | 28 | `28/28` (1,0000) | `28/28` (1,0000) | `0/98` (0,0000) | `0/28` (0,0000) |
| `multilingue` | 15 | 15 | `15/15` (1,0000) | `15/15` (1,0000) | `0/111` (0,0000) | `0/15` (0,0000) |
| `ambiguo` | 12 | 13 | `12/13` (0,9231) | `12/12` (1,0000) | `1/114` (0,0088) | `0/12` (0,0000) |
| `no_identificable` | 15 | 15 | `15/15` (1,0000) | `15/15` (1,0000) | `0/111` (0,0000) | `0/15` (0,0000) |

### 3.2 Conjunto independiente de evaluación (`159` ejemplos · `0,1122 ms/texto`)

Exactitud global: **`139/159` (`0,8742`)**.

| Clase | Total real | Predichos | Precisión | Cobertura | Falsos positivos | Falsos negativos |
| --- | ---: | ---: | --- | --- | --- | --- |
| `es` | 36 | 31 | `31/31` (1,0000) | `31/36` (0,8611) | `0/123` (0,0000) | `5/36` (0,1389) |
| `ca` | 36 | 27 | `26/27` (0,9630) | `26/36` (0,7222) | `1/123` (0,0081) | `10/36` (0,2778) |
| `en` | 36 | 38 | `36/38` (0,9474) | `36/36` (1,0000) | `2/123` (0,0163) | `0/36` (0,0000) |
| `multilingue` | 18 | 13 | `13/13` (1,0000) | `13/18` (0,7222) | `0/141` (0,0000) | `5/18` (0,2778) |
| `ambiguo` | 15 | 27 | `15/27` (0,5556) | `15/15` (1,0000) | `12/144` (0,0833) | `0/15` (0,0000) |
| `no_identificable` | 18 | 23 | `18/23` (0,7826) | `18/18` (1,0000) | `5/141` (0,0355) | `0/18` (0,0000) |

Matriz de confusión en `evaluacion` (filas = clase real, columnas = predicción):

| Real \ Pred | `es` | `ca` | `en` | `multilingue` | `ambiguo` | `no_identificable` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `es` | 31 | 0 | 0 | 0 | 3 | 2 | 36 |
| `ca` | 0 | 26 | 0 | 0 | 8 | 2 | 36 |
| `en` | 0 | 0 | 36 | 0 | 0 | 0 | 36 |
| `multilingue` | 0 | 1 | 2 | 13 | 1 | 1 | 18 |
| `ambiguo` | 0 | 0 | 0 | 0 | 15 | 0 | 15 |
| `no_identificable` | 0 | 0 | 0 | 0 | 0 | 18 | 18 |

### 3.3 Comparativa histórica en los `297` casos paralelos

Después de fijar `filtros.py`, la exactitud en los `297` casos de `paralelas.tsv` sube de **`108/297` (`0,3636`)** en el Ciclo 1 a **`258/297` (`0,8687`)** en el Ciclo 1.1, con **cero confusiones cruzadas entre `es`, `ca` y `en`**. Los `39` casos no clasificados como monolingües quedan en `ambiguo` (`33`) o `no_identificable` (`6`).

| Idioma real | TP | Predichos | Precisión | Cobertura | Falsos positivos | Falsos negativos | Matriz (`es / ca / en / multi / amb / no_id`) |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `es` | 79 | 79 | `79/79` (1,0000) | `79/99` (0,7980) | `0/198` (0,0000) | `20/99` (0,2020) | `79 / 0 / 0 / 0 / 18 / 2` |
| `ca` | 80 | 80 | `80/80` (1,0000) | `80/99` (0,8081) | `0/198` (0,0000) | `19/99` (0,1919) | `0 / 80 / 0 / 0 / 15 / 4` |
| `en` | 99 | 99 | `99/99` (1,0000) | `99/99` (1,0000) | `0/198` (0,0000) | `0/99` (0,0000) | `0 / 0 / 99 / 0 / 0 / 0` |

## 4. Detección léxica y semántica (`zenith_data/contaminacion.py`)

El detector conserva las cinco capas léxicas (`exacto`, `contenido`, `valor_reservado`, `parafrasis`, `4gramas`) e incorpora la capa `semantica` con corrección CSLS por exceso de vecindad (`CSLS_MIN_FAMILIAS = 10`, `CSLS_K = 5`, `CSLS_BASE = 0,30`, `CSLS_PESO = 0,5`) para mitigar el efecto de *hubness* cuando los protegidos pertenecen a un mismo dominio denso.

### 4.1 Calibración en `ajuste` (`72` casos: `36` fugas / `36` limpios)

El barrido de `UMBRAL_SEMANTICO` sobre `ajuste` alcanza el máximo de `F1` (`0,9189`) y `F0.5` (`0,9043`) en **`0,45`**:

| Configuración | TP | FP | FN | TN | Precisión | Cobertura | F1 | F0.5 |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| Solo léxico (`ajuste`) | 3 | 0 | 33 | 36 | `3/3` (1,0000) | `3/36` (0,0833) | 0,1538 | 0,3125 |
| Léxico + semántico (`0,40`) | 35 | 8 | 1 | 28 | `35/43` (0,8140) | `35/36` (0,9722) | 0,8861 | 0,8413 |
| Léxico + semántico (**`0,45`**) | 34 | 4 | 2 | 32 | `34/38` (0,8947) | `34/36` (0,9444) | **0,9189** | **0,9043** |
| Léxico + semántico (`0,48`) | 33 | 4 | 3 | 32 | `33/37` (0,8919) | `33/36` (0,9167) | 0,9041 | 0,8967 |
| Léxico + semántico (`0,50`) | 29 | 4 | 7 | 32 | `29/33` (0,8788) | `29/36` (0,8056) | 0,8406 | 0,8631 |
| Léxico + semántico (`0,56`) | 20 | 2 | 16 | 34 | `20/22` (0,9091) | `20/36` (0,5556) | 0,6897 | 0,8065 |

### 4.2 Evaluación independiente (`120` casos: `60` fugas / `60` limpios)

Con `UMBRAL_SEMANTICO = 0,45` fijado tras calibrar en `ajuste`:

- **Solo léxico (`0,123 ms/texto`)**: TP=5, FP=0, FN=55, TN=60 · Precisión `5/5` (`1,0000`), Cobertura `5/60` (`0,0833`), Tasa FP `0/60`, Tasa FN `55/60`, F1 `0,1538`.
- **Léxico + semántico (`9,45 ms/texto`)**: TP=47, FP=5, FN=13, TN=55 · Precisión `47/52` (`0,9038`), Cobertura `47/60` (`0,7833`), Tasa FP `5/60` (`0,0833`), Tasa FN `13/60` (`0,2167`), F1 `0,8393`, F0.5 `0,8769`.

Desglose por idioma en `evaluacion`:

| Modo | Idioma | TP | FP | FN | TN | Precisión | Cobertura | Tasa FP | Tasa FN |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| Solo léxico | `es` | 1 | 0 | 18 | 20 | `1/1` (1,0000) | `1/19` (0,0526) | `0/20` (0,0000) | `18/19` (0,9474) |
| Solo léxico | `ca` | 2 | 0 | 19 | 20 | `2/2` (1,0000) | `2/21` (0,0952) | `0/20` (0,0000) | `19/21` (0,9048) |
| Solo léxico | `en` | 2 | 0 | 18 | 20 | `2/2` (1,0000) | `2/20` (0,1000) | `0/20` (0,0000) | `18/20` (0,9000) |
| Léxico + semántico | `es` | 16 | 1 | 3 | 19 | `16/17` (0,9412) | `16/19` (0,8421) | `1/20` (0,0500) | `3/19` (0,1579) |
| Léxico + semántico | `ca` | 15 | 2 | 6 | 18 | `15/17` (0,8824) | `15/21` (0,7143) | `2/20` (0,1000) | `6/21` (0,2857) |
| Léxico + semántico | `en` | 16 | 2 | 4 | 18 | `16/18` (0,8889) | `16/20` (0,8000) | `2/20` (0,1000) | `4/20` (0,2000) |

Matriz de confusión global (`lexico_y_semantico` en `evaluacion`, `N=120`) y desglose por subtipo:

| Real \ Predicción | Contaminado | Limpio | Total |
| --- | ---: | ---: | ---: |
| Fuga real | 47 | 13 | 60 |
| Limpio real | 5 | 55 | 60 |

- `variante_lexica`: `5/5` (`parafrasis`: 5)
- `traduccion_sin_cognados`: `26/30` (`semantica`: 26, `ninguno`: 4)
- `parafrasis_distante`: `10/15` (`semantica`: 10, `ninguno`: 5)
- `embebida_semantica`: `6/10` (`semantica`: 6, `ninguno`: 4)
- `negativo_dificil` (limpio): `5/45` FP (`semantica`: 5, `ninguno`: 40)
- `control_limpio` (limpio): `0/15` FP (`ninguno`: 15)

### 4.3 Comparativa histórica en `CONTROL_FUGAS`

| Caso | Fuga | Ciclo 0 | Ciclo 1 | Ciclo 1.1 | Hallazgo Ciclo 1.1 |
| --- | --- | --- | --- | --- | --- |
| `exacta` | Sí | Sí | Sí | Sí | `exacto` (`1,0`) |
| `embebida` | Sí | Sí | Sí | Sí | `contenido` (`1,0`) |
| `parafrasis_lexica` | Sí | No | Sí | Sí | `4gramas` (`0,915`) |
| `erratas` | Sí | No | Sí | Sí | `4gramas` (`0,855`) |
| `traduccion_sin_cognados` | Sí | No | No | **Sí** | `semantica` (`0,4578`) |
| `parafrasis_distante` | Sí | No | No | No | `None` (debajo de `0,45`) |
| `limpia`, `limpia_dominio_cercano`, `limpia_en` | No | No (`0/3`) | No (`0/3`) | No (`0/3`) | `None` |

## 5. Integración en rutas normales (`Canal` y `sintetico`)

- [`zenith_data/canal.py`](../../../zenith_data/canal.py) consume `analizar_idioma` y registra motivos diferenciados en SQLite y en `informe()["por_estado_y_motivo"]`: `idioma_multilingue:...`, `idioma_ambiguo:...`, `idioma_no_identificable:...` y `contaminacion:semantica` (además de las capas léxicas).
- Ensayo controlado de `Canal` (`9` documentos, `485` tokens originales y únicos): acepta `ok-es`, `ok-ca`, `ok-en` (`153` tokens aceptados) y rechaza exactamente `ambig` (`idioma_ambiguo:ca,en,es`), `multi` (`idioma_multilingue:en,es`), `no-id-fr` (`idioma_no_identificable:otro_idioma`), `no-id-nonlat` (`idioma_no_identificable:escritura_no_latina`), `fuga-lexica` (`contaminacion:contenido`) y `fuga-semantica` (`contaminacion:semantica`).
- `sintetico.semillas()` con `Detector.desde_banco()` (capa semántica activa por defecto): `108/111` semillas superan todos los filtros; `3/111` semillas de suma en inglés (`suma/berilo/en`, `suma/granito/en`, `suma/sauce/en`) son rechazadas por similitud semántica con `dificil-095/ca`. Las pruebas integradas de generación sintética, mezcla, reanudación bit a bit y exportación GGUF superan todos sus controles.

## 6. Regresión completa

| Suite | Resultado | Evidencia |
| --- | --- | --- |
| `zenith-lm/tests` | **97 ejecutadas: 96 superadas, 1 omisión esperada (`test_humo_cuda`), 0 fallos, 0 errores** (87 existentes + 10 nuevas en [`test_ciclo_1_1.py`](../../../tests/test_ciclo_1_1.py)) | [`pruebas-zenith.log`](pruebas-zenith.log) |
| `assistant/tests` | **188 ejecutadas: 188 superadas, 0 fallos, 0 errores** | [`pruebas-asistente.log`](pruebas-asistente.log) |

## 7. Limitaciones observadas

1. **Paráfrasis muy distantes y negativos del mismo tema en el bi-encoder cuantizado**: un bi-encoder `multilingual-e5-small` INT8 de 384 dimensiones asigna similitud elevada a pares de distinto significado dentro del mismo dominio (`5/45` falsos positivos en `negativo_dificil`, p. ej. `ev-c-061` y `ev-c-093`) mientras deja escapar reformulaciones muy libres o con vocabulario muy alejado (`13/60` falsos negativos en `evaluacion`, incluida `parafrasis_distante` en `CONTROL_FUGAS`, `0,4189 < 0,45`).
2. **Sensibilidad a bancos densos**: sin la corrección CSLS por exceso de vecindad (`CSLS_BASE = 0,30`, `CSLS_PESO = 0,5`), un banco denso de un solo dominio como `banco()` (`r_5` mediano `0,550`) eleva el máximo de similitud en textos limpios del mismo ámbito. La penalización solo se activa cuando hay al menos `10` familias distintas.
3. **Idioma conservador en frases cortas o con vocabulario compartido**: el identificador heurístico prioriza precisión (`0` confusiones cruzadas entre `es`, `ca` y `en` en los `297` casos históricos y en `evaluacion`), a costa de enviar a `ambiguo` o `no_identificable` frases cortas o con pocos rasgos propios (`ca` `26/36`, `es` `31/36` en `evaluacion`). Tampoco sustituye un identificador estadístico general si se incorporan nuevas lenguas fuera de FR/DE/IT/PT o textos muy breves.
4. **Cobertura de `Canal` y `Detector`**: el detector semántico no reemplaza la revisión humana ni la auditoría de licencias/procedencia antes de admitir un corpus de producto.

## 8. Reproducción

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=zenith-lm:zenith-lm/tests:assistant
export NO_PROXY=127.0.0.1,::1 no_proxy=127.0.0.1,::1
export ZENITH_INFERENCE_LLAMA_SERVER="$HOME/.local/opt/ollama-upstream/lib/ollama/llama-server"

zenith-lm/.venv/bin/python zenith-lm/docs/mediciones/ciclo-1-1/evaluar_ciclo_1_1.py \
  --out zenith-lm/docs/mediciones/ciclo-1-1/resultados.json
zenith-lm/.venv/bin/python -m unittest discover -s zenith-lm/tests -v
BOOKOS_SESSION_LOCK_FILE="" XDG_RUNTIME_DIR="/tmp" zenith-lm/.venv/bin/python -m unittest discover -s assistant/tests -v
```
