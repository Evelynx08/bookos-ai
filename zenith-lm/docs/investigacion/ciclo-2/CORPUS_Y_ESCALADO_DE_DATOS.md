# Corpus, Licencias y Escalado de Datos (ES / CA / EN) para Zenith LM (`15M–400M`)

> **Alcance y disciplina epistémica:** Este informe evalúa el cuello de botella de datos actual de **Zenith LM** (modelo propietario cerrado para BookOS en castellano, catalán e inglés), traza el mapa completo de corpus disponibles y su régimen jurídico bajo distribución comercial cerrada, define las proporciones trilingües óptimas y la estrategia de datos sintéticos/curación, y fija el presupuesto de tokens por escala (`15M`, `30M`, `125M`, `400M`) bajo dos regímenes de cumplimiento: **Nivel 1 estricto** y **Nivel 1 + Nivel 2**. Toda referencia externa usa exclusivamente IDs `[FNNN]` de [FUENTES.md](FUENTES.md), separando **`[Demostrado SLM <500M]`**, **`[Demostrado >1B]`**, **`[Medido en Zenith LM]`** e **`[Hipótesis]`**.

---

## 1. Diagnóstico del cuello de botella actual en `datos/fuentes.json`

La puerta de [`09-protocolo-ciclo-2.md`](../../09-protocolo-ciclo-2.md) exige para el piloto `125M` un mínimo de **`2.000 M` de tokens únicos utilizables** con **al menos `400 M` de tokens por idioma** (`es`, `ca`, `en`) y predominio de prosa no restringida a boletines oficiales. Frente a esa exigencia, la inspección directa de [`datos/fuentes.json`](../../../datos/fuentes.json), [`zenith_lm/procedencia.py`](../../../zenith_lm/procedencia.py), [`docs/04-entrenamiento-y-datos.md`](../../04-entrenamiento-y-datos.md) y [`docs/mediciones/ciclo-1/prosa-shell.json`](../../mediciones/ciclo-1/prosa-shell.json) confirma un **bloqueo crítico en inglés y un déficit estructural en catalán no institucional** (`[Medido en Zenith LM]`):

| Estado en [`procedencia.py`](../../../zenith_lm/procedencia.py) | Entradas en [`fuentes.json`](../../../datos/fuentes.json) (`21` total) | Volumen verificado y cuello de botella real |
| :--- | :--- | :--- |
| **`aprobada`** (3) | `catalog-dogc-ca` (`70.508.628` pal.), `catalog-dogv-ca` (`76.478.719` pal.), `catalog-les-corts-ca` (`26.884.732` pal.) — todos `CC0-1.0` | **`173.872.079` palabras brutas** (`~226–313 M` tokens estimados a `1,3–1,8 tok/pal`). **100 % registro jurídico-parlamentario**; faltan todavía **`~87–174 M` tokens CA** incluso antes de limpiar, y carecen de prosa general/técnica. |
| **`condicionada`** (2) | `alia-dogv-es` (`CC-BY-4.0`, `7,01 GB` brutos: `dogv-v2-md.base.jsonl` + `dogv-v3-md.delta.jsonl`; vista parcial `5 GB`: `679.950` filas, `343.346` `es`); `carpentries-shell-en` (`CC-BY-4.0`) | **`alia-dogv-es`** aporta ES institucional pendiente de descargar, filtrar `language=es` y agrupar por signatura frente a `catalog-dogv-ca`. **`carpentries-shell-en`** es la **única fuente EN legible**, y tras filtrar bloques de código y calidad en `medir_prosa_shell.py` quedaron **`10.797` bytes (`~10,8 KB` / `10,54 KiB`)** en 46 párrafos (`1.892` palabras = **`1.929` train + `501` val = `2.430` tokens BPE**). **Falta el `99,9994 %` del mínimo de `400 M` tokens EN**. |
| **`pendiente` (cuarentena)** (11) | `bookos-acciones-existentes` (`4.000` filas / `3.046` peticiones únicas / `141.958` B de órdenes usuario, reservadas para SFT); `fineweb-2-es-ca`; `catalog-completo`; `lexboe-es` (`58.453` filas); `pressbooks-en` (`1,5 GB`); `pg19-en` (`1.973 M` tok); `tldr-pages`; `rust-book-en`; `carpentries-otras-lecciones`; `kubernetes-docs`; `common-pile-cc0-by` | Bloqueadas por `procedencia.exigir_leible` (`PermissionError`) hasta resolver revisión inmutable, verificación por documento/capítulo o examen jurídico de rastreo web. Notablemente, **`common-pile-cc0-by`** ya figura registrado pero sigue en cuarentena por `licencia_coleccion: null` y `verificacion_pendiente: true`. |
| **`rechazada`** (5) | `wikipedia-es-ca-en` (`CC-BY-SA-4.0`), `archwiki` (`GFDL-1.3-or-later`), `mdn-prosa` (`CC-BY-SA-4.0`), `fedora-docs` (`CC-BY-SA-4.0`), `pro-git` (`CC-BY-NC-SA-3.0`) | Excluidas de política por licencias *copyleft* (*ShareAlike* / `GFDL`) o no comerciales (`NC`). |

A este déficit de datos naturales se suman **dos cuellos de botella de tubería** verificados en el repositorio (`[Medido en Zenith LM]`):
1. **Profesores sintéticos en cuarentena ([`datos/profesores.json`](../../../datos/profesores.json))**: `qwen35-4b`, `qwen35-9b` y `salamandra-7b` (`Apache-2.0`) siguen `pendiente` (sin revisión inmutable, GGUF SHA-256 ni `salidas_autorizadas: true`), mientras `claude`, `gpt` y `gemini` están correctamente `rechazada`.
2. **Formatos de entrada en [`zenith_data/canal.py`](../../../zenith_data/canal.py#L49-L71)**: solo lee `jsonl`, `jsonl.gz` y texto por líneas; **Parquet y `zstd`** (formatos estándar de `Common Pile`, `FineWeb-2`, `HPLT v2.0` y `Common Corpus`) quedan fuera del lector actual (`ciclo-1/ESTADO.md`) y exigen un preprocesador streaming hacia JSONL/Canal.

---

## 2. Mapa exhaustivo de corpus ES / CA / EN y postura legal bajo distribución propietaria

El diseño de [`zenith_lm/procedencia.py`](../../../zenith_lm/procedencia.py) distingue con rigor jurídico **`licencia_coleccion`** (los derechos sobre la base de datos o compilación) frente a **`licencia_contenido`** (los derechos de cada documento u obra subyacente). Bajo distribución comercial cerrada de **Zenith LM**, los corpus candidatos se dividen en tres niveles de riesgo:

### 2.1 Nivel 1 — Dominio Público y licencias abiertas sin rastreo web no aclarado (Riesgo bajo)

Constituyen la base de mayor seguridad jurídica para pesos propietarios cerrados: cada obra cuenta con dedicación al dominio público (`CC0-1.0` / DP) o licencia permisiva explícita (`CC-BY-4.0`, `MIT`, `Apache-2.0`, `BSD`), cumpliendo avisos y atribuciones vía `procedencia.obligaciones`:

| Corpus / Recurso | Volúmenes verificados (Total y ES / CA / EN) | Diversidad y dominio | Licencia y requisitos de admisión en Zenith LM |
| :--- | :--- | :--- | :--- |
| **`Common Pile v0.1`** `[F115]` | **`8 TB`** brutos (`~233 M` docs, `30` fuentes). Validado entrenando `Comma v0.1-1T` y `2T` (`7B`). **Predominantemente EN**. | Muy alta: artículos `arXiv`/`PubMed Central`, libros DP (`Project Gutenberg`, LoC pre-1929), código permisivo (`Stack v2` filtrado), `StackExchange`, documentos legales/gubernamentales, wikis abiertas. | **Strictly PD & Open-Definition** (`CC0`, `CC-BY`, `MIT`, etc.). **Resuelve el cuello de botella de EN**. En `fuentes.json` (`common-pile-cc0-by`) exige fijar commit/SHA-256, seleccionar solo lotes `CC0`/`CC-BY-4.0`/`MIT`/`Apache-2.0` y propagar atribuciones `CC-BY`. |
| **`Common Corpus` (PleIAs)** `[F116]` | **`~2,0–2,27 T` tokens** totales. **EN:** `~968,8 B` tokens (`~64,4 %`). **ES:** `~46,5 B` tokens (4.º idioma). **CA:** minoritario (`<9,4 B`, fuera del top 10). | Alta diversidad cultural/histórica y técnica: libros, prensa histórica, literatura científica, archivos legales/públicos, código, Wikidata. | **PD / licencias permisivas** (`CC0`, `CC-BY`, `MIT`, `Apache`, `BSD`, `ODC`) con metadatos por documento alineados con el **EU AI Act**. Seguridad comercial muy alta (respetando atribución `CC-BY`). |
| **`CATalog` — Subconjuntos institucionales y académicos limpios** `[F117]` | Total global `~17,45 B` palabras en `26` fuentes (`licenses.json`), de las que **`~5,20 B` son `CC0`** y **`~2,05 B` `CC-BY-4.0`**. **Institucionales no-web `CC0`**: `DOGC` (`70,51 M`), `DOGV` (`76,48 M`), `Les Corts` (`26,88 M`), `BOUA` (`13,42 M`), `Parlament` (`10,09 M`) = **`197,38 M` palabras**. **Académico `CC-BY-4.0`**: `TDX` (*Tesis Doctorales en Xarxa*) = **`323,60 M` palabras**. | Subconjuntos institucionales (jurídico-administrativo) + **`TDX`** (tesis doctorales en ciencia, ingeniería, humanidades y derecho: **clave para romper el sesgo de boletín en CA**). | Filtrar estrictamente mediante `licenses.json`. **Nota crítica**: dentro de `CATalog`, `OSCAR-2301` (`2,17 B`), `OSCAR-2201` (`1,40 B`), `Crawling populars` (`838,4 M`), `Colossal OSCAR` (`598,0 M`) y `MaCoCu` (`1,72 B` `CC-BY-4.0`) provienen de **rastreo web** y deben tratarse jurídicamente como Nivel 2, no como DP puro. |
| **`ALIA_DOGV`** (`gplsi/alia_dogv`) `[F118]` | **`7,01 GB`** JSONL (`es` y `va`) anonimizados (`679.950` filas en primeros `5 GB`, `343.346` `es` en vista parcial). | Diario oficial autonómico bilingüe ES/VA. | **`CC-BY-4.0`** con atribución explícita ya auditada en `fuentes.json`. Adquirir, filtrar `es` y agrupar por signatura con `catalog-dogv-ca` para evitar redundancia y explotar alineación paralela ES↔CA. |
| **`EuroParl`** `[F208]` | `~35 GB` en paquete estándar (`~400 K–2,3 M` pares por par de lenguas; 21+ lenguas UE, incluyendo ES↔EN). | Actas parlamentarias oficiales de la UE; prosa formal y alineación paralela ES↔EN de alta calidad. | **Actos públicos oficiales UE reutilizables comercialmente** con atribución. Seguro para preentrenamiento y calibración bilingüe. |
| **`Cosmopedia v2`** (`SmolLM-Corpus`, vía `[F173]`) | **`~25 B` tokens** (`~26 M` filas) en **EN**. | Libros de texto, guías prácticas, relatos y artículos pedagógicos generados sintéticamente con `Mixtral-8x7B-Instruct`. | **`Apache-2.0`**. Limpio para distribución comercial propietaria; altísimo valor por token para SLM (`[Demostrado SLM <500M]` en `SmolLM2` `[F173]`). |
| **`The Stack v2`** `[F121]` | `67,5 TB` SWH (`619` lenguajes); `StarCoder 2` entrenado en **`3,3–4,3 T` tokens** de código y documentación. | Código fuente multi-lenguaje, *issues*, PRs y documentación técnica (fundamental para JSON, Bash y razonamiento estructurado). | **¡Alerta crítica de licencia!**: `The Stack v2` mezcla repositorios permisivos con repositorios **sin licencia declarada (*unlicensed*)** (solo excluye copyleft y NC). Bajo política propietaria estricta, **filtrar obligatoriamente por metadatos SWHID a `MIT` / `Apache-2.0` / `BSD`** y honrar *opt-outs* (`[F121]`). |

*(Nota de referencia sobre `Salamandra` `[F186]` y `ALIA-40b`: aunque sus pesos se publican bajo `Apache-2.0`, sus corpus de preentrenamiento de `12,875 T` y `9,37 T` tokens mezclan fuentes institucionales con `Colossal OSCAR` web (`66,06 %` en Salamandra `[F186]`), por lo que no califican en bloque como Nivel 1 si se ingieren crudos).*

### 2.2 Nivel 2 — Rastreo web bajo `ODC-By 1.0` / `CC0` (Sujeto a EU DSM Art. 4(3) y derechos subyacentes)

Como impone [`zenith_lm/procedencia.py`](../../../zenith_lm/procedencia.py#L54-L61), `ODC-By-1.0` y `CC0` en conjuntos web **cubren únicamente la compilación/base de datos**, **no la titularidad de cada página web de origen** (`Common Crawl` / `Internet Archive`). Su explotación comercial en la UE descansa sobre la excepción de Minería de Textos y Datos (**Art. 4 de la Directiva (UE) 2019/790 `[F206]`**), que exige **acceso lícito y respeto verificable a exclusiones legibles por máquina (*opt-outs* TDM / `robots.txt` / metadatos Art. 4(3))**, además del cumplimiento de transparencia del EU AI Act:

| Corpus / Recurso | Volúmenes verificados (Total y ES / CA / EN) | Calidad y pipeline | Licencia de compilación y condiciones Nivel 2 |
| :--- | :--- | :--- | :--- |
| **`FineWeb-2`** `[F120]` | **`~20 TB`** (`>5 B` docs, `>1.000` lenguas). **`spa_Latn` (ES):** **`261,52 B` palabras**, `441,29 M` docs, **`1,32 TB` UTF-8** (`593,82 GB` Parquet). **`cat_Latn` (CA):** **`8,35 B` palabras**, `17,14 M` docs, **`40,35 GB` UTF-8** (`18,52 GB` Parquet). | Filtrado y deduplicación MinHash ajustados por lengua sobre Common Crawl. Principal fuente abierta masiva de prosa moderna diversa en ES y CA. | **`ODC-By 1.0`** sobre compilación. Ya figura en `fuentes.json` (`fineweb-2-es-ca`) en estado `pendiente` hasta decidir cobertura Art. 4(3) `[F206]` y verificación de derechos/exclusiones. |
| **`FineWeb-Edu`** `[F119]` | **`1,3 T` tokens** (estricto) / **`5,4 T` tokens** (edu) en **EN**. | Web filtrada mediante clasificador de valor educativo anotado por `Llama-3-70B-Instruct`; referencia en `SmolLM2` `[F173]`. | **`ODC-By 1.0`** sobre compilación; mismo régimen de *opt-outs* TDM sobre Common Crawl `[F206]`. |
| **`FinePDFs`** (familia `HuggingFaceFW`, hermana de `[F119, F120]`) | **`~3 T` tokens**, `475 M` docs en `1.733` lenguas (**`~1,1 T` EN** más ES, DE, FR, etc.). | Extraído de PDFs web (`Docling` + OCR) con alta densidad técnica, académica y legal (complementa el HTML web). | **`ODC-By 1.0`** sobre compilación; mismo régimen TDM `[F206]` sobre PDFs rastreados. *(Requiere alta y revisión propia en [FUENTES.md](FUENTES.md) y `fuentes.json` si se decide incorporar).* |
| **`HPLT v2.0`** `[F125]` | **`~8 T` tokens** (`~15 TB` limpio / `21 TB` dedup, `193` lenguas + `380 M` pares). **`eng-Latn`:** `3,75 T` pal. dedup (`17,19 TB` limpio). **`spa-Latn`:** `2,58 TB` dedup (`1,99 TB` limpio). **`cat-Latn`:** `80,28 GB` dedup (`61,99 GB` limpio). | Archivo de Internet Archive + Common Crawl extraído con `Trafilatura` + `OpenLID`. Aporta gran volumen adicional en ES y CA (`cat-Latn` supera en bytes brutos a `FineWeb-2`). | Empaquetado **`CC0`** sobre el lanzamiento HPLT; hereda la necesidad de respetar derechos/opt-outs de las páginas web archivadas `[F206]`. |
| **`DCLM-Baseline`** `[F122]` | **`3,8 T` tokens EN** filtrados desde un pool de `240 T` tokens (`4,1 T` con código/math). | Retiene el **top 10 %** puntuado por clasificador `FastText` entrenado con `OpenHermes 2.5` + `ELI5`. | Compilación abierta de Common Crawl; mismo régimen TDM/derechos subyacentes en origen web. |
| **`CulturaX`** `[F124]` | **`6,3 T` tokens** (`167` lenguas): **EN** `2,847 T` (`45,13 %`), **ES** `373,85 B` (`5,93 %`), **CA** `12,53 B` (`0,20 %`). | Fusión limpia de `mC4` + `OSCAR`. Útil sobre todo como referencia cuantitativa de asimetría web y para contraste `MixMinMatch` `[F131]`. | Compilación derivada de rastreos web heterogéneos (`mC4`/`OSCAR`); exige auditoría de subconjuntos y deduplicación frente a `FineWeb-2` y `HPLT`. |

### 2.3 Nivel 3 — Fuentes bloqueadas o de alto riesgo (Excluidas de Zenith LM propietario)

- **`Wikipedia`** `[F207]` (y `ArchWiki`, `MDN`, `Fedora Docs`, `Pro Git` en `fuentes.json`): licenciadas bajo **`CC-BY-SA-4.0`**, **`GFDL`** o **`CC-BY-NC-SA-3.0`**. Bajo política conservadora comercial, la cláusula *ShareAlike* impone un riesgo legal no resuelto de contaminación viral sobre pesos propietarios cerrados.
- **`Nemotron-CC`** `[F123]` (`6,3 T` tokens EN, incluyendo `1,9 T` reformulados): términos personalizados de NVIDIA y acceso condicionado incompatibles sin dictamen jurídico expreso sobre distribución propietaria.
- **`OPUS` (`-NC` / `-SA` / utilidades `GPLv3`)** `[F208]`: OPUS es un agregador heterogéneo; las particiones `-NC` y `-SA` quedan **bloqueadas**, y solo pueden admitirse subcorpus específicamente verificados (p. ej. `EuroParl` `[F208]`) tras revisar la licencia por subcolección.
- **`CATalog` subconjuntos `CC-BY-NC-ND`, `CC-BY-SA` o `DSA` particulares** `[F117]`: deben filtrarse y descartarse sistemáticamente mediante `licenses.json`.
- **Subconjuntos mixtos sin auditar por obra** (`PG-19` / `PressBooks` bruto en [`fuentes.json`](../../../datos/fuentes.json), o repositorios *unlicensed* en `The Stack v2` `[F121]`): permanecen bloqueados mientras no se verifique y aísle cada unidad con licencia limpia (`CC0` / `CC-BY-4.0` / `MIT` / `Apache-2.0` / `BSD`).

---

## 3. Proporciones óptimas entre idiomas y transferencia lingüística

### 3.1 Por qué `33 % / 33 % / 33 %` NO es óptimo para Zenith LM

La disponibilidad única verificada de datos ES / CA / EN difiere en **dos a tres órdenes de magnitud**:
- En datos web + abiertos limpios (Nivel 1+2): **EN** supera `1–5 T` tokens; **ES** aporta `~46,5 B` (Nivel 1) hasta `~260–374 B+` tokens (`FineWeb-2` / `CulturaX` / `HPLT v2`); **CA** dispone de **`~0,68–0,94 B` tokens no-web** (`CATalog` institucional + `TDX`) y **`~10–20 B` tokens únicos deduplicados totales** incluyendo web (`FineWeb-2` `8,35 B` pal., `CulturaX` `12,53 B` tok, `HPLT` `80,28 GB` dedup, con fuerte solapamiento entre sí `[F131]`).
- Según `Muennighoff et al.` (`Data-Constrained Scaling Laws` `[F112]`), **repetir datos únicos hasta `~4` épocas produce degradación mínima, pero por encima de `4` épocas el valor marginal de cada token repetido cae exponencialmente hacia cero** (`[Demostrado >1B]` / extrapolable como techo duro de repetición).
- En consecuencia, forzar un reparto simétrico **`33 % / 33 % / 33 %`** en cualquier entrenamiento serio (`>= 60 B–2 T` tokens en `125M–400M`) obligaría a repetir el catalán **`10×–100×` veces**, sobreajustando y memorizando fragmentos institucionales/web mientras priva al modelo de la masa crítica de razonamiento, código y conocimiento general contenida en inglés y castellano. (Incluso en el piloto `2.000 M` de `09-protocolo-ciclo-2.md`, exigir `>= 400 M` por idioma implica ya que el resto del presupuesto puede destinarse a fortalecer ES y EN+código).

### 3.2 Leyes de escalado multilingüe y transferencia ES ↔ CA ↔ EN

1. **`UniMax` (`Chung et al., 2023` `[F126]`)**: demuestra que el muestreo clásico por temperatura ($p_i \propto n_i^\alpha$) sobre-repite en exceso las lenguas de cola. **UniMax** sustituye $\alpha$ por **topes máximos explícitos de épocas por idioma**, asignando primero hasta $\le E_{\max}$ épocas a las lenguas pequeñas (p. ej. `CA` $\le 4$ épocas `[F112]`) y repartiendo el cómputo restante entre las lenguas grandes (`ES`, `EN`) sin sobreajuste destructivo.
2. **Leyes de escalado multilingüe y transferibilidad desde pilotos pequeños**:
   - **`Fernandes et al. (2023)` `[F128]`**: modelan cómo las proporciones entre pares de lenguas alteran el **factor multiplicativo** de la ley de pérdida pero preservan el exponente, mostrando transferencia asimétrica según proximidad tipológica.
   - **`He et al.` (`Multilingual Scaling Laws`, 2024 `[F127]`)**: `[Demostrado SLM <500M / >1B]` agrupan lenguas por familia y prueban que **las proporciones óptimas medidas a `85M` se transfieren fielmente a `1.2B`**. Este resultado respalda directamente calibrar la mezcla ES/CA/EN de Zenith LM usando `RegMix` (`1M` proxy `[F150]`) y pilotos `30M–125M` (Nivel 0c) antes de comprometer cómputo en `400M`.
   - **`DataDecide` (`AI2, ICML 2025` `[F185]`)**: confirma sobre 25 corpus que modelos proxy de `150M` (`15B` tok) predicen rankings a `1B` con `~80 %` de acierto.
   - **`Aya CLT` (`Shimabucoro et al., 2025` `[F129]`)**: cuantifica cómo la transferencia positiva desde el inglés hacia lenguas destino depende conjuntamente de la proporción EN/destino y de la complejidad de la tarea.
3. **Precedentes europeos abiertos y sinergia ES↔CA↔EN**:
   - **`EuroLLM` `[F187]`**: arranca en fase 1 con **`50 % EN`** y **`5 % código/math`**, enfriando en fase final a **`32,5 % EN`** y subiendo código/math al **`23 %`**, mientras reparte la cuota restante entre lenguas europeas.
   - **`Salamandra` `[F186]`**: asigna **`39,31 % EN`** entre 35 lenguas y aplica un **sobremuestreo de `2×` a castellano, catalán, gallego y euskera**, logrando alta fluidez ibérica sin colapsar la capacidad general.
   - **Sinergia estructural ES↔CA**: al compartir raíz romance, orden sintáctico, cognados y morfología flexiva paralela, los corpus de **castellano (`35–45 %`)** transfieren fuertemente representaciones gramaticales y semánticas hacia el **catalán** (y viceversa), siempre que el pretokenizador no fracture las raíces catalanas (véase [TOKENIZACION_MULTILINGUE.md](TOKENIZACION_MULTILINGUE.md)).

### 3.3 Mezclas recomendadas por fase para Zenith LM

Respetando el techo estricto de `<= 4` épocas únicas en catalán (`[F112, F126]`) y la prioridad operativa de BookOS (órdenes de escritorio, JSON de herramientas, Bash, aritmética básica y respuesta trilingüe):

| Fase de entrenamiento | EN (+ código / math / JSON) | ES (prosa + edu + sintético) | CA (único $\le 4$ ép. + sintético/paralelo) | Objetivo de la fase |
| :--- | :---: | :---: | :---: | :--- |
| **Fase 1 — Base general (80–85 % del presupuesto)** | **`45–50 %`** (incl. `10–15 %` código permisivo/JSON/math) | **`35–40 %`** | **`10–15 %`** (acotado estrictamente a $\le 4$ épocas únicas) | Construir conocimiento del mundo, estructura sintáctica, lógica de código/JSON y transferencia EN/ES $\rightarrow$ CA sin quemar el techo de catalán único (`[F112, F126, F187]`). |
| **Fase 2 — Enfriamiento / *Cooldown* `WSD` / `1-sqrt` (`10–15 %` final)** `[F146, F173, F191]` | **`30–35 %`** (alta densidad `FineMath`/`Stack-Edu`/`Cosmopedia`) | **`40–45 %`** (libros de texto sintéticos + prosa limpia) | **`20–25 %`** (reforzado con `TDX`, paralelo ES↔CA y sintético limpio `Apache-2.0`) | Subir la densidad educativa y equilibrar la calidad idiomática ES/CA en la caída de tasa de aprendizaje (`WSD` `[F146]`, `SmolLM2` `[F173]`). |
| **Fase 3 — SFT / Especialización BookOS** | **`25–30 %`** | **`40 %`** | **`30–35 %`** | Paridad exacta de intención, llamadas JSON, Linux/Bash (`NL2SH` `[F091]`) y abstención calibrada en los tres idiomas (`[F082, F083, F084, F095]`). |

---

## 4. Datos educativos de alta calidad y datos sintéticos de profesores autorizados

### 4.1 Evidencia en SLM y síntesis verificable para BookOS

1. **`Textbooks Are All You Need` (`phi-1`, `F130`) y `SmolLM2` (`F173`)**: `[Demostrado SLM <500M / >1B]` Prueban que sustituir web ruidosa por explicaciones estructuradas tipo libro de texto, ejercicios paso a paso (`Cosmopedia v2`, `FineMath`, `Stack-Edu`) y currículos progresivos multi-etapa multiplica la inteligencia por token de modelos `135M–1.3B`.
2. **Síntesis y enmascarado para llamadas a herramientas (`<500M`)**: `Hammer` `[F082]` demuestra que el enmascarado de nombres de función más ejemplos negativos (`irrelevance`) evita la memorización superficial de esquemas y mejora la abstención; `xLAM` `[F083]` y `ToolACE` `[F084]` validan la síntesis verificada por ejecución multiagente hasta `0.5B`. En Zenith LM, [`zenith_data/sintetico.py`](../../../zenith_data/sintetico.py) ya implementa esta lógica de forma limpia con `SimuladorBookOS`, validando argumentos literales y excluyendo familias de evaluación antes de generar.

### 4.2 Matriz de cumplimiento de profesores sintéticos (`datos/profesores.json`)

| Profesor / Origen | Licencia de pesos / Términos | Estatus para generar datos / destilar en Zenith LM (propietario) | Rol recomendado y acción en `datos/profesores.json` |
| :--- | :--- | :--- | :--- |
| **`Qwen3` (`0.6B–235B`, `Qwen3.5 4B/9B`)** `[F176, F205]` | **`Apache-2.0`** | **AUTORIZADO** (tras fijar commit/SHA-256 del GGUF y marcar `salidas_autorizadas: true`). | Profesor principal multilingüe (ES/CA/EN), código, matemáticas y reescritura educativa. **Cuidado**: verificar por checkpoint; modelos `Qwen2.5-3B` con *Qwen Research License* (`[F205]`) están bloqueados. |
| **`Salamandra 7B Instruct` / `2B` / `40B`** `[F186]` | **`Apache-2.0`** | **AUTORIZADO** (tras fijar revisión y SHA-256 en `profesores.json`). | **Profesor de referencia para catalán y castellano** (traducción paralela ES↔CA, paráfrasis y textos educativos en CA para ampliar el techo de datos únicos sin repetir web). |
| **`SmolLM3` (`3B`) / `Mixtral-8x7B` (`Cosmopedia`)** `[F191, F173]` | **`Apache-2.0`** | **AUTORIZADO** (tras ficha verificada). | Generación de prosa didáctica EN/ES (`SmolLM3`) y reutilización directa de `Cosmopedia v2` (`Apache-2.0`). |
| **`DeepSeek-R1`** `[F198]` | **`MIT`** | **AUTORIZADO** (bajo aviso `MIT`; revisar si el razonamiento largo encaja a `125M` `[F191]`). | Razonamiento verificable / matemáticas si se destilan trazas cortas compatibles con `125M–400M`. |
| **APIs comerciales (`OpenAI`, `Claude`, `Gemini`)** `[F193, F194, F195]` | Prohibición expresa de entrenar modelos competidores. | **BLOQUEADO** (`rechazada` en `profesores.json`). | Prohibido usar sus salidas en corpus o destilación. |
| **`Gemma` / `FunctionGemma`** `[F196, F181]` | *Gemma Terms*: salidas generan *Model Derivative*. | **BLOQUEADO** como profesor/destilación. | Usar solo como referencia conceptual de arquitectura/benchmarks; nunca como fuente de corpus ni logits. |
| **`Llama 3.2`** `[F197]` | *Llama Community License* (`700M MAU`, prefijo obligatorio `"Llama"`). | **BLOQUEADO** como profesor/destilación para modelo propietario Zenith. | Excluido de generación sintética y destilación. |
| **`DeepSeek-V3` (`LICENSE-MODEL`)** `[F198]` | Cláusulas OpenRAIL propagadas a derivados. | **BLOQUEADO** (evitar confundir con `DeepSeek-R1` `MIT`). | Excluido. |
| **`LFM2`** (`LFM Open License v1.0`) `[F199]` | Tope de `10 M USD` de facturación anual de grupo. | **RESTRINGIDO** por umbral de facturación (`F183` ideas libres, pesos restringidos). | No usar pesos como profesor; solo estudiar ideas arquitectónicas del paper `[F183]`. |

---

## 5. Deduplicación, filtrado de calidad y descontaminación trilingüe

El ciclo actual ya dispone de una base sólida local en [`zenith_data/`](../../../zenith_data/), pero el escalado a gigabytes/terabytes exige evolucionar del flujo por documento unitario hacia una arquitectura de dos velocidades:

1. **Deduplicación léxica exacta y aproximada (`zenith_data/similitud.py`)**:
   - Actualmente [`similitud.py`](../../../zenith_data/similitud.py#L13-L18) aplica SHA-256 normalizado (`huella_exacta`) más **MinHash LSH** sobre *shingles* de `5` palabras (`128` permutaciones, `16` bandas $\times$ `8` filas, umbral Jaccard `>= 0,80`) respaldado en SQLite.
   - Al escalar a corpus de `10–200 GB` (`FineWeb-2`, `HPLT`, `Common Pile`), SQLite por transacción secuencial será lento para millones de filas; conviene pre-deduplicar lotes masivos con LSH en memoria/particionado por cubetas (siguiendo la metodología de `FineWeb` `[F119, F120]`) y aplicar **`MixMinMatch`** `[F131]` cuando se fusionen múltiples rastreos (`FineWeb-2` + `HPLT` + `CulturaX`), ya que estos comparten **`>40 %` de solapamiento** y la coincidencia entre fuentes independientes actúa como filtro gratuito de calidad.
2. **Deduplicación semántica intra- y cross-lingüe (`SemDeDup`, `D4` `[F131]` y conexión con `zenith_data/semantico.py`)**:
   - MinHash léxico tiene **recuerdo exactamente cero (`0 %`) entre traducciones** (por ejemplo, el mismo documento del DOGV en castellano en `ALIA_DOGV` y en catalán en `CATalog`, o noticias paralelas EN/ES/CA).
   - `SemDeDup` `[F131]` poda redundancia semántica hasta **`-50 %` de volumen** sin pérdida apreciable, y `D4` `[F131]` logra **`~20 %` más eficiencia de entrenamiento** combinando MinHash + diversificación por embeddings.
   - En el Ciclo 1.1, Zenith LM integró [`zenith_data/semantico.py`](../../../zenith_data/semantico.py) usando **`intfloat/multilingual-e5-small`** (`ONNX INT8`, licencia **`MIT`** `[F210]`, completamente desacoplado de `zenith_lm/`), con centrado por idioma mediante 12 anclas neutras (`_ANCLAS_REFERENCIA`), similitud simétrica `sym_lang_self` y corrección **CSLS** en [`zenith_data/contaminacion.py`](../../../zenith_data/contaminacion.py). Esto elevó la cobertura de fugas en evaluación independiente de **`5/60` (`8,33 %`) a `47/60` (`78,33 %`)** con `90,38 %` de precisión (`5/60` FP) y pasó de `4/6` a `5/6` en `CONTROL_FUGAS` (`[Medido en Zenith LM]`, [`ciclo-1-1/ESTADO.md`](../../mediciones/ciclo-1-1/ESTADO.md)).
   - **Cuello de botella operativo de `CodificadorE5`**: en modo unitario (`batch_size=1` para evitar deriva INT8), `contaminacion.py` tarda **`9,45 ms/texto` en CPU** (~`105` textos/s). Para **descontaminar** millones de documentos frente a un banco protegido pequeño (`ZenithBench`), la proyección matricial `similitudes_matriz` funciona tras un filtro léxico previo; pero para **deduplicación semántica cross-lingüe masiva** (corpus contra corpus), se debe ejecutar E5 en GPU/ONNX por lotes validados o índice **HNSW/ANN** tras la poda léxica MinHash (`[Hipótesis]`).
3. **Filtrado de idioma y calidad (`filtros.py` + `FastText` estilo `DCLM` `[F122]`)**:
   - [`zenith_data/filtros.py`](../../../zenith_data/filtros.py) ejecuta análisis heurístico a **`0,1122 ms/texto`** con **`0` confusiones cruzadas** ES/CA/EN (`258/297` en `paralelas.tsv`, `139/159` en evaluación `[Medido en Zenith LM]`), aunque conserva conservadurismo en frases cortas (`ca` `26/36`). Para filtrar calidad educativa en terabytes de `Common Pile` / `Common Corpus` / `FineWeb-2`, la receta más rentable para RTX 4060 es entrenar un **clasificador `FastText` ligero trilingüe estilo `DCLM-Baseline` `[F122]`** (usando ejemplos positivos educativos/técnicos ES/CA/EN y negativos de baja calidad, reteniendo el top 10–25 %) complementado con las reglas deterministas de `filtros.py`.
4. **Descontaminación resistente a paráfrasis y traducciones (`Yang et al.` `[F131]`)**:
   - `Yang et al.` `[F131]` demostraron que el filtrado clásico por $n$-gramas (p. ej. 13-gramas) deja pasar **`8–18 %` de fugas parafraseadas o traducidas** en benchmarks como HumanEval/MMLU/GSM8K.
   - En el Ciclo 1.1 de Zenith LM se constató el mismo fenómeno: la capa puramente léxica solo capturaba `5/60` (`8,33 %`) de las fugas construidas, mientras la capa semántica E5 capturó **`26/30` traducciones sin cognados** y `10/15` paráfrasis distantes (aunque `parafrasis_distante` aún escapó en `0,4189 < 0,45`, [`ciclo-1-1/ESTADO.md`](../../mediciones/ciclo-1-1/ESTADO.md)).
   - **Protocolo obligatorio**: toda ingesta de preentrenamiento y SFT debe pasar (a) exclusión por familias antes de dividir (`particiones_por_familia` en `sintetico.py`), (b) filtro exacto + 4-gramas, y (c) barrido semántico cross-lingüe (ES/CA/EN) contra `ZenithBench` (desarrollo y reservado inédito) más los benchmarks públicos trilingües de evaluación.

---

## 6. Escasez de datos y número óptimo de tokens para `15M`, `30M`, `125M` y `400M`

### 6.1 Comparativa de regímenes: Chinchilla (`20×`), pilotos RTX 4060 y sobreentrenamiento inferencia-óptimo

Cuando el coste dominante del producto es la **inferencia local acumulada** en millones de turnos sobre `RTX 4060`, `Ryzen 5 8500G` y `Core Ultra 7 258V` (`Sardana et al., ICML 2024` `[F113]`, minimizando $C_{\text{total}} = 6ND_{\text{train}} + 2ND_{\text{inf}}$), la ley compute-optimal de `Chinchilla` (`20 tokens/parámetro` `[F111]`) queda completamente superada para modelos `<500M` (`[Demostrado SLM <500M]` en `Gadre et al.` `[F114]` y `SmolLM2` `[F173]`):

| Escala modelo | Chinchilla `20×` `[F111]` | Piloto Ciclo 2 RTX 4060 (presupuesto equilibrado / exhaustivo) | Sobreentrenamiento frontera inferencia-óptima (`Sardana` `[F113]`, `SmolLM2` `[F173]`) | Referencia publicada `<500M` |
| :--- | ---: | :--- | :--- | :--- |
| **`15M`** | `0,30 B` tokens | N/A (solo proxy opcional; `30M` es el nivel de cribado) | **`100 B–300 B`** (`6.700×–20.000×`) si se buscara producto ultra-diminuto `[Hipótesis]` | `Pythia-14M / 31M` `[F184]`; `Gadre` desde `11M` `[F114]`. |
| **`30M`** | `0,60 B` tokens | **`0,60 B–2,00 B` por brazo** (`Nivel 0a/0b/0c`: `21,2 B–66,5 B` acumulados entre todos los brazos, `43,2 días` equiv. @ 35 % MFU en equilibrado / `258,8 h` Colab L4) | **`300 B–600 B`** (`10.000×–20.000×`) `[Hipótesis]` | Validación de cribado `30M–85M` (`He et al.` `[F127]`, `Mehta` `[F040]`). |
| **`125M`** | `2,50 B` tokens | **`2,00 B–4,00 B`** en finalistas + **`10 B–20 B`** en ganador largo (`262–524 h` en RTX 4060 @ 35 % MFU = `10,9–21,8 días`; `~65–131 h` en Colab L4) | **`500 B–2,00 T` tokens** (`4.000×–16.000×`, óptimo en horizonte producto multi-GPU/L4/cloud) | `SmolLM2-135M`: **`2 T`** (`14.815:1` `[F173]`); `MobileLLM-R1-140M`: **`2 T`** `[F174]`. |
| **`400M`** | `8,00 B` tokens | **`8,00 B`** en sonda Nivel 2 (`~1.361 h` para 2 brazos en RTX 4060; `~340 h` en Colab L4) | **`1,50 T–4,00 T` tokens** (`3.750×–10.000×`) | `SmolLM2-360M`: **`4 T`** (`11.111:1` `[F173]`); `Gemma 3 270M`: **`6 T`** `[F180]`; `Granite-4.0-H-350M`: **`15 T`** `[F182]`. |

### 6.2 Impacto cuantitativo de las restricciones: Nivel 1 estricto vs Nivel 1 + Nivel 2

Al cruzar estos objetivos de tokens con la cota de repetición de `Muennighoff et al.` (**`~4` épocas únicas máx.** `[F112]`) y la mezcla recomendada (`45–50 % EN`, `35–40 % ES`, `10–15 % CA`), surge la diferencia decisiva entre operar exclusivamente con datos Nivel 1 o habilitar datos web Nivel 2 bajo TDM `[F206]`:

1. **Bajo restricción estricta Nivel 1 (sin rastreo web de `Common Crawl` / `FineWeb-2` / `HPLT`)**:
   - **Disponibilidad única real**:
     - **EN**: `~1,0–2,0 T` tokens limpios (`Common Pile` `[F115]` + `Common Corpus` `[F116]` + `Cosmopedia v2` `[F173]` + `Stack v2 MIT/Apache/BSD` `[F121]`). **Sin restricción de escasez**.
     - **ES**: `~46,5 B` tokens en `Common Corpus` `[F116]` + `ALIA_DOGV` `[F118]` + `EuroParl` `[F208]` (`~186 B` tokens efectivos en 4 épocas). **Suficiente hasta `~400–500 B` tokens totales**.
     - **CA (cuello de botella absoluto)**: excluidos los subconjuntos web de `CATalog`, quedan únicamente `~197,4 M` palabras institucionales `CC0` + `323,6 M` palabras `TDX` `CC-BY-4.0` = **`~521 M` palabras $\approx$ `0,68–0,94 B` tokens únicos**. Aplicando el límite de `4` épocas `[F112]`, **el catalán natural Nivel 1 se agota en `~2,7–3,8 B` tokens efectivos**.
   - **Consecuencia por escala**:
     - **Pilotos `30M` y piloto corto `125M` (`2 B–20 B` tokens totales)**: **totalmente viables en Nivel 1 estricto** (`10–15 % CA` = `0,3 B–3,0 B` tokens CA, dentro de `<= 4` épocas!), aunque `CA` estaría muy sesgado hacia registro oficial y tesis doctorales sin añadir generación sintética.
     - **Preentrenamiento de producto `125M` (`0,5 T–2 T`) o `400M` (`1,5 T–4 T`) en Nivel 1 estricto**: **`0,94 B` tokens únicos de CA son insuficientes (`50×–100×` por debajo de lo necesario)**. Exige obligatoriamente **generar `20 B–80 B` de corpus sintético/paralelo limpio en catalán** (y ampliar prosa diversa ES) usando profesores `Apache-2.0` autorizados (`Salamandra` `[F186]`, `Qwen3` `[F176]`), combinando traducción verificada ES/EN $\rightarrow$ CA, reformulación estilística y libros de texto tipo `Cosmopedia` `[F173]`.
2. **Bajo régimen Nivel 1 + Nivel 2 (incorporando `FineWeb-2`, `HPLT v2.0`, `FineWeb-Edu`, `FinePDFs` con auditoría TDM Art. 4(3) `[F206]`)**:
   - **Disponibilidad única deduplicada**: **EN** `>5 T` tokens; **ES** `~260–370 B+` tokens (`>1 T` en 4 épocas); **CA** alcanza **`~10–20 B` tokens únicos deduplicados** (`FineWeb-2 cat_Latn` `8,35 B` pal. + `HPLT v2.0 cat-Latn` `80,28 GB` dedup + `CATalog` `OSCAR/MaCoCu/TDX`, descontando solapamientos entre fuentes `[F131]`), elevando el techo `4×` a **`~40–80 B` tokens efectivos en catalán**.
   - **Consecuencia por escala**: permite ejecutar **pilotos hasta `200 B–600 B` tokens con `10–15 %` CA natural diverso sin rebasar `4` épocas**, y en corridas extremas tipo `SmolLM2` (`2 T–4 T` tokens) fija el techo sano de CA natural en **`~2–4 %` del cómputo total** (`40–80 B` tokens) complementado hasta el **`10–15 %`** mediante corpus paralelo/sintético limpio (`Salamandra` / `Qwen3` `Apache-2.0`) y transferencia positiva desde ES+EN (`[F126, F127, F128]`).

---

## 7. Hoja de ruta operativa de datos para el Ciclo 2

1. **Desbloqueo inmediato de Nivel 1 en `fuentes.json` (sin esperar dictamen de rastreo web)**:
   - Auditar e incorporar subconjuntos `CC0`/`CC-BY-4.0`/`MIT`/`Apache-2.0` de **`Common Pile v0.1`** `[F115]` y **`Common Corpus` (EN/ES)** `[F116]`, **`CATalog-TDX` (`CC-BY-4.0`)**, **`CATalog-Parlament`/`BOUA` (`CC0`)** `[F117]`, **`Cosmopedia v2` (`Apache-2.0`)** `[F173]`, **`EuroParl`** `[F208]` y **`The Stack v2` filtrado estrictamente a `MIT`/`Apache-2.0`/`BSD`** `[F121]` — fijando revisión inmutable y atribuciones en `fuentes.json` y añadiendo soporte lector Parquet/`zstd` al pipeline previo a `Canal`.
2. **Resolución jurídica Nivel 2**: documentar el protocolo de cumplimiento TDM Art. 4(3) `[F206]` e AI Act para admitir `FineWeb-2` (`spa_Latn`, `cat_Latn` `[F120]`), `FineWeb-Edu` `[F119]` y `HPLT v2.0` `[F125]`.
3. **Activación de profesores locales `Apache-2.0`**: cerrar SHA-256, revisión y `salidas_autorizadas: true` en `datos/profesores.json` para `Qwen3`/`Qwen3.5` `[F176]` y `Salamandra 7B Instruct` `[F186]`, generando un bloque sintético/paralelo limpio de alta densidad educativa en CA y ES.
4. **Cribado empírico de mezcla (`RegMix` + Nivel 0c `30M`)**: usar `1M`/`30M` para optimizar la proporción exacta EN+código / ES / CA (`~45/40/15` en base) respetando siempre $\le 4$ épocas únicas de catalán `[F112, F126, F127, F150]` y validando la descontaminación léxica + semántica E5 `[F210, F131]` antes de lanzar `125M` y `400M`.
