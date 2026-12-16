# Tokenización Multilingüe (ES / CA / EN) para Zenith LM (`15M–400M`)

> **Alcance y disciplina epistémica:** Este documento sintetiza la revisión científica del Ciclo 2 sobre paradigmas de tokenización, lingüística comparada castellano–catalán–inglés, leyes de escalado de vocabulario, coste exacto en embeddings sobre las arquitecturas de **Zenith LM** (`15M`, `30M`, `125M` y `400M`) y metodología experimental libre de contaminación. Todas las fuentes externas citan exclusivamente identificadores `[FNNN]` verificados en [FUENTES.md](FUENTES.md), distinguiendo expresamente entre evidencia **`[Demostrado SLM <500M]`**, **`[Demostrado >1B]`**, **`[Medido en Zenith LM]`** e **`[Hipótesis]`** / estimación analítica.

---

## 1. Resumen ejecutivo y veredicto de diseño

La auditoría del código actual ([`zenith_lm/tokenizador.py`](../../../zenith_lm/tokenizador.py), [`zenith_lm/exportar_gguf.py`](../../../zenith_lm/exportar_gguf.py), [`zenith_lm/lotes.py`](../../../zenith_lm/lotes.py)) frente a la literatura 2020–2026 arroja cinco conclusiones operativas críticas para **Zenith LM**:

1. **El paradigma Byte-Level BPE (o SentencePiece BPE con `byte_fallback`) sigue siendo la opción de mayor retorno en `15M–400M` frente a modelos *byte-latent* (`BLT`, `H-Net`) y superpalabras (`SuperBPE`, `BoundlessBPE`)**: aunque `BLT` `[F102]` y `H-Net` `[F103]` demuestran paridad o superioridad frente a BPE a escalas mayores (`[Demostrado >1B]` en `BLT`), sus codificadores locales y longitudes de parche dinámicas carecen hoy de soporte maduro en `llama.cpp` `[F162]`, `OpenVINO` o `ONNX Runtime` `[F203]` y añaden latencia/complejidad prohibitiva en `15M–30M`. A la inversa, `SuperBPE` `[F104]` y `BoundlessBPE` `[F105, F106]` reducen tokens a `V=200K` y `8B`, pero introducen riesgo severo de subentrenamiento estadístico en embeddings a `15M–125M` con $V \le 49\text{K}$ (`[Hipótesis]`).
2. **El pretokenizador regex `qwen2` vigente en [`zenith_lm/tokenizador.py`](../../../zenith_lm/tokenizador.py#L14-L18) penaliza estructuralmente el catalán y el castellano** (`[Medido en Zenith LM]` sobre `tokenizers 0.23.3`): (i) reserva contracciones solo para inglés; (ii) corrompe proclíticos catalanes (`"l'arbre"` $\rightarrow$ `["l", "'arbre"]`), duplicando el léxico vocal-inicial; (iii) fractura la *ela geminada* `l·l` (`"col·legi"` $\rightarrow$ `["col", "·legi"]`), **imposibilitando para siempre** su fusión BPE; y (iv) pega asimétricamente `¿` y `¡` al primer lexema español (`"¿Qué"` $\rightarrow$ `["¿Qué"]`).
3. **Un vocabulario de `128K–256K` (tipo `Llama 3`, `Qwen3`, `Gemma 2`, `Salamandra`) es aritméticamente inviable por debajo de `400M`**: de acuerdo con la ley sublineal de `Tao et al.` ($N_v^{\text{opt}} \propto N_{nv}^{0.83}$) `[F097]`, los SLM de `15M–400M` deben operar en el rango **`16K–49K`** según escala (`24K` o `32K` para compartir una familia unificada centrada en `125M` y `400M`, con `16K–24K` o embeddings factorizados si se optimiza `15M`/`30M` de forma independiente).
4. **El tope `uint16` de [`zenith_lm/lotes.py`](../../../zenith_lm/lotes.py#L43-L44) (`<= 65.535`) no bloquea el rango óptimo `24K–49K`**, aunque exige coherencia estricta al cambiar `PATRON` con `exportar_gguf.py` (`"tokenizer.ggml.pre"`) y el motor `llama.cpp` / `zenith-inference` (`[F162]`, [`ADR-004`](../../decisiones/ADR-004-tokenizador-y-procedencia.md)).
5. **La selección de tokenizador debe juzgarse exclusivamente por bits por byte (**BPB**) sobre UTF-8 retenido en presupuestos *iso-bytes* e *iso-FLOP*** (`[F110]`), nunca por perplejidad por token ni por fertilidad aislada (`[F099, F107]`), midiendo tanto prosa ES/CA/EN como órdenes BookOS, JSON de herramientas y rutas Unix (incluido NFD).

---

## 2. Comparativa de paradigmas de tokenización (subpalabra, *byte-latent* y avances 2024–2026)

| Paradigma / Método | Mecanismo central | Evidencia empírica y escala | Idoneidad para Zenith LM (`15M–400M`, ES/CA/EN + local) |
| :--- | :--- | :--- | :--- |
| **BPE ByteLevel** (`tokenizers` `[F204]`, `zenith_lm/tokenizador.py`) | Fusiones voraces ascendentes por frecuencia sobre bytes UTF-8 acotadas por una regex pretokenizadora. | Reversibilidad UTF-8 exacta (cero `<UNK>`), determinista y con ejecución mínima en Rust/C++ `[F162, F204]`. Sesgo voraz hacia la lengua mayoritaria y segmentación subóptima si el pretokenizador es anglocéntrico `[F099, F100]`. | **Recomendado (con pretokenizador Romance-aware y muestreo equilibrado)**: equilibrio óptimo entre reversibilidad de rutas/JSON/NFD, coste en RAM/VRAM y soporte inmediato en `llama.cpp` / Vulkan / CPU `[F162]`. |
| **Unigram (`SentencePiece` con `byte_fallback=True`)** `[F100, F204]` | Poda probabilística descendente mediante EM desde un vocabulario candidato inicial; segmenta maximizando verosimilitud. | `[Demostrado >1B / preentrenamiento clásico]` `Bostrom & Durrett` `[F100]` prueban que alinea mejor con raíces y afijos morfológicos e iguala o supera a BPE en tareas finales. La normalización `nmt_nfkc` por defecto altera espacios, comillas y rutas Unix si no se desactiva explícitamente (`identity` + `byte_fallback`). | **Candidato de ablación Nivel 0a (`30M`)**: atractivo por la morfología flexiva ES/CA, siempre que se desactive NFKC destructivo para preservar rutas Unix/NFD y JSON de BookOS (`ADR-004`). |
| **MegaByte** (`Yu et al., 2023` `[F101]`) | Agrupa secuencias de bytes en parches de longitud **fija** alimentados a un Transformer global y un decodificador local ligero. | Reduce el coste cuadrático global por encima de `1M` bytes y suprime la tabla de embeddings de salida. | **Descartado**: los parches de tamaño fijo desperdician cómputo en tramos predecibles y saturan la capacidad local en fronteras de alta entropía; superado por `BLT` y `H-Net`. |
| **BLT (*Byte Latent Transformer*)** (`Pagnoni et al., Meta FAIR, 2024` `[F102]`) | Parcheo dinámico de bytes guiado por entropía del byte siguiente (`Local Encoder` $\rightarrow$ `Latent Transformer` $\rightarrow$ `Local Decoder`). | `[Demostrado >1B]` Primer estudio controlado por FLOPs (`1B–8B`, hasta `4T` bytes): iguala o supera a Llama 3 BPE con hasta **50 % menos FLOPs de inferencia** y alta tolerancia a erratas/ruido. | **Inviable en Ciclo 2 (`15M–400M`)**: el modelo auxiliar de entropía, el encoder/decoder local y las longitudes variables de parche añaden sobrecarga fija excesiva a `15M–125M` y carecen de kernels estables en `llama.cpp` / NPU `[F162, F203]`. |
| **H-Net (*Dynamic Chunking*)** (`Hwang, Wang & Gu, 2025` `[F103]`) | Aprende segmentación jerárquica extremo-a-extremo desde bytes crudos de forma conjunta con bloques Transformer o SSM. | `[Demostrado]` Supera a Transformers BPE igualados en cómputo y datos; ganancias destacadas en código, chino y secuencias con heurísticas débiles de pretokenización. | **Vigilancia futura (post-Ciclo 2)**: requiere redefinir completamente la arquitectura, el entrenador y el motor de inferencia (`llama.cpp` / `zenith-inference`), incompatible con la hoja de ruta rápida `15M–400M`. |
| **SuperBPE** (`Liu et al., 2025` `[F104]`) | Currículo en dos fases: primero aprende subpalabras y luego relaja la barrera de espacios para fusionar *superwords* multipalabra. | `[Demostrado >1B]` Hasta **`-33 %` de tokens** a `V=200K`; en `8B` logra **`+4,0 %`** medio en 30 tareas (`+8,2 %` MMLU) con **`-27 %` de cómputo de inferencia**. | **No prioritario en `15M–125M`** (`[Hipótesis]`): las *superwords* dependen de vocabularios amplios (`~200K`); a `24K–49K` y `d=256–768` expulsan subpalabras morfológicas útiles y dejan cola larga infraentrenada. |
| **BoundlessBPE + aceleración `>600×`** (`Schmidt et al., 2025/2026` `[F105, F106]`) | Fusiona selectivamente pretokens contiguos completos con borrado dinámico de entradas poco útiles. `F106` formula agregación por frecuencia de candidatos en Rust/Python. | `[Demostrado]` Mejora bytes/token y uniformidad de frecuencia; **`Faster Superword Tokenization` (`F106`, abr. 2026)** acelera el entrenamiento **`>600×`** (~`10 min` sobre `1 GB` frente a días). | **Misma cautela de escala que `SuperBPE`**: viable como experimento exploratorio en `400M` si el presupuesto sobra, pero riesgoso a `15M–30M` por dispersión de embeddings y pérdida de alineación literal en JSON/herramientas. |
| **PathPiece** (`Schmidt et al., EMNLP 2024` `[F107]`) | Segmentación por programación dinámica que halla el camino con el **mínimo absoluto de tokens** para un vocabulario dado. | `[Demostrado SLM <500M / >1B]` 64 LMs (`350M–2.4B`): **refuta** la creencia de que minimizar el número de tokens mejora por sí solo el modelo; **la pretokenización y la construcción BPE dominan el resultado**. | **Herramienta diagnóstica**: confirma que en Zenith LM la prioridad es **corregir el pretokenizador regex** antes que perseguir compresión ciega. |
| **Parity-Aware BPE** (`Foroutan et al., 2025` `[F108]`) | Sustituye la regla voraz por frecuencia global por una regla **`fair-max`** que maximiza la compresión de la lengua peor comprimida en cada paso. | `[Demostrado]` Elimina el dominio del idioma mayoritario (inglés) en las fusiones y reduce drásticamente la disparidad de longitud de secuencia frente a lenguas con menos corpus. | **Candidato de alto valor en ablación (`30M`)**: protege al **catalán** frente al inglés y al castellano sin exigir $V=256\text{K}$; debe evaluarse frente a muestreo uniforme (estilo `Salamandra` `[F186]`) para no fragmentar raíces compartidas ES↔CA. |
| **MorphPiece** (`Jabbar, 2023` `[F109]`) | Segmentación morfológica determinista previa al BPE (`prefijo#`, `raíz`, `#sufijo`). | `[Demostrado]` Alinea cortes con morfemas reales en inglés y converge con menos pasos que GPT-2 BPE. | **Descartado para producción BookOS**: requiere segmentadores morfológicos robustos sincronizados en ES, CA y EN y falla o introduce fragilidad en rutas Unix, JSON, código Bash y préstamos técnicos. |

---

## 3. Lingüística comparada ES / CA / EN y auditoría exacta del regex `qwen2`

### 3.1 Asimetrías lingüísticas críticas frente al inglés

El reparto trilingüe de Zenith LM combina una lengua germánica analítica (**EN**) con dos lenguas romances flexivas estrechamente emparentadas (**ES**, **CA**), más texto estructurado de sistema (**JSON de herramientas, comandos Bash, rutas Unix y nombres de archivo en NFC/NFD**):

1. **Clíticos apostrofados en catalán (`'` `U+0027` y `’` `U+2019`)**:
   - **Proclíticos obligatorios** antes de vocal o *h* muda: `l'` (*l'arbre, l'home, l'illa, l'Àfrica, l'11*), `d'` (*d'or, d'aigua, d'aquí*), `n'` (*n'hi ha*), `s'` (*s'espera, s'obre*), `m'` (*m'agrada*), `t'` (*t'ho dic*).
   - **Enclíticos posverbales**: `'l` (*porta'l*), `'ls` (*dóna'ls*), `'ns` (*digues'ns*), `'s` (*no's*), `'m` (*ajuda'm*), `'t` (*posa't*), `'n` (*anar-se'n*), además de formas con guion (`-me`, `-te`, `-se`, `-lo`, `-hi`, `-ho`, `-ne`, `-nos`, `-vos`).
   - En inglés las contracciones son sufijos breves al final de palabra (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`); en catalán la inmensa mayoría de elisiones son **prefijos proclíticos** que preceden inmediatamente a la raíz léxica.
2. ***Ela geminada* catalana (`l·l`, *punt volat* `U+00B7`)**:
   - Grafema normativo irrenunciable en términos de alta frecuencia cotidiana y técnica (*col·legi, intel·ligent, col·laborar, cèl·lula, pel·lícula, paral·lel, il·lusió*).
   - En Unicode, `U+00B7` (`MIDDLE DOT`) pertenece a la categoría **`Po`** (*Punctuation, Other*), **no a `\p{L}`**. Cualquier expresión regular estándar derivada de GPT-2/`tiktoken` trata el *punt volat* como frontera de palabra.
3. **Diacríticos y puntuación de apertura**:
   - **Catalán**: `à, è, é, í, ï, ò, ó, ú, ü, ç` (más `l·l` y `ny`/`tx`/`tz`).
   - **Castellano**: `á, é, í, ó, ú, ü, ñ`, y signos dobles iniciales **`¿`** (`U+00BF`) y **`¡`** (`U+00A1`), también en categoría Unicode `Po`.
   - **Descomposición NFD en rutas del sistema**: tal como documentan [`ADR-004`](../../decisiones/ADR-004-tokenizador-y-procedencia.md) y [`tests/test_exportacion.py`](../../../tests/test_exportacion.py#L25), las peticiones del escritorio de BookOS conservan bytes crudos en rutas y nombres de archivo, incluyendo marcas combinantes `\p{M}` como `"cafe\u0301"` (`e` + `U+0301`).
4. **Flexión verbal romance y transferencia léxico-morfológica ES↔CA**:
   - Frente a la morfología verbal analítica del inglés, el castellano y el catalán despliegan paradigmas flexivos extensos (persona, número, tiempo, modo) y derivación paralela de alta coincidencia (`-ción`/`-ció`, `-dad`/`-tat`, `-miento`/`-ment`, `-mente`/`-ment`, `-able`/`-ible`). Un tokenizador conjunto que preserve limpiamente la frontera entre clíticos/puntuación y raíces permite que los morfemas compartidos transfieran representaciones entre ES y CA (`[Hipótesis]` consistente con `[F127, F128, F188]`).

### 3.2 Crítica técnica exacta de `PATRON` (`qwen2`) en `zenith_lm/tokenizador.py`

En [`zenith_lm/tokenizador.py`](../../../zenith_lm/tokenizador.py#L14-L18), el pretokenizador vigente se define mediante `pre_tokenizers.Split(Regex(PATRON), behavior="isolated")` seguido de `ByteLevel(add_prefix_space=False, use_regex=False)`:

```python
PATRON = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
```

La ejecución directa de este patrón en `tokenizers 0.23.3` (`[Medido en Zenith LM]`) demuestra **cuatro defectos estructurales concretos** (más un quinto efecto colateral sobre NFD y rutas):

1. **Rama 1 exclusiva para contracciones inglesas**: la primera alternativa `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])` solo contempla el inglés. Deja fuera los proclíticos catalanes (`l'`, `d'`, `n'`, `s'`, `m'`, `t'`) y los enclíticos específicamente catalanes (`'l`, `'ls`, `'ns`, `'n`), además de ignorar el apóstrofo tipográfico `’` (`U+2019`). Aunque `'s` y `'t` coinciden por azar en inglés y catalán (`no's`, `posa't`), y `'l`/`'ls`/`'ns`/`'n` al final de palabra caen en la rama 2 (`[^\r\n\p{L}\p{N}]?\p{L}+` generando `"'l"`, `"'ls"`), el comportamiento es accidental y se rompe ante guiones (`"anar-se'n"` $\rightarrow$ `["anar", "-se", "'n"]`, soldando `-` a `se`) o apóstrofos iniciales.
2. **Corrupción sistemática de proclíticos catalanes (`"l'arbre"` $\rightarrow$ `["l", "'arbre"]`)**:
   - En `"l'arbre"`, la rama 2 consume `"l"` con `\p{L}+`; al llegar al apóstrofo, el prefijo opcional `[^\r\n\p{L}\p{N}]?` **absorbe `'` y lo pega al lexema siguiente**: `'arbre`.
   - En `" l'arbre"`, produce `["Ġl", "'arbre"]`; con apóstrofo tipográfico `"l’arbre"`, produce `["l", "âĢĻarbre"]` (`["l", "’arbre"]`).
   - **Consecuencia crítica**: toda palabra catalana que empieza por vocal o *h* duplica su identidad en la tabla BPE (`arbre` vs `'arbre`, `home` vs `'home`, `aigua` vs `'aigua`, `Àfrica` vs `'Àfrica`), **fragmentando frecuencias, desperdiciando entradas del vocabulario limitado (`24K–49K`) y bloqueando el alineamiento con cognados castellanos e ingleses**.
3. **Fractura estructural de la *ela geminada* `l·l`**:
   - Como `U+00B7` es `\p{Po}`, `"col·legi"` activa `[^\r\n\p{L}\p{N}]?\p{L}+` dos veces y se parte en `["col", "Â·legi"]` (`["col", "·legi"]`); `"intel·ligent"` en `["Ġintel", "Â·ligent"]`; `"L·L"` en `["ĠL", "Â·L"]`.
   - Dado que en BPE las fusiones **no pueden cruzar fronteras de pretokens**, `PATRON` **prohíbe matemáticamente** que `col·legi`, `intel·ligent`, `paral·lel` o `pel·lícula` lleguen a ser jamás un único token, sin importar cuánto catalán tenga el corpus ni cuántos pasos de entrenamiento reciba el tokenizador.
4. **Pegado asimétrico de `¿` y `¡` españoles al primer lexema**:
   - Al inicio de cadena (`"¿Qué hora es?"`, `"¡Hola!"`) o tras salto de línea (`"\n¿Qué"`), no hay espacio previo; por tanto, `[^\r\n\p{L}\p{N}]?\p{L}+` consume `¿` o `¡` junto a la primera palabra: **`["Â¿QuÃ©", "Ġhora", ...]`** y **`["Â¡Hola", "!"]`**.
   - En cambio, tras espacio (`" ¿Qué"`, `" ¡Hola!"`), el espacio ocupa el hueco opcional de la rama 2 y al encontrar `¿`/`¡` la rama 2 falla, delegando en ` ?[^\s\p{L}\p{N}]+[\r\n]*` y produciendo **`["ĠÂ¿", "QuÃ©"]`** y **`["ĠÂ¡", "Hola", "!"]`**.
   - Este comportamiento dependiente del contexto izquierdo parte inútilmente tokens de alta frecuencia (`Qué` vs `¿Qué`, `Hola` vs `¡Hola`, `Por` vs `¿Por`) y en JSON/rutas suelda puntuaciones iniciales (`_col`, `/usuari`, `.ods` $\rightarrow$ en `{"buscar_archivo":{"nombre":"/home/usuari/informe_col·legi_café.ods"}}` la marca `\u0301` de `cafe\u0301` se separa del lexema y **se suelda al punto de extensión** generando `['_cafe', 'Ìģ.', 'ods']`).

### 3.3 Propuesta concreta Romance-aware, reversibilidad UTF-8 y acoplamiento del repositorio

Para corregir los cuatro defectos manteniendo **100 % de reversibilidad byte-a-byte en UTF-8**, compatibilidad con el alfabeto `ByteLevel` de 256 bytes y preservación intacta de JSON, rutas Unix y secuencias NFD, se propone sustituir `PATRON` por la siguiente expresión regular (`PATRON_ROMANCE`):

```python
PATRON_ROMANCE = (
    r"(?i:'ls|'ns|'re|'ve|'ll|'s|'t|'m|'d|'l|'n"
    r"|’ls|’ns|’re|’ve|’ll|’s|’t|’m|’d|’l|’n)"
    r"|(?i: ?(?:[ldnsmt]['’])(?!(?:[stmd]|re|ve|ll)\b))"
    r"| ?(?:[lL]\u00B7[lL]|\p{L}\p{M}*)+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
```

**Justificación regla a regla:**
- **Rama 1 (enclíticos CA + contracciones EN, recta y tipográfica)**: aísla `'ls`, `'ns`, `'l`, `'n`, `'s`, `'t`, `'m`, `'d`, `'re`, `'ve`, `'ll` (y variantes `’`).
- **Rama 2 (proclíticos CA con espacio opcional)**: captura `l'`, `d'`, `n'`, `s'`, `m'`, `t'` (y con espacio inicial `" l'"`) delante de la palabra siguiente, **sin absorber la raíz**. El anticipo negativo `(?!(?:[stmd]|re|ve|ll)\b)` protege siglas o letras aisladas en inglés con genitivo/contracción (p. ej. `"M's"`, `"T's"`, `"d's"`, `"n't"`), mientras sí separa `"l'11"`, `"l'Àfrica"`, `"d'aquí"` o `"s'espera"`.
- **Rama 3 (palabras ES/CA/EN con `l·l`, NFD y solo espacio inicial opcional)**: reemplaza el prefijo indiscriminado `[^\r\n\p{L}\p{N}]?` por **` ?`** (espacio único opcional), impidiendo de raíz que `¿`, `¡`, `-`, `_`, `/` o `.` se peguen a la primera letra. Colocar `[lL]\u00B7[lL]` antes de `\p{L}\p{M}*` unifica `col·legi`, `cèl·lula`, `pel·lícula` y `L·L` en un solo pretoken (mientras `a·b` sigue separándose en `['a', '·', 'b']`), y `\p{M}*` mantiene cada marca combinante NFD (`cafe\u0301`) unida a su vocal base.
- **Ramas 4–6**: conservan dígitos individuales `\p{N}` (vital para aritmética en SLM `[F178]` y paridad actual de `tokenizador.py`), puntuación y espacios finales sin cambios semánticos.

#### Comparativa empírica verificada (`tokenizers 0.23.3`, `[Medido en Zenith LM]`)

| Cadena de entrada | `qwen2` actual (`zenith_lm/tokenizador.py`) | `PATRON_ROMANCE` propuesto | Mejora lingüística / estructural |
| :--- | :--- | :--- | :--- |
| `"l'arbre"` | `['l', "'arbre"]` | `["l'", 'arbre']` | Raíz `arbre` íntegra; unificada con `" l'arbre"` (`["Ġl'", 'arbre']`) y `"arbre"`. |
| `"l’arbre i d’or"` | `['l', 'âĢĻarbre', 'Ġi', 'Ġd', 'âĢĻor']` | `['lâĢĻ', 'arbre', 'Ġi', 'ĠdâĢĻ', 'or']` | Resuelve también apóstrofo tipográfico `U+2019`. |
| `"porta'l, dóna'ls, anar-se'n"` | `['porta', "'l", ',', 'ĠdÃ³na', "'ls", ',', 'Ġanar', '-se', "'n"]` | `['porta', "'l", ',', 'ĠdÃ³na', "'ls", ',', 'Ġanar', '-', 'se', "'n"]` | Enclíticos `'l`/`'ls`/`'n` aislados; guion `-` deja de soldarse a `se`. |
| `"col·legi pel·lícula L·L"` | `['col', 'Â·legi', 'Ġpel', 'Â·lÃŃcula', 'ĠL', 'Â·L']` | `['colÂ·legi', 'ĠpelÂ·lÃŃcula', 'ĠLÂ·L']` | Preserva la *ela geminada* como unidad léxica apta para BPE. |
| `"¿Qué hora es? ¡Hola!"` | `['Â¿QuÃ©', 'Ġhora', 'Ġes', '?', 'ĠÂ¡', 'Hola', '!']` | `['Â¿', 'QuÃ©', 'Ġhora', 'Ġes', '?', 'ĠÂ¡', 'Hola', '!']` | `¿` y `¡` separados de forma consistente al inicio, tras `\n` y tras espacio. |
| `"M's don't I'm we'll"` | `['M', "'s", 'Ġdon', "'t", 'ĠI', "'m", 'Ġwe', "'ll"]` | `['M', "'s", 'Ġdon', "'t", 'ĠI', "'m", 'Ġwe', "'ll"]` | Cero regresiones en contracciones y genitivos ingleses. |
| `'{"buscar_archivo":{"nombre":"/home/usuari/informe_col·legi_cafe\u0301.ods"}}'` | `['{"', 'buscar', '_archivo', '":{"', 'nombre', '":"/', 'home', '/usuari', '/informe', '_col', 'Â·legi', '_cafe', 'Ìģ.', 'ods', '"}}']` | `['{"', 'buscar', '_', 'archivo', '":{"', 'nombre', '":"/', 'home', '/', 'usuari', '/', 'informe', '_', 'colÂ·legi', '_', 'cafeÌģ', '.', 'ods', '"}}']` | Preserva `col·legi`, mantiene `\u0301` unido a `cafe` sin fusionarlo con `.`, y separa `_`/`/`/`.`. |

> **Verificación de ida y vuelta (`round-trip`)**: ejecutado en memoria con `tokenizers 0.23.3` sobre todos los casos ES/CA/EN/NFD/JSON y la cadena completa `chr(0)..chr(255)` (`initial_alphabet=ByteLevel.alphabet()`), `PATRON_ROMANCE` obtiene **100 % de reconstrucción exacta sin pérdida de bytes**.

#### Impacto en `lotes.py` (`uint16`) y acoplamiento con `exportar_gguf.py` / `llama.cpp`

- **Tope `uint16` en almacenamiento (`lotes.py` y `tokenizador.py`)**: [`zenith_lm/lotes.py`](../../../zenith_lm/lotes.py#L43-L50) serializa todos los fragmentos en little-endian `uint16` (`<u2`) exigiendo `tokens.max() <= 0xFFFF` (`65.535`), mientras [`zenith_lm/tokenizador.py`](../../../zenith_lm/tokenizador.py#L22) restringe `len(ESPECIALES) + 256 <= vocabulario <= 65535` (288 a 65.535 tokens, dejando sin usar el ID `65535` aunque cabe en `uint16`). Como el rango óptimo demostrado para `15M–400M` se sitúa en **`24K–49K`** (Sección 4), **el formato `uint16` no es un cuello de botella** y ahorra **50 % de E/S y RAM frente a `int32`**. Solo habría que ampliar a `uint32` si en un futuro escenario `>=1.2B` se adoptara $V > 65.536$.
- **Sincronización obligatoria con `llama.cpp` / `zenith-inference` (`ADR-004`, `[F162]`)**: actualmente [`zenith_lm/exportar_gguf.py`](../../../zenith_lm/exportar_gguf.py#L65) escribe `"tokenizer.ggml.pre": "qwen2"`. Como advierte [`ADR-004`](../../decisiones/ADR-004-tokenizador-y-procedencia.md), cambiar `PATRON` en Python exige que `llama.cpp` (`src/llama-vocab.cpp`, vía `zenith-inference`) reconozca exactamente la misma regla pretokenizadora (añadiendo un perfil propio como `"zenith-romance"` en `llama.cpp` `[F162]` o soportando regex personalizada) y volver a acreditar paridad bit a bit ID-a-ID en [`tests/test_exportacion.py`](../../../tests/test_exportacion.py) antes de congelar el tokenizador de producto.

---

## 4. Estudio cuantitativo: fertilidad, ley de escalado de vocabulario e impacto en embeddings

### 4.1 Leyes de escalado de vocabulario y hallazgos de fertilidad

1. **Ley sublineal de vocabulario óptimo (`Tao et al., NeurIPS 2024` `[F097]`)**:
   - `[Demostrado SLM <500M / >1B]` Mediante barridos *IsoFLOPs*, estimación por derivadas y ajuste paramétrico sobre modelos de **`33M` a `3B`** parámetros no-vocabulario ($N_{nv}$) entrenados hasta `500B` caracteres, `Tao et al.` demuestran que los parámetros de vocabulario ($N_v = V \cdot d$) deben escalar de forma **sublineal** respecto al cuerpo del modelo:
     $$N_v^{\text{opt}} \propto N_{nv}^{\gamma}, \qquad \gamma \approx 0,83 < 1$$
   - Cuanto menor es el presupuesto de cómputo y menor es $N_{nv}$, **menor debe ser el vocabulario $V$**. Si modelos de `70B` infrautilizaban su vocabulario de `32K` (óptimo predicho $\ge 216\text{K}$), aplicar vocabularios de `128K–256K` a modelos de `15M–400M` invierte la ley de escalado y destruye capacidad de razonamiento en los bloques Transformer.
2. **Vocabulario amplio y reemplazo entre escalas (`Takase et al., 2024 / ACL 2025` `[F098]`)**:
   - `[Demostrado >1B]` Confirma que ampliar $V$ mejora la calidad cuando $N_{nv}$ lo soporta, y propone un método de reemplazo continuo de vocabulario al escalar de un tamaño menor a otro mayor. En Zenith LM, **cambiar de vocabulario entre `125M` y `400M` rompería la compatibilidad de destilación directa de logits top-$k$ y decodificación especulativa**, por lo que debe medirse si un vocabulario compartido (`32K` o `24K`) penaliza demasiado a `400M` o si merece la pena un salto controlado `32K -> 49K` únicamente para `400M` (`[Hipótesis]`).
3. **Coste de tokenizadores anglocéntricos y límites de la fertilidad (`Ali et al., NAACL 2024` `[F099]`)**:
   - `[Demostrado >1B]` Evaluando 24 modelos de `2.6B`, los tokenizadores centrados en inglés imponen **hasta `+68 %` de sobrecoste de entrenamiento** en lenguas distintas del inglés (al inflar los tokens por palabra $T/W$ y encarecer cada paso a igual texto crudo). Además, igualar la eficiencia en cinco lenguas europeas requirió `~3×` más vocabulario que en inglés monolingüe; en Zenith LM el problema es más acotado porque **solo cubre 3 lenguas de alfabeto latino con alto solapamiento léxico ES/CA/EN**.
   - **Advertencia metodológica crítica (`[F099, F107]`)**: tanto `Ali et al.` `[F099]` como `PathPiece` `[F107]` demuestran que **menor fertilidad (`tokens/palabra`) o mayor compresión (`bytes/token`) por sí solas NO predicen linealmente mejor desempeño posterior**. Dos métricas importan juntas:
     - **Tokens por palabra (fertilidad, $F_\ell$)** y **tokens por carácter ($T/C$) / bytes por token ($B/T$)**: determinan cuánta ventana semántica cabe en `2.048` u `8.192` tokens y cuántos pasos autoregresivos exige generar una respuesta en `Core Ultra 7 258V` o `Ryzen 5 8500G` (impacto directo en latencia p95 y julios por orden `[F169, F170]`).
     - **Capacidad efectiva por bloque y regularidad de frecuencias**: un vocabulario inflado reduce $N_{nv}$ y deja tokens raros sin convergencia de gradientes.

### 4.2 Impacto exacto sobre embeddings en `15M`, `30M`, `125M` (`30L/576d` vs `16L/768d`) y `400M`

A partir de [`zenith_lm/configuracion.py`](../../../zenith_lm/configuracion.py) (`ConfigZenith`, embeddings atados `token_embd.weight` de tamaño $V \cdot d$, sin sesgos), la tabla siguiente recoge los recuentos exactos verificados (`[Medido en Zenith LM]` analíticamente mediante `ConfigZenith`):

| Escala y geometría (`L / d / Q:KV / ffn`) | Bloques ($N_{nv}$, sin emb.) | $V = 16.384$ (`Emb` / `Total` / `%`) | $V = 24.576$ (`Emb` / `Total` / `%`) | $V = 32.768$ (`Emb` / `Total` / `%`) | $V = 49.152$ (`Emb` / `Total` / `%`) | $V = 65.536^*$ (`Emb` / `Total` / `%`) | $V = 128.000$ (`Emb` / `Total` / `%`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`15M` piloto** (`12L / 256d / 4:2 / 768`) | `9,45M` | `4,19M` / `13,64M` (**`30,75 %`**) | `6,29M` / `15,74M` (**`39,98 %`**) | `8,39M` / `17,83M` (**`47,04 %`**) | `12,58M` / `22,03M` (`57,12 %` · `83,9 %` de `15M`) | `16,78M` (`111,8 %` de `15M`) | `32,77M` (**`218,5 %` inviable**) |
| **`30M` piloto** (`14L / 384d / 6:2 / 1024`) | `22,03M` | `6,29M` / `28,32M` (**`22,21 %`**) | `9,44M` / `31,47M` (**`29,99 %`**) | `12,58M` / `34,62M` (`36,35 %`) | `18,87M` / `40,91M` (`46,14 %`) | `25,17M` (`83,9 %` de `30M`) | `49,15M` (**`163,8 %` inviable**) |
| **`30M` compacto** (`12L / 384d / 6:2 / 1024`) | `18,89M` | `6,29M` / `25,18M` (`24,99 %`) | `9,44M` / `28,32M` (`33,32 %`) | `12,58M` / `31,47M` (**`39,99 %`**) | `18,87M` / `37,76M` (`49,99 %`) | `25,17M` (`83,9 %` de `30M`) | `49,15M` (**`163,8 %` inviable**) |
| **`125M` actual** (`30L / 576d / 9:3 / 1536`) | `106,21M` | `9,44M` / `115,64M` (`8,16 %`) | `14,16M` / `120,36M` (**`11,76 %`**) | `18,87M` / `125,08M` (**`15,09 %`**) | `28,31M` / `134,52M` (**`21,05 %`**) | `37,75M` / `143,96M` (`26,22 %`) | `73,73M` / `179,94M` (`40,97 %` · `58,9 %` de `125M`) |
| **`125M` equilibrado** (`16L / 768d / 12:4 / 2048`) | `100,69M` | `12,58M` / `113,27M` (`11,11 %`) | `18,87M` / `119,57M` (**`15,79 %`**) | `25,17M` / `125,86M` (**`20,00 %`**) | `37,75M` / `138,44M` (**`27,27 %`**) | `50,33M` / `151,02M` (`33,33 %`) | `98,30M` / `198,99M` (`49,40 %` · `78,6 %` de `125M`) |
| **`400M` actual** (`32L / 1024d / 16:4 / 2816`) | `360,78M` | `16,78M` / `377,56M` (`4,44 %`) | `25,17M` / `385,95M` (`6,52 %`) | `33,55M` / `394,34M` (**`8,51 %`**) | `50,33M` / `411,11M` (**`12,24 %`**) | `67,11M` / `427,89M` (`15,68 %`) | `131,07M` / `491,85M` (`26,65 %` · `33,2 %` de `400M`) |

*\*Nota técnica: [`zenith_lm/tokenizador.py`](../../../zenith_lm/tokenizador.py#L22) fija el máximo en `65.535` (uno menos que `65.536` representables en `uint16`).*

**Lectura crítica de la tabla para las decisiones de arquitectura del Ciclo 2:**
- **El dilema `30L/576d` vs `16L/768d` en `125M` afecta directamente al presupuesto de vocabulario**: a igual $V$, ampliar $d$ de `576` a `768` (`+33,3 %` de anchura para reducir latencia secuencial por capa `[F049]`) incrementa el coste de embeddings en un `33,3 %`. Con `V=32K`, `16L/768d` ya dedica exactamente **`20,00 %` (`25,17M`)** a embeddings frente al `15,09 %` (`18,87M`) de `30L/576d`. Si se subiera a `V=49K` sobre `16L/768d`, los embeddings consumirían **`27,27 %` (`37,75M`)** (y `30,2 %` de `125M` nominales). Por tanto, la geometría equilibrada `16L/768d` empuja con más fuerza hacia **`V=24K` (`15,79 %`) o `V=32K` (`20,00 %`)**, evitando `V >= 49K` salvo que la ganancia en BPB y compresión ES/CA compense perder `~12,6M` de parámetros de bloque (`16L -> 14L`).
- **Implicación para `15M` y `30M`**: como ya constató `Pythia` `[F184]` (donde un vocabulario de `50K` dejaba apenas `1,19M` y `4,74M` parámetros no-embedding en `14M` y `31M`), usar `V >= 32K` en `15M` absorbe casi la mitad del modelo (`47,04 %`). Para pilotos de cribado rápido en `30M` (Nivel 0b) se puede usar el mismo `32K` compartido (o `24K`), pero si se llega a desplegar un modelo de producto `15M` real conviene o bien un vocabulario propio de **`16K` (`30,75 %`)**, o bien **factorización de embeddings tipo ALBERT** ($V \times E + E \times d$ con $E=128$ `[F054]`) para conservar un vocabulario común `32K` con solo `4,2M` parámetros (`[Hipótesis]`).
- **Impacto en `400M` y desatado de pesos (`weight tying`)**: a `400M` (`d=1024`), `V=32K` cuesta apenas **`8,51 %`** y `V=49K` cuesta **`12,24 %`**. `Lopardo et al.` (`ACL 2026 Findings` `[F055]`) demuestran mecanicistamente que el atado de pesos sesga los embeddings de entrada hacia el espacio de salida en las capas tempranas; a `125M` el atado es rentable por ahorro de memoria (`MobileLLM` `[F047]`), pero a **`400M` (`8,5 %` extra con `V=32K`)** puede evaluarse desatar entrada/salida como ablación tardía si mejora el equilibrio semántico multilingüe (`[Hipótesis]`).
- **VRAM de logits durante entrenamiento en RTX 4060 8 GB**: en la implementación actual (`trozo_perdida=1024`, [`zenith_lm/configuracion.py`](../../../zenith_lm/configuracion.py#L94)), materializar los logits FP32 y su gradiente por trozos consume `256 MiB` para `V=32K` (`~384 MiB` para `V=49K`, `512 MiB` para `V=65K` — o `0,50 GB` a `B·T=2048` sin troceado). Adoptar **entropía cruzada lineal fusionada** mediante **`Liger-Kernel`** (`BSD-2-Clause` `[F144, F201]`, reproduciendo la formulación matemática de `CCE` `[F145]` **sin empaquetar jamás el repositorio de Apple** por su exclusión de patentes `[F200]`) reduce ese pico a **`~0,01 GB`** independientemente de si $V$ es `24K`, `32K` o `49K`, eliminando la penalización de VRAM al probar vocabularios mayores.

### 4.3 Comparativa con modelos de referencia (SLM y multilingües ibéricos/globales)

| Familia / Modelo | Escala parámetros | Tipo de tokenizador | Vocabulario ($V$) | Coste/diseño de mezcla del tokenizador | Hallazgo clave aplicable a Zenith LM |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **SmolLM2** `[F173]` | `135M`, `360M`, `1.7B` | Byte-level BPE | `49.152` | Predominantemente EN (`70 %` FineWeb-Edu, `15 %` Cosmopedia v2 + código/math). | Geometría base del `125m` actual de Zenith (`576/30`); muestra que `49K` ya exige `~21 %` de `135M` incluso en un modelo monolingüe EN. |
| **FLOR** (`BSC`, `[F188]`) | `1.3B`, `6.3B` | Byte-level BPE adaptado | `50.257` (base GPT-2/Cerebras) / reducción desde `250.680` (BLOOM) | Corpus curado **trilingüe `CA / ES / EN`**. | `[Demostrado >1B]` Reducir/adaptar el vocabulario masivo de BLOOM (`250K`) recortó `~30 %` los parámetros de `760M` de embeddings y redujo la fertilidad en **catalán y castellano**, validando vocabularios compactos trilingües. |
| **EuroLLM** `[F187]` | `1.7B`, `9B`, `22B` | SentencePiece BPE + `byte_fallback` | `128.000` | Lenguas oficiales de la UE balanceadas. | `[Demostrado >1B]` Logra fertilidad mediana **~1,2–1,4 tokens/palabra** en lenguas UE; iguala a `Gemma 256K` con la mitad de vocabulario y bate a `Mistral 32K` y `Llama 3 128K` en lenguas europeas no inglesas. |
| **Salamandra / ALIA-40b** (`BSC`, `[F186]`) | `2B`, `7B`, `40B` | SentencePiece BPE + `byte_fallback` | `256.000` | Muestreo **uniforme** entre 35 lenguas UE + código (`3,3B` palabras). | `[Demostrado >1B]` Muestra que el **muestreo equilibrado por lengua** al entrenar el tokenizador evita la fragmentación de CA/ES, aunque `256K` es solo apto para `>=2B` (`128–256K` destruiría `15M–400M`). |
| **Granite 4.0 H 350M** (`IBM`, `[F182]`) | `350M` (`28 Mamba-2 + 4 GQA`, `d=768`) | BPE multilingüe | `100.352` | Multilingüe + código (`15T` tokens). | En `d=768`, `100.352` consume `~77,1M` params (`~22 %` de `350M`); ilustra que en `125M` con `d=768` un `V=100K` consumiría más de la mitad del modelo (`61 %`). |
| **Llama 3 / 3.2 Edge** `[F189]` | `1B`, `3B`, `8B–405B` | `tiktoken` BPE | `128.256` | Multilingüe + código (`15T` tokens). | `128K` exige mucha mayor escala o destilación/poda (`1B/3B`); mantiene menor fertilidad en EN pero mayor fragmentación en lenguas europeas no EN que `EuroLLM`. |
| **Qwen2.5 / Qwen3** `[F175, F176]` | `0.5B–72B` / `0.6B–235B` | Byte-level BPE (`qwen2`) | `151.936` | `29` $\rightarrow$ `119` lenguas + código (`18T` $\rightarrow$ `36T` tokens). | En `Qwen2.5-0.5B` (`[F175]`), `151.936` entradas absorben **`~136M`** de parámetros solo en embeddings no atados (`d=896`), imposible en `15M–400M`. Además, su regex `qwen2` daña CA/ES. |
| **Gemma 2 / Gemma 3 270M** `[F178, F180]` | `2B–27B` / `270M` | SentencePiece (dígitos partidos, bytes) | `256.128` (`256K`) | Heredado de Gemini (cobertura masiva global/CJK). | `[Demostrado SLM <500M]` `Gemma 3 270M` (`18L/640d`, `4Q/1KV` `[F180]`) gasta **`170M` en el vocabulario `262K` y solo `100M` en bloques** (`63 %` en embeddings!), viable únicamente mediante preentrenamiento destilado a `6T` tokens, no desde cero en `15M–125M`. |

### 4.4 Transferencia ES↔CA↔EN en el vocabulario conjunto

1. **Muestreo al entrenar el tokenizador**: si el tokenizador BPE se entrena sobre las proporciones brutas de Internet (`CulturaX`: EN `45,13 %`, ES `5,93 %`, CA `0,20 %` `[F124]`), el catalán sufre una infrarrepresentación `>200:1` frente al inglés, reservando casi toda la tabla de fusiones para subpalabras inglesas (`+68 %` de sobrecoste multilingüe `[F099]`).
2. **Equilibrio recomendado para entrenar el tokenizador de Zenith LM**: replicando el principio de `Salamandra` `[F186]` adaptado a tres lenguas, debe entrenarse sobre una muestra limpia equilibrada (`~33 % ES / ~33 % CA / ~33 % EN`, incorporando además una cuota `~10 %` de código/JSON/rutas/comandos Linux para cubrir el dominio de agente BookOS — p. ej. `30 % ES / 30 % CA / 30 % EN / 10 % código-JSON`).
3. **Ablación `Parity-Aware BPE` `[F108]` vs BPE uniforme**: la muestra `30/30/30/10` ya iguala bytes de entrada entre las tres lenguas; sin embargo, como ES y CA comparten muchas más subpalabras entre sí que con EN, las fusiones compartidas ES↔CA pueden beneficiar ambos idiomas o descompensar el inglés. El cribado Nivel 0a en `30M` determinará empíricamente si `Parity-Aware BPE` (`fair-max` por lengua `[F108]`) reduce BPB en catalán sin penalizar el BPB en inglés ni la transferencia ES↔CA.

---

## 5. Metodología experimental libre de contaminación y protocolo Nivel 0a

### 5.1 Por qué nunca debe compararse perplejidad (PPL) entre vocabularios

Como demuestran `Mielke et al.` `[F110]` (`[Demostrado]`), la perplejidad clásica por token $\text{PPL}_{\text{tok}} = \exp(\frac{1}{T}\sum_{i=1}^T -\ln p(t_i \mid t_{<i}))$ **es matemáticamente incomparable entre dos tokenizadores distintos**. Para un mismo texto de $B$ bytes UTF-8:
- Un tokenizador $A$ que fragmente más el catalán generará $T_A > T_B$ tokens que un tokenizador $B$.
- Como la suma de entropía cruzada sobre toda la secuencia está acotada por la entropía real del texto ($\sum \text{NLL} \approx H_{\text{texto}}$), dividir por un denominador $T_A$ mayor **rebaja artificialmente la pérdida media por token y la $\text{PPL}_{\text{tok}}$**, haciendo parecer "mejor" al tokenizador que peor comprime.

### 5.2 Estándar obligatorio: BPB UTF-8 sobre documentos retenidos y presupuestos *iso-bytes* / *iso-FLOP*

Zenith LM ya incorpora el esqueleto correcto en [`zenith_bench/lenguaje.py`](../../../zenith_bench/lenguaje.py#L29-L58) (`bits_por_byte`):

$$\text{BPB} = \frac{\sum_{d \in \mathcal{D}_{\text{val}}} \sum_{i=1}^{T_d} -\ln p(t_{d,i} \mid t_{d,<i})}{\ln(2) \cdot \sum_{d \in \mathcal{D}_{\text{val}}} B_d}$$

donde $B_d = \text{len}(\text{texto}_d.\text{encode}(\text{"utf-8"}))$ es invariante al tokenizador y cada token se puntúa exactamente una vez con paso de medio contexto y enmascaramiento de prefijo (`IGNORAR = -100`). Para que el experimento del Ciclo 2 sea riguroso y libre de fugas:

1. **Invarianza de bytes de evaluación**: los textos de validación retenidos en UTF-8 (`ZB-LM` ES, CA, EN + subconjunto estructurado BookOS/JSON/rutas Unix en NFC y NFD) se almacenan como texto crudo idéntico y **no** sufren normalizaciones NFKC dependientes del tokenizador. Si el conjunto contiene rutas NFD (`cafe\u0301`), ambos tokenizadores deben reconstruir exactamente los mismos bytes UTF-8 al decodificar.
2. **Presupuesto *iso-bytes* e *iso-FLOP* (prohibido *iso-tokens*)**: comparar dos tokenizadores a igual número de *tokens* de entrenamiento entrega sistemáticamente más texto crudo (más bytes y más conocimiento del mundo) al tokenizador con mayor compresión (`bytes/token`), sesgando la curva. En la ablación Nivel 0a de Zenith LM:
   - Todos los brazos consumen el **mismo flujo exacto de bytes UTF-8** de entrenamiento (equivalente aproximado a `0,60B–1,50B` tokens a escala `30M`).
   - Se igualan **FLOPs efectivos totales** (ajustando si fuera necesario los pasos o la longitud FFN para compensar el coste $V \cdot d$ de la cabeza de salida al variar $V \in \{24\text{K}, 32\text{K}, 49\text{K}\}$).
3. **Suite combinada de evaluación del tokenizador (intrínseca + extrínseca)**:
   - **Intrínseca por lengua y dominio**: fertilidad (`tokens/palabra`), `tokens/carácter`, `bytes/token`, tasa de paridad $\text{tokens}_{\text{CA}} / \text{tokens}_{\text{EN}}$ y $\text{tokens}_{\text{ES}} / \text{tokens}_{\text{EN}}$ sobre las `99` oraciones paralelas de [`datos/paralelas.tsv`](../../../datos/paralelas.tsv) (y subconjunto paralelo limpio adicional), más compresión específica sobre **órdenes BookOS, llamadas JSON de herramientas y rutas Unix con NFD y `l·l`**.
   - **Extrínseca en piloto `30M` (Nivel 0a)**: BPB por idioma (`es`, `ca`, `en`), BPB en código/JSON/rutas, recuperación `ZB-Long` (`2K`) y estabilidad en `3` semillas (o `2` en presupuesto equilibrado).
4. **Cribado en RTX 4060 8 GB**: siguiendo [`09-protocolo-ciclo-2.md`](../../09-protocolo-ciclo-2.md) y los presupuestos calibrados para la RTX 4060 (`30,22 TFLOPS` BF16 con acumulación FP32 `[F140]`):
   - *Mínimo*: 3 candidatos (`32K qwen2` control vs `24K PATRON_ROMANCE` vs `32K PATRON_ROMANCE`) × `0,60B` tokens @ `30M` = `7,6–13,7 h` (`9,8 h` @ 35 % MFU).
   - *Equilibrado (recomendado)*: **4 candidatos** (`32K qwen2`, `24K PATRON_ROMANCE`, `32K PATRON_ROMANCE`, `49K PATRON_ROMANCE` o `32K Unigram/Parity-Aware`) × 2 semillas × `1,00B` tokens @ `30M` = `33,8–60,9 h` (`43,5 h` @ 35 % MFU), congelando el ganador único antes de lanzar el cribado de arquitecturas Nivel 0b.

---

## 6. Recomendación accionable para el Ciclo 2

1. **Mantener Byte-Level BPE (`tokenizers` `[F204]`) y el almacenamiento `uint16` (`lotes.py`)**, descartando `BLT`/`H-Net`/`MorphPiece` para el ciclo actual y dejando `SuperBPE`/`BoundlessBPE` `[F104, F105, F106]` fuera del núcleo `15M–125M`.
2. **Sustituir `PATRON` (`qwen2`) por `PATRON_ROMANCE` en [`zenith_lm/tokenizador.py`](../../../zenith_lm/tokenizador.py)**, implementando el perfil equivalente en `llama.cpp` / `zenith-inference` `[F162]` y acreditando paridad exacta en `tests/test_exportacion.py`.
3. **Entrenar el tokenizador sobre una muestra trilingüe equilibrada más código/JSON (`~30 % ES / 30 % CA / 30 % EN / 10 % código-JSON-rutas`)**, nunca sobre las proporciones brutas de rastreo web.
4. **Fijar la ablación Nivel 0a en `V ∈ {24.576, 32.768, 49.152}` (`09-protocolo-ciclo-2.md`)**:
   - **Candidato favorito para familia unificada (`125M` + `400M`)**: **`V = 32.768` con `PATRON_ROMANCE`** (`15,09 %` de embeddings en `125M 30L/576d`, `20,00 %` en `125M 16L/768d` y `8,51 %` en `400M`), reservando `V = 24.576` si la geometría ganadora es `16L/768d` y el piloto `30M` demuestra mejor compromiso BPB/capacidad de bloques, y evaluando `16.384` (o factorización `[F054]`) solo si se fabrica una variante dedicada de `15M`.
