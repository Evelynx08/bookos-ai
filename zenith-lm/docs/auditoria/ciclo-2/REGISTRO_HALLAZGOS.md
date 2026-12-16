# Registro de hallazgos — Auditoría Ciclo 2.1

Identificadores únicos con el prefijo del subagente que los detectó: `A1` fuentes, `A2` arquitecturas y matemáticas, `A3` corpus y tokenizador, `A4` rendimiento, energía e infraestructura, `A5` legal, `A6` integridad del repositorio. El detalle y la evidencia completa de cada uno están en el documento indicado. **Estado** de todos al cierre de la auditoría 2.1: *Abierto* (esta auditoría no corrige nada). El estado actual por hallazgo está en `ESTADO_CICLO_2_2.md` y las correcciones a documentos ajenos en `ERRATAS.md`.

Gravedad: **P0** bloquea de forma segura, legal o científicamente válida la fase afectada · **P1** debe corregirse antes de implementar o ejecutar el componente · **P2** mejora recomendable · **P3** observación menor.

**Totales: 1 P0 · 15 P1 · 31 P2 · 16 P3 = 63 hallazgos.** El P0 bloquea el cribado y el piloto, **no** la implementación de prototipos ni la calibración de la GPU.

## P0

| ID | Doc. | Evidencia y descripción | Impacto | Corrección | Criterio de resolución | Fase |
|---|---|---|---|---|---|---|
| A3-1 | AUDITORIA_CORPUS_TOKENIZADOR §1 | `datos/fuentes.json` (`carpentries-shell-en`): el inglés legible son 10.797 bytes ≈ 2.430 tokens. El cribado necesita 0,3–1B | Sin inglés no hay cribado trilingüe ni bits por byte válidos | Registrar un lote de Common Pile (CC0/CC-BY por documento, revisión inmutable) y añadir lector Parquet/zstd al canal | ≥0,3B tokens EN únicos por `Canal` con informe `por_estado_y_motivo` | Cribado y piloto 125M |

## P1

| ID | Doc. | Evidencia y descripción | Impacto | Corrección | Criterio de resolución | Fase |
|---|---|---|---|---|---|---|
| A2-1 | AUDITORIA_MATEMATICA §4 | `MATRIZ_COMPARATIVA` C2–C5 «<1 % de ajuste de d_ff»: el recálculo exige −12,5 % a −37,5 % (C2 H=12: 1600 frente a 2048) | Comparación C0 frente a híbridos confundida | Tabla de diseño por candidato con recuento por componente | Test de conteo por candidato (±0,5 % total) | Antes de implementar C2–C5 |
| A2-2 | AUDITORIA_ARQUITECTURAS §3 | C1 = SWA+RNoPE+Canon y C2 = GDN+RNoPE+Canon: no hay C0+Canon ni C0+NoPE | Resultados no atribuibles; contradice «GQA es el control» | Brazos C0+Canon, C0+NoPE, C0+SWA y C2 sin Canon | Matriz factorial mínima en el plan | Plan |
| A3-2 | AUDITORIA_CORPUS_TOKENIZADOR §3 | Catalán aprobado = 226–313M tokens (<400M); BOUA, Parlament y TDX no registrados | La puerta del piloto no se cumple | Registrar fuentes, trocear largos, medir con el tokenizador final | ≥400M tokens CA únicos | Piloto 125M |
| A3-3 | idem | Cifras de Common Corpus (ES 46,5B, EN 968,8B, CA <9,4B) sin respaldo en la ficha | Planificación sobre cifras inciertas | Citar la fuente o marcar hipótesis | Cada cifra con URL y fecha | Planificación |
| A3-4 | idem | `zenith_data/filtros.py:455`: `max_caracteres=200_000` rechaza documentos largos sin trocearlos | Pérdida silenciosa de tesis y libros | Segmentar antes de deduplicar | `muy_largo` <1 % en 1.000 documentos TDX | Ingesta |
| A3-5 | idem | `canal.py`: validación por hash de documento; traducciones DOGV ES/CA a ambos lados; `Detector` no cubre ZB-LM retenido | Bits por byte de validación optimistas | Partición por familia o signatura | 0 pares traducidos cruzando train/val | Todas |
| A3-6 | idem §4 | `PATRON_ROMANCE` no existe en el repo; la propuesta falla con `qu'`, `'ll`, U+22C5 y empeora código (+36 %, +67 % de pretokens) | Tokenizador defectuoso o sin evidencia | Corregir la clase proclítica; mapa explícito de variantes; sin NFKC global | Tabla de regresión y pretokens/byte por dominio | Antes del cribado |
| A3-7 | idem | Con 7 KB de datos locales no se puede medir fertilidad ni bits por byte; nada fijado (V, algoritmo, muestra, normalización) | Comparación de tokenizadores sin base | Fijar muestra, V único, normalización, métrica, versión y SHA | Tabla de fertilidad con corpus real | Antes del cribado |
| A3-8 | idem | Idioma y semántico validados solo con frases de 14–200 caracteres; FP 8,3 % por tramo | Rechazo masivo de documentos reales; coste ~8 días de un núcleo por 2B tokens [E] | Medir en 5.000 documentos reales; prefiltro léxico | Rechazo ≤0,5 % y coste documentado | Ingesta |
| A4-1 | AUDITORIA_MATEMATICA §3 | `EFICIENCIA_ENTRENAMIENTO` §6.2 y `PLAN` §4: MFU 25–45 % sin medida; sostenida plausible 8–20 % [H] | Horas ×1,8–4,4 | Publicar la tabla como función de la MFU; declarar MFU de modelo frente a hardware | EXP-C1 con ≥600 s ×3 y plan recalculado | Todas |
| A4-2 | idem §2 | `presupuesto_entrenamiento` 400M = 6,55 GiB sin la caché bf16 de autocast (~0,75 GiB) ni el contexto CUDA | OOM probable en 8 GiB | Medir `vram_reservada_pico_mib` | Pico ≤7,0 GiB en 100 pasos | Nivel 2 |
| A4-3 | AUDITORIA_EFICIENCIA §3.2 | `entrenamiento.py:339-347` y `test_pytorch.py:454` exigen el mismo `micro_lote`, `acumulacion` y `precision` | El escenario PC→Colab→PC no es ejecutable | Identidad por `lote_global`; `--cambiar-precision` | Pruebas de aceptación a–c de `HANDOFF_CODEX.md` §6 | Con Colab |
| A4-4 | idem | Cuaderno: Drive de solo lectura, salida en `/content`, sin checkpoint por tiempo, `timeout` mata el proceso | Se pierde todo al desconectar | Espejo verificado a Drive, `--cada-minutos`, señal de fin de sesión | Pruebas d–f | Con Colab |
| A5-8 | AUDITORIA_LEGAL §9 | CATalog etiqueta CC0 los subconjuntos web (OSCAR, Colossal OSCAR, Crawling populars) | Podría eludirse la puerta `web_rastreada` | Regla en `procedencia.py` o ADR-004 | Test que rechaza `licencia_contenido` nula en origen web | Corpus |
| A5-9 | idem | F209: US20250200277A1 es de Huawei y está pendiente, no es de Google | Afirmación factual errónea en un informe de riesgo | Reescribir F209 con titular y estado; FTO profesional antes de MoE o cuantización con recorte | Tabla de patentes corregida | Cuantización / MoE |

## P2

| ID | Doc. | Descripción | Corrección | Criterio de resolución | Fase |
|---|---|---|---|---|---|
| A1-1 | VERIFICACION_FUENTES §2 | F069 enlaza `2404.12217` (óptica); el correcto es `2404.12224`. Citado por ID en dos documentos | Corregir el enlace | F069 abre el artículo correcto | Informe |
| A1-2 | idem §4 | Las filas agrupadas ocultan ~43 publicaciones sin verificar; «210» infravalora el recuento (~250) | Una fila por publicación o tabla anexa verificada | Cada publicación con ID, título y fecha | Informe |
| A2-3 | AUDITORIA_MATEMATICA §4 | Los candidatos difieren 3–16 % en FLOP/token a igual parámetros: iso-tokens e iso-FLOP no coexisten | Iso-tokens primario; FLOP y tok/s aparte | El plan lo fija (hecho en `PLAN_EXPERIMENTAL_OPTIMIZADO.md` §3) | Plan |
| A2-4 | idem | Estado de Mamba-2 subestimado ×2 (fórmula con `expand=1`) | Declarar `expand` | Tabla con `expand` explícito | Informe |
| A2-5 | idem §5 | `gdn_wy`/`gdn_recurrente` no validan el contrato: k sin normalizar da ≈8e214 → NaN | Aserciones en el `nn.Module` | Un test falla si k no está normalizada | C2 |
| A2-6 | idem | `solve_triangular` no existe en BF16 en CPU; en CUDA NV | FP32 en el núcleo | Paridad BF16 frente a FP64 | C2 |
| A2-7 | idem | `modelo.py::reiniciar` pone a 1,0 todo parámetro 1-D y escala 1/√(2L) por nombre de tensor | Inicialización por tipo con error ante nombre desconocido | Cada parámetro en exactamente una regla | Implementación |
| A2-8 | idem | SWA de referencia con máscara densa: sin ahorro de FLOP ni memoria | Ventana nativa | tok/s medido | C1 |
| A2-9 | AUDITORIA_ARQUITECTURAS §3 | «Canon ≈30 % de tokens» no figura en el resumen leído (1,3B/100B) | Rebajar a hipótesis | Cita con tabla | Informe |
| A2-10 | idem | GDN «demostrado <500M»: solo parcial; 400M/15B NV; híbridos del artículo no son GDN+GQA global | Reetiquetar C2 | Fuente exacta | Informe |
| A2-11 | idem | SVFormer es un trueque, no una ganancia | Medir pérdida | Resultado a 30M | Plan |
| A2-12 | AUDITORIA_MATEMATICA §6 | Muon solo cubre matrices 2D ocultas; CompleteP es relativo a μP | Experimentos con AdamW afinado | Resultado a 30M y 125M con LR afinado en ambos | Eficiencia |
| A2-13 | AUDITORIA_ARQUITECTURAS §3 | A ~10M con V=32K los embeddings son el 53–59 %: pilotos poco informativos | ≥30M, V reducido o parámetros no-embedding | Pilotos con IC y ≥3 semillas | Plan |
| A3-10 | CORPUS §3 | Deduplicación solo de documento; sin cruce de idiomas ni párrafo; SQLite no escala | Ver §5 del documento | Docs/s medidos | Piloto |
| A3-12 | idem | `tokenizers` no está en `.venv` | Instalar en el entorno | `.venv/bin/python -I -c "import tokenizers"` OK | Todas |
| A3-13 | idem | ALIA DOGV: recuento mal descrito; `va` descartado sin medir solapamiento | Medir solapamiento | Informe | Ingesta |
| A4-5 | EFICIENCIA §3.2 | `colab-t4-125m.json` apunta a `/content/drive` con `MONTAR_DRIVE=False`; la celda 3 falla (confirma además A6, «Drive es opcional») | Rutas parametrizadas desde el cuaderno | Prueba g | Colab |
| A4-6 | idem | Regla fija «CUDA ≥13.2» y rueda `cu132`; sm_75 NV | Tabla capacidad→rueda verificada | Fallo claro tras `torch.cuda.is_available()` | Colab |
| A4-7 | MATEMATICA §1 | Sin nivel de cribado <30M; embeddings dominan a ~10M | Nivel −1 con V reducido | `PLAN_EXPERIMENTAL_OPTIMIZADO.md` | Plan |
| A4-8 | EFICIENCIA §1 | «L4 ≈ 4×» compara picos; ancho de banda ~300 frente a ~272 GB/s | Medir | EXP-C1 por GPU | N1/N2 |
| A4-9 | idem | Cada arranque vuelve a calcular el hash de todos los fragmentos | Manifiesto firmado; rehash solo al copiar | Tiempo de arranque medido | N1+ |
| A4-10 | EFICIENCIA §2 | `power_now` no existe aquí; RAPL root-only; sin `psys`; `xe` sin hwmon; NPU solo `power_state`; `amd_energy` no lista el 8500G | Tabla sensor/permiso/resolución | EXP-C2 | Energía |
| A4-11 | EFICIENCIA §3.2 | Restaurar entre CPU y CUDA o con otro número de GPU no probado | Tolerar variaciones y probar | Prueba b | Híbrido |
| A4-12 | ARQUITECTURAS §6 | GDN sin arquitectura genérica en llama.cpp; exportador solo `qwen3` | Criterio de despliegue por candidato | Paridad de logits en 20 tokens o decisión de fork | N2 |
| A5-1 | LEGAL §9 | «Prohibido sin excepciones» sobredimensiona la cláusula de no competencia | Reformular como PE condicionada + DCP | Cláusula literal citada | Sintético |
| A5-2 | idem | Gemma presentada como bloqueo; es RC con herencia | Reclasificar | Cláusula citada | Profesores |
| A5-3 | idem | Llama: el motivo real es marca y atribución | Reclasificar | Tabla corregida | Profesores |
| A5-4 | idem | «Permisivo» no equivale a salidas autorizadas | Revisión y SHA fijados; filtro de reproducción | Fichas completas | Sintético |
| A5-6 | idem | Wikipedia: contagio SA presentado cercano a hecho | Etiquetar IJ + DCP | Nota de política | Corpus |
| A5-7 | idem | Cita errónea de la licencia de Apple CCE | Reclasificar | Cita correcta | Kernels |
| A5-10 | idem | AI Act y Directiva sin fuente primaria en el repo | Copia local del DOUE | Nota con artículos y FLOP | Antes de distribuir |

## P3

| ID | Descripción | Doc. |
|---|---|---|
| A1-3 | F141 da 404; F177 apunta a la portada `qwen.ai`; F163 devuelve 403 (NV); F193 fecha 2026-01-16 frente a 2026-01-01 | VERIFICACION_FUENTES |
| A2-14 | 30L/576d frente a 16L/768d: +0,62 % de parámetros pero −5,2 % no-embedding y −5,9 % de FLOP | AUDITORIA_MATEMATICA |
| A2-15 | `estado_gdn`: cola de convolución con convención Qwen3.5 (+6 % a 3·H·dh) | idem |
| A2-16 | Evidencia «demostrada» a 100B–3T tokens frente a 2–20B de Zenith; varias cifras NV | VERIFICACION_FUENTES |
| A2-17 | Los tests de gradiente de `test_ablacion.py` solo usan bloque 4 y sin puertas extremas | AUDITORIA_MATEMATICA |
| A3-14 | Common Pile y Pressbooks incluyen CC BY-SA | CORPUS |
| A3-15 | Sintético: licencia Apache en ficha frente a `salidas_autorizadas: false` | CORPUS / LEGAL |
| A4-13 | La tabla de picos mezcla FP8 denso y disperso | EFICIENCIA |
| A4-14 | Falta `fsync` del directorio tras `os.replace`; Drive FUSE NV | EFICIENCIA |
| A5-5 | LFM2: «or more» frente a «exceeds» y alcance de *Derivative Work* | LEGAL |
| A5-11 | NOTICE incompleto (Triton, PyTorch, bitsandbytes, Carpentries) | LEGAL |
| A6-1 | `ESTADO_ACTUAL` dice «BF16/FP16 GradScaler»; el escalador solo existe con fp16 (`entrenamiento.py:183`) | — |
| A6-2 | `ESTADO_ACTUAL` habla de «1 omisión esperada»: la suite real da **97 pruebas, OK, 3 omitidas** (2 de `llama-server` que exigen `ZENITH_INFERENCE_LLAMA_SERVER`, y 1 de CUDA). Las pruebas de paridad HTTP no se ejecutaron en esta auditoría | — |
| A6-3 | `ESTADO_ACTUAL` nombra «The Unix Shell» y el HANDOFF `carpentries-shell-en` para la misma fuente; «5 fuentes leíbles» no se verificó ejecutando `procedencia.evaluar()` | — |
| A6-4 | `tests/test_colab.py` no cubre `readonly`, `cu132` ni la ruta de salida | tests/test_colab.py:12-29 |
| A6-5 | `../zenith-inference` solo es correcta desde la raíz del repo: está en `/home/eve/Descargas/BookOS/zenith-inference`, fuera de `bookos-ai` | — |

## Lo que se confirmó sin discrepancia

Presets 125M y 400M y sus parámetros; `repeat_interleave` y ausencia de `enable_gqa` y `torch.compile`; GDN y SWA solo como funciones; AdamW fused solo en CUDA; calentamiento más coseno; contenido y atomicidad del checkpoint (SHA-256, `weights_only=True`); exportador solo FP32 y `qwen3`; tokenizador `qwen2`, tope `uint16`, 32 IDs especiales; las tres configuraciones JSON; ADR-001..005 existen y no han cambiado desde `655b62d`; zenith-inference 0.2.1 con `llama-server 39febd2ad`; el nº de pruebas definidas (97); fórmulas de GDN (recurrente y WY); KV y estado de los candidatos.
