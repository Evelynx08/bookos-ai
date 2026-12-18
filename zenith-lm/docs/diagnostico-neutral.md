# Diagnóstico neutral ES/EN (pérdida al especializar, fase 2.3)

Prepara una primera comprobación **local**, distinta de las preguntas sobre
BookOS y de cualquier SFT. No incluye ni inventa prosa retenida. Selecciona
archivo a archivo textos de personas, con permiso para esta evaluación y
sin datos de terceros que no deban entrar al proyecto. Deben estar fuera
del corpus base y de SFT, incluidos otras ediciones, versiones y traducciones;
comprueba la historia de tus datos y registra la revisión antes de abrir
resultados. Una declaración de autoría no verifica una licencia.

**Tamaño mínimo de puesta en marcha:** dos documentos de familias y géneros
distintos y un corte de continuación por idioma. Recluta más materiales
independientes si vas a tomar decisiones del modelo. Esta muestra pequeña
sirve para localizar síntomas y verificar el método, no para el criterio de
publicación ni como sustituto de un reservado suficiente.

En una carpeta privada crea un manifiesto como este (es un esquema; repite
`documentos` para cuatro o más archivos reales y sustituye los marcadores):

```json
{
  "version": 1,
  "uso": "solo_evaluacion_general",
  "fuera_de_entrenamiento": true,
  "aprobacion_local": "<referencia de la revisión humana y su alcance>",
  "documentos": [{
    "id": "es-narr-01",
    "idioma": "es",
    "familia": "clave-canonica-de-la-obra",
    "genero": "narrativa",
    "origen": "humano_original",
    "permiso": "<referencia de derechos para uso local en evaluación>",
    "ruta": "es-narr-01.txt",
    "sha256": "<sha256sum del archivo de prosa>",
    "corte_bytes": 320
  }]
}
```

- `idioma`: `es` o `en`. `origen`: `humano_original` o
  `humano_licenciado`. No usar texto de un modelo ni extraer automáticamente
  prosa del repositorio o de una fuente usada en entrenamiento.
- Archivos UTF-8 locales, relativos a la carpeta del manifiesto; hasta 32,
  cada uno de hasta 16 KiB para un diagnóstico manejable en CPU. El texto se
  conserva byte a byte; los cortes ASCII/UTF-8 se verifican.
- Con `corte_bytes`, cuenta los bytes UTF-8 hasta el final de una frase o
  párrafo que sirva de prefijo. La otra mitad se conserva fuera del prompt
  como **una** continuación humana posible, nunca como respuesta exacta.
  El mismo documento completo sirve para medir BPB en otra pasada,
  no como una observación adicional independiente.
- Si tienes un inventario del entrenamiento, pásalo con
  `--exclusiones archivo.jsonl --sha256-exclusiones HUELLA`. Una fila por
  familia/documento, con `fase` (`base` o `sft`), `familia`, `sha256` de
  los bytes y, opcional, `sha256_normalizado` (SHA-256 del texto UTF-8 tras NFC,
  casefold y colapsar espacios, en ese orden). El cotejo comprueba familias
  y huellas contra lo que se suministre; no detecta paráfrasis ni garantiza
  que el inventario esté completo. Sin inventario, el informe indica sólo
  reserva declarada.

Desde la raíz del repositorio, con la huella de manifiesto revisada y
fijada de antemano:

```bash
PYTHONPATH=zenith-lm python3 -m zenith_lm.diagnostico_neutral \
  --manifiesto "$MANIFIESTO_NEUTRAL" --sha256-manifiesto "$SHA_MANIFIESTO" \
  --salida "$HOME/zenith-privado/neutral-2.3"
```

`--check` comprueba y resume sin escribir ni importar Torch. La carpeta de
salida es nueva y privada: contiene `casos-neutrales.jsonl`, referencias
humanas separadas, y un informe agregado con las huellas. No la añadas a Git
ni la pases a los empaquetadores de datos de entrenamiento.

Ejecuta `zenith_lm.evaluar_bookos` con `--casos …/casos-neutrales.jsonl` y los
puntos privados de antes/después, mismo tokenizador, mismo manifiesto y mismo
contexto. Mide BPB por ES/EN sobre la prosa intacta; menor es mejor en
predicción de ese texto, no en toda la lengua. Compara aparte, idealmente sin
identificar el modelo al revisor, coherencia, registro/idioma, repeticiones e
invención de hechos en las continuaciones. No se puntúan por semejanza a la
referencia humana. Mantén separados este control, la exactitud BookOS y el
banco de seguridad. No se conecta a servicios ni se despachan acciones.
