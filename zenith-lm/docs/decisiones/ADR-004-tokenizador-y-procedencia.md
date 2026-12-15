# ADR-004. BPE reversible y licencias por capa

Aceptada para el ciclo 0.

Usamos ByteLevel BPE con el patrón qwen2 que ya interpreta llama.cpp. Los IDs de chat se reservan y los nombres que llegan desde el sistema conservan sus bytes, incluidos caracteres descompuestos. NFC se aplica al texto general del corpus, donde la equivalencia canónica es deseable. Un patrón nuevo requeriría mantener además una implementación equivalente en el motor.

Se registran por separado licencias de colección y contenido porque pueden corresponder a titulares distintos. La admisión exige una revisión inmutable, evidencia fechada y atribución para CC BY 4.0. Una verificación de alcance pendiente bloquea el lote. Para web rastreada se necesita acreditar los derechos de cada página. [Datos](../04-entrenamiento-y-datos.md)
