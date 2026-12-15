# ADR-002. GDN 3:1 como candidato de ablación

Aceptada como línea de investigación.

Consideramos un híbrido de tres capas GDN por cada capa GQA global, frente a GQA, SWA híbrida y una recurrente pura. La capa global conserva acceso directo a los tokens previos. En el escenario de 22 capas recurrentes y ocho globales, la caché bajaría de 45 a 15,34 MiB a 2K y de 720 a 195,34 MiB a 32K. Son cálculos para una misma geometría, sin contar temporales del kernel. La ventaja a contexto largo y la evidencia a 1B y 7B justifican una ablación en torno a 125M antes de incorporar GDN o WY al runtime. [Olmo Hybrid](https://arxiv.org/html/2604.03444v4)

Usaremos igualdad aproximada de parámetros, muestras idénticas y tres semillas. El híbrido exige paridad de prefill y paso recurrente, validación del kernel Vulkan y mejora en BPB o recuperación con latencia aceptable en BookOS. [Diseño de ablación](../02-arquitecturas.md)
