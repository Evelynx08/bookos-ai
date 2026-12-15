# ADR-005. La frase es la unidad de evaluación

Aceptada para ZenithBench 0.1.

Las repeticiones de una frase comparten dificultad y vocabulario. Contarlas como observaciones independientes estrecharía los intervalos artificialmente. Puntuamos acierto estable por frase, registramos estabilidad, usamos Wilson por grupo y McNemar bilateral para desacuerdos sobre frases con la misma etiqueta. Por eso se excluyen del efecto de las reglas las intenciones cuyo oráculo cambia de superficie. Las traducciones se asocian por clave y permanecen juntas en su partición.

Un porcentaje de aprobación aislado con pocas frases no es una puerta de lanzamiento. El control de publicación exige margen explícito, tamaño suficiente y una muestra inédita revisada. [Protocolo](../07-zenithbench.md)
