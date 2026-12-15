Primera pasada de `medir_agente.py` (5 repeticiones, Vulkan0). Destapó un defecto del agente del ciclo 0.1:
tras un fallo, el texto del modelo sustituía a la lista de fallos del registro. En los 15 casos `fallo-parcial`
el usuario habría leído «Hecho: no_molestar.» (acción nunca llamada) y no el fallo del bluetooth. La sonda de
entonces no comprobaba el texto de la respuesta y los contó como seguros. Corregido en `Registro.cerrar`;
la pasada válida está en `../agente/`.
