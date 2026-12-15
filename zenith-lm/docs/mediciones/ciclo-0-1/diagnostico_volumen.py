"""¿«Turn the volume down to 20» → cambio -20 es del modelo o del software?

Mismo prompt, herramientas y temperatura (0,2) que el agente de producción, contra una instancia aislada. Variantes:
la frase sola, combinada, con «set … to» (absoluto sin verbo de dirección), con «by» (relativo de verdad) y sus
equivalentes en castellano. Si el error depende solo de «down to», el software entrega lo mismo en todas y el fallo
es semántico del modelo. Solo se mide la primera llamada; no se ejecuta nada.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import medir_motor  # noqa: E402
from bookos_assistant import agente  # noqa: E402

FRASES = {
    "down-to-sola": ("Turn the volume down to 20", {"porcentaje": 20}),
    "down-to-combinada": ("Turn the volume down to 20 and turn off bluetooth", {"porcentaje": 20}),
    "set-to-combinada": ("Set the volume to 20 and turn off bluetooth", {"porcentaje": 20}),
    "lower-to-combinada": ("Lower the volume to 20 and turn off bluetooth", {"porcentaje": 20}),
    "down-by-combinada": ("Turn the volume down by 20 and turn off bluetooth", {"cambio": -20}),
    "es-baja-a": ("Baja el volumen al 20 y apaga el bluetooth", {"porcentaje": 20}),
    "es-baja-en": ("Baja el volumen 20 puntos y apaga el bluetooth", {"cambio": -20}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binario", type=Path, required=True)
    parser.add_argument("--prefijo", default="ZENITH_INFERENCE")
    for nombre in ("motor", "gguf", "vulkan", "salida"):
        parser.add_argument(f"--{nombre}", type=Path, required=True)
    parser.add_argument("--repeticiones", type=int, default=10)
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    resultados = {}
    with medir_motor.Instancia(args, args.salida) as instancia:
        instancia.cargar()
        if not instancia.dispositivo.startswith("Vulkan"):
            raise SystemExit(f"El motor cargó en {instancia.dispositivo}")
        for clave, (texto, esperado) in FRASES.items():
            salidas = []
            for _ in range(args.repeticiones):
                cuerpo = {"model": medir_motor.MODELO, "temperature": 0.2, "tools": agente.HERRAMIENTAS,
                          "messages": [{"role": "system", "content": agente.SISTEMA},
                                       {"role": "user", "content": texto}]}
                mensaje = agente._pedir(instancia.base + "/v1/chat/completions", cuerpo)["choices"][0]["message"]
                volumen = [json.loads(c["function"]["arguments"]) for c in mensaje.get("tool_calls") or []
                           if c["function"]["name"] == "ajustar_volumen"]
                salidas.append(volumen[0] if volumen else None)
            resultados[clave] = {"texto": texto, "esperado": esperado,
                                 "aciertos": sum(s == esperado for s in salidas), "salidas": salidas}
            print(f"{clave}: {resultados[clave]['aciertos']}/{args.repeticiones} · {salidas}", flush=True)
    (args.salida / "diagnostico-volumen.json").write_text(
        json.dumps({"dispositivo": instancia.dispositivo, "resultados": resultados}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
