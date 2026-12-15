"""Datos sintéticos diminutos para pruebas técnicas del entrenamiento (no son un corpus).

    python -m zenith_lm.humo DIRECTORIO
"""

import argparse
from pathlib import Path

import numpy as np

from .lotes import escribir_fragmento, escribir_indice

MODULO = 61


def escribir_cadena(directorio: Path, nombre: str, vocabulario: int, inicio: int, longitud: int,
                    idioma: str | None = None, mascara=None) -> None:
    """Tokens con una regla determinista aprendible: siguiente = (2·anterior + 3) mod 61."""
    if vocabulario < MODULO:
        raise ValueError("El vocabulario debe cubrir los 61 símbolos de la regla")
    pasos = [inicio]
    # Los inicios 1 y 29 comparten las 60 transiciones. El desfase de 3 impide que sus
    # ventanas de paso 32 empiecen en la misma fase, porque mcd(32, 60) = 4.
    for _ in range(longitud - 1):
        pasos.append((2 * pasos[-1] + 3) % MODULO)
    entrada = escribir_fragmento(directorio, nombre, np.array(pasos), mascara=mascara, idioma=idioma)
    escribir_indice(directorio, [entrada], vocabulario)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directorio", type=Path)
    args = parser.parse_args()
    escribir_cadena(args.directorio / "entrenamiento", "cadena", 64, inicio=1, longitud=4096, idioma="es")
    escribir_cadena(args.directorio / "validacion", "cadena", 64, inicio=29, longitud=1024, idioma="es")
    print(f"Datos sintéticos en {args.directorio}")


if __name__ == "__main__":
    main()
