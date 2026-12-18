"""Vista previa local de una orden; no ejecuta acciones ni usa el modelo."""

import argparse
import json
from dataclasses import asdict

from .actions import ejecutar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orden", nargs="+")
    args = parser.parse_args(argv)
    resultado = ejecutar(" ".join(args.orden), simular=True)
    print(json.dumps(asdict(resultado), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
