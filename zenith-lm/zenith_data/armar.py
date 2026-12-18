"""Construye un corpus ES/EN local, con un tokenizador fijo y un solo índice de duplicados.

El plan (JSON) es una lista de objetos {"fuente", "idioma", "archivo", "sha256"}.
Cada archivo relativo al plan es JSONL con id, texto, familia y una partición opcional.
Una familia identifica el original y sus capítulos/ediciones/traducciones. Usa la misma
clave canónica cuando una obra aparece en varias fuentes. No se adquieren datos por red.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from zenith_lm.lotes import huella_archivo
from zenith_lm.procedencia import exigir_leible

from .canal import Canal, leer_jsonl
from .contaminacion import Detector


def _documentos(ruta: Path):
    for fila in leer_jsonl(ruta):
        if not isinstance(fila, dict) or not all(isinstance(fila.get(c), str) and fila[c].strip()
                                                for c in ("id", "texto", "familia")):
            raise ValueError(f"{ruta.name}: cada documento requiere id, texto y familia no vacíos")
        # No aceptar (ni tokenizar) conversaciones, campos de control o tool calls.
        if set(fila) - {"id", "texto", "familia", "particion"}:
            raise ValueError(f"{ruta.name}: campos fuera del formato de preentrenamiento")
        yield fila


def armar(plan: Path, fuentes: Path, tokenizador: Path, salida: Path) -> dict:
    plan_bytes, fuentes_bytes = plan.read_bytes(), fuentes.read_bytes()
    lotes = json.loads(plan_bytes)
    catalogo = json.loads(fuentes_bytes)
    fichas = {f["id"]: f for f in catalogo}
    if not isinstance(lotes, list) or not lotes or len(fichas) != len(catalogo):
        raise ValueError("Plan vacío o catálogo con identificadores repetidos")
    base = plan.resolve().parent
    entradas = []
    vistos = set()
    for lote in lotes:
        id_fuente, idioma = lote["fuente"], lote["idioma"]
        if id_fuente in vistos:
            raise ValueError("Una fuente debe tener una única entrada de avance en este plan")
        vistos.add(id_fuente)
        ficha = fichas[id_fuente]
        exigir_leible(ficha)
        if idioma not in ("es", "en") or idioma not in ficha["idiomas"]:
            raise ValueError(f"{id_fuente}: solo castellano e inglés, conforme a la ficha")
        ruta = (base / lote["archivo"]).resolve()
        if not ruta.is_relative_to(base):
            raise ValueError("Los archivos deben estar dentro del directorio del plan")
        if not ruta.is_file() or huella_archivo(ruta) != lote["sha256"]:
            raise ValueError(f"{id_fuente}: archivo ausente o distinto de su SHA-256")
        entradas.append((ficha, idioma, ruta))
    if {idioma for _, idioma, _ in entradas} != {"es", "en"}:
        raise ValueError("El plan debe declarar castellano e inglés")
    identidad = sha256(plan_bytes + b"\0" + fuentes_bytes).hexdigest()
    marca = salida / "plan.sha256"
    if salida.exists() and any(salida.iterdir()):
        if not marca.is_file() or marca.read_text(encoding="ascii").strip() != identidad:
            raise ValueError("La salida ya pertenece a otro plan; no se sobreescribe")
    else:
        salida.mkdir(parents=True, exist_ok=True)
        marca.write_text(identidad + "\n", encoding="ascii")
    canal = Canal(salida, tokenizador, Detector.desde_banco(semantico=False), idiomas=("es", "en"))
    try:
        for ficha, idioma, ruta in entradas:
            canal.procesar(ficha, _documentos(ruta), "preentrenamiento", idioma)
        if canal.auditar_particiones():
            raise ValueError("Familias de documentos cruzan particiones")
        informe = canal.informe()
        (salida / "informe.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        return informe
    finally:
        canal.cerrar()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("fuentes", type=Path)
    parser.add_argument("tokenizador", type=Path)
    parser.add_argument("salida", type=Path)
    args = parser.parse_args()
    try:
        informe = armar(args.plan, args.fuentes, args.tokenizador, args.salida)
    except (OSError, ValueError, KeyError) as err:
        parser.exit(2, f"No se construyó un corpus utilizable: {err}\n")
    print(json.dumps(informe, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
