"""Empaqueta solo las filas humanas ya admitidas y verificadas; no entrena."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from zenith_data.conversaciones import tokenizar_conversacion
from zenith_data.filtros import anonimizar, normalizar
from zenith_lm.lotes import escribir_fragmento, escribir_indice, huella_archivo
from zenith_lm.tokenizador import ESPECIALES, cargar

IDIOMAS = {"es", "en"}


def empaquetar(admision: Path, sha_informe: str, tokenizador: Path, contexto: int, destino: Path) -> dict:
    if type(contexto) is not int or not 32 <= contexto <= 2048:
        raise ValueError("El contexto del piloto SFT debe estar entre 32 y 2048")
    if destino.exists() or destino.is_symlink():
        raise FileExistsError("La salida SFT debe ser un directorio nuevo")
    ruta_informe = admision / "informe.json"
    if huella_archivo(ruta_informe) != sha_informe:
        raise ValueError("El informe de admisión no coincide con su SHA-256 fijado")
    informe = json.loads(ruta_informe.read_text(encoding="utf-8"))
    entrada = admision / "entrenamiento.jsonl"
    if huella_archivo(entrada) != informe["salida_sha256"] or informe["particion"] != "entrenamiento":
        raise ValueError("JSONL distinto del lote de entrenamiento admitido")
    fichas = {f["id"] for f in informe["fuentes"]}
    tok = cargar(tokenizador)
    huella_tok = huella_archivo(tokenizador)
    pad, eos = ESPECIALES.index("<|pad|>"), ESPECIALES.index("<|eos|>")
    ids_usados = set()
    por_idioma = dict.fromkeys(sorted(IDIOMAS), 0)
    # Un archivo por fuente/idioma, con ventanas fijas. El último token de cada
    # ventana empieza la siguiente; basta un pad extra para completar el fragmento.
    # No se concatenan ventanas de documentos distintos de forma que el objetivo
    # atraviese el relleno, y nunca se mezclan identidades de fuente.
    lotes: dict[tuple[str, str], list] = {}
    with entrada.open(encoding="utf-8") as archivo:
        for i, linea in enumerate(archivo, 1):
            fila = json.loads(linea)
            id_, idioma, fuente = (fila[k] for k in ("id", "idioma", "fuente_id"))
            if (id_ in ids_usados or idioma not in IDIOMAS or fuente not in fichas
                    or fila.get("particion") != "entrenamiento" or fila.get("origen") != "humano"):
                raise ValueError(f"Fila {i}: fuente, partición u origen no admitido (solo humano en esta ruta)")
            mensajes = fila["mensajes"]
            if ([m.get("role") for m in mensajes] != ["user", "assistant"] or any(
                    set(m) != {"role", "content"} or not isinstance(m["content"], str) or not m["content"].strip()
                    for m in mensajes)):
                raise ValueError(f"Fila {i}: solo un turno usuario/asistente, sin acciones")
            if any(anonimizar(normalizar(m["content"]))[1] for m in mensajes):
                raise ValueError(f"Fila {i}: contiene un patrón de datos personales; revisar antes de tokenizar")
            ids, mascara = tokenizar_conversacion(tok, mensajes)
            if len(ids) + 1 > contexto or not mascara.any():
                raise ValueError(f"Fila {i}: falta contexto sin truncamiento o no hay objetivos de asistente")
            falta = contexto - len(ids) - 1
            lotes.setdefault((idioma, fuente), []).append((
                np.pad(np.append(ids, eos), (0, falta), constant_values=pad),
                np.pad(mascara, (0, falta + 1)),
            ))
            ids_usados.add(id_)
            por_idioma[idioma] += 1
    if len(ids_usados) != informe["filas"] or not all(por_idioma.values()):
        raise ValueError("SFT requiere la cuenta declarada y ejemplos ES/EN en el mismo lote")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".zenith-sft-", dir=destino.parent) as tmp:
        temporal = Path(tmp) / "sft"
        temporal.mkdir(mode=0o700)
        fragmentos = []
        por_fuente = {}
        for n, ((idioma, fuente), pares) in enumerate(sorted(lotes.items()), 1):
            ids = np.append(np.concatenate([m[0] for m in pares]), pad)
            mascara = np.append(np.concatenate([m[1] for m in pares]), 0)
            fragmentos.append(escribir_fragmento(temporal, f"{idioma}-{n:04d}", ids, mascara,
                                                  idioma=idioma, corpus="instrucciones", fuente=fuente))
            por_fuente[f"{idioma}:{fuente}"] = {"ventanas": len(pares),
                                             "objetivos_asistente": int(mascara.sum())}
        escribir_indice(temporal, fragmentos, tok.get_vocab_size(), huella_tok)
        resumen = {"admision_sha256": sha_informe, "tokenizador_sha256": huella_tok,
                   "contexto": contexto, "por_idioma": por_idioma, "por_fuente": por_fuente,
                   "validacion": "independiente: no reutiliza el reservado de admisión como entrenamiento"}
        (temporal / "sft.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
        for fichero in temporal.iterdir():
            fichero.chmod(0o600)
        temporal.rename(destino)
    return resumen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admision", type=Path, required=True)
    parser.add_argument("--sha256-informe", required=True)
    parser.add_argument("--tokenizador", type=Path, required=True)
    parser.add_argument("--contexto", type=int, default=512)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    try:
        r = empaquetar(args.admision, args.sha256_informe, args.tokenizador, args.contexto, args.salida)
        print(json.dumps(r, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"No se empaquetó el lote SFT: {exc}\n")


if __name__ == "__main__":
    main()
