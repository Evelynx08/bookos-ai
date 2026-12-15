"""Mide prosa de los episodios autorizados de The Unix Shell sin publicar el corpus."""

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from zenith_data.contaminacion import Detector
from zenith_data.filtros import PALABRA, anonimizar, identificar_idioma, motivos_de_baja_calidad, normalizar
from zenith_data.similitud import IndiceDuplicados
from zenith_lm.procedencia import exigir_leible, obligaciones
from zenith_lm.tokenizador import entrenar

MANIFIESTO = Path(__file__).resolve().parents[3] / "datos/fuentes.json"
CERCADO = re.compile(r"^\s*(`{3,}|~{3,})\s*.*$")
MARCADO = re.compile(r"[`$<>\[\]{}|\\]|^\s{4}|^\s*(?:[#*+>-]\s|\d+\.\s)", re.MULTILINE)


def prosa(md):
    lineas = md.splitlines()
    if not lineas or lineas[0] != "---":
        raise ValueError("El episodio carece del encabezado esperado")
    limpia = []
    cierre = None
    for linea in lineas[lineas.index("---", 1) + 1:]:
        if marca := CERCADO.match(linea):
            if cierre is None:
                cierre = marca[1]
                limpia.append("")
            elif linea.strip() and set(linea.strip()) == {cierre[0]} and len(linea.strip()) >= len(cierre):
                cierre = None
        elif cierre is None:
            limpia.append(linea)
    if cierre is not None:
        raise ValueError("El episodio tiene un bloque de código sin cierre")
    for parrafo in re.split(r"\n\s*\n", "\n".join(limpia)):
        if parrafo and parrafo[0].isalpha() and not MARCADO.search(parrafo):
            yield normalizar(" ".join(parrafo.split()).replace("**", "").replace("*", ""))


def medir(repositorio):
    fuentes = json.loads(MANIFIESTO.read_text())
    fuente = next(f for f in fuentes if f["id"] == "carpentries-shell-en")
    exigir_leible(fuente)
    revision = fuente["revision"]

    def git(*argumentos):
        return subprocess.check_output(["git", "-C", repositorio, *argumentos])

    episodios = git("ls-tree", "-r", "--name-only", revision, "_episodes").decode().splitlines()
    episodios = sorted(e for e in episodios if e.endswith(".md"))
    if len(episodios) < 2:
        raise ValueError("La revisión debe contener episodios de entrenamiento y validación")
    detector = Detector.desde_banco()
    episodios_medidos, retenidos, descartes = [], {}, Counter()
    with closing(sqlite3.connect(":memory:")) as db:
        indice = IndiceDuplicados(db)
        for episodio in episodios:
            bruto = git("show", f"{revision}:{episodio}")
            retenidos[episodio] = lista = []
            for n, parrafo in enumerate(prosa(bruto.decode("utf-8"))):
                limpio, _ = anonimizar(parrafo)
                if motivos_de_baja_calidad(limpio):
                    descartes["calidad"] += 1
                elif identificar_idioma(limpio)[0] != "en":
                    descartes["idioma"] += 1
                elif detector.contaminado(limpio):
                    descartes["contaminacion_lexica"] += 1
                elif duplicado := indice.buscar(limpio):
                    descartes[f"duplicado_{duplicado[0]}"] += 1
                else:
                    indice.registrar(f"{episodio}:{n}", limpio)
                    lista.append(limpio)
            filtrado = "\n\n".join(lista).encode("utf-8")
            episodios_medidos.append({"ruta": episodio, "sha256_original": hashlib.sha256(bruto).hexdigest(),
                                      "sha256_prosa": hashlib.sha256(filtrado).hexdigest(), "bytes_brutos": len(bruto),
                                      "bytes_prosa": len(filtrado), "parrafos": len(lista),
                                      "palabras": sum(len(PALABRA.findall(p)) for p in lista)})
    # El episodio de validación tampoco se usa para aprender fusiones del tokenizador.
    with TemporaryDirectory() as carpeta:
        entrenamiento = (p for e in episodios[:-1] for p in retenidos[e])
        tokenizador = entrenar(entrenamiento, Path(carpeta) / "tok.json", 24576)
        for medida in episodios_medidos:
            episodio = medida["ruta"]
            medida["particion"] = "validacion" if episodio == episodios[-1] else "entrenamiento"
            texto = "\n\n".join(retenidos[episodio])
            medida["tokens_bpe_provisional"] = len(tokenizador.encode(texto).ids)
    campos = ("bytes_brutos", "bytes_prosa", "parrafos", "palabras", "tokens_bpe_provisional")
    return {"fuente": fuente["id"], "revision": revision, "licencia": fuente["evidencia"],
            "obligaciones": obligaciones(fuente), "vocabulario_solicitado": 24576,
            "vocabulario_obtenido": tokenizador.get_vocab_size(), "descartes_de_prosa": dict(descartes),
            "total": {c: sum(e[c] for e in episodios_medidos) for c in campos}, "episodios": episodios_medidos}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repositorio", type=Path)
    print(json.dumps(medir(parser.parse_args().repositorio), ensure_ascii=False, indent=2))
