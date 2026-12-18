"""Canario de tubería, no corpus de entrenamiento ni benchmark de calidad neuronal.

Lee seis lecciones públicas fijadas, excluye código/medios y reserva traducciones juntas.
Se ejecuta con PYTHONPATH=zenith-lm:assistant. Solo descarga ~131 KiB si se indica --descargar.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from zenith_data.adquisicion import descargar
from zenith_data.armar import armar
from zenith_data.contaminacion import Detector
from zenith_data.auditar_particiones import auditar_estados
from zenith_data.filtros import analizar_idioma, anonimizar, motivos_de_baja_calidad, normalizar
from zenith_data.fusion import fusionar
from zenith_data.verificar_corpus import verificar
from zenith_lm.tokenizador import entrenar

REPOS = {
    "es": ("shell-novice-es", "c1d336b0fa4037d7e42cadb7cad95e537a5de0f9", "episodes"),
    "en": ("shell-novice", "a50591f0a6519cf3d45f0c3ce155248dd4bbe648", "_episodes"),
}
PIEZAS = {
    "es": {
        "01-intro.md": "06fae900e26d988c025a149e89e428ea2767e580648e67842c70ec203812e838",
        "02-filedir.md": "e39f8df7f5009a938d5151bdd406df48fab2dc7dc1d5499bee5ade590f13219e",
        "04-pipefilter.md": "b8fc81a8558299a63740c1bd9cfea5f326362ada3e55f1b54c45b31f864d5944",
    },
    "en": {
        "01-intro.md": "3d6380d96f3b4e1995764f4a69d4fdb2e5ee93781df473453884c45897742eaa",
        "02-filedir.md": "2a7322bfe299b130c9b11738be52c6ffbe368d56e3fbd6df6f7e37988f34442e",
        "04-pipefilter.md": "9bb1fc34df564a9c716adb83474568f48e02c11f1c41f693b7dd098a5dce9982",
    },
}


def extraer_prosa(marcado: str, idioma: str):
    if marcado.startswith("---\n"):
        marcado = marcado.split("\n---\n", 1)[-1]
    marcado = re.sub(r"<!--.*?-->", "", marcado, flags=re.S)
    bloques = []
    valla = None
    for linea in marcado.splitlines():
        texto = linea.strip()
        if m := re.match(r"^(?P<valla>`{3,}|~{3,})", texto):
            marca = m["valla"]
            if valla is None:
                valla = marca
            elif marca[0] == valla[0] and len(marca) >= len(valla):
                valla = None
            continue
        if valla is not None:
            continue
        if texto.startswith(("#", ">", ":", "{", "<", "|", "![", "[!", "~~~")) or linea.startswith(("    ", "\t")):
            bloques.append("")
            continue
        texto = re.sub(r"`[^`]*`|!\[[^]]*\]\([^)]*\)|\[[^]]*\]\([^)]*\)", "", texto)
        bloques.append(texto)
    for parrafo in re.split(r"\n\s*\n", "\n".join(bloques)):
        texto = normalizar(" ".join(parrafo.split()))
        if len(texto) < 100:
            continue
        limpio, _ = anonimizar(texto)
        analisis = analizar_idioma(limpio)
        if analisis.estado == "monolingue" and analisis.idioma == idioma and not motivos_de_baja_calidad(limpio):
            yield limpio


def construir(crudo: Path, raiz: Path, descargar_faltantes: bool) -> dict:
    raiz.mkdir(parents=True, exist_ok=False)
    (raiz / "tok").mkdir()
    catalogo, plan, muestra, registrados = [], [], [], []
    detector = Detector.desde_banco(semantico=False)
    for idioma, (repo, rev, sub) in REPOS.items():
        base = f"https://raw.githubusercontent.com/swcarpentry/{repo}/{rev}"
        ficha = {
            "id": f"carpentries-canario-{idioma}", "tipo": "coleccion", "idiomas": [idioma],
            "licencia_coleccion": "CC-BY-4.0", "licencia_contenido": "CC-BY-4.0",
            "evidencia": f"{base}/LICENSE.md", "revision": rev, "fecha_evidencia": "2026-12-17",
            "atribucion": f"The Carpentries, The Unix Shell ({repo}), https://carpentries.org/, CC BY 4.0.",
        }
        catalogo.append(ficha)
        salida = raiz / f"{idioma}.jsonl"
        with salida.open("w", encoding="utf-8") as f:
            for nombre, hash_original in PIEZAS[idioma].items():
                ruta = crudo / f"{idioma}-{nombre}"
                url = f"{base}/{sub}/{nombre}"
                if not ruta.exists() and descargar_faltantes:
                    descargar(ficha, url, hash_original, ruta, maximo_bytes=100_000)
                bruto = ruta.read_bytes()
                if hashlib.sha256(bruto).hexdigest() != hash_original:
                    raise ValueError(f"{idioma}/{nombre}: la lección no coincide con la fuente fijada")
                prosa = list(extraer_prosa(bruto.decode(), idioma))
                particion = "validacion" if nombre.startswith("04") else "entrenamiento"
                if particion == "entrenamiento":
                    muestra.extend(t for t in prosa if not detector.contaminado(t))
                registrados.append({"idioma": idioma, "leccion": nombre, "url": url,
                                     "sha256_original": hash_original, "parrafos": len(prosa),
                                     "particion": particion})
                for n, texto in enumerate(prosa):
                    fila = {"id": f"{nombre}#{n}", "texto": texto,
                            "familia": f"carpentries-shell:{nombre}", "particion": particion}
                    f.write(json.dumps(fila, ensure_ascii=False) + "\n")
        plan.append({"fuente": ficha["id"], "idioma": idioma, "archivo": salida.name,
                     "sha256": hashlib.sha256(salida.read_bytes()).hexdigest()})
    for nombre, datos in (("plan.json", plan), ("fuentes.json", catalogo), ("originales.json", registrados)):
        (raiz / nombre).write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tok = raiz / "tok/tokenizer.json"
    entrenar(muestra, tok, vocabulario=512)
    informe = armar(raiz / "plan.json", raiz / "fuentes.json", tok, raiz / "proceso")
    auditoria = auditar_estados([raiz / "proceso"])
    if not auditoria["apto_control_exacto"]:
        raise ValueError(f"El canario no acredita el control exacto: {auditoria}")
    fusionar(raiz, raiz / "fusion")
    return {"aviso": "Canario técnico ES/EN; no usar para entrenar ni evaluar calidad",
            "originales": registrados, "informe": informe, "auditoria": auditoria,
            "ventanas": verificar(raiz / "fusion", contexto=64)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crudo", type=Path)
    parser.add_argument("salida_nueva", type=Path)
    parser.add_argument("--descargar", action="store_true")
    args = parser.parse_args()
    print(json.dumps(construir(args.crudo, args.salida_nueva, args.descargar),
                     ensure_ascii=False, indent=2))
