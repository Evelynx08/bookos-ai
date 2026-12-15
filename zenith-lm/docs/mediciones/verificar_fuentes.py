"""Coteja fichas, licencias y tamaños declarados mediante metadatos pequeños."""

import json
import re
import sys
from datetime import datetime
from hashlib import sha256
from urllib.request import urlopen

from zenith_bench.evidencias import RAIZ

HF = "https://huggingface.co"
DOGV = "gplsi/alia_dogv"
CATALOG = "projecte-aina/CATalog"
SHELL = "swcarpentry/shell-novice"
MAX_BYTES = 1024**2


def main():
    manifiesto = json.loads((RAIZ / "zenith-lm/datos/fuentes.json").read_text())
    fuentes = {f["id"]: f for f in manifiesto}
    consultas = {}

    def consultar(clave, url, extraer):
        resultado = consultas[clave] = {"url": url}
        try:
            with urlopen(url, timeout=20) as respuesta:
                cuerpo = respuesta.read(MAX_BYTES + 1)
            if len(cuerpo) > MAX_BYTES:
                raise ValueError("La respuesta supera el límite de metadatos")
            resultado.update(sha256=sha256(cuerpo).hexdigest(), resultado=extraer(cuerpo))
        except (OSError, ValueError, KeyError, TypeError) as error:
            resultado["error"] = str(error)

    dogv = fuentes["alia-dogv-es"]
    consultar("alia_dogv_ficha", f"{HF}/api/datasets/{DOGV}/revision/{dogv['revision']}",
              lambda cuerpo: {k: json.loads(cuerpo)["cardData"][k] for k in ("license", "language")})
    consultar("alia_dogv_archivos", f"{HF}/api/datasets/{DOGV}/tree/{dogv['revision']}?recursive=true",
              lambda cuerpo: {f["path"]: f["size"] for f in json.loads(cuerpo) if f["path"].endswith(".jsonl")})

    def visor(cuerpo):
        datos = json.loads(cuerpo)
        return {"parcial": datos["partial"], "particiones": [
            {k: p[k] for k in ("split", "num_rows")} for p in datos["size"]["splits"]
        ]}

    consultar("alia_dogv_visor", f"https://datasets-server.huggingface.co/size?dataset={DOGV}", visor)
    catalog = [f for f in manifiesto if f["id"] in ("catalog-dogc-ca", "catalog-dogv-ca", "catalog-les-corts-ca")]

    def catalogo(cuerpo):
        ficha = cuerpo.decode("utf-8")
        resultado = {}
        for fuente in catalog:
            lote = fuente["lote"]
            filas = [fila.strip("|").split("|") for fila in ficha.splitlines() if lote in fila and fila.startswith("|")]
            licencia = any(re.search(r"\bcc0\b", c, re.I) for fila in filas for c in fila)
            palabras = fuente["palabras_publicadas"]
            recuento = any(re.sub(r"[,.\s]", "", c) == str(palabras) for fila in filas for c in fila)
            if not (licencia and recuento):
                raise ValueError(f"No se localizaron licencia y recuento del lote {lote}")
            resultado[lote] = {"licencia": "CC0-1.0", "palabras_declaradas": palabras}
        return resultado

    consultar("catalog_ca", f"{HF}/datasets/{CATALOG}/raw/{catalog[0]['revision']}/README.md", catalogo)
    shell = fuentes["carpentries-shell-en"]

    def episodios(cuerpo):
        arbol = json.loads(cuerpo)
        if arbol["truncated"]:
            raise ValueError("El árbol de GitHub está truncado")
        archivos = {f["path"]: f["size"] for f in arbol["tree"]
                    if re.fullmatch(r"_episodes/0[1-7]-[^/]+\.md", f["path"])}
        if len(archivos) != 7:
            raise ValueError("Falta algún episodio de The Unix Shell")
        return {"archivos": archivos, "bytes_brutos": sum(archivos.values())}

    consultar("unix_shell_archivos", f"https://api.github.com/repos/{SHELL}/git/trees/{shell['revision']}?recursive=1",
              episodios)
    consultar("unix_shell_licencias", shell["evidencia"],
              lambda cuerpo: {"prosa_cc_by_4_0": b"creativecommons.org/licenses/by/4.0" in cuerpo,
                              "software_mit": b"MIT license" in cuerpo})
    print(json.dumps({"fecha": datetime.now().astimezone().isoformat(),
                      "alcance": "Metadatos y licencias. Volumen utilizable sin medir.",
                      "consultas": consultas}, ensure_ascii=False, indent=2))
    return int(any("error" in consulta for consulta in consultas.values()))


if __name__ == "__main__":
    sys.exit(main())
