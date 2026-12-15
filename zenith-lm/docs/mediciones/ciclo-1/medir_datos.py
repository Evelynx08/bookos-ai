"""Mide idioma en los casos paralelos y sensibilidad sobre fugas construidas."""

import json
from collections import Counter

from test_zenith_data import CONTROL_FUGAS, PROTEGIDOS
from zenith_bench.casos import DATOS, banco
from zenith_data.contaminacion import Detector
from zenith_data.filtros import identificar_idioma


def medir():
    claves = {linea.split("\t", 1)[0] for linea in (DATOS / "paralelas.tsv").read_text().splitlines() if linea}
    matriz = {idioma: Counter() for idioma in ("es", "ca", "en")}
    for caso in banco():
        if caso.clave in claves:
            matriz[caso.idioma][identificar_idioma(caso.texto)[0] or "indeterminado"] += 1
    aciertos = sum(matriz[i][i] for i in matriz)
    total = sum(sum(fila.values()) for fila in matriz.values())
    anterior, actual = Detector(PROTEGIDOS, gramas=False), Detector(PROTEGIDOS)
    controles = [{"tipo": tipo, "fuga": fuga, "antes": anterior.contaminado(texto), "despues": actual.contaminado(texto)}
                 for tipo, texto, fuga in CONTROL_FUGAS]
    return {"idioma": {"matriz": matriz, "aciertos": aciertos, "total": total, "exactitud": aciertos / total},
            "contaminacion": controles}


if __name__ == "__main__":
    print(json.dumps(medir(), indent=2, ensure_ascii=False))
