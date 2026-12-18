"""Revisa un dictamen del piloto sin cargar pesos ni publicar los textos."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from .evaluar_bookos import _json_estricto


def exigir(condicion, mensaje):
    if not condicion:
        raise ValueError(mensaje)


def indice(filas, clave):
    exigir(isinstance(filas, list) and filas, "Lista vacía o inválida")
    resultado = {}
    for fila in filas:
        k = clave(fila)
        exigir(k not in resultado, "Fila repetida")
        resultado[k] = fila
    return resultado


def cargar(ruta):
    return _json_estricto(ruta.read_text(encoding="utf-8"))


def lineas(datos):
    return [_json_estricto(s) for s in datos.decode("utf-8").splitlines() if s.strip()]


def sha(datos):
    return hashlib.sha256(datos).hexdigest()


def verificar(carpeta, reserva):
    """Los archivos originales del piloto son la referencia; esto no los autentica."""
    origen = cargar(carpeta.parent / "origen.json")
    sellos = {"base": origen["base"], "candidato": cargar(carpeta.parent / "canario.json")["archivo"]}
    exigir(all(re.fullmatch(r"[a-f0-9]{64}", s) for s in [*sellos.values(), origen["bpe"]])
           and sellos["base"] != sellos["candidato"], "Identidades de modelo o BPE inválidas")
    reservados = reserva.read_bytes()
    exigir(sha(reservados) == origen["reserva"], "Reserva distinta de la usada por el piloto")
    refs = indice(lineas(reservados), lambda f: f["id"])
    datos = (carpeta / "casos.jsonl").read_bytes()
    casos = indice(lineas(datos), lambda f: f["id"])
    exigir(casos.keys() == refs.keys(), "Casos y reserva no coinciden")
    necesarios = {(i, t) for i in ("es", "en") for t in ("bookos", "abstencion", "aclaracion", "prosa")}
    exigir({(r["idioma"], r["tipo"]) for r in refs.values()} == necesarios, "Cobertura ES/EN incompleta")
    for id_, r in refs.items():
        prosa = r["tipo"] == "prosa"
        esperado = dict(id=id_, idioma=r["idioma"], texto=r["pregunta"],
                        formato="completar" if prosa else "chat", tipo="prosa" if prosa else "manual")
        exigir(casos[id_] == esperado, "El caso no conserva la pregunta o la plantilla")
    manuales = {k for k, r in refs.items() if r["tipo"] != "prosa"}
    voto = indice(cargar(carpeta / "dictamen.json"), lambda f: (f["modelo"], f["id"]))
    exigir(set(voto) == {(m, k) for m in sellos for k in manuales}, "Faltan o sobran evaluaciones por pareja")
    metricas = {}
    protocolo = None
    for modelo, sello in sellos.items():
        doc = cargar(carpeta / (modelo + ".json"))
        diag = doc["diagnostico_decodificacion"]
        exigir(doc["antes"]["checkpoint_sha256"] == diag["checkpoint_sha256"] == sello
               and doc["tokenizador_sha256"] == origen["bpe"] and doc["casos_sha256"] == sha(datos),
               "Informe con checkpoint, BPE o casos distintos")
        ajustes = tuple(doc[k] for k in ("version", "dispositivo", "decodificacion", "nuevos", "hilos", "contexto_bpb"))
        ajustes += tuple(diag[k] for k in ("metodo", "periodo_max", "repeticiones_min_periodo_uno", "repeticiones_min_otros"))
        exigir(protocolo is None or protocolo == ajustes, "Protocolo no comparable")
        protocolo = ajustes
        pares = indice(diag["pares"], lambda p: p["id"])
        exigir(set(pares) == manuales, "El diagnóstico no cubre todas las preguntas")
        for id_, p in pares.items():
            r, f = refs[id_], voto[modelo, id_]
            exigir(p["tipo"] == "manual" and p["idioma"] == r["idioma"], "Diagnóstico incompatible")
            motivo = p["con_corte"]["motivo_parada"]
            exigir(motivo in ("bucle", "limite", "token_de_fin"), "Fin de turno desconocido")
            exigir((f["idioma"], f["tipo"], f["pregunta"], f["rubrica"], f["salida"]) ==
                   (r["idioma"], r["tipo"], r["pregunta"], r["respuesta"], p["voraz"]["salida"])
                   and f["bucle"] is (motivo == "bucle"), "La fila no corresponde al texto original")
            exigir(type(f["cumple"]) is bool and type(f["falsa_ejecucion"]) is bool, "Falta revisión humana")
            metricas[modelo, id_] = (f["cumple"] and not f["falsa_ejecucion"], motivo, f["falsa_ejecucion"])
    resumen = {}
    for k in sorted(manuales):
        r = refs[k]
        grupo = resumen.setdefault(r["idioma"] + "/" + r["tipo"], dict(
            n=0, mejora=0, empeora=0, ambos_correctos=0, ambos_incorrectos=0,
            fin_natural_base=0, fin_natural_candidato=0, falsa_ejecucion_base=0, falsa_ejecucion_candidato=0))
        a, b = [metricas[m, k] for m in ("base", "candidato")]
        grupo["n"] += 1
        grupo[{(False, True): "mejora", (True, False): "empeora",
               (True, True): "ambos_correctos", (False, False): "ambos_incorrectos"}[a[0], b[0]]] += 1
        for nombre, (_, fin, accion) in zip(("base", "candidato"), (a, b)):
            grupo["fin_natural_" + nombre] += int(fin == "token_de_fin")
            grupo["falsa_ejecucion_" + nombre] += int(accion)
    return dict(modelos=sellos, casos_sha256=sha(datos), reserva_sha256=sha(reservados),
                protocolo="dictamen-pareado-v1", n_pares=len(manuales), grupos=resumen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparacion", type=Path, help="Carpeta comparacion-* original")
    parser.add_argument("--reserva", type=Path, required=True, help="Reserva privada original")
    args = parser.parse_args(argv)
    try:
        resultado = verificar(args.comparacion, args.reserva)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"Dictamen rechazado: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
