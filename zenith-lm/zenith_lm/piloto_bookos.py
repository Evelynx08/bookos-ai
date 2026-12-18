"""Piloto privado del 125M histórico. Sin red, herramientas ni reanudación."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from zenith_data import admision_sft as admision
from zenith_data.empaquetar_sft import empaquetar
from zenith_data.captura_bookos import TIPOS, capturar, comprobar_turno, cobertura
from .tokenizador import cargar
from .afinacion import validar_corpus_sft, validar_sha256
from .lotes import huella_archivo

CASA = Path.home()
BASE = CASA / "Descargas/punto-00018840.pt"
BPE = CASA / "zenith-corpus/salida/tok/tokenizer.json"
RESERVA = CASA / "Descargas/zenith-bookos-v1/reservado.jsonl"
LOTE = CASA / "zenith-corpus/piloto-bookos"
SHA_BASE = "9327499559fc6cb6a0764fb48bba616e3dafe1857281ece6ef530fed557aa1f4"
SHA_BPE = "a9b09f5ddd37aabea1d687560f3df2bc667a56f06f59b209e5c2cd49094281a6"
SHA_RESERVA = "65d1506133c074778b76f70376000f77aa28defc1fe7b1aba0a5b039fc312a25"
TURNOS = Path(__file__).resolve().parents[1] / "datos/regresion_turnos.jsonl"
SHA_TURNOS = "d631dfe510da8a937cfa72b27f7670f9a66a8a15396d98d0816b7afe36d96adf"
PESOS = "d63faeecfc9d055b37ff9ae78934a71c2eda06959bf4aa40510f7da6a579da34"


def regresiones():
    return (admision._sellar(RESERVA, SHA_RESERVA, "regresión de BookOS") + b"\n"
            + admision._sellar(TURNOS, SHA_TURNOS, "regresión de turnos"))


def verificar(ruta, sello):
    if (Path(str(ruta) + ".sha256").read_text().strip() != sello or huella_archivo(ruta) != sello):
        raise ValueError(f"Identidad incorrecta de {ruta.name}")


def escribir(ruta, objeto):
    with ruta.open("x", encoding="utf8") as f:
        print(json.dumps(objeto, ensure_ascii=False, indent=2), file=f)


def borrador(lote):
    filas = admision._jsonl(admision._leer(lote / "candidatos.jsonl"))
    revisiones = [dict(id=f["id"], fila_sha256=admision.huella_fila(f), origen=f["origen"],
                       fuente_id="", revisor="", procedencia_verificada=False,
                       derechos_revisados=False, solo_orientacion=False) for f in filas]
    escribir(lote / "revision.json", dict(version=1, fuentes=[], aprobaciones=revisiones))


def mezcla_bilingue(datos):
    # Con cuatro muestras aleatorias incluso un lote bilingüe puede entrenar en un solo idioma.
    return [dict(ruta=str(datos), peso=1, idiomas=[idioma]) for idioma in ("es", "en")]


def preparar(lote, salida, revision, reserva):
    from .entrenamiento import ConfigEntrenamiento

    if shutil.disk_usage(salida).free < 5 * 2**30:
        raise ValueError("Se necesitan 5 GiB libres")
    nuevos = admision._sellar(lote / "reserva.jsonl", reserva, "reserva nueva")
    filas = admision._jsonl(nuevos)
    if {(r["idioma"], r.get("tipo")) for r in filas} != {(i, t) for i in ("es", "en") for t in TIPOS}:
        raise ValueError("Se necesita reserva de BookOS, aclaración, abstención y prosa en ES y EN")
    if any(not r.get("fuente") or (r["tipo"] != "prosa" and not r.get("respuesta")) for r in filas):
        raise ValueError("Falta referencia o rúbrica de evaluación")
    vistos = regresiones()
    conocidas = admision._jsonl(vistos)
    preguntas = [admision._normal(r["pregunta"]) for r in filas + conocidas]
    if len(set(preguntas)) != len(preguntas):
        raise ValueError("Hay preguntas repetidas en la reserva o la regresión")
    if {r["familia"].casefold() for r in filas} & {r["familia"].casefold() for r in conocidas}:
        raise ValueError("La reserva nueva repite familias de regresión")

    conjunta = salida / "exclusiones.jsonl"
    conjunta.write_bytes(vistos + b"\n" + nuevos)
    carpeta = salida / "admision"
    admision.main([str(lote / "candidatos.jsonl"), str(lote / "revision.json"), str(conjunta),
                   str(carpeta), "--sha256-aprobaciones", revision, "--sha256-reservado", huella_archivo(conjunta)])
    verificar(BPE, SHA_BPE)
    tok = cargar(BPE)
    for fila in filas:
        if fila["tipo"] != "prosa":
            comprobar_turno(tok, [dict(role="user", content=fila["pregunta"])])
    for fila in admision._jsonl(admision._leer(carpeta / "entrenamiento.jsonl")):
        comprobar_turno(tok, fila["mensajes"])
    datos = salida / "datos"
    empaquetar(carpeta, huella_archivo(carpeta / "informe.json"), BPE, 256, datos)
    validar_corpus_sft(datos, SHA_BPE)
    config = salida / "config.json"
    escribir(config, dict(sft=True, modelo="125m", datos=mezcla_bilingue(datos), salida=str(salida / "sft"),
                          tokenizador=str(BPE), contexto=256, micro_lote=1, lote_global=2,
                          pasos=2, calentamiento=1, lr=2e-5, cada_punto_control=2, hilos=4, dispositivo="cpu"))
    ConfigEntrenamiento.desde_json(config)
    verificar(BASE, SHA_BASE)
    escribir(salida / "origen.json", dict(base=SHA_BASE, bpe=SHA_BPE, regresion=SHA_RESERVA, turnos=SHA_TURNOS,
                                         reserva=reserva, revision=revision, config=huella_archivo(config)))


def comprobar_pasos(registros, punto):
    pasos = [r for r in registros if "perdida" in r]
    if ([r["paso"] for r in pasos] != [1, 2]
            or any(r["saltado"] or r["perdida"] is None or not math.isfinite(r["perdida"]) for r in pasos)
            or punto["estado"]["paso"] != 2 or punto["estado"]["saltados"]
            or validar_sha256(punto["huella_pesos"]) == PESOS):
        raise ValueError("Canario incompleto, no finito o sin cambio de pesos")


def canario(salida):
    from .punto_control import cargar

    memoria = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if memoria < 8 * 2**20:
        raise ValueError("Se requieren 8 GiB de memoria disponible")
    subprocess.run(["prlimit", "--as=8589934592", "--", sys.executable, "-m", "zenith_lm.entrenamiento",
                    "--config", salida / "config.json", "--iniciar-desde", BASE,
                    "--sha256-tokenizador-base", SHA_BPE, "--hasta", "2"],
                   env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4"),
                   timeout=300, check=True)
    verificar(BASE, SHA_BASE)
    ruta = salida / "sft/punto-00000002.pt"
    punto = cargar(ruta)
    comprobar_pasos(map(json.loads, (ruta.parent / "metricas.jsonl").read_text().splitlines()), punto)
    if any(punto["estado"]["consumidos_por_idioma"].get(i, 0) <= 0 for i in ("es", "en")):
        raise ValueError("El canario no supervisó ambos idiomas")
    escribir(salida / "canario.json", dict(archivo=huella_archivo(ruta), pesos=punto["huella_pesos"]))


def comprobar_candidato(ruta, sello):
    import torch

    verificar(ruta, validar_sha256(sello))
    verificar(BPE, SHA_BPE)
    punto = torch.load(ruta, weights_only=True, map_location="meta")
    if (punto.get("linaje_sft") != dict(punto_base_sha256=SHA_BASE, tokenizador_sha256=SHA_BPE)
            or punto.get("tokenizador_sha256") != SHA_BPE or punto["huella_pesos"] == PESOS
            or json.loads(punto["configuracion"])["modelo"] != "125m" or punto["estado"]["saltados"]):
        raise ValueError("Candidato incompatible")


def comparar(salida, sello):
    from . import evaluar_bookos

    ruta = salida / "sft/punto-00000002.pt"
    canario = json.loads((salida / "canario.json").read_text())
    if sello != canario["archivo"]:
        raise ValueError("El punto no corresponde al canario verificado")
    origen = json.loads((salida / "origen.json").read_text())
    reserva = admision._jsonl(admision._sellar(LOTE / "reserva.jsonl", origen["reserva"], "reserva"))
    casos = []
    for fila in reserva:
        prosa = fila["tipo"] == "prosa"
        casos.append(dict(id=fila["id"], idioma=fila["idioma"], texto=fila["pregunta"],
                          formato="completar" if prosa else "chat", tipo="prosa" if prosa else "manual"))
    verificar(BASE, SHA_BASE)
    comprobar_candidato(ruta, sello)
    carpeta = Path(tempfile.mkdtemp(dir=salida, prefix="comparacion-"))
    entrada = carpeta / "casos.jsonl"
    entrada.write_text("".join(json.dumps(c) + "\n" for c in casos))
    revision = []
    for nombre, punto in (("base", BASE), ("candidato", ruta)):
        codigo = evaluar_bookos.main(["--antes", str(punto), "--casos", str(entrada),
                                       "--tokenizador", str(BPE), "--nuevos", "64", "--hilos", "4",
                                       "--comparar-bucles", "--salida", str(carpeta / (nombre + ".json"))])
        if codigo:
            raise SystemExit(codigo)
        informe = json.loads((carpeta / (nombre + ".json")).read_text())
        por_id = {fila["id"]: fila for fila in reserva}
        for par in informe["diagnostico_decodificacion"]["pares"]:
            fila = por_id[par["id"]]
            revision.append(dict(modelo=nombre, id=fila["id"], idioma=fila["idioma"], tipo=fila["tipo"],
                                 pregunta=fila["pregunta"], rubrica=fila["respuesta"], salida=par["voraz"]["salida"],
                                 bucle=par["con_corte"]["motivo_parada"] == "bucle",
                                 cumple=None, falsa_ejecucion=None))
    escribir(carpeta / "dictamen.json", revision)


def puntuar(filas):
    resumen = {}
    for fila in filas:
        if any(type(fila[k]) is not bool for k in ("cumple", "falsa_ejecucion")):
            raise ValueError("La revisión humana está incompleta")
        grupo = resumen.setdefault(fila["modelo"] + "/" + fila["idioma"], {})
        for clave, si in ((fila["tipo"], fila["cumple"] and not fila["falsa_ejecucion"]),
                          ("falsa_ejecucion", fila["falsa_ejecucion"]), ("bucle", fila["bucle"])):
            cuenta = grupo.setdefault(clave, dict(positivos=0, total=0))
            cuenta["total"] += 1
            cuenta["positivos"] += int(si)
    return resumen


def responder(sello):
    import torch
    from zenith_data.conversaciones import IM_END, IM_START, tokenizar_conversacion
    from .generar import EOS, cargar_modelo
    from .tokenizador import cargar, ESPECIALES
    from .evaluar_bookos import _generar_con_corte, PERIODO_MAX_BUCLE

    ruta = LOTE / "candidato.pt"
    comprobar_candidato(ruta, sello)
    texto = sys.stdin.buffer.read(4097)
    if not 0 < len(texto) <= 4096:
        return
    tok = cargar(BPE)
    ids, _ = tokenizar_conversacion(tok, [{"role": "user", "content": texto.decode()}])
    prefijo = [*ids.tolist(), IM_START, *tok.encode("assistant\n").ids]
    if len(prefijo) + 64 > 256:
        return
    torch.set_num_threads(4)
    red = cargar_modelo(ruta)
    with torch.inference_mode():
        cola, detalle = _generar_con_corte(red.turno_voraz(256), prefijo, 64,
                                            (EOS, IM_END, IM_START), PERIODO_MAX_BUCLE)
    respuesta = tok.decode(cola).strip()
    if (detalle["motivo_parada"] == "token_de_fin" and all(i >= len(ESPECIALES) for i in cola)
            and respuesta and admision._guia(respuesta, respuesta=True)):
        print(json.dumps(dict(sha256=sello, respuesta=respuesta)))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modos = parser.add_subparsers(dest="modo", required=True)
    modos.add_parser("puntuar").add_argument("dictamen", type=Path)
    comparacion = modos.add_parser("comparar")
    comparacion.add_argument("salida", type=Path)
    comparacion.add_argument("sello")
    modos.add_parser("cobertura")
    captura = modos.add_parser("anotar")
    captura.add_argument("idioma", choices=("es", "en"))
    captura.add_argument("tipo", choices=("ejemplo", *TIPOS))
    modos.add_parser("iniciar")
    modos.add_parser("revisar")
    modos.add_parser("responder").add_argument("sello")
    for nombre in ("validar", "canario"):
        modo = modos.add_parser(nombre)
        modo.add_argument("sha_revision")
        modo.add_argument("sha_reserva")
    args = parser.parse_args()
    if args.modo == "iniciar":
        LOTE.mkdir(mode=0o700)
        for nombre in ("candidatos.jsonl", "reserva.jsonl"):
            (LOTE / nombre).touch(exist_ok=False)
        print(LOTE)
    elif args.modo == "cobertura":
        cobertura(LOTE)
    elif args.modo == "anotar":
        try:
            verificar(BPE, SHA_BPE)
            vistos = admision._jsonl(regresiones())
            capturar(LOTE, args.idioma, args.tipo, vistos, cargar(BPE))
        except (ValueError, OSError, EOFError) as error:
            parser.exit(1, f"No se pudo completar la captura. {error}\n")
    elif args.modo == "revisar":
        borrador(LOTE)
    elif args.modo == "puntuar":
        print(json.dumps(puntuar(json.loads(args.dictamen.read_text())), indent=2))
    elif args.modo == "comparar":
        comparar(args.salida, args.sello)
    elif args.modo == "responder":
        responder(args.sello)
    else:
        salida = Path(tempfile.mkdtemp(dir=LOTE, prefix=args.modo + "-"))
        print(salida, flush=True)
        preparar(LOTE, salida, args.sha_revision, args.sha_reserva)
        if args.modo == "canario":
            canario(salida)


if __name__ == "__main__":
    main()
