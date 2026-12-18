"""Lista puertas de evaluación de Zenith v1 (ES/EN), sin cargar modelos.

    PYTHONPATH=zenith-lm python -m zenith_lm.validar_hoja_ruta \
      --casos retenido.jsonl --casos-sha256 SHA_ANTES_DE_EVALUAR \
      --informe informe-cpu.json --base-sha256 SHA_CHECKPOINT_FINAL \
      --rubrica rubrica.md --revision revision.json --exigir 2.3

Sin --exigir imprime lo comprobable y los bloqueos; no interpreta ausencia
como cero ni como aprobado. Formatos JSON auxiliares, versión 1:
* --revision: informe_sha256, rubrica_sha256, revisiones: lista de
  objetos {checkpoint_sha256, id, revisor, aprobado: true/false}.
* --evidencias: commit, evidencias: lista de objetos
  {etapa, tipo, archivo, sha256, revisor, resultado}. En 8.1 exige
  checkpoint_sha256. Los tipos están en EXTERNAS y las rutas son
  relativas al manifiesto. Resultado: aprobado, pendiente o rechazado.
Las huellas tienen que fijarse fuera del informe;
un JSON coherente no demuestra por sí solo la ejecución ni la independencia
humana del reservado. Nunca habilita entrenamiento o publicación.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from .evaluar_bookos import _json_estricto, leer_casos, puntuar

IDIOMAS = ("es", "en")
ETAPAS = ("2.3", "3.5", "6.1", "8.1")
EXTERNAS = {
    "6.1": ("auditoria_arquitectura", "regresion_arquitectura"),
    "8.1": ("seguridad_privacidad", "procedencia_licencias", "integracion_en_equipo"),
}
HUELLA = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")


def _sha(datos):
    return hashlib.sha256(datos).hexdigest()


def _leer_json(ruta):
    datos = ruta.read_bytes()
    valor = _json_estricto(datos.decode("utf-8"))
    if not isinstance(valor, dict):
        raise ValueError(f"{ruta.name}: se espera un objeto JSON")
    return valor, _sha(datos)


def _huella(valor, nombre):
    if not isinstance(valor, str) or not HUELLA.fullmatch(valor):
        raise ValueError(f"SHA-256 no válida: {nombre}")
    return valor


def _texto(valor, nombre):
    if not isinstance(valor, str) or not valor.strip():
        raise ValueError(f"Texto no válido: {nombre}")
    return valor


def _entero(valor, minimo=0):
    return type(valor) is int and valor >= minimo


def _numero(valor):
    return type(valor) in (float, int) and math.isfinite(valor) and valor >= 0


def _version_uno(valor):
    return _entero(valor.get("version"), 1) and valor["version"] == 1


def _auditar_informe(casos, sha_casos, informe):
    if not _version_uno(informe) or informe.get("dispositivo") != "cpu" or informe.get("decodificacion") != "voraz":
        raise ValueError("Se necesita un informe v1 de evaluar_bookos en CPU y modo voraz")
    if _huella(informe.get("casos_sha256"), "casos del informe") != sha_casos:
        raise ValueError("El informe no corresponde a los bytes del archivo de casos")
    _huella(informe.get("tokenizador_sha256"), "tokenizador")
    for nombre in ("nuevos", "hilos", "contexto_bpb"):
        if not _entero(informe.get(nombre), 1):
            raise ValueError(f"Parámetro de ejecución no válido: {nombre}")

    exactos_y_manuales = {c["id"]: c for c in casos if c["tipo"] != "prosa"}
    prosa = Counter(c["idioma"] for c in casos if c["tipo"] == "prosa")
    bytes_por_idioma = Counter()
    for c in casos:
        if c["tipo"] == "prosa":
            bytes_por_idioma[c["idioma"]] += len(c["texto"].encode("utf-8"))

    fases = {}
    for clave in ("antes", "despues"):
        if clave not in informe:
            continue
        fase = informe[clave]
        if not isinstance(fase, dict):
            raise ValueError(f"Fase no válida: {clave}")
        checkpoint = _huella(fase.get("checkpoint_sha256"), f"checkpoint de {clave}")
        filas = {}
        ejemplos = fase.get("ejemplos")
        if not isinstance(ejemplos, list):
            raise ValueError(f"Faltan ejemplos en {clave}")
        for e in ejemplos:
            if not isinstance(e, dict):
                raise ValueError(f"Ejemplo no válido en {clave}")
            id_ = _texto(e.get("id"), "id")
            if id_ in filas or id_ not in exactos_y_manuales:
                raise ValueError(f"ID no esperado o repetido en {clave}: {id_}")
            c = exactos_y_manuales[id_]
            if any(e.get(k) != c[k] for k in ("idioma", "tipo", "formato", "texto")):
                raise ValueError(f"Metadatos no pareados en {clave}: {id_}")
            salida = e.get("salida")
            if not isinstance(salida, str):
                raise ValueError(f"Falta salida generada en {clave}: {id_}")
            acierto = puntuar(c, salida)
            if "acierto" not in e or e["acierto"] is not acierto:
                raise ValueError(f"El acierto de {id_} no reproduce la rúbrica exacta")
            filas[id_] = (c["idioma"], c["tipo"], acierto)
        if filas.keys() != exactos_y_manuales.keys():
            raise ValueError(f"IDs faltantes en {clave}: {sorted(exactos_y_manuales.keys() - filas.keys())}")

        n = Counter((idioma, tipo) for idioma, tipo, _ in filas.values())
        si = Counter((idioma, tipo) for idioma, tipo, bien in filas.values() if bien is True)
        totales = fase.get("exactas_y_manuales")
        if not isinstance(totales, list):
            raise ValueError(f"No hay totales de evaluación en {clave}")
        vistos = set()
        for f in totales:
            if not isinstance(f, dict):
                raise ValueError(f"Total no válido en {clave}")
            grupo = (_texto(f.get("idioma"), "idioma"), _texto(f.get("tipo"), "tipo"))
            cuenta, aciertos = f.get("n"), f.get("aciertos")
            if (grupo in vistos or grupo not in n or not _entero(cuenta, 1) or cuenta != n[grupo]
                    or "aciertos" not in f
                    or (aciertos is not None if grupo[1] == "manual"
                        else not _entero(aciertos) or aciertos != si[grupo])):
                raise ValueError(f"Los totales no coinciden con los ejemplos en {clave}: {grupo}")
            vistos.add(grupo)
        if vistos != n.keys():
            raise ValueError(f"Faltan grupos en los totales de {clave}")

        bpb = fase.get("prosa_bpb")
        if not isinstance(bpb, dict) or bpb.keys() != prosa.keys():
            raise ValueError(f"El informe de prosa no cubre los idiomas de los casos en {clave}")
        metricas = {}
        for idioma, f in bpb.items():
            if not isinstance(f, dict):
                raise ValueError(f"BPB no válido en {clave}/{idioma}")
            bt, tokens, nats, valor = (f.get(k) for k in ("bytes", "tokens", "nats", "bpb"))
            if (not _entero(bt, 1) or bt != bytes_por_idioma[idioma] or not _entero(tokens, 1)
                    or not _numero(nats) or not _numero(valor)
                    or not math.isclose(valor, nats / (bt * math.log(2)), rel_tol=1e-8, abs_tol=1e-10)):
                raise ValueError(f"BPB, tokens o bytes incoherentes en {clave}/{idioma}")
            metricas[idioma] = {"documentos": prosa[idioma], "bytes": bt, "tokens": tokens, "bpb": valor}

        fases[clave] = {"huella": checkpoint, "filas": filas, "n": n, "aciertos": si, "prosa": metricas}
    if "antes" not in fases:
        raise ValueError("Informe sin checkpoint base")
    if "despues" in fases and fases["antes"]["huella"] == fases["despues"]["huella"]:
        raise ValueError("Base y candidato son el mismo checkpoint; no testean un cambio")
    return fases


def _revision_humana(revision, sha_informe, sha_rubrica, fases):
    if (not _version_uno(revision) or sha_informe is None or sha_rubrica is None
            or revision.get("informe_sha256") != sha_informe or revision.get("rubrica_sha256") != sha_rubrica):
        raise ValueError("La revisión humana no está anclada a este informe y a esta rúbrica")
    revisiones = revision.get("revisiones")
    if not isinstance(revisiones, list):
        raise ValueError("revisiones debe ser una lista")
    por_checkpoint = {f["huella"]: f["filas"] for f in fases.values()}
    resultado = {}
    for fila in revisiones:
        if not isinstance(fila, dict):
            raise ValueError("Fila inválida de revisión humana")
        huella = _huella(fila.get("checkpoint_sha256"), "revisión por checkpoint")
        id_ = _texto(fila.get("id"), "id revisado")
        revisor = _texto(fila.get("revisor"), "revisor").strip()
        aprobado = fila.get("aprobado")
        meta = por_checkpoint.get(huella, {}).get(id_)
        if meta is None or meta[1] != "manual" or type(aprobado) is not bool:
            raise ValueError(f"Revisión huérfana, no manual o sin veredicto: {id_}")
        if (huella, id_) in resultado:
            raise ValueError(f"Hay más de un veredicto para el mismo caso y checkpoint: {id_}")
        resultado[(huella, id_)] = (aprobado, revisor)
    return resultado


def _evidencia_externa(manifiesto, carpeta, commit, sha_candidato):
    if (not _version_uno(manifiesto) or not isinstance(commit, str) or not COMMIT.fullmatch(commit)
            or manifiesto.get("commit") != commit):
        raise ValueError("Fija --commit y usa evidencia externa para esa misma revisión")
    evidencias = manifiesto.get("evidencias")
    if not isinstance(evidencias, list):
        raise ValueError("evidencias debe ser una lista")
    ruta_base = carpeta.resolve()
    salida, huellas = {}, set()
    for e in evidencias:
        if not isinstance(e, dict):
            raise ValueError("Entrada inválida de evidencia externa")
        etapa = _texto(e.get("etapa"), "etapa")
        tipo = _texto(e.get("tipo"), "tipo")
        _texto(e.get("revisor"), "responsable de evidencia")
        if tipo not in EXTERNAS.get(etapa, ()) or (etapa, tipo) in salida:
            raise ValueError(f"Evidencia desconocida o duplicada: {etapa}/{tipo}")
        veredicto = e.get("resultado")
        if veredicto not in ("aprobado", "pendiente", "rechazado"):
            raise ValueError(f"Falta resultado explícito de {etapa}/{tipo}")
        if etapa == "8.1" and (sha_candidato is None or e.get("checkpoint_sha256") != sha_candidato):
            raise ValueError(f"{etapa}/{tipo}: evidencia no ligada al candidato fijado")
        archivo = Path(_texto(e.get("archivo"), "archivo"))
        ruta = (ruta_base / archivo).resolve()
        sha = _huella(e.get("sha256"), tipo)
        if archivo.is_absolute() or not ruta.is_relative_to(ruta_base) or not ruta.is_file():
            raise ValueError(f"Archivo de evidencia fuera del directorio o ausente: {tipo}")
        with ruta.open("rb") as f:
            if not f.read(1):
                raise ValueError(f"El archivo de evidencia está vacío: {tipo}")
            f.seek(0)
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"La huella de la evidencia no coincide: {tipo}")
        if sha in huellas:
            raise ValueError("Un mismo documento no puede sustituir evidencias de controles diferentes")
        huellas.add(sha)
        salida[(etapa, tipo)] = {"resultado_declarado": veredicto, "sha256": sha}
    return salida


def _resumen(fase, revisadas, idioma):
    n, aciertos = fase["n"], fase["aciertos"]
    r = {}
    if idioma in fase["prosa"]:
        r["prosa"] = fase["prosa"][idioma]
    for tipo in ("texto", "accion"):
        if (idioma, tipo) in n:
            r[tipo] = {"n": n[idioma, tipo], "aciertos": aciertos[idioma, tipo]}
    if (idioma, "manual") in n:
        notas = [revisadas[(fase["huella"], id_)] for id_, (lang, tipo, _) in fase["filas"].items()
                 if (lang, tipo) == (idioma, "manual") and (fase["huella"], id_) in revisadas]
        r["manual"] = {"n": n[idioma, "manual"], "revisadas": len(notas),
                       "pendientes": n[idioma, "manual"] - len(notas)}
        if notas:
            r["manual"].update(aprobadas=sum(nota for nota, _ in notas),
                               revisores_distintos=len({revisor for _, revisor in notas}))
    return r


def _pareadas(fases, revisadas):
    if fases.keys() != {"antes", "despues"}:
        return {}
    antes, despues = fases["antes"], fases["despues"]
    comparacion = {}
    for idioma in IDIOMAS:
        en = {}
        for tipo in ("texto", "accion"):
            pares = [(previa[2], despues["filas"][id_][2]) for id_, previa in antes["filas"].items()
                     if previa[:2] == (idioma, tipo)]
            if pares:
                en[tipo] = {"n": len(pares),
                            "mejoran": sum(not a and b for a, b in pares),
                            "empeoran": sum(a and not b for a, b in pares)}
        manuales = [(revisadas[(antes["huella"], id_)][0], revisadas[(despues["huella"], id_)][0])
                    for id_, fila in antes["filas"].items() if fila[:2] == (idioma, "manual")
                    and (antes["huella"], id_) in revisadas and (despues["huella"], id_) in revisadas]
        if manuales:
            en["manual_revisada_en_ambos"] = {"n": len(manuales),
                                            "mejoran": sum(not a and b for a, b in manuales),
                                            "empeoran": sum(a and not b for a, b in manuales)}
        if idioma in antes["prosa"] and idioma in despues["prosa"]:
            en["cambio_bpb_agregado"] = despues["prosa"][idioma]["bpb"] - antes["prosa"][idioma]["bpb"]
        if en:
            comparacion[idioma] = en
    return comparacion


def verificar(args):
    casos, sha_casos = leer_casos(args.casos)
    if {r["idioma"] for r in casos} - set(IDIOMAS):
        raise ValueError("Esta puerta v1 admite únicamente casos ES/EN")
    if args.casos_sha256 is not None and _huella(args.casos_sha256, "reservado fijado") != sha_casos:
        raise ValueError("El archivo de casos no coincide con la huella fijada fuera del informe")
    esperadas = {"antes": args.base_sha256, "despues": args.candidato_sha256}
    for etapa, huella in esperadas.items():
        if huella is not None:
            _huella(huella, etapa)
    if args.informe:
        informe, sha_informe = _leer_json(args.informe)
        fases = _auditar_informe(casos, sha_casos, informe)
    else:
        sha_informe, fases = None, {}
    for etapa in fases.keys():
        if esperadas[etapa] is not None and fases[etapa]["huella"] != esperadas[etapa]:
            raise ValueError(f"La fase {etapa} no usa el checkpoint fijado")
    datos_rubrica = args.rubrica.read_bytes() if args.rubrica else None
    if datos_rubrica is not None and not datos_rubrica.strip():
        raise ValueError("La rúbrica no puede estar vacía")
    sha_rubrica = _sha(datos_rubrica) if datos_rubrica else None
    humanas = (_revision_humana(_leer_json(args.revision)[0], sha_informe, sha_rubrica, fases)
               if args.revision else {})
    externas = (_evidencia_externa(_leer_json(args.evidencias)[0], args.evidencias.parent,
                                  args.commit, args.candidato_sha256) if args.evidencias else {})
    metricas = {k: {"checkpoint_sha256": f["huella"],
                    "idiomas": {lang: _resumen(f, humanas, lang) for lang in IDIOMAS}}
                for k, f in fases.items()}

    def bloqueos_fase(nombre, *, acciones):
        motivos = []
        if not args.casos_sha256:
            motivos.append("Falta fijar --casos-sha256 fuera del informe antes de evaluar")
        if not esperadas[nombre]:
            motivos.append("Falta fijar --base-sha256" if nombre == "antes" else "Falta fijar --candidato-sha256")
        if nombre not in metricas:
            motivos.append(f"No hay mediciones del checkpoint {nombre}")
            return motivos
        for idioma, lang in metricas[nombre]["idiomas"].items():
            prosa = lang.get("prosa", {})
            if prosa.get("documentos", 0) < args.min_prosa or prosa.get("bytes", 0) < args.min_bytes:
                motivos.append(f"{idioma}: prosa por debajo de {args.min_prosa} documentos / {args.min_bytes} bytes")
            manual = lang.get("manual", {})
            if manual.get("revisadas", 0) < args.min_manual or manual.get("pendientes", 0):
                motivos.append(f"{idioma}: revisión humana incompleta (mínimo {args.min_manual} y sin casos pendientes)")
            if acciones and lang.get("accion", {}).get("n", 0) < args.min_acciones:
                motivos.append(f"{idioma}: faltan casos de acción (mínimo {args.min_acciones})")
        return motivos

    def bloqueos_evidencia(etapa):
        return [f"{tipo}: falta evidencia aprobada y con huella" for tipo in EXTERNAS[etapa]
                if externas.get((etapa, tipo), {}).get("resultado_declarado") != "aprobado"]

    b23 = bloqueos_fase("antes", acciones=False)
    b35 = bloqueos_fase("despues", acciones=True)
    if b23 or not fases:
        b35.append("Falta evaluación acreditada de la base (2.3)")
    if any(v.get("accion", {}).get("n", 0) < args.min_acciones
           for v in metricas.get("antes", {}).get("idiomas", {}).values()):
        b35.append("Faltan acciones pareadas en la base")
    b61 = bloqueos_evidencia("6.1")
    b81 = bloqueos_evidencia("8.1")
    b81.extend(f"Falta acreditar {e}" for e, b in (("2.3", b23), ("3.5", b35), ("6.1", b61)) if b)
    bloqueos = {"2.3": b23, "3.5": b35, "6.1": b61, "8.1": b81}
    puertas = {e: {"estado": ("pendiente" if b else "atestiguada" if e in EXTERNAS else "evaluada"),
                   "bloqueos": b} for e, b in bloqueos.items()}
    for (etapa, tipo), evidencia in externas.items():
        puertas[etapa].setdefault("evidencias", {})[tipo] = evidencia
    return {"version": 1, "alcance": "Zenith v1 ES/EN; evaluación, no aprobación de producto",
            "casos_sha256": sha_casos, "informe_sha256": sha_informe, "rubrica_sha256": sha_rubrica,
            "tokenizador_sha256": informe["tokenizador_sha256"] if sha_informe else None,
            "umbrales_de_cobertura": {"prosa_documentos": args.min_prosa, "prosa_bytes": args.min_bytes,
                                    "manual": args.min_manual, "acciones": args.min_acciones},
            "metricas": metricas, "comparacion": _pareadas(fases, humanas), "puertas": puertas,
            "limites": ["Evaluada significa que existe la evidencia mínima, no que la calidad sea suficiente.",
                        "Atestiguada valida huellas y declaraciones locales; no autentica evaluadores ni demuestra independencia.",
                        "La pareja de BPB se compara en agregado, en los mismos textos; el informe no tiene pérdidas por documento."]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--casos", required=True, type=Path)
    p.add_argument("--casos-sha256", help="Huella fijada antes de abrir o evaluar el reservado")
    p.add_argument("--informe", type=Path, help="Salida CPU v1 de evaluar_bookos")
    p.add_argument("--base-sha256", help="Huella del punto final base, fijada externamente")
    p.add_argument("--candidato-sha256", help="Huella del candidato SFT, fijada externamente")
    p.add_argument("--rubrica", type=Path)
    p.add_argument("--revision", type=Path, help="JSON de revisión humana v1 ligado a informe y rúbrica")
    p.add_argument("--evidencias", type=Path, help="JSON v1 de evidencias locales por etapa y tipo")
    p.add_argument("--commit", help="Revisión git de 40 caracteres para evidencias externas")
    p.add_argument("--min-prosa", type=int, default=10)
    p.add_argument("--min-bytes", type=int, default=10_000)
    p.add_argument("--min-manual", type=int, default=10)
    p.add_argument("--min-acciones", type=int, default=20)
    p.add_argument("--exigir", choices=ETAPAS, nargs="+", default=[])
    args = p.parse_args(argv)
    if min(args.min_prosa, args.min_bytes, args.min_manual, args.min_acciones) < 1:
        p.error("Los mínimos de cobertura tienen que ser positivos")
    try:
        resultado = verificar(args)
    except (OSError, ValueError, UnicodeError, RecursionError, OverflowError) as err:
        print(f"Evidencia no válida: {err}", file=sys.stderr)
        return 2
    print(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False))
    return int(any(resultado["puertas"][e]["bloqueos"] for e in args.exigir))


if __name__ == "__main__":
    raise SystemExit(main())
