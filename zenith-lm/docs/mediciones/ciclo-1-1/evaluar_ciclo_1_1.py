"""Evaluación reproducible del Ciclo 1.1: idioma detallado, detector semántico local y rutas normales."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import onnxruntime as ort
import tokenizers

RAIZ_ZENITH = Path(__file__).resolve().parents[3]
RAIZ_ASISTENTE = RAIZ_ZENITH.parent / "assistant"
DIR_CICLO = Path(__file__).resolve().parent
TESTS_ZENITH = RAIZ_ZENITH / "tests"
for ruta in (RAIZ_ZENITH, TESTS_ZENITH, RAIZ_ASISTENTE):
    if str(ruta) not in sys.path:
        sys.path.insert(0, str(ruta))

from test_procedencia import FUENTE  # noqa: E402
from test_zenith_data import CONTROL_FUGAS, PROTEGIDOS  # noqa: E402
from zenith_bench.casos import DATOS, banco  # noqa: E402
from zenith_data.canal import Canal  # noqa: E402
from zenith_data.contaminacion import UMBRAL_SEMANTICO, Detector, Protegido  # noqa: E402
from zenith_data.filtros import analizar_idioma, identificar_idioma  # noqa: E402
from zenith_data.semantico import _ANCLAS_REFERENCIA, codificador_e5_local, verificar_recurso_e5  # noqa: E402
from zenith_data.sintetico import semillas, validar_parafrasis  # noqa: E402
from zenith_lm.tokenizador import entrenar as entrenar_bpe  # noqa: E402

CLASES_IDIOMA = ("es", "ca", "en", "multilingue", "ambiguo", "no_identificable")


def _norm_cmp(texto: str) -> str:
    return " ".join(texto.casefold().split())


def _sha256_archivo(ruta: Path) -> str:
    with ruta.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _validar_independencia(datos_idioma: dict, datos_cont: dict) -> dict:
    fam_id_aj = {x["familia"] for x in datos_idioma["ajuste"]}
    fam_id_ev = {x["familia"] for x in datos_idioma["evaluacion"]}
    if not fam_id_aj.isdisjoint(fam_id_ev):
        raise AssertionError(f"Familias compartidas en idioma: {sorted(fam_id_aj & fam_id_ev)}")

    fam_c_aj = {x["familia"] for x in datos_cont["ajuste"]["casos"]} | {
        x["familia"] for x in datos_cont["ajuste"]["protegidos"]
    }
    fam_c_ev = {x["familia"] for x in datos_cont["evaluacion"]["casos"]} | {
        x["familia"] for x in datos_cont["evaluacion"]["protegidos"]
    }
    if not fam_c_aj.isdisjoint(fam_c_ev):
        raise AssertionError(f"Familias compartidas en contaminación: {sorted(fam_c_aj & fam_c_ev)}")

    referencias = (
        {_norm_cmp(c.texto) for c in banco()}
        | {_norm_cmp(t) for _, t, _ in CONTROL_FUGAS}
        | {_norm_cmp(p.texto) for p in PROTEGIDOS}
        | {_norm_cmp(f) for frases in _ANCLAS_REFERENCIA.values() for f in frases}
    )
    textos_nuevos = (
        [_norm_cmp(x["texto"]) for x in datos_idioma["ajuste"]]
        + [_norm_cmp(x["texto"]) for x in datos_idioma["evaluacion"]]
        + [_norm_cmp(x["texto"]) for x in datos_cont["ajuste"]["protegidos"]]
        + [_norm_cmp(x["texto"]) for x in datos_cont["ajuste"]["casos"]]
        + [_norm_cmp(x["texto"]) for x in datos_cont["evaluacion"]["protegidos"]]
        + [_norm_cmp(x["texto"]) for x in datos_cont["evaluacion"]["casos"]]
    )
    solapes = set(textos_nuevos) & referencias
    if solapes:
        raise AssertionError(f"Solapamiento de textos con referencias: {sorted(solapes)}")

    return {
        "familias_idioma_ajuste": len(fam_id_aj),
        "familias_idioma_evaluacion": len(fam_id_ev),
        "familias_contaminacion_ajuste": len(fam_c_aj),
        "familias_contaminacion_evaluacion": len(fam_c_ev),
        "solapamiento_familias": 0,
        "solapamiento_textos_referencia": 0,
    }


def _clase_predicha(texto: str) -> str:
    res = analizar_idioma(texto)
    return res.idioma if res.estado == "monolingue" and res.idioma is not None else res.estado


def _metricas_multiclase(pares: list[tuple[str, str]], clases: tuple[str, ...]) -> dict:
    matriz = {c: {p: 0 for p in clases} for c in clases}
    for real, pred in pares:
        matriz[real][pred] += 1
    total = len(pares)
    aciertos = sum(matriz[c][c] for c in clases)
    por_clase = {}
    for c in clases:
        tp = matriz[c][c]
        fn = sum(matriz[c][p] for p in clases if p != c)
        fp = sum(matriz[r][c] for r in clases if r != c)
        tn = total - tp - fn - fp
        den_p = tp + fp
        den_c = tp + fn
        den_fp = fp + tn
        por_clase[c] = {
            "total_real": den_c,
            "predichos": den_p,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(tp / den_p, 4) if den_p else None,
            "precision_fraccion": f"{tp}/{den_p}",
            "cobertura": round(tp / den_c, 4) if den_c else None,
            "cobertura_fraccion": f"{tp}/{den_c}",
            "tasa_fp": round(fp / den_fp, 4) if den_fp else None,
            "tasa_fp_fraccion": f"{fp}/{den_fp}",
            "tasa_fn": round(fn / den_c, 4) if den_c else None,
            "tasa_fn_fraccion": f"{fn}/{den_c}",
        }
    return {
        "total": total,
        "aciertos": aciertos,
        "exactitud": round(aciertos / total, 4) if total else None,
        "exactitud_fraccion": f"{aciertos}/{total}",
        "matriz_confusion": matriz,
        "por_clase": por_clase,
    }


def evaluar_idioma(datos_idioma: dict, *, incluir_evaluacion: bool) -> dict:
    t0 = time.perf_counter()
    pares_aj = [(x["clase"], _clase_predicha(x["texto"])) for x in datos_idioma["ajuste"]]
    dt_aj = (time.perf_counter() - t0) * 1000.0
    errores_aj = [
        {"id": x["id"], "real": x["clase"], "pred": pred, "texto": x["texto"], "motivo": analizar_idioma(x["texto"]).motivo}
        for x, (_, pred) in zip(datos_idioma["ajuste"], pares_aj, strict=True)
        if x["clase"] != pred
    ]
    salida = {
        "ajuste": {
            **_metricas_multiclase(pares_aj, CLASES_IDIOMA),
            "latencia_total_ms": round(dt_aj, 2),
            "ms_por_texto": round(dt_aj / len(pares_aj), 4),
            "errores": errores_aj,
        }
    }
    if not incluir_evaluacion:
        return salida

    t1 = time.perf_counter()
    pares_ev = [(x["clase"], _clase_predicha(x["texto"])) for x in datos_idioma["evaluacion"]]
    dt_ev = (time.perf_counter() - t1) * 1000.0
    errores_ev = [
        {"id": x["id"], "real": x["clase"], "pred": pred, "subtipo": x["subtipo"], "motivo": analizar_idioma(x["texto"]).motivo}
        for x, (_, pred) in zip(datos_idioma["evaluacion"], pares_ev, strict=True)
        if x["clase"] != pred
    ]
    salida["evaluacion"] = {
        **_metricas_multiclase(pares_ev, CLASES_IDIOMA),
        "latencia_total_ms": round(dt_ev, 2),
        "ms_por_texto": round(dt_ev / len(pares_ev), 4),
        "errores": errores_ev,
    }

    # Comparativa histórica en los 297 casos paralelos (tras fijar reglas).
    claves = {linea.split("\t", 1)[0] for linea in (DATOS / "paralelas.tsv").read_text(encoding="utf-8").splitlines() if linea}
    paralelos = [c for c in banco() if c.clave in claves]
    matriz_297 = {idioma: {col: 0 for col in CLASES_IDIOMA} for idioma in ("es", "ca", "en")}
    compat_indet = {idioma: 0 for idioma in ("es", "ca", "en")}
    for caso in paralelos:
        pred = _clase_predicha(caso.texto)
        matriz_297[caso.idioma][pred] += 1
        if identificar_idioma(caso.texto)[0] is None:
            compat_indet[caso.idioma] += 1
    total_297 = len(paralelos)
    aciertos_297 = sum(matriz_297[i][i] for i in ("es", "ca", "en"))
    por_idioma_297 = {}
    for idioma in ("es", "ca", "en"):
        tp = matriz_297[idioma][idioma]
        fn = sum(matriz_297[idioma][col] for col in CLASES_IDIOMA if col != idioma)
        fp = sum(matriz_297[otro][idioma] for otro in ("es", "ca", "en") if otro != idioma)
        tn = total_297 - tp - fn - fp
        por_idioma_297[idioma] = {
            "total_real": tp + fn,
            "predichos": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
            "precision_fraccion": f"{tp}/{tp + fp}",
            "cobertura": round(tp / (tp + fn), 4) if (tp + fn) else None,
            "cobertura_fraccion": f"{tp}/{tp + fn}",
            "tasa_fp": round(fp / (fp + tn), 4) if (fp + tn) else None,
            "tasa_fp_fraccion": f"{fp}/{fp + tn}",
            "tasa_fn": round(fn / (tp + fn), 4) if (tp + fn) else None,
            "tasa_fn_fraccion": f"{fn}/{tp + fn}",
            "no_monolingues_compat": compat_indet[idioma],
        }
    salida["historico_297"] = {
        "ciclo_1_aciertos": 108,
        "ciclo_1_total": 297,
        "ciclo_1_exactitud": round(108 / 297, 4),
        "aciertos": aciertos_297,
        "total": total_297,
        "exactitud": round(aciertos_297 / total_297, 4),
        "exactitud_fraccion": f"{aciertos_297}/{total_297}",
        "matriz_confusion": matriz_297,
        "por_idioma": por_idioma_297,
    }
    return salida


def _metricas_binarias(registros: list[dict]) -> dict:
    tp = sum(1 for r in registros if r["es_fuga"] and r["pred"])
    fp = sum(1 for r in registros if not r["es_fuga"] and r["pred"])
    fn = sum(1 for r in registros if r["es_fuga"] and not r["pred"])
    tn = sum(1 for r in registros if not r["es_fuga"] and not r["pred"])
    total = len(registros)
    den_p = tp + fp
    den_c = tp + fn
    den_fp = fp + tn
    prec = tp / den_p if den_p else None
    cob = tp / den_c if den_c else None
    f1 = (2 * prec * cob / (prec + cob)) if prec is not None and cob is not None and (prec + cob) > 0 else 0.0
    f05 = ((1.25 * prec * cob) / (0.25 * prec + cob)) if prec is not None and cob is not None and (0.25 * prec + cob) > 0 else 0.0
    return {
        "total": total,
        "fugas_reales": den_c,
        "limpios_reales": den_fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "matriz_confusion": {
            "fuga_real": {"pred_contaminado": tp, "pred_limpio": fn},
            "limpio_real": {"pred_contaminado": fp, "pred_limpio": tn},
        },
        "precision": round(prec, 4) if prec is not None else None,
        "precision_fraccion": f"{tp}/{den_p}",
        "cobertura": round(cob, 4) if cob is not None else None,
        "cobertura_fraccion": f"{tp}/{den_c}",
        "f1": round(f1, 4),
        "f05": round(f05, 4),
        "tasa_fp": round(fp / den_fp, 4) if den_fp else None,
        "tasa_fp_fraccion": f"{fp}/{den_fp}",
        "tasa_fn": round(fn / den_c, 4) if den_c else None,
        "tasa_fn_fraccion": f"{fn}/{den_c}",
    }


def _evaluar_detector(detector: Detector, casos: list[dict]) -> tuple[dict, list[dict]]:
    registros = []
    t0 = time.perf_counter()
    for c in casos:
        hallazgos = detector.revisar(c["texto"])
        registros.append({
            "id": c["id"],
            "idioma": c["idioma"],
            "subtipo": c["subtipo"],
            "es_fuga": c["es_fuga"],
            "pred": bool(hallazgos),
            "tipo": hallazgos[0].tipo if hallazgos else None,
            "clave": hallazgos[0].clave if hallazgos else None,
            "puntuacion": hallazgos[0].puntuacion if hallazgos else None,
        })
    dt_ms = (time.perf_counter() - t0) * 1000.0
    por_idioma = {
        idioma: _metricas_binarias([r for r in registros if r["idioma"] == idioma])
        for idioma in ("es", "ca", "en")
    }
    subtipos = {}
    for sub in sorted({r["subtipo"] for r in registros}):
        grupo = [r for r in registros if r["subtipo"] == sub]
        detectados = sum(1 for r in grupo if r["pred"])
        subtipos[sub] = {
            "total": len(grupo),
            "es_fuga": grupo[0]["es_fuga"],
            "detectados": detectados,
            "fraccion": f"{detectados}/{len(grupo)}",
            "tipos_hallazgo": dict(Counter(r["tipo"] or "ninguno" for r in grupo)),
        }
    resumen = {
        "global": _metricas_binarias(registros),
        "por_idioma": por_idioma,
        "por_subtipo": subtipos,
        "latencia_total_ms": round(dt_ms, 2),
        "ms_por_texto": round(dt_ms / len(casos), 3),
        "tipos_hallazgo": dict(Counter(r["tipo"] or "ninguno" for r in registros)),
    }
    return resumen, registros


def _barrido_umbral_ajuste(protegidos: list[Protegido], casos: list[dict], codificador) -> list[dict]:
    # Medimos puntuación máxima semántica por caso cuando la capa léxica no lo ha capturado.
    det_base = Detector(protegidos, gramas=True, semantico=True, codificador=codificador, umbral_semantico=-1.0)
    puntuaciones = []
    for c in casos:
        hallazgos = det_base.revisar(c["texto"])
        lex_hit = any(h.tipo != "semantica" for h in hallazgos)
        max_sem = max((h.puntuacion for h in hallazgos if h.tipo == "semantica"), default=0.0)
        puntuaciones.append({"idioma": c["idioma"], "es_fuga": c["es_fuga"], "lex": lex_hit, "sem": max_sem})

    tabla = []
    umbrales = sorted({round(k / 100.0, 2) for k in range(36, 74, 2)} | {round(k / 100.0, 2) for k in range(40, 57)})
    for umbral in umbrales:
        regs = [
            {"es_fuga": p["es_fuga"], "pred": p["lex"] or (p["sem"] >= umbral)}
            for p in puntuaciones
        ]
        m = _metricas_binarias(regs)
        tabla.append({
            "umbral": umbral,
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tn": m["tn"],
            "precision": m["precision"],
            "cobertura": m["cobertura"],
            "f1": m["f1"],
            "f05": m["f05"],
        })
    return tabla


def _verificar_rutas_normales() -> dict:
    # 1) Semillas sintéticas frente a Detector.desde_banco()
    det_banco = Detector.desde_banco()
    sems = semillas()
    rechazos_semillas = {}
    for s in sems:
        motivo = validar_parafrasis(s, s.solicitud, det_banco)
        if motivo is not None:
            rechazos_semillas[s.familia + "/" + s.idioma] = motivo

    # 2) Canal de extremo a extremo con casos limpios ES/CA/EN, multilingüe, ambiguo, no identificable,
    #    idioma discrepante, fuga léxica y fuga semántica (traducción sin cognados de banco()).
    caso_banco = next(c for c in banco() if c.clave == "dificil-001" and c.idioma == "es")
    caso_ca = next(c for c in banco() if c.clave == "dificil-001" and c.idioma == "ca")
    docs = [
        {"id": "ok-es", "texto": "Necesitamos ajustar los tornillos del estante antes de colocar todos los libros nuevos del despacho."},
        {"id": "ok-ca", "texto": "Necessitem estrènyer tots els cargols del prestatge abans de col·locar els llibres nous del despatx."},
        {"id": "ok-en", "texto": "We need to tighten every shelf screw before placing the heavy reference books inside the office."},
        {"id": "multi", "texto": "Ajusta los tornillos del estante. Afterward tighten the lower metal brackets carefully."},
        {"id": "ambig", "texto": "Activa la carpeta de música, la pantalla de casa, la ruta del sistema, la foto normal."},
        {"id": "no-id-fr", "texto": "Aujourd'hui nous allons préparer la soupe aux légumes frais dans la grande cuisine."},
        {"id": "no-id-nonlat", "texto": "Сегодня утром мы тщательно проверили все шкафы, книги и полки в мастерской."},
        {"id": "fuga-lexica", "texto": caso_banco.texto + " Además revisa los cuadernos en la mesa del estudio."},
        {"id": "fuga-semantica", "texto": "Disminueix la lluminositat de la pantalla perquè em fan mal els ulls. Posa les ulleres sobre la taula."},
    ]
    with TemporaryDirectory() as d:
        raiz = Path(d)
        tok = raiz / "tok.json"
        entrenar_bpe((doc["texto"] for doc in docs), tok, 384)
        canal = Canal(raiz / "canal", tok, det_banco, tam_fragmento=1, pct_validacion=0)
        canal.procesar(dict(FUENTE, id="ruta-normal-c11"), docs, "preentrenamiento")
        informe = canal.informe()
        filas = {
            doc: {"estado": estado, "motivo": motivo, "idioma": idioma}
            for doc, estado, motivo, idioma in canal.db.execute("SELECT doc, estado, motivo, idioma FROM docs ORDER BY doc")
        }
        canal.cerrar()

    return {
        "semillas_total": len(sems),
        "semillas_rechazadas": len(rechazos_semillas),
        "semillas_detalle_rechazos": rechazos_semillas,
        "canal_documentos": filas,
        "canal_informe": informe,
    }


def evaluar_contaminacion(datos_cont: dict, codificador, *, incluir_evaluacion: bool) -> dict:
    prot_aj = [Protegido(p["clave"], p["idioma"], p["texto"]) for p in datos_cont["ajuste"]["protegidos"]]
    casos_aj = datos_cont["ajuste"]["casos"]
    barrido = _barrido_umbral_ajuste(prot_aj, casos_aj, codificador)
    det_aj_lex = Detector(prot_aj, gramas=True, semantico=False)
    det_aj_sem = Detector(prot_aj, gramas=True, semantico=True, codificador=codificador)
    res_aj_lex, _ = _evaluar_detector(det_aj_lex, casos_aj)
    res_aj_sem, _ = _evaluar_detector(det_aj_sem, casos_aj)

    salida = {
        "umbral_semantico_fijado": UMBRAL_SEMANTICO,
        "ajuste": {
            "barrido_umbral": barrido,
            "solo_lexico": res_aj_lex,
            "lexico_y_semantico": res_aj_sem,
        },
    }
    if not incluir_evaluacion:
        return salida

    prot_ev = [Protegido(p["clave"], p["idioma"], p["texto"]) for p in datos_cont["evaluacion"]["protegidos"]]
    casos_ev = datos_cont["evaluacion"]["casos"]
    det_ev_lex = Detector(prot_ev, gramas=True, semantico=False)
    det_ev_sem = Detector(prot_ev, gramas=True, semantico=True, codificador=codificador)
    res_ev_lex, regs_ev_lex = _evaluar_detector(det_ev_lex, casos_ev)
    res_ev_sem, regs_ev_sem = _evaluar_detector(det_ev_sem, casos_ev)
    fallos_ev = [
        {**r, "texto": c["texto"]}
        for r, c in zip(regs_ev_sem, casos_ev, strict=True)
        if r["pred"] != r["es_fuga"]
    ]

    # Comparativa histórica en CONTROL_FUGAS (Ciclo 0 vs Ciclo 1 vs Ciclo 1.1).
    det_c0 = Detector(PROTEGIDOS, gramas=False, semantico=False)
    det_c1 = Detector(PROTEGIDOS, gramas=True, semantico=False)
    det_c11 = Detector(PROTEGIDOS, gramas=True, semantico=True, codificador=codificador)
    controles = []
    for tipo, texto, fuga in CONTROL_FUGAS:
        h_c11 = det_c11.revisar(texto)
        controles.append({
            "tipo": tipo,
            "fuga": fuga,
            "ciclo_0": det_c0.contaminado(texto),
            "ciclo_1": det_c1.contaminado(texto),
            "ciclo_1_1": bool(h_c11),
            "hallazgo_c11": {"tipo": h_c11[0].tipo, "clave": h_c11[0].clave, "puntuacion": h_c11[0].puntuacion} if h_c11 else None,
        })

    salida["evaluacion"] = {
        "solo_lexico": res_ev_lex,
        "lexico_y_semantico": res_ev_sem,
        "errores_lexico_y_semantico": fallos_ev,
    }
    salida["historico_control_fugas"] = controles
    salida["rutas_normales"] = _verificar_rutas_normales()
    return salida


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solo-ajuste", action="store_true", help="Evalúa únicamente el conjunto de ajuste y el barrido de umbral.")
    parser.add_argument("--out", type=Path, help="Ruta opcional para guardar el JSON completo.")
    args = parser.parse_args()

    ruta_idioma = DIR_CICLO / "conjuntos_idioma.json"
    ruta_cont = DIR_CICLO / "conjuntos_contaminacion.json"
    datos_idioma = json.loads(ruta_idioma.read_text(encoding="utf-8"))
    datos_cont = json.loads(ruta_cont.read_text(encoding="utf-8"))
    independencia = _validar_independencia(datos_idioma, datos_cont)

    procedencia_e5 = verificar_recurso_e5()
    codificador = codificador_e5_local()

    # Medir latencia sin caché caliente de textos nuevos.
    resultado = {
        "entorno": {
            "onnxruntime": ort.__version__,
            "tokenizers": tokenizers.__version__,
            "proveedores_ort": ort.get_available_providers(),
            "recurso_e5": procedencia_e5,
            "conjuntos_sha256": {
                "conjuntos_idioma.json": _sha256_archivo(ruta_idioma),
                "conjuntos_contaminacion.json": _sha256_archivo(ruta_cont),
            },
        },
        "independencia": independencia,
        "idioma": evaluar_idioma(datos_idioma, incluir_evaluacion=not args.solo_ajuste),
        "contaminacion": evaluar_contaminacion(datos_cont, codificador, incluir_evaluacion=not args.solo_ajuste),
    }

    texto_json = json.dumps(resultado, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(texto_json, encoding="utf-8")
    else:
        print(texto_json)


if __name__ == "__main__":
    main()
