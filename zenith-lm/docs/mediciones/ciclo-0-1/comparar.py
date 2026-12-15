"""Compara Aster 0.1.0 con Zenith Inference 0.2.1 a partir de los JSONL de medir_motor.py, sin volver a medir.

Para estabilidad y fidelidad usa las mismas historias en las dos versiones (semillas 1–20, referencia ×5, estrés ×3)
y, aparte, el total de Zenith Inference (100 explícitas, 50 automáticas). Un dato semántico «perdido» se separa en
pérdida real y cambio de forma («diez» → «10»): la métrica busca la cadena literal y no sabe de cifras.
Escribe comparacion.json junto a este archivo.
"""

import json
import re
import statistics
from pathlib import Path

AQUI = Path(__file__).resolve().parent
VERSIONES = {"aster-0.1.0": AQUI / "linea-base/motor-0.1.0", "zenith-inference-0.2.1": AQUI / "zenith-inference-0.2.1"}
RENDIMIENTO = {"aster-0.1.0": AQUI / "linea-base/motor-0.1.0-performance",
               "zenith-inference-0.2.1": AQUI / "zenith-inference-0.2.1"}
NUMEROS = {"una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9,
           "diez": 10, "once": 11, "doce": 12, "one": 1, "two": 2, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
           "twelve": 12, "vuit": 8, "nou": 9, "deu": 10, "onze": 11, "dotze": 12}


def filas(carpeta, fase, hasta=None):
    ruta = carpeta / f"{fase}.jsonl"
    if not ruta.exists():
        return []
    todas = [json.loads(linea) for linea in ruta.read_text().splitlines() if linea.strip()]
    if hasta is not None:
        todas = [f for f in todas if int(f["clave"].split("-")[1]) <= hasta]
    return todas


def percentil(valores, p):
    valores = sorted(valores)
    return valores[min(len(valores) - 1, round(p * (len(valores) - 1)))] if valores else None


def solo_forma(dato, resumen):
    palabra = dato.split()[-1].lower()
    return palabra in NUMEROS and re.search(rf"\b{NUMEROS[palabra]}\b", resumen or "") is not None


def resumir(lista):
    evaluaciones = [(f["evaluacion"], f.get("resumen")) for f in lista if f.get("evaluacion")]
    semanticos = [(d, r) for e, r in evaluaciones for d in e["semanticos_perdidos"]]
    segundos = [f["segundos"] for f in lista if f.get("segundos")]
    reducciones = [(f.get("tokens_after") or f.get("tokens_motor_despues")) / (f.get("tokens_before") or f.get("tokens_motor_antes"))
                   for f in lista if f["clasificacion"].startswith("exito")
                   and (f.get("tokens_after") or f.get("tokens_motor_despues"))]
    llamadas = [f["summary_calls"] for f in lista if f.get("summary_calls") is not None]
    clases = {}
    for f in lista:
        clases[f["clasificacion"]] = clases.get(f["clasificacion"], 0) + 1
    return {
        "n": len(lista), "clasificacion": clases,
        "criticos_perdidos": sum(len(e["criticos_perdidos"]) for e, _ in evaluaciones),
        "ejecuciones_con_criticos_perdidos": sum(bool(e["criticos_perdidos"]) for e, _ in evaluaciones),
        "herramientas_rotas": sum(not e["herramientas_intactas"] for e, _ in evaluaciones),
        "controles_en_resumen": sum(e["controles_en_resumen"] for e, _ in evaluaciones),
        "semanticos_marcados": len(semanticos),
        "semanticos_reales": sum(not solo_forma(d, r) for d, r in semanticos),
        "http_503": sum("503" in json.dumps(f.get("error")) for f in lista),
        "segundos_p50": percentil(segundos, 0.5), "segundos_p95": percentil(segundos, 0.95),
        "reduccion_mediana": round(statistics.median(reducciones), 3) if reducciones else None,
        "llamadas_resumen_mediana": statistics.median(llamadas) if llamadas else None,
        # El estrés solo exige la clave OLIVA para clasificarse como éxito; los pares sede/páginas dicen cuánto
        # del historial denso sobrevivió a un «éxito».
        "hechos_densos": [f["hechos_densos_conservados"] for f in lista if f.get("hechos_densos_conservados")],
    }


def rendimiento(carpeta):
    for ruta in sorted(carpeta.glob("instancia-*.json")):
        datos = json.loads(ruta.read_text())
        if "rendimiento" in datos:
            r = datos["rendimiento"]
            return {"perfil_energia": datos["inicio"]["perfil_energia"], "temperatura_inicio_c": datos["inicio"]["x86_pkg_temp_c"],
                    "sha256_binario": datos["sha256"]["binario"], "arranque_s": datos["arranque_s"], "carga_s": datos["carga_s"],
                    "tokens_s_p50": r["tokens_s"]["p50"], "primer_token_s_p50": r["primer_token_s"]["p50"],
                    "chat_corto_s": {k: r["chat_corto_s"][k] for k in ("p50", "p95", "p99")},
                    "orden_agente_s": {k: r["orden_agente_s"][k] for k in ("p50", "p95", "p99")},
                    "rss_motor": r["memoria_motor"], "supervisor_kib": r["memoria_supervisor_kib"],
                    "gtt_bytes": r["drm"][0]["drm-total-gtt"],
                    "reposo_cambios_contexto_60s": r["reposo_cambios_contexto_60s"]}
    return None


def main():
    salida = {"comparable": {}, "zenith_inference_total": {}, "rendimiento": {}}
    for nombre, carpeta in VERSIONES.items():
        salida["comparable"][nombre] = {
            "explicita_1_20": resumir(filas(carpeta, "explicita", 20)),
            "automatica_1_20": resumir(filas(carpeta, "automatica", 20)),
            "referencia_x5": resumir(filas(carpeta, "referencia")),
            "estres_x3": resumir(filas(carpeta, "estres")),
        }
    carpeta = VERSIONES["zenith-inference-0.2.1"]
    for fase in ("explicita", "automatica", "cancelacion"):
        salida["zenith_inference_total"][fase] = resumir(filas(carpeta, fase))
    salida["zenith_inference_total"]["cancelacion_estados"] = [
        f["estado_tras_corte"] for f in filas(carpeta, "cancelacion")]
    for nombre, carpeta in RENDIMIENTO.items():
        salida["rendimiento"][nombre] = rendimiento(carpeta)
    (AQUI / "comparacion.json").write_text(json.dumps(salida, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(salida, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
