"""Evalúa uno o dos checkpoints de Zenith LM en CPU con un JSONL local. No ejecuta acciones."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

IDIOMAS = ("es", "ca", "en")
TIPOS = ("texto", "accion", "manual", "prosa")
LLAMADA = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
PERIODO_MAX_BUCLE = 16
COPIAS_TOKEN = 4
COPIAS_FRASE = 3


def _json_estricto(texto):
    def objeto(pares):
        salida = {}
        for clave, valor in pares:
            if clave in salida:
                raise ValueError(f"Clave JSON duplicada: {clave}")
            salida[clave] = valor
        return salida

    def constante(valor):
        raise ValueError(f"Constante JSON no permitida: {valor}")

    valor = json.loads(texto, object_pairs_hook=objeto, parse_constant=constante)
    # Python admite 1e999 como float infinito incluso sin constantes especiales.
    _canon(valor)
    return valor


def _canon(valor):
    return json.dumps(valor, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _accion_valida(accion):
    return (isinstance(accion, dict) and accion.keys() == {"name", "arguments"}
            and isinstance(accion["name"], str) and bool(accion["name"].strip())
            and isinstance(accion["arguments"], dict))


def leer_casos(ruta: Path):
    datos = ruta.read_bytes()
    casos, ids = [], set()
    for i, linea in enumerate(datos.decode("utf-8").split("\n"), 1):
        if not linea.strip():
            continue
        try:
            caso = _json_estricto(linea)
            if not isinstance(caso, dict):
                raise ValueError("se espera un objeto")
            id_, idioma, tipo, texto = (caso[k] for k in ("id", "idioma", "tipo", "texto"))
            if not isinstance(id_, str) or not id_.strip() or id_ in ids:
                raise ValueError("id vacío o repetido")
            if idioma not in IDIOMAS or tipo not in TIPOS or not isinstance(texto, str) or not texto.strip():
                raise ValueError("idioma, tipo o texto no válido")
            formato = caso.get("formato", "chat" if tipo == "accion" else "completar")
            if formato not in ("completar", "chat") or (tipo == "accion" and formato != "chat"):
                raise ValueError("formato no válido")
            herramientas = caso.get("herramientas", [])
            if (not isinstance(herramientas, list) or not all(isinstance(h, dict) for h in herramientas)
                    or (herramientas and (formato != "chat" or tipo == "prosa"))):
                raise ValueError("herramientas solo se admite como una lista de objetos para chat")
            esperado = caso.get("esperado")
            if tipo == "texto" and (not isinstance(esperado, str) or not esperado.strip()):
                raise ValueError("texto exige un esperado no vacío")
            if tipo == "accion" and not _accion_valida(esperado):
                raise ValueError("accion exige esperado.name y esperado.arguments")
            if tipo in ("manual", "prosa") and "esperado" in caso:
                raise ValueError("manual y prosa no tienen un esperado exacto")
        except (ValueError, KeyError) as error:
            raise ValueError(f"Casos, línea {i}: {error}") from error
        ids.add(id_)
        casos.append({**caso, "formato": formato, "herramientas": herramientas})
    if not casos:
        raise ValueError("El archivo de casos está vacío")
    return casos, hashlib.sha256(datos).hexdigest()


def puntuar(caso, salida):
    """Pruebas exactas de formato/contenido; no puntúan similitud semántica."""
    if caso["tipo"] == "texto":
        def limpiar(s):
            return unicodedata.normalize("NFC", s).strip()
        return limpiar(salida) == limpiar(caso["esperado"])
    if caso["tipo"] == "accion":
        if not (llamada := LLAMADA.fullmatch(salida.strip())):
            return False
        try:
            obtenido = _json_estricto(llamada[1])
            return _accion_valida(obtenido) and _canon(obtenido) == _canon(caso["esperado"])
        except (ValueError, RecursionError):
            return False
    return None


def _bucle_final(cola, max_periodo):
    """Devuelve (periodo, copias, comienzo) de un patrón consecutivo al final.

    Solo examinamos tokens que generó el modelo, nunca el propio prompt.
    Las coincidencias no consecutivas, caracteres parecidos y paráfrasis
    no son un bucle. Es una heurística, no un criterio de calidad.
    """
    for periodo in range(1, min(max_periodo, len(cola) // COPIAS_FRASE) + 1):
        copias = COPIAS_TOKEN if periodo == 1 else COPIAS_FRASE
        largo = periodo * copias
        if largo <= len(cola) and cola[-largo:] == cola[-periodo:] * copias:
            comienzo = len(cola) - largo
            # Si dos copias precedían la racha mínima, tampoco se muestran.
            while comienzo >= periodo and cola[comienzo - periodo:comienzo] == cola[-periodo:]:
                comienzo -= periodo
                copias += 1
            return periodo, copias, comienzo
    return None


def _generar_con_corte(siguiente, prefijo, nuevos, paradas, max_periodo):
    """Voraz, igual que el control hasta el punto en que decide parar."""
    ids, cola = list(prefijo), []
    for paso in range(1, nuevos + 1):
        token = siguiente(ids)
        if token in paradas:
            return cola, {"motivo_parada": "token_de_fin", "pasos_modelo": paso}
        cola.append(token)
        if bucle := _bucle_final(cola, max_periodo):
            periodo, copias, comienzo = bucle
            # No devolvemos una repetición a medio escribir. Dejamos la primera
            # copia y anotamos cuánto se descartó; no añadimos ni cambiamos texto.
            hasta = comienzo + periodo
            return cola[:hasta], {
                "motivo_parada": "bucle", "pasos_modelo": paso,
                "bucle": {"periodo_tokens": periodo, "copias_detectadas": copias,
                          "tokens_descartados": len(cola) - hasta},
            }
        ids.append(token)
    return cola, {"motivo_parada": "limite", "pasos_modelo": nuevos}


def _es_comparable(caso):
    # No modificar respuestas de herramienta, ni siquiera en simulación. El
    # diagnóstico de texto no es una política del ejecutor.
    return caso["tipo"] in ("texto", "manual") and not caso["herramientas"]


def _evaluar(backend, casos, nuevos, contexto, periodo_max=None):
    resultados, totales, aciertos = [], Counter(), Counter()
    pares, excluidos = [], 0
    for caso in casos:
        if caso["tipo"] == "prosa":
            continue
        alternativa = None
        if periodo_max is not None and _es_comparable(caso):
            (salida, detalle), alternativa = backend.generar_comparado(caso, nuevos, periodo_max)
        else:
            salida, detalle = backend.generar(caso, nuevos)
            excluidos += periodo_max is not None
        acierto = puntuar(caso, salida)
        if alternativa is not None:
            pares.append({k: caso[k] for k in ("id", "idioma", "tipo")} |
                         {"voraz": {"salida": salida, "acierto": acierto, **detalle},
                          "con_corte": {**alternativa, "acierto": puntuar(caso, alternativa["salida"])}})
        totales[caso["idioma"], caso["tipo"]] += 1
        aciertos[caso["idioma"], caso["tipo"]] += acierto is True
        resultados.append({k: caso[k] for k in ("id", "idioma", "tipo", "formato", "texto")} |
                          {"salida": salida, "esperado": caso.get("esperado"), "acierto": acierto, **detalle})
    prosa = [(c["idioma"], c["texto"]) for c in casos if c["tipo"] == "prosa"]
    informe = {
        "exactas_y_manuales": [
            {"idioma": idioma, "tipo": tipo, "n": n,
             "aciertos": None if tipo == "manual" else aciertos[idioma, tipo]}
            for (idioma, tipo), n in sorted(totales.items())
        ],
        "prosa_bpb": backend.prosa(prosa, contexto) if prosa else {},
        "ejemplos": resultados,
    }
    if periodo_max is not None:
        exactos = [p for p in pares if p["tipo"] == "texto"]
        resumen = {
            "n_pareados": len(pares),
            "n_excluidos_accion_o_herramientas": excluidos,
            "voraz_al_limite": sum(p["voraz"]["tokens_generados"] == nuevos for p in pares),
            "con_corte_al_limite": sum(p["con_corte"]["motivo_parada"] == "limite" for p in pares),
            "con_corte_cortes_por_bucle": sum(p["con_corte"]["motivo_parada"] == "bucle" for p in pares),
            "n_comparadas_exacto": len(exactos),
        }
        if exactos:
            resumen["mejoran_exacto"] = sum(not p["voraz"]["acierto"] and p["con_corte"]["acierto"] for p in exactos)
            resumen["empeoran_exacto"] = sum(p["voraz"]["acierto"] and not p["con_corte"]["acierto"] for p in exactos)
        informe["diagnostico_decodificacion"] = {
            "metodo": "corte-voraz-por-repeticion-consecutiva-v1",
            "periodo_max": periodo_max, "repeticiones_min_periodo_uno": COPIAS_TOKEN,
            "repeticiones_min_otros": COPIAS_FRASE, "modelo": backend.modelo_info(),
            "pares": pares, "resumen": resumen,
        }
    return informe


def _comparar(antes, despues):
    posterior = {e["id"]: e for e in despues["ejemplos"]}
    filas = []
    for previo in antes["ejemplos"]:
        nuevo = posterior[previo["id"]]
        if previo["acierto"] is not None:
            filas.append({k: previo[k] for k in ("id", "idioma", "tipo")} |
                         {"antes": previo["acierto"], "despues": nuevo["acierto"]})
    a, d = antes["prosa_bpb"], despues["prosa_bpb"]
    return {
        "mejoran_exacto": sum(not f["antes"] and f["despues"] for f in filas),
        "empeoran_exacto": sum(f["antes"] and not f["despues"] for f in filas),
        "n_comparadas_exacto": len(filas),
        "exactas": filas,
        "cambio_bpb_por_idioma": {l: d[l]["bpb"] - a[l]["bpb"] for l in sorted(a.keys() & d.keys())},
    }


def _crear_cargador(ruta_tokenizador, hilos):
    """Deja importar y probar el arnés sin instalar Torch ni cargar un modelo."""
    import torch

    from zenith_bench.lenguaje import bits_por_byte
    from zenith_data.conversaciones import IM_END, IM_START, tokenizar_conversacion
    from .generar import EOS, cargar_modelo, generar
    from .tokenizador import cargar

    torch.set_num_threads(hilos)
    tok = cargar(ruta_tokenizador)

    class Backend:
        def __init__(self, punto):
            self.red = cargar_modelo(punto)
            if self.red.cfg.vocabulario != tok.get_vocab_size():
                raise ValueError("El vocabulario del checkpoint no coincide con el tokenizador")

        def modelo_info(self):
            return {"parametros": sum(p.numel() for p in self.red.parameters()),
                    "contexto": self.red.cfg.contexto,
                    "dtype_parametros": str(next(self.red.parameters()).dtype)}

        def _preparar(self, caso, nuevos):
            if caso["formato"] == "chat":
                prefijo, _ = tokenizar_conversacion(
                    tok, [{"role": "user", "content": caso["texto"]}], caso["herramientas"])
                ids = prefijo.tolist() + [IM_START, *tok.encode("assistant\n").ids]
                paradas = (IM_END, IM_START)
            else:
                ids = tok.encode(caso["texto"]).ids
                paradas = ()
            if not ids or len(ids) + nuevos > self.red.cfg.contexto:
                raise ValueError(f"{caso['id']}: entrada y salida exceden el contexto o no hay entrada")
            return ids, paradas

        def _voraz(self, ids, paradas, nuevos):
            inicio = time.perf_counter()
            cola = generar(self.red, ids, nuevos, 0.0, 1.0, 0, parar_en=paradas)[len(ids):]
            return tok.decode(cola), {
                "tokens_entrada": len(ids), "tokens_generados": len(cola),
                "segundos_generacion_cpu": time.perf_counter() - inicio,
            }

        def generar(self, caso, nuevos):
            ids, paradas = self._preparar(caso, nuevos)
            return self._voraz(ids, paradas, nuevos)

        @torch.no_grad()
        def generar_comparado(self, caso, nuevos, periodo_max):
            ids, paradas = self._preparar(caso, nuevos)
            voraz = self._voraz(ids, paradas, nuevos)

            def siguiente(actual):
                # La misma ruta y el mismo desempate que el voraz de control.
                contexto = torch.tensor([actual[-self.red.cfg.contexto:]])
                return int(self.red(contexto)[0, -1].float().argmax())

            inicio = time.perf_counter()
            cola, diagnostico = _generar_con_corte(siguiente, ids, nuevos, (EOS, *paradas), periodo_max)
            return voraz, {"salida": tok.decode(cola), "tokens_generados": len(cola),
                           "segundos_generacion_cpu": time.perf_counter() - inicio, **diagnostico}

        def prosa(self, textos, contexto):
            return bits_por_byte(self.red, tok, textos, contexto=contexto)

    return Backend


def _huella_esperada(ruta):
    """El cargador del artefacto comprueba esta huella con los bytes de entrada."""
    huella = ruta.with_name(ruta.name + ".sha256").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[a-f0-9]{64}", huella):
        raise ValueError(f"Huella SHA-256 inválida para {ruta.name}")
    return huella


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--antes", type=Path, required=True, help="Checkpoint .pt local")
    parser.add_argument("--despues", type=Path, help="Otro checkpoint local, mismo tokenizador")
    parser.add_argument("--tokenizador", type=Path, required=True)
    parser.add_argument("--casos", type=Path, required=True, help="Lista retenida JSONL local")
    parser.add_argument("--salida", type=Path, required=True, help="Informe JSON (archivo nuevo)")
    parser.add_argument("--nuevos", type=int, default=32, help="Límite de tokens por respuesta (1 a 256)")
    parser.add_argument("--hilos", type=int, default=2)
    parser.add_argument("--contexto-bpb", type=int, default=256, help="Mismo contexto en ambos checkpoints")
    parser.add_argument("--comparar-bucles", "--paired", action="store_true",
                        help="Contrasta el voraz y el corte por bucle con el mismo punto; no altera el control")
    parser.add_argument("--periodo-max-bucle", type=int, default=PERIODO_MAX_BUCLE,
                        help="Longitud máxima del patrón repetido en tokens (1 a 32)")
    args = parser.parse_args(argv)
    if args.comparar_bucles and args.despues is not None:
        parser.error("--comparar-bucles usa un solo checkpoint: quita --despues")
    if not 1 <= args.periodo_max_bucle <= 32:
        parser.error("--periodo-max-bucle debe ser 1..32")
    if not 1 <= args.nuevos <= 256 or not 1 <= args.hilos <= 64 or args.contexto_bpb < 1:
        parser.error("--nuevos debe ser 1..256, --hilos 1..64 y --contexto-bpb positivo")
    try:
        if args.salida.exists() or args.salida.is_symlink():
            raise ValueError("La salida ya existe; elige un archivo nuevo")
        casos, sha_casos = leer_casos(args.casos)
        puntos = {"antes": args.antes}
        if args.despues is not None:
            puntos["despues"] = args.despues
        if not all(p.is_file() for p in (args.tokenizador, *puntos.values())):
            raise ValueError("El tokenizador y los puntos tienen que ser archivos locales existentes")
        sha_tok = _huella_esperada(args.tokenizador)
        huellas = {etapa: _huella_esperada(punto) for etapa, punto in puntos.items()}
        cargar = _crear_cargador(args.tokenizador, args.hilos)
        salida = {"version": 1, "dispositivo": "cpu", "decodificacion": "voraz",
                  "casos_sha256": sha_casos, "tokenizador_sha256": sha_tok,
                  "nuevos": args.nuevos, "hilos": args.hilos, "contexto_bpb": args.contexto_bpb}
        for etapa, punto in puntos.items():
            medicion = _evaluar(cargar(punto), casos, args.nuevos, args.contexto_bpb,
                                args.periodo_max_bucle if args.comparar_bucles else None)
            diagnostico = medicion.pop("diagnostico_decodificacion", None)
            salida[etapa] = {"checkpoint_sha256": huellas[etapa], **medicion}
            if diagnostico is not None:
                salida["diagnostico_decodificacion"] = {"checkpoint_sha256": huellas[etapa], **diagnostico}
        if "despues" in salida:
            salida["comparacion_pareada"] = _comparar(salida["antes"], salida["despues"])
        informe = json.dumps(salida, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with args.salida.open("x", encoding="utf-8") as f:
            f.write(informe)
    except (OSError, ValueError, ImportError) as error:
        print(f"No se pudo evaluar: {error}", file=sys.stderr)
        return 2
    print(f"Informe local: {args.salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
