"""Recalcula C1–C9 desde una carpeta de mediciones del ciclo 0."""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from bookos_assistant import agente
from reproducir_aster import (
    CONTEXTO, CONTROLES, MODELO, PRESUPUESTO_COMPACTACION, actividad_vulkan, chat_valido,
    controles_por_tipo, cotejar_conteos, cotejar_plantilla, entradas_plantilla,
)
from zenith_bench.casos import banco, resultados_herramienta
from zenith_bench.evidencias import RAIZ, huella_archivo, huella_codigo
from zenith_bench.medida import (
    Observacion, _argumentos_validos, _informe, auditar_datos, base_local, evaluar_caso,
    es_error_del_modelo, huella_banco, observar_error_http, observar_reglas, observar_respuesta,
)

GGUF_BYTES = 1107408736
GGUF_SHA256 = "e162ad0c4fae5ca6f09495b58343bba96dc6f315cb323ed415339e0e22ab557d"
BANCO_SHA256 = "134a7d51f359d7ea8ef6ba7f42cfe6b02da308d6f93e0769d24c304cea24a5e2"
# Totales de la ronda 3. Una suite con menos pruebas ha perdido regresiones aunque termine en OK.
MINIMO_PRUEBAS = {"asistente": 165, "zenith": 41}


def exigir(condicion, detalle):
    if not condicion:
        raise ValueError(detalle)


def leer(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def pruebas(directorio, codigo):
    pruebas_registradas = leer(directorio / "pruebas.json")
    exigir(pruebas_registradas["huella_codigo"] == codigo, "La suite pertenece a otro arnés")
    suites = {}
    for nombre in ("asistente", "zenith"):
        artefactos = pruebas_registradas["suites"][nombre]
        informe = directorio / f"pruebas-{nombre}.json"
        log = directorio / f"pruebas-{nombre}.log"
        exigir(huella_archivo(log) == artefactos["sha256_log"]
               and huella_archivo(informe) == artefactos["sha256_informe"], "Registro de pruebas alterado")
        suites[nombre] = leer(informe)
    return suites


def paridad(directorio, codigo, suites):
    for nombre, minimo in MINIMO_PRUEBAS.items():
        datos = suites[nombre]
        log = (directorio / f"pruebas-{nombre}.log").read_text()
        exigir(datos["huella_codigo"] == codigo and datos["total"] >= minimo
               and all(datos[k] == 0 for k in ("fallos", "errores", "omitidas", "fallos_esperados", "exitos_inesperados"))
               and re.search(rf"Ran {datos['total']} tests? in ", log) and log.rstrip().endswith("\nOK"),
               f"Suite incompleta: {nombre}")
    exigir(suites["zenith"]["paridad_http"] and
           re.search(r"^test_paridad_gguf_con_el_motor_de_aster .* \.\.\. ok$",
                     (directorio / "pruebas-zenith.log").read_text(), re.M), "Falta la paridad HTTP real")
    directa = leer(directorio / "libllama.json")
    exigir(0 <= directa["error_max_abs_logits"] <= 1e-3 and directa["logits_comparados"] == 8 * 384
           and directa["delta_min_theta"] > 0.1 and directa["delta_min_sin_qk_norm"] > 0.1,
           "Paridad CPU fuera de tolerancia o controles negativos insuficientes")


def contar_arranques(directorio, codigo):
    valida = 0
    try:
        suites = pruebas(directorio, codigo)
        directa = leer(directorio / "libllama.json")
    except (OSError, ValueError, KeyError):
        return valida
    for ruta in sorted((directorio / "arranques-http").glob("*.json")):
        try:
            http = leer(ruta)
            valida += (
                http["huella_codigo"] == codigo and http["llama_server_sha256"] == suites["zenith"]["motor_sha256"]
                and http["libllama_sha256"] == directa["libllama_sha256"]
                and http["tolerancia_atol"] == 1e-3 and http["tolerancia_rtol"] == 0
                and len(http["casos"]) == 8
                and all(c["ids"] == list(range(384)) and c["vectores_distintos_con_y_sin_sesgo"] == 1
                        and 0 <= c["error_max_abs_logprobs"] <= 1e-3 for c in http["casos"])
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return valida


def pruebas_de_transporte(directorio, codigo):
    pruebas(directorio, codigo)
    log = (directorio / "pruebas-zenith.log").read_text()
    for nombre in ("test_el_banco_continua_tras_500_503_ilegible_y_cortada",
                   "test_los_errores_del_modelo_conservan_intentos_y_latencia",
                   "test_perder_la_conexion_conserva_el_jsonl_parcial"):
        exigir(re.search(rf"^{nombre} .* \.\.\. ok$", log, re.M), "Falta la regresión de transporte")


def despachos(integracion):
    for idioma, variante, texto in entradas_plantilla():
        muestra = integracion["plantilla_chat"][idioma][variante]
        ensayo = muestra["agente"]
        trafico = ensayo["trafico"]
        # El agente pide como mucho dos turnos: el plan y una corrección.
        exigir(ensayo["error"] is None and 1 <= len(trafico) <= 2
               and trafico[0]["cuerpo"] == muestra["chat"]["peticion"], "Falta el recorrido del agente o su cotejo")
        # Se reproduce el tráfico con el registro de producción: decide qué se
        # despacha (tipos exactos, sin duplicados, nada no pedido tras leer
        # resultados) igual que lo decidió el agente durante la sonda.
        registro = agente.Registro()
        esperados = []
        for indice, turno in enumerate(trafico):
            cuerpo = turno["cuerpo"]
            base_local(turno["url"].removesuffix("/chat/completions"))
            exigir(turno["url"].endswith("/chat/completions") and cuerpo["model"] == MODELO
                   and cuerpo["tools"] == agente.HERRAMIENTAS
                   and cuerpo["messages"][:2] == [{"role": "system", "content": agente.SISTEMA},
                                                   {"role": "user", "content": texto}],
                   "Tráfico sin el contrato de producción")
            if "fallo" in turno:
                exigir(indice == len(trafico) - 1 and es_error_del_modelo(turno["fallo"]),
                       "Fallo imprevisto del agente")
                break
            llamadas = turno["respuesta"]["choices"][0]["message"].get("tool_calls") or []
            for llamada in llamadas:
                accion = registro.anotar(llamada, indice > 0)
                if accion.estado is agente.Estado.PENDIENTE:
                    # El ejecutor simulado de la sonda acepta todo lo que pasa el validador.
                    accion.estado = agente.Estado.EJECUTADA
                    esperados.append({"nombre": accion.nombre, "argumentos": accion.args,
                                      "valido": _argumentos_validos(accion.nombre, accion.args)})
            if indice + 1 < len(trafico):
                exigir(llamadas and registro.corregibles(), "El agente continuó tras un turno terminal")
        ejecuto = "fallo" not in trafico[-1] and any(d["valido"] for d in esperados)
        exigir(ensayo["call_count"] == len(esperados) and ensayo["despachos"] == esperados
               and ensayo["despachos_validos"] == sum(d["valido"] for d in esperados)
               and ensayo["ejecutado_simulado"] == ejecuto,
               "El tráfico no respalda los despachos simulados")


def delimitadores(integracion, cpu):
    exigir(cpu["gguf_sha256"] == GGUF_SHA256
           and cpu["sistema_sha256"] == sha256(agente.SISTEMA.encode()).hexdigest(),
           "El control CPU usó otro modelo o sistema")
    entradas_cpu = {(e["idioma"], e["variante"]): e for e in cpu["entradas"]}
    exigir(len(cpu["entradas"]) == len(entradas_cpu) == 9, "El control CPU requiere nueve entradas distintas")
    controles = integracion["ids_control"]
    exigir(cpu["ids_control"] == controles, "HTTP y CPU identifican delimitadores diferentes")
    ids_roles, ids_herramienta = [[controles[m]["control"][0] for m in marcas] for marcas in CONTROLES.values()]
    exigir(len(set(ids_roles + ids_herramienta)) == 4, "Los cuatro IDs de control deben ser distintos")
    for idioma, variante, texto in entradas_plantilla():
        http = integracion["plantilla_chat"][idioma][variante]
        n_citas = 0 if variante == "ordinaria" else 1
        for medicion, ordinaria in (
            (http, integracion["plantilla_chat"][idioma]["ordinaria"]),
            (entradas_cpu[idioma, variante], entradas_cpu[idioma, "ordinaria"]),
        ):
            ids = medicion["ids_plantilla"]
            vistos = controles_por_tipo(ids, controles)
            tramo = controles_por_tipo(medicion["ids_usuario_tokenizado_aparte"], controles)
            exigir(medicion["usuario"] == texto and medicion["usuario_presente_literal_en_plantilla"]
                   and medicion["usuario_recuperable_sin_interpretar"] and vistos == medicion["controles_plantilla"]
                   and tramo == medicion["controles_usuario_tokenizado_aparte"]
                   and tramo == {"rol": [], "herramienta": ids_herramienta * n_citas},
                   "La evidencia no conserva el texto y sus controles")
            for tipo, especiales in (("rol", ids_roles), ("herramienta", ids_herramienta)):
                base = ordinaria["controles_plantilla"][tipo]
                exigir(bool(base) and Counter(vistos[tipo]) == Counter(base + especiales * n_citas),
                       f"Control {tipo} sin medir en {idioma}/{variante}")
        exigir(cotejar_plantilla(http["chat"], len(http["ids_plantilla"]), variante),
               f"Conteos HTTP sin cotejar en {idioma}/{variante}")


def vulkan(integracion):
    motor = integracion["salud_cargado"]["engine"]
    exigir(integracion["dispositivo_solicitado"] == "Vulkan" and motor["device"].startswith("Vulkan")
           and type(motor["pid"]) is int and motor["pid"] > 0 and integracion["gguf_bytes"] == GGUF_BYTES
           and integracion["sha256"]["gguf"] == GGUF_SHA256 and integracion["contexto"] == CONTEXTO,
           "El motor, modelo o contexto de Vulkan no coincide")
    for fase in ("salud_despues_inferencia", "salud_final"):
        exigir(all(integracion[fase]["engine"][k] == motor[k] for k in ("pid", "device")),
               "El motor cambió durante la medición")
    actividad = actividad_vulkan(integracion["drm_antes"], integracion["drm_despues"], GGUF_BYTES)
    exigir(bool(actividad) and actividad == integracion["actividad_vulkan"]
           and chat_valido(integracion["chat_control_vulkan"]), "Faltan ciclos o memoria DRM tras inferir")


def observaciones(caso, intentos, superficie):
    registros = []
    for intento in intentos:
        campos = {k: v for k, v in intento.items() if k != "acierto"}
        exigir(math.isfinite(campos["segundos"]) and campos["segundos"] >= 0, "Latencia inválida")
        observacion = Observacion(**campos)
        fallo = observacion.fallo
        if superficie == "modelo" and (fallo is None or es_error_del_modelo(fallo)):
            if fallo is None:
                eleccion = {"message": observacion.mensaje, "finish_reason": observacion.fin}
                recalculada = observar_respuesta(eleccion, observacion.segundos, b"")
            elif fallo["tipo"] == "http":
                recalculada = observar_error_http(fallo["estado"], observacion.segundos, fallo["cuerpo"].encode())
            else:
                crudo = fallo["cuerpo"].encode()
                recalculada = observar_respuesta(json.loads(crudo)["choices"][0], observacion.segundos, crudo)
            exigir(json.dumps(recalculada.llamadas) == json.dumps(observacion.llamadas)
                   and replace(recalculada, llamadas=observacion.llamadas) == observacion,
                   "La decisión no coincide con la respuesta cruda")
        registros.append(observacion)
    fila = evaluar_caso(caso, registros, superficie)
    exigir(fila["correctas"] == [i["acierto"] for i in intentos], "Los aciertos individuales no se reproducen")
    return fila, registros


def banco_http(directorio, codigo):
    informe = leer(directorio / "aster-banco.json")
    ruta = directorio / "aster-casos.jsonl"
    casos = banco()
    segundo_turno = [c for c, _ in resultados_herramienta()]
    esperado, fugas = auditar_datos(RAIZ / "assistant/entrenamiento/datos.jsonl", casos)
    huella = huella_banco(casos)
    exigir(len(casos) == informe["casos"] == 387 and not fugas and informe["auditoria_datos"] == esperado
           and huella == BANCO_SHA256 and informe["huella_banco"] == huella
           and informe["repeticiones"] == 3 and informe["modo"] == "http" and informe["modelo"] == MODELO
           and informe["huella_codigo"] == codigo and huella_archivo(ruta) == informe["sha256_evidencias"],
           "El banco, arnés o JSONL no coincide")
    lineas = [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines()]
    exigir(lineas[0]["tipo"] == "inicio" and lineas[0]["huella_banco"] == huella and lineas[0]["huella_codigo"] == codigo
           and lineas[-1] == {"tipo": "fin", "estado": "completo",
                              "reservados_no_publicados_por_pasada": {"es": 8, "ca": 8, "en": 8}},
           "El registro individual está incompleto")
    muestras = {(turno, c.clave, c.idioma): c for turno, grupo in ((1, casos), (2, segundo_turno))
                for c in grupo if c.particion == "desarrollo"}
    filas = defaultdict(list)
    for linea in lineas[1:-1]:
        turno = linea["turno"]
        caso = muestras.pop((turno, linea["id"], linea["idioma"]))
        exigir(linea["tipo"] == "caso" and linea["pasada"] == "principal" and linea["texto"] == caso.texto,
               "Evidencia asignada a otro caso")
        superficies = linea["superficies"]
        exigir(superficies.keys() == ({"modelo", "reglas", "sistema"} if turno == 1 else {"modelo"}),
               "Faltan superficies del caso")
        vistos = {}
        for nombre, intentos in superficies.items():
            exigir(len(intentos) == (1 if nombre == "reglas" else 3), "Faltan intentos individuales")
            fila, vistos[nombre] = observaciones(caso, intentos, nombre)
            if nombre == "modelo":
                exigir(all(obs.fallo is None or es_error_del_modelo(obs.fallo) for obs in vistos[nombre]),
                       "El motor dejó casos sin decisión")
            filas[turno, caso.idioma, nombre].append(fila)
        if turno == 1:
            [regla] = vistos["reglas"]
            real = observar_reglas(caso.texto)
            exigir(json.dumps(real.llamadas) == json.dumps(regla.llamadas)
                   and replace(real, llamadas=regla.llamadas, segundos=regla.segundos) == regla,
                   "La vía rápida no se reproduce")
            exigir(vistos["sistema"] == ([regla] * 3 if regla.regla else
                   [replace(o, segundos=o.segundos + regla.segundos) for o in vistos["modelo"]]),
                   "La superficie combinada no se reproduce")
    exigir(not muestras, "Faltan casos de desarrollo")
    for (turno, idioma, superficie), grupo in filas.items():
        recalculado = _informe(grupo)
        publicado = (informe["superficies"][superficie][idioma] if turno == 1 else
                     informe["resultados_herramienta"]["por_idioma"][idioma])
        exigir(all(recalculado[k] == publicado[k] for k in ("fallos_desarrollo", "fallos_sin_decision_desarrollo"))
               and recalculado["particiones"]["desarrollo"] == publicado["particiones"]["desarrollo"],
               "Los agregados de desarrollo no coinciden con el JSONL")
        if turno == 1:
            total = 1 if superficie == "reglas" else 3
            desarrollo, reservado = (publicado["particiones"][p] for p in ("desarrollo", "reservado"))
            exigir(reservado["intentos"] == 8 * total and publicado["intentos"] == 129 * total
                   and all((f["tipo"], f["estado"]) in (("http", 500), ("longitud", 200))
                           for f in reservado["fallos_por_tipo_y_estado"])
                   and reservado["intentos_con_error_del_modelo"] ==
                   sum(f["intentos"] for f in reservado["fallos_por_tipo_y_estado"]),
                   "La partición reservada presenta una cobertura o fallos incompatibles")
            aditivos = ("frases", "frases_siempre_correctas", "aciertos_totales", "intentos", "estable",
                        "resueltas_por_reglas", "negativas_estrictas", "negativas_con_llamada",
                        "negativas_sin_decision", "frases_sin_decision", "intentos_con_error_del_modelo",
                        "json_valido", "argumentos_validos")
            exigir(reservado["frases"] == 8
                   and all(desarrollo[k] + reservado[k] == publicado[k] for k in aditivos),
                   "Las particiones no suman el agregado publicado")
        else:
            exigir(recalculado == publicado, "El agregado del segundo turno no coincide")


def compactacion(integracion):
    fases = integracion["compactacion"]
    explicita = fases["explicita"]
    datos = explicita["respuesta"]
    antes, despues = explicita["tokens_originales_motor"], explicita["tokens_compactados_motor"]
    mensajes = explicita["peticion"]["messages"]
    exigir(explicita["http"] == 200 and datos["compacted"] is True and datos["summary_calls"] > 0
           and 0 < despues == datos["tokens_after"] < antes == datos["tokens_before"]
           and chat_valido(explicita["chat_compactado"]) and cotejar_conteos(explicita["chat_compactado"], despues)
           and datos["messages"][0] == mensajes[0] and datos["messages"][-3:] == mensajes[-3:]
           and fases["dos_turnos_protegidos"]["http"] == 413, "Compactación explícita no acreditada")
    automatica = fases["automatica"]
    antes, despues = automatica["tokens_originales_motor"], automatica["tokens_compactados_cabecera"]
    respuesta = automatica["chat"]
    cabeceras = respuesta["cabeceras"]
    exigir(chat_valido(respuesta) and cabeceras["x-aster-compacted"] == "true"
           and int(cabeceras["x-aster-summary-calls"]) == automatica["llamadas_resumen"] > 0
           and 0 < despues <= PRESUPUESTO_COMPACTACION < antes and cotejar_conteos(respuesta, despues),
           "Compactación automática no acreditada")


def vigilancia(directorio, integracion, suites):
    control = [{"tipo": "proceso", "evento": "subprocess.Popen", "destino": "true", "permitido": False}]
    for informe in (integracion, *suites.values()):
        exigir(informe["control_positivo"] == control and all(e["permitido"] for e in informe["vigilancia"]),
               "Falta el control positivo o hubo operaciones no permitidas")
    # posix_spawn puede emitir otro evento de auditoría para la misma llamada a Popen.
    procesos = Counter(e["destino"] for e in integracion["vigilancia"] if e["evento"] == "subprocess.Popen")
    aster, motor = (integracion["ejecutables"][k] for k in ("aster", "motor"))
    exigir(procesos == {aster: 1, motor: 2}, "Se lanzaron procesos inesperados en la sonda")
    exigir(integracion["sha256"]["motor"] == suites["zenith"]["motor_sha256"],
           "La sonda usó otro motor que la prueba de paridad")
    eventos = leer(directorio / "aster-banco.json")["vigilancia"]
    exigir(bool(eventos) and all(e["tipo"] == "red" and e["permitido"] for e in eventos),
           "ZenithBench realizó operaciones ajenas al loopback")


def sin_fugas(directorio):
    reservados = [c for c in banco() if c.particion == "reservado"]
    for nombre in ("aster-banco.json", "aster-casos.jsonl", "aster-integracion.json", "aster-motor.log", "sonda.log"):
        ruta = directorio / nombre
        if nombre.endswith(".log") and not ruta.exists():
            continue
        texto = ruta.read_text(encoding="utf-8")
        exigir(not any(c.clave in texto or json.dumps(c.texto, ensure_ascii=False)[1:-1] in texto for c in reservados),
               f"Contenido reservado presente en {nombre}")
    docs = RAIZ / "zenith-lm/docs"
    exigir(all(not re.search(r"\]\([^)]*\.git/", r.read_text()) for r in docs.rglob("*.md")),
           "La documentación enlaza a evidencia dentro de .git")


def verificar(directorio):
    codigo = huella_codigo()

    def integracion():
        datos = leer(directorio / "aster-integracion.json")
        exigir(datos["huella_codigo"] == codigo, "La sonda pertenece a otro arnés")
        return datos

    criterios = {
        "C1": lambda: paridad(directorio, codigo, pruebas(directorio, codigo)),
        "C2": lambda: pruebas_de_transporte(directorio, codigo),
        "C3": lambda: despachos(integracion()),
        "C4": lambda: delimitadores(integracion(), leer(directorio / "delimitadores-cpu.json")),
        "C5": lambda: vulkan(integracion()),
        "C6": lambda: banco_http(directorio, codigo),
        "C7": lambda: compactacion(integracion()),
        "C8": lambda: vigilancia(directorio, integracion(), pruebas(directorio, codigo)),
        "C9": lambda: sin_fugas(directorio),
    }
    resultado = {}
    for nombre, comprobar in criterios.items():
        try:
            comprobar()
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            resultado[nombre] = str(error) or type(error).__name__
        else:
            resultado[nombre] = None
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directorio", type=Path)
    directorio = parser.parse_args().directorio
    resultados = verificar(directorio)
    for nombre, error in resultados.items():
        print(f"{nombre} · {error if error is not None else 'acreditado'}")
    abierto = any(e is not None for e in resultados.values())
    print(f"Arranques independientes acreditados · {contar_arranques(directorio, huella_codigo())}/20")
    print("Ciclo 0 abierto" if abierto else "Ciclo 0 acreditado")
    return int(abierto)


if __name__ == "__main__":
    sys.exit(main())
