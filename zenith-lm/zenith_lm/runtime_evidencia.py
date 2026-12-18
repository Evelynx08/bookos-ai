"""Verifica y resume mediciones locales de Zenith Inference sin iniciar el motor."""
import argparse
import json
import math
import re
import sys
from pathlib import Path

FASES = ("frio", "caliente", "post_ttl")
HUMO = (
    "desactivado_por_defecto",
    "carga_revision_verificada",
    "cancelacion_sin_despacho",
    "fallback_sin_motor",
    "retorno_alias_previo",
    "sesion_sigue_operativa",
)
LATENCIAS = ("ui_ms", "asr_ms", "primer_token_ms", "decision_ms")
MEMORIAS = (
    "rss_bytes", "pss_bytes", "gpu_dedicada_bytes", "gpu_compartida_bytes",
)
AMBITOS_POTENCIA = ("sistema_bateria", "sistema_enchufe", "cpu_paquete", "gpu")
MAX_BYTES = 8 * 2**20
MIN_MUESTRAS = 20


def esquema(obj, requeridas, opcionales=()):
    if not isinstance(obj, dict):
        raise ValueError("Se esperaba un objeto JSON")
    faltan = set(requeridas) - obj.keys()
    extras = obj.keys() - set(requeridas) - set(opcionales)
    if faltan or extras:
        raise ValueError(f"Campos requeridos ausentes: {sorted(faltan)}; no admitidos: {sorted(extras)}")
    return obj


def texto(v, nombre):
    if not isinstance(v, str) or not v.strip() or len(v) > 160 or not v.isprintable():
        raise ValueError(f"{nombre}: se requiere una etiqueta breve")
    return v


def codigo(v, nombre, forma=r"[a-zA-Z0-9._:-]{1,128}"):
    if not isinstance(v, str) or not re.fullmatch(forma, v, flags=re.ASCII):
        raise ValueError(f"{nombre}: identificador o huella incorrectos")
    return v


def opcion(v, valores, nombre):
    if v not in valores:
        raise ValueError(f"{nombre}: valor no admitido")
    return v


def numero(v, nombre, *, maximo=None):
    if (type(v) not in (int, float) or v < 0
            or (maximo is not None and v > maximo) or not math.isfinite(v)):
        raise ValueError(f"{nombre}: número finito no negativo fuera de rango")
    return v


def entero(v, nombre, minimo=0):
    if type(v) is not int or not minimo <= v <= 2**63 - 1:
        raise ValueError(f"{nombre}: entero fuera de rango")
    return v


def resumen(valores):
    """Percentiles de rango más cercano; devuelve null para datos ausentes."""
    datos = sorted(valores)
    if not datos:
        return None
    n = len(datos)
    return {
        "n": n,
        **{f"p{p}": datos[(p * n + 99) // 100 - 1] for p in (50, 90, 95)},
        "max": datos[-1],
        "muestra_p95_suficiente": n >= MIN_MUESTRAS,
    }


def integrar(traza, max_hueco):
    if not isinstance(traza, list) or len(traza) < 2:
        raise ValueError("La traza de potencia requiere dos muestras o más")
    anterior = None
    energia = 0.0
    mayor_hueco = 0.0
    for muestra in traza:
        if not isinstance(muestra, list) or len(muestra) != 2:
            raise ValueError("Potencia: se espera [segundos, vatios]")
        t = numero(muestra[0], "segundos", maximo=86_400)
        w = numero(muestra[1], "vatios", maximo=100_000)
        if anterior is None:
            if t != 0:
                raise ValueError("La traza debe comenzar en cero")
        else:
            t0, w0 = anterior
            dt = t - t0
            if dt <= 0 or dt > max_hueco:
                raise ValueError("Reloj no monótono o hueco excesivo en potencia")
            energia += dt * (w0 + w) / 2
            mayor_hueco = max(mayor_hueco, dt)
        anterior = (t, w)
    return {"duracion_s": t, "energia_j": energia, "media_w": energia / t,
            "muestras": len(traza), "max_hueco_s": mayor_hueco}


def potencia(obj, entorno, peticiones):
    esquema(obj, ("ambito", "sensor", "max_hueco_s", "reposo", "activo", "ordenes_activas"))
    ambito = opcion(obj["ambito"], AMBITOS_POTENCIA, "ámbito del sensor")
    sensor = texto(obj["sensor"], "sensor")
    if ambito == "sistema_bateria" and entorno["alimentacion"] != "bateria":
        raise ValueError("La potencia de batería exige una prueba alimentada por batería")
    if ambito == "sistema_enchufe" and entorno["alimentacion"] != "red":
        raise ValueError("La potencia de enchufe exige una prueba alimentada por la red")
    max_hueco = numero(obj["max_hueco_s"], "hueco máximo", maximo=10)
    if max_hueco == 0:
        raise ValueError("El hueco máximo debe ser positivo")
    ids = obj["ordenes_activas"]
    if not isinstance(ids, list) or not ids:
        raise ValueError("Identifica las órdenes realmente incluidas en la ventana activa")
    for id_orden in ids:
        if codigo(id_orden, "orden activa") not in peticiones:
            raise ValueError("Una orden activa no figura en las peticiones")
    if len(set(ids)) != len(ids):
        raise ValueError("Orden activa repetida")
    fases = {peticiones[i]["fase"] for i in ids}
    if len(fases) != 1:
        raise ValueError("La ventana de energía no debe mezclar frío, caliente y post-TTL")
    reposo, activo = (integrar(obj[k], max_hueco) for k in ("reposo", "activo"))
    incremental = activo["energia_j"] - reposo["media_w"] * activo["duracion_s"]
    exito = sum(peticiones[i]["estado"] == "ok" for i in ids)
    return {"ambito": ambito, "sensor": sensor, "fase": fases.pop(), "reposo": reposo,
            "activo": activo, "energia_incremental_j": incremental, "ordenes": len(ids),
            "exitos": exito, "j_por_intento": incremental / len(ids),
            "j_por_orden_exitosa": incremental / exito if exito else None,
            "incremento_no_positivo": incremental <= 0}


def humo(obj):
    esquema(obj, (), HUMO)
    resultado = {}
    for clave in HUMO:
        if clave not in obj:
            resultado[clave] = {"estado": "pendiente"}
            continue
        dato = esquema(obj[clave], ("estado",), ("evidencia",))
        estado = opcion(dato["estado"], ("ok", "fallo", "pendiente"), "humo")
        if estado != "pendiente":
            codigo(dato.get("evidencia"), "referencia de evidencia")
        elif "evidencia" in dato:
            raise ValueError("Un caso pendiente no lleva evidencia de ejecución")
        resultado[clave] = dato
    return resultado


def analizar(obj):
    esquema(obj, ("version", "origen", "artefactos", "entorno", "peticiones"),
            ("potencia", "humo"))
    if type(obj["version"]) is not int or obj["version"] != 1:
        raise ValueError("Versión de evidencia desconocida")
    origen = opcion(obj["origen"], ("hardware_declarado", "fixture"), "origen")
    artefactos = esquema(obj["artefactos"], (
        "commit", "gguf_sha256", "motor_sha256", "tokenizador_sha256",
        "carga_sha256", "cuantizacion",
    ))
    codigo(artefactos["commit"], "commit", r"[0-9a-f]{40}")
    for k in ("gguf_sha256", "motor_sha256", "tokenizador_sha256", "carga_sha256"):
        codigo(artefactos[k], k, r"[0-9a-f]{64}")
    texto(artefactos["cuantizacion"], "cuantización")
    campos_texto = ("equipo", "os", "kernel", "cpu", "dispositivo", "driver",
                    "backend_solicitado", "backend_observado", "perfil_energia",
                    "condicion_frio", "condicion_reposo")
    entorno = esquema(obj["entorno"], campos_texto + (
        "alimentacion", "contexto_tokens", "hilos", "ttl_s", "ambito_memoria",
    ), ("brillo_pct", "refresco_hz"))
    for k in campos_texto:
        texto(entorno[k], k)
    backend_correcto = (
        entorno["backend_solicitado"].casefold() == entorno["backend_observado"].casefold()
        and entorno["backend_observado"].casefold() not in ("desconocido", "unknown", "auto")
    )
    opcion(entorno["alimentacion"], ("bateria", "red"), "alimentación")
    opcion(entorno["ambito_memoria"], ("motor", "motor_y_asistente", "sesion"), "ámbito de memoria")
    for k in ("contexto_tokens", "hilos"):
        entero(entorno[k], k, 1)
    numero(entorno["ttl_s"], "TTL", maximo=86_400)
    if "brillo_pct" in entorno:
        numero(entorno["brillo_pct"], "brillo", maximo=100)
    if "refresco_hz" in entorno:
        if numero(entorno["refresco_hz"], "refresco", maximo=1_000) == 0:
            raise ValueError("El refresco debe ser positivo")

    filas = obj["peticiones"]
    if not isinstance(filas, list):
        raise ValueError("peticiones debe ser una lista")
    peticiones = {}
    por_fase = {fase: [] for fase in FASES}
    for fila in filas:
        esquema(fila, ("id", "fase", "estado"), LATENCIAS + ("memoria",))
        id_orden = codigo(fila["id"], "id de petición")
        if id_orden in peticiones:
            raise ValueError("ID de petición repetido")
        fase = opcion(fila["fase"], FASES, "fase")
        estado = opcion(fila["estado"], ("ok", "error", "cancelada"), "estado")
        if estado == "ok" and "decision_ms" not in fila:
            raise ValueError("Una petición correcta necesita duración total de decisión")
        for k in LATENCIAS:
            if k in fila:
                numero(fila[k], k, maximo=86_400_000)
                if k != "decision_ms" and "decision_ms" in fila and fila[k] > fila["decision_ms"]:
                    raise ValueError("Un tiempo de fase supera la duración total")
        if "memoria" in fila:
            for k, v in esquema(fila["memoria"], (), MEMORIAS).items():
                entero(v, k)
        peticiones[id_orden] = fila
        por_fase[fase].append(fila)

    cantidades = {}
    latencias = {}
    memorias = {}
    objetivos_ui = {}
    for fase, grupo in por_fase.items():
        buenos = [r for r in grupo if r["estado"] == "ok"]
        cantidades[fase] = {k: sum(r["estado"] == k for r in grupo)
                            for k in ("ok", "error", "cancelada")}
        latencias[fase] = {k: resumen(r[k] for r in buenos if k in r) for k in LATENCIAS}
        memorias[fase] = {k: resumen(r["memoria"][k] for r in grupo if k in r.get("memoria", {}))
                          for k in MEMORIAS}
        ui = latencias[fase]["ui_ms"]
        objetivos_ui[fase] = (
            None if origen != "hardware_declarado" or not backend_correcto
            or not ui or not ui["muestra_p95_suficiente"] else ui["p95"] <= 100
        )

    observaciones = humo(obj.get("humo", {}))
    if origen == "fixture":
        estado_humo = "fixture_no_acredita"
    elif not backend_correcto or any(d["estado"] == "fallo" for d in observaciones.values()):
        estado_humo = "no_conforme"
    elif any(d["estado"] == "pendiente" for d in observaciones.values()):
        estado_humo = "pendiente"
    else:
        estado_humo = "humo_declarado_completo"
    return {
        "version": 1, "origen": origen, "artefactos": artefactos, "entorno": entorno,
        "backend_coincide": backend_correcto, "peticiones_por_fase": cantidades,
        "latencia_ms": latencias, "memoria_observada_bytes": memorias,
        "potencia": potencia(obj["potencia"], entorno, peticiones) if "potencia" in obj else None,
        "objetivo_ui_p95_100_ms_observado": objetivos_ui,
        "humo": {"estado": estado_humo, "casos": observaciones},
        "fase_6_2": "experimental_no_evaluada_por_esta_sonda",
        "publicacion_acreditada": False,
    }


def objetos_sin_duplicados(pares):
    resultado = {}
    for k, v in pares:
        if k in resultado:
            raise ValueError("Campo JSON repetido")
        resultado[k] = v
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mediciones", type=Path, help="JSON local; el resultado se escribe en stdout")
    args = parser.parse_args()
    try:
        with args.mediciones.open("rb") as f:
            bytes_ = f.read(MAX_BYTES + 1)
        if len(bytes_) > MAX_BYTES:
            raise ValueError("El JSON supera 8 MiB; usa un archivo por ensayo")
        datos = json.loads(bytes_, object_pairs_hook=objetos_sin_duplicados)
        resultado = analizar(datos)
    except (OSError, ValueError, RecursionError, OverflowError) as err:
        print(f"Evidencia inválida: {err}", file=sys.stderr)
        return 2
    print(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
