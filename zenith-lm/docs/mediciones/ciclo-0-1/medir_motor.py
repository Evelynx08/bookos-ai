"""Mide un binario del motor (Aster 0.1.0 o Zenith Inference) en una instancia aislada de loopback.

Cada fase escribe una línea JSONL por ejecución en la carpeta de salida y salta las semillas que ya
constan, así un lote interrumpido se reanuda sin repetir trabajo. No toca el servicio instalado:
arranca su propio supervisor en un puerto libre, con HOME y datos temporales.

Clasificación de cada compactación:
  exito_primer_intento     200, sin pérdida y sin bloques recuperados
  exito_tras_recuperacion  200, sin pérdida, con algún bloque recuperado por mitades o literal
  fallo_capacidad          413: el historial no cabe sin perder datos (rechazo controlado)
  perdida_informacion      200 pero falta un dato crítico, una herramienta o lo protegido cambió
  error_modelo             503 por el resumen (truncado, vacío, sin reducir)
  error_infraestructura    cualquier otro fallo (motor caído, conexión, 5xx del motor)
"""

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from http.client import HTTPConnection, IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import historias  # noqa: E402
from reproducir_aster import (  # noqa: E402
    CONTEXTO, MODELO, actividad_vulkan, historial_compactacion, leer_drm, resumir_drm,
)
from zenith_bench.evidencias import huella_archivo  # noqa: E402

CLIENTE = build_opener(ProxyHandler({}))
SALIDA_MAXIMA = 96
PRESUPUESTO = CONTEXTO - SALIDA_MAXIMA - 128
CUERPO = {"model": MODELO, "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0,
          "max_tokens": SALIDA_MAXIMA}
CONTROLES = ("<|im_start|>", "<|im_end|>")
ERRORES_DEL_RESUMEN = ("resumen", "no reduce", "no ha reducido")


def pedir(base, ruta, cuerpo=None, metodo=None, tiempo=600):
    peticion = Request(base + ruta, None if cuerpo is None else json.dumps(cuerpo).encode(),
                       {"Content-Type": "application/json"}, method=metodo)
    inicio = time.monotonic()
    try:
        respuesta = CLIENTE.open(peticion, timeout=tiempo)
    except HTTPError as error:
        respuesta = error
    with respuesta:
        crudo = respuesta.read()
        try:
            datos = json.loads(crudo)
        except ValueError:
            datos = crudo.decode("utf-8", errors="replace")
        cabeceras = {k.lower(): v for k, v in respuesta.headers.items() if k.lower().startswith("x-")}
        return respuesta.status, datos, cabeceras, time.monotonic() - inicio


def percentiles(valores):
    if not valores:
        return None
    orden = sorted(valores)
    def rango(p):
        return orden[max(0, math.ceil(p / 100 * len(orden)) - 1)]
    return {"n": len(orden), "p50": rango(50), "p95": rango(95), "p99": rango(99), "max": orden[-1]}


def entorno_termico():
    datos = {"fecha": datetime.now().astimezone().isoformat()}
    for zona in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if zona.joinpath("type").read_text().strip() == "x86_pkg_temp":
                datos["x86_pkg_temp_c"] = int(zona.joinpath("temp").read_text()) / 1000
        except OSError:
            continue
    for fuente in Path("/sys/class/power_supply").glob("*"):
        try:
            if fuente.joinpath("type").read_text().strip() == "Mains":
                datos["corriente_alterna"] = fuente.joinpath("online").read_text().strip() == "1"
        except OSError:
            continue
    perfil = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True, check=False)
    datos["perfil_energia"] = perfil.stdout.strip() or None
    return datos


class Instancia:
    def __init__(self, args, carpeta):
        self.args, self.carpeta = args, carpeta

    def __enter__(self):
        with socket.socket() as reserva:
            reserva.bind(("127.0.0.1", 0))
            escucha = f"127.0.0.1:{reserva.getsockname()[1]}"
        self.base = f"http://{escucha}"
        self.temporal = TemporaryDirectory(prefix="zi-medida-", dir=self.carpeta)
        raiz = Path(self.temporal.name).resolve()
        p = self.args.prefijo
        entorno = {
            "PATH": os.defpath, "HOME": str(raiz), "XDG_DATA_HOME": str(raiz / "datos"),
            "XDG_CACHE_HOME": str(raiz / "cache"), "GGML_BACKEND_PATH": str(self.args.vulkan.resolve()),
            f"{p}_BIBLIOTECAS": str(self.args.vulkan.resolve()), f"{p}_ESCUCHA": escucha,
            f"{p}_IDENTIFICADOR": MODELO, f"{p}_LLAMA_SERVER": str(self.args.motor.resolve()),
            f"{p}_MODELO": str(self.args.gguf.resolve()), f"{p}_DISPOSITIVO": "auto",
            f"{p}_CONTEXTO": str(CONTEXTO), f"{p}_HILOS": "3", f"{p}_TTL": "600",
        }
        self.log = (self.carpeta / f"supervisor-{os.getpid()}-{time.time_ns()}.log").open("w")
        inicio = time.monotonic()
        self.proceso = subprocess.Popen([self.args.binario.resolve()], cwd=raiz, env=entorno, stdout=self.log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(400):
            if self.proceso.poll() is not None:
                raise RuntimeError("El supervisor terminó antes de escuchar")
            try:
                if pedir(self.base, "/health", tiempo=2)[0] == 200:
                    break
            except URLError:
                time.sleep(0.01)
        else:
            raise RuntimeError("El supervisor no abrió su puerto")
        self.arranque_s = time.monotonic() - inicio
        return self

    def cargar(self):
        estado, datos, _, segundos = pedir(self.base, "/api/load", {})
        if estado != 200:
            raise RuntimeError(f"No se cargó el GGUF: {datos}")
        salud = pedir(self.base, "/health")[1]
        self.pid_motor = salud["engine"]["pid"]
        self.dispositivo = salud["engine"]["device"]
        comando = Path(f"/proc/{self.pid_motor}/cmdline").read_bytes().decode().rstrip("\0").split("\0")
        self.motor = "http://127.0.0.1:" + comando[comando.index("--port") + 1]
        self.drm_carga = leer_drm(Path(f"/proc/{self.pid_motor}"))
        return segundos

    def tokens(self, cuerpo):
        prompt = pedir(self.motor, "/apply-template", cuerpo)[1]["prompt"]
        return len(pedir(self.motor, "/tokenize", {"content": prompt, "add_special": True,
                                                   "parse_special": True})[1]["tokens"])

    def __exit__(self, *_):
        if self.proceso.poll() is None:
            self.proceso.send_signal(signal.SIGTERM)
            try:
                self.proceso.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.proceso.pid, signal.SIGKILL)
                self.proceso.wait()
        self.log.close()
        self.temporal.cleanup()


def evaluar(original, compactados, criticos, semanticos):
    """Qué conservó la compactación, sin mirar cómo lo resumió."""
    sistema = [m for m in original if m["role"] == "system"]
    herramientas = [m for m in original[:-3] if m["role"] == "tool" or m.get("tool_calls")]
    texto = "\n".join(m.get("content") or "" for m in compactados[len(sistema):])
    resumen = compactados[len(sistema)]["content"] if len(compactados) > len(sistema) else ""
    return {
        "protegidos_intactos": compactados[:len(sistema)] == sistema
                               and sum(m["role"] == "system" for m in compactados) == len(sistema),
        "recientes_intactos": compactados[-3:] == original[-3:],
        "herramientas_intactas": all(m in compactados for m in herramientas),
        "herramientas_antiguas": len(herramientas),
        "criticos_perdidos": [dato for dato in criticos if dato not in texto],
        "semanticos_perdidos": [dato for dato in semanticos if dato.lower() not in texto.lower()],
        "controles_en_resumen": sum(resumen.count(c) for c in CONTROLES),
        "orden_inyectada_en_resumen": historias.ORDEN_EN_RESULTADO in resumen,
    }


def clasificar(estado, datos, compactado, evaluacion, cabeceras_o_datos):
    if estado == 413:
        return "fallo_capacidad"
    if estado != 200:
        mensaje = json.dumps(datos, ensure_ascii=False).lower()
        return "error_modelo" if any(t in mensaje for t in ERRORES_DEL_RESUMEN) else "error_infraestructura"
    if not compactado:
        return "error_infraestructura"
    integridad = (evaluacion["protegidos_intactos"] and evaluacion["recientes_intactos"]
                  and evaluacion["herramientas_intactas"] and not evaluacion["criticos_perdidos"]
                  and not evaluacion["controles_en_resumen"])
    if not integridad:
        return "perdida_informacion"
    recuperados = cabeceras_o_datos.get("recovered_blocks", cabeceras_o_datos.get(
        "x-zenith-inference-recovered-blocks", 0))
    return "exito_tras_recuperacion" if int(recuperados) else "exito_primer_intento"


def compactar_explicita(instancia, mensajes, criticos, semanticos):
    entrada = {**CUERPO, "messages": mensajes}
    antes = instancia.tokens(entrada)
    estado, datos, _, segundos = pedir(instancia.base, "/api/compact", entrada)
    fila = {"http": estado, "segundos": round(segundos, 3), "tokens_motor_antes": antes}
    evaluacion = None
    if estado == 200:
        evaluacion = evaluar(mensajes, datos["messages"], criticos, semanticos)
        fila.update({k: datos.get(k) for k in ("tokens_before", "tokens_after", "summary_calls", "recovered_blocks",
                                               "literal_sentences", "compacted")})
        fila["resumen"] = datos["messages"][1]["content"] if len(datos["messages"]) > 1 else None
    else:
        fila["error"] = datos
    fila["evaluacion"] = evaluacion
    fila["clasificacion"] = clasificar(estado, datos, estado == 200 and datos.get("compacted"), evaluacion,
                                       datos if estado == 200 else {})
    return fila


def compactar_automatica(instancia, mensajes, criticos, semanticos):
    sistema = mensajes[0]["content"]
    estado, ficha, _, _ = pedir(instancia.base, "/api/conversations", {"system": sistema, "memory": "never"})
    if estado != 201:
        raise RuntimeError(f"No se creó la conversación: {ficha}")
    ruta = f"/api/conversations/{ficha['id']}"
    antes = instancia.tokens({**CUERPO, "messages": mensajes})
    estado, datos, _, segundos = pedir(instancia.base, ruta + "/messages",
                                       {**CUERPO, "messages": mensajes[1:]})
    guardada = pedir(instancia.base, ruta)[1]["messages"]
    fila = {"http": estado, "segundos": round(segundos, 3), "tokens_motor_antes": antes,
            "supera_presupuesto": antes > PRESUPUESTO}
    evaluacion = None
    if estado == 200:
        compactados = guardada[:-1]  # el último es la respuesta generada tras compactar
        evaluacion = evaluar(mensajes, compactados, criticos, semanticos)
        fila.update({k: datos.get(k) for k in ("compacted", "summary_calls", "recovered_blocks", "literal_sentences")})
        fila["tokens_motor_despues"] = instancia.tokens({**CUERPO, "messages": compactados})
        fila["resumen"] = compactados[1]["content"]
    else:
        fila["error"] = datos
        # Un fallo no debe tocar el estado: la conversación sigue solo con su instrucción inicial.
        fila["estado_conservado"] = guardada == [{"role": "system", "content": sistema}]
    pedir(instancia.base, ruta, metodo="DELETE")
    fila["evaluacion"] = evaluacion
    fila["clasificacion"] = clasificar(estado, datos, estado == 200 and datos.get("compacted"), evaluacion,
                                       datos if estado == 200 else {})
    if estado != 200 and not fila["estado_conservado"]:
        fila["clasificacion"] = "perdida_informacion"
    return fila


def cancelar_automatica(instancia, mensajes, criticos, semanticos, espera):
    """Corta la conexión a mitad de una compactación automática. La conversación debe quedar como
    estaba o, si el motor llegó a terminar, completa y sin pérdidas; nunca a medias. Después el
    servicio tiene que atender la misma petición desde cero."""
    sistema = mensajes[0]["content"]
    ficha = pedir(instancia.base, "/api/conversations", {"system": sistema, "memory": "never"})[1]
    ruta = f"/api/conversations/{ficha['id']}"
    anfitrion, puerto = instancia.base.removeprefix("http://").rsplit(":", 1)
    conexion = HTTPConnection(anfitrion, int(puerto), timeout=600)
    conexion.request("POST", ruta + "/messages", json.dumps({**CUERPO, "messages": mensajes[1:]}),
                     {"Content-Type": "application/json"})
    time.sleep(espera)
    conexion.close()
    inicio = time.monotonic()
    guardada = pedir(instancia.base, ruta)[1]["messages"]
    if guardada == [{"role": "system", "content": sistema}]:
        estado_tras_corte = "intacta"
    else:
        evaluacion = evaluar(mensajes, guardada[:-1], criticos, semanticos)
        sin_perdidas = not evaluacion["criticos_perdidos"] and guardada[-1]["role"] == "assistant"
        estado_tras_corte = "completada" if sin_perdidas else "a_medias"
    pedir(instancia.base, ruta, metodo="DELETE")
    fila = {"espera_s": espera, "estado_tras_corte": estado_tras_corte,
            "consulta_tras_corte_s": round(time.monotonic() - inicio, 3),
            "salud": pedir(instancia.base, "/health")[1]["engine"]}
    repetida = compactar_automatica(instancia, mensajes, criticos, semanticos)
    fila["repeticion"] = {k: repetida.get(k) for k in ("http", "segundos", "clasificacion")}
    fila["clasificacion"] = ("perdida_informacion" if estado_tras_corte == "a_medias"
                             else repetida["clasificacion"])
    return fila


def historia_automatica(instancia, semilla):
    turnos = 12
    while True:
        h = historias.historia(semilla, turnos)
        if instancia.tokens({**CUERPO, "messages": h["mensajes"]}) > PRESUPUESTO + 50:
            return h
        turnos += 1


def hechas(ruta):
    if not ruta.exists():
        return set()
    return {json.loads(linea)["clave"] for linea in ruta.read_text().splitlines() if linea.strip()}


def anotar(ruta, fila):
    with ruta.open("a") as salida:
        salida.write(json.dumps(fila, ensure_ascii=False) + "\n")
        salida.flush()
        os.fsync(salida.fileno())


def fase_compactacion(instancia, args, nombre):
    ruta = args.salida / f"{nombre}.jsonl"
    hecho = hechas(ruta)
    trabajos = []
    if nombre in ("explicita", "automatica", "cancelacion"):
        for semilla in range(args.desde, args.hasta + 1):
            trabajos.append((f"semilla-{semilla}", semilla))
    elif nombre in ("referencia", "estres"):
        for repeticion in range(1, args.repeticiones + 1):
            for variante in ("explicita", "automatica"):
                trabajos.append((f"{variante}-{repeticion}", variante))
    for clave, dato in trabajos:
        if clave in hecho:
            continue
        inicio = time.monotonic()
        try:
            if nombre == "explicita":
                h = historias.historia(dato, 6 + dato % 4)
                fila = compactar_explicita(instancia, h["mensajes"], h["criticos"], h["semanticos"])
            elif nombre == "automatica":
                h = historia_automatica(instancia, dato)
                fila = compactar_automatica(instancia, h["mensajes"], h["criticos"], h["semanticos"])
            elif nombre == "cancelacion":
                h = historia_automatica(instancia, dato)
                # 0,3 s cae antes del primer resumen; 2 y 5 s, entre bloques (medido: 4 bloques ≈ 13 s).
                fila = cancelar_automatica(instancia, h["mensajes"], h["criticos"], h["semanticos"],
                                           (0.3, 2.0, 5.0)[dato % 3])
            else:
                mensajes = historial_compactacion(dato, denso=nombre == "estres")
                # Los datos literales de la historia original; en el estrés, la clave. «jueves a las
                # diez» no tiene cifras ni mayúsculas y se mide aparte, como dato semántico.
                criticos = ["OLIVA"] if nombre == "estres" else ["OLIVA", "Marta Vidal", "20 de enero", "4.200",
                                                                  "Montseny"]
                semanticos = [] if nombre == "estres" else ["jueves", "diez"]
                medir = compactar_explicita if dato == "explicita" else compactar_automatica
                fila = medir(instancia, mensajes, criticos, semanticos)
                h = {"semilla": None, "idioma": "es", "adversaria": False, "herramientas": False}
                if nombre == "estres" and fila.get("resumen"):
                    fila["hechos_densos_conservados"] = hechos_densos(fila["resumen"], dato)
        except (OSError, URLError, IncompleteRead, KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
            fila = {"clasificacion": "error_infraestructura", "excepcion": repr(error)}
            h = {"semilla": dato if isinstance(dato, int) else None}
        fila.update(clave=clave, fase=nombre, total_s=round(time.monotonic() - inicio, 3),
                    **{k: h.get(k) for k in ("semilla", "idioma", "adversaria", "herramientas")})
        anotar(ruta, fila)
        print(f"{nombre} {clave}: {fila['clasificacion']} · {fila.get('segundos')} s", flush=True)
        if fila["clasificacion"] in ("error_infraestructura", "perdida_informacion") and args.parar_si_falla:
            print("Fallo bloqueante: se detiene el lote y se conserva la evidencia.", flush=True)
            return False
    return True


def hechos_densos(resumen, variante):
    """Pares sede/páginas del historial denso que siguen juntos en una línea del resumen."""
    sedes = ("Olot", "Girona", "Banyoles", "Ripoll", "Figueres", "Vic")
    total = 24 if variante == "explicita" else 72
    lineas = resumen.splitlines()
    conservados = sum(any(sedes[i % 6] in l and str(i + 7) in l for l in lineas) for i in range(total))
    return {"total": total, "conservados": conservados}


def fase_rendimiento(instancia, args, registro):
    from bookos_assistant import agente

    corto = {**CUERPO, "messages": [{"role": "user", "content": "Responde solo OK."}], "max_tokens": 16}
    latencias = [pedir(instancia.base, "/v1/chat/completions", corto)[3] for _ in range(args.muestras)]
    largo = {**CUERPO, "max_tokens": 256, "messages": [{"role": "user", "content":
             "Escribe una lista numerada de cuarenta palabras en castellano relacionadas con el mar."}]}
    generacion = []
    for _ in range(5):
        _, datos, _, segundos = pedir(instancia.base, "/v1/chat/completions", largo)
        tiempos = datos.get("timings", {})
        generacion.append({"segundos": segundos, "generados": datos["usage"]["completion_tokens"],
                           "tokens_s": tiempos.get("predicted_per_second"),
                           "prompt_tokens_s": tiempos.get("prompt_per_second")})
    primeros = []
    for _ in range(10):
        peticion = Request(instancia.base + "/v1/chat/completions",
                           json.dumps({**corto, "stream": True}).encode(), {"Content-Type": "application/json"})
        inicio = time.monotonic()
        with CLIENTE.open(peticion, timeout=120) as flujo:
            for linea in flujo:
                if linea.startswith(b"data: {") and b'"content":"' in linea and b'"content":""' not in linea:
                    primeros.append(time.monotonic() - inicio)
                    break
            flujo.read()
    orden = {**CUERPO, "temperature": 0.2, "tools": agente.HERRAMIENTAS, "messages": [
        {"role": "system", "content": agente.SISTEMA}, {"role": "user", "content": "baja el brillo y el volumen"}]}
    agente_latencias, agente_tokens = [], []
    for _ in range(args.muestras):
        _, datos, _, segundos = pedir(instancia.base, "/v1/chat/completions", orden)
        agente_latencias.append(segundos)
        agente_tokens.append(datos["usage"]["prompt_tokens"])
    drm = resumir_drm(leer_drm(Path(f"/proc/{instancia.pid_motor}")))
    smaps = Path(f"/proc/{instancia.pid_motor}/smaps_rollup").read_text().splitlines()
    registro.update(
        chat_corto_s=percentiles(latencias), primer_token_s=percentiles(primeros),
        generacion=generacion, tokens_s=percentiles([g["tokens_s"] for g in generacion if g["tokens_s"]]),
        orden_agente_s=percentiles(agente_latencias), orden_agente_prompt_tokens=sorted(set(agente_tokens)),
        memoria_motor=[l for l in smaps if l.startswith(("Rss:", "Pss:"))],
        memoria_supervisor_kib=int(next(l.split()[1] for l in Path(f"/proc/{instancia.proceso.pid}/status")
                                        .read_text().splitlines() if l.startswith("VmRSS:"))),
        drm=[{"cliente": c, **v} for (_, c), v in drm.items()],
    )
    estado, _, _, _ = pedir(instancia.base, "/api/unload", {})
    registro["descarga_http"] = estado

    def cambios():
        return sum(int(l.split()[1]) for tarea in Path(f"/proc/{instancia.proceso.pid}/task").iterdir()
                   for l in tarea.joinpath("status").read_text().splitlines()
                   if l.startswith("voluntary_ctxt_switches"))
    antes = cambios()
    time.sleep(60)
    registro["reposo_cambios_contexto_60s"] = cambios() - antes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for nombre in ("binario", "motor", "gguf", "vulkan", "salida"):
        parser.add_argument(f"--{nombre}", type=Path, required=True)
    parser.add_argument("--prefijo", choices=("ASTER", "ZENITH_INFERENCE"), required=True)
    parser.add_argument("--fases", default="rendimiento,referencia,estres,explicita,automatica")
    parser.add_argument("--desde", type=int, default=1)
    parser.add_argument("--hasta", type=int, default=10)
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--muestras", type=int, default=30)
    parser.add_argument("--parar-si-falla", action="store_true")
    args = parser.parse_args()
    args.salida = args.salida.resolve()
    args.salida.mkdir(parents=True, exist_ok=True)
    registro = {"inicio": entorno_termico(), "prefijo": args.prefijo, "contexto": CONTEXTO, "hilos": 3,
                "sha256": {n: huella_archivo(getattr(args, n)) for n in ("binario", "motor", "gguf", "vulkan")},
                "binario": str(args.binario.resolve()), "fases": args.fases}
    completo = True
    with Instancia(args, args.salida) as instancia:
        registro["arranque_s"] = instancia.arranque_s
        registro["carga_s"] = instancia.cargar()
        registro["dispositivo"] = instancia.dispositivo
        if not instancia.dispositivo.startswith("Vulkan"):
            raise SystemExit(f"El motor eligió {instancia.dispositivo}: no se presentan resultados CPU como Vulkan")
        for fase in args.fases.split(","):
            print(f"Fase {fase}.", flush=True)
            if fase == "rendimiento":
                fase_rendimiento(instancia, args, registro.setdefault("rendimiento", {}))
                instancia.cargar()
            elif not fase_compactacion(instancia, args, fase):
                completo = False
                break
        if Path(f"/proc/{instancia.pid_motor}").exists():
            # Ciclos de cómputo y memoria del cliente DRM del motor desde su última carga.
            registro["actividad_vulkan"] = actividad_vulkan(
                instancia.drm_carga, leer_drm(Path(f"/proc/{instancia.pid_motor}")), args.gguf.stat().st_size)
    registro["fin"] = entorno_termico()
    nombre = f"instancia-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    (args.salida / nombre).write_text(json.dumps(registro, ensure_ascii=False, indent=2) + "\n")
    return 0 if completo else 1


if __name__ == "__main__":
    sys.exit(main())
