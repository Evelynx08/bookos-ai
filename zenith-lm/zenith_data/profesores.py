"""Generación local de texto con ficha de procedencia y registro sin prompts ni salidas."""

import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from zenith_bench.medida import _SinRedireccion, base_local
from zenith_lm.lotes import huella_archivo as huella_gguf
from zenith_lm.procedencia import exigir_leible

BACKENDS = ("zenith-inference", "llama-server", "openai-local")


def exigir_profesor_apto(ficha: dict) -> None:
    if ficha.get("estado") not in ("aprobada", "condicionada") or ficha.get("salidas_autorizadas") is not True:
        raise PermissionError(f"El profesor {ficha.get('id')} carece de autorización sobre sus salidas")
    exigir_leible(ficha)
    if ficha.get("backend") != "simulado" and not re.fullmatch(r"[0-9a-f]{64}", ficha.get("sha256") or ""):
        raise PermissionError("El profesor local requiere la huella SHA-256 de los pesos")


@dataclass(frozen=True)
class Respuesta:
    texto: str
    tokens_entrada: int | None
    tokens_salida: int | None
    segundos: float
    parametros: dict
    sha256: str
    terminacion: str | None = None

    @property
    def tokens_s(self) -> float | None:
        return self.tokens_salida / self.segundos if self.tokens_salida is not None and self.segundos else None


def _parametros(temperatura, top_p, semilla, max_tokens):
    if not (0 <= temperatura <= 2 and 0 < top_p <= 1 and type(semilla) is int
            and type(max_tokens) is int and max_tokens > 0):
        raise ValueError("Parámetros de generación fuera de rango")
    return {"temperature": temperatura, "top_p": top_p, "seed": semilla, "max_tokens": max_tokens}


class ProfesorHTTP:
    def __init__(self, ficha: dict, base: str, modelo: str, ruta_gguf: Path):
        self.base = base_local(base)
        exigir_profesor_apto(ficha)
        if ficha["backend"] not in BACKENDS:
            raise ValueError("Backend de profesor no admitido")
        if huella_gguf(ruta_gguf) != ficha["sha256"]:
            raise ValueError("El GGUF local no reproduce la huella del profesor")
        self.ficha, self.modelo = dict(ficha), modelo
        self._transporte = build_opener(ProxyHandler({}), _SinRedireccion())
        self.ruta_servidor_verificada = False
        try:
            with self._transporte.open(self.base.removesuffix("/v1") + "/props", timeout=10) as respuesta:
                ruta = json.load(respuesta).get("model_path")
        except HTTPError as error:
            if error.code not in (404, 405, 501):
                raise
            error.close()
            ruta = None
        if ruta:
            if Path(ruta).resolve() != ruta_gguf.resolve():
                raise ValueError("El servidor anuncia un GGUF distinto del verificado")
            self.ruta_servidor_verificada = True

    def generar(self, mensajes, *, temperatura, top_p, semilla, max_tokens) -> Respuesta:
        parametros = _parametros(temperatura, top_p, semilla, max_tokens)
        cuerpo = {"model": self.modelo, "messages": mensajes, "stream": False, **parametros}
        peticion = Request(self.base + "/chat/completions", json.dumps(cuerpo).encode(),
                           {"Content-Type": "application/json"})
        inicio = time.monotonic()
        with self._transporte.open(peticion, timeout=120) as respuesta:
            crudo = respuesta.read(2**20 + 1)
        segundos = time.monotonic() - inicio
        if len(crudo) > 2**20:
            raise ValueError("Respuesta del profesor superior a 1 MiB")
        datos = json.loads(crudo)
        uso = datos.get("usage", {})
        eleccion = datos["choices"][0]
        mensaje = eleccion["message"]
        texto = mensaje.get("content")
        if mensaje.get("tool_calls") or not isinstance(texto, str):
            raise ValueError("El profesor debe devolver texto sin llamadas a herramientas")
        return Respuesta(texto, uso.get("prompt_tokens"), uso.get("completion_tokens"), segundos, parametros,
                         hashlib.sha256(crudo).hexdigest(), eleccion.get("finish_reason"))


class ProfesorSimulado:
    def __init__(self, ficha: dict, funcion):
        exigir_profesor_apto(ficha)
        if ficha["backend"] != "simulado":
            raise ValueError("La ficha debe identificar el profesor simulado")
        self.ficha, self.funcion = dict(ficha), funcion

    def generar(self, mensajes, *, temperatura, top_p, semilla, max_tokens) -> Respuesta:
        parametros = _parametros(temperatura, top_p, semilla, max_tokens)
        texto = self.funcion(mensajes, parametros)
        return Respuesta(texto, None, None, 0.0, parametros, hashlib.sha256(texto.encode()).hexdigest(), "stop")


def registrar_sesion(ruta: Path, profesor, intentos, *, pid: int | None = None) -> dict:
    rss = None
    if pid is not None:
        for linea in Path(f"/proc/{pid}/status").read_text().splitlines():
            if linea.startswith("VmRSS:"):
                rss = int(linea.split()[1])
                break
    detalles = [{"parametros": r.parametros, "tokens_entrada": r.tokens_entrada, "tokens_salida": r.tokens_salida,
                 "segundos": r.segundos, "tokens_s": r.tokens_s, "sha256": r.sha256, "aceptada": motivo is None,
                 "motivo": motivo, "terminacion": r.terminacion} for r, motivo in intentos]
    informe = {"fecha": datetime.now().astimezone().isoformat(), "ficha": profesor.ficha,
               "ruta_servidor_verificada": getattr(profesor, "ruta_servidor_verificada", None),
               "rss_servidor_kib": rss, "motivo_rss_ausente": None if rss is not None else "PID o RSS no disponible",
               "tasa_aceptacion": sum(d["aceptada"] for d in detalles) / len(detalles) if detalles else None,
               "intentos": detalles}
    with ruta.open("a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(informe, ensure_ascii=False) + "\n")
    return informe
