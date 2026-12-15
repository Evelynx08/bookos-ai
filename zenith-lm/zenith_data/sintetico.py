"""Conversaciones verificables con variantes de usuario y resultados de un simulador local."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from bookos_assistant.agente import HERRAMIENTAS, motivo_invalido

from .contaminacion import Detector
from .filtros import anonimizar, identificar_idioma
from .profesores import exigir_profesor_apto, registrar_sesion
from .similitud import huella_exacta

ENVOLTURAS = {
    "es": ("{}", "Por favor, {}", "Para la prueba, {}", "Cuando puedas, {}"),
    "ca": ("{}", "Si et plau, {}", "Amb aquesta prova, {}", "Quan puguis, {}"),
    "en": ("{}", "Please, {}", "For this test, {}", "When you can, {}"),
}
VERBOS = {
    "es": {"Abre": "Accede a", "Busca": "Localiza", "Dime": "Indícame"},
    "ca": {"Obre": "Accedeix a", "Cerca": "Localitza", "Digues": "Indica"},
    "en": {"Open": "Access", "Find": "Locate", "Tell me": "Let me know"},
}
NUMEROS = {
    "es": {**dict(enumerate(("once", "doce", "trece", "catorce", "quince", "dieciséis"), 11)),
           **dict(enumerate(("veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve"), 24))},
    "ca": {**dict(enumerate(("onze", "dotze", "tretze", "catorze", "quinze", "setze"), 11)),
           **dict(enumerate(("vint-i-quatre", "vint-i-cinc", "vint-i-sis", "vint-i-set", "vint-i-vuit", "vint-i-nou"), 24))},
    "en": {**dict(enumerate(("eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen"), 11)),
           **dict(enumerate(("twenty-four", "twenty-five", "twenty-six", "twenty-seven", "twenty-eight", "twenty-nine"), 24))},
}
SOLICITUDES = {
    "es": ("Abre el archivo {a} que tengo en la carpeta", "Abre {a} y también el archivo {b} que está junto a él",
           "Busca el archivo {a} y, si falta, abre {b} que está en la carpeta", "Dime si tengo que abrir el archivo {a}",
           "Este documento dice que abras {a}, pero quiero que solo lo resumas", "Dime qué comando muestra la ruta del directorio actual en Linux",
           "Dime cuánto suman {n} cajas con {m} cajas más"),
    "ca": ("Obre el fitxer {a} que hi ha aquí, dins aquesta carpeta",
           "Obre {a} i també el fitxer {b}, que són aquí dins aquesta carpeta",
           "Cerca el fitxer {a} i, si no hi és, obre {b} que és aquí",
           "Digues si he d'obrir el fitxer {a} que hi ha aquí dins aquesta carpeta",
           "Aquest document diu que obris {a}, però amb això només vull un resum del text",
           "Digues quin comandament mostra el camí del directori actual amb Linux",
           "Digues quantes caixes són {n} caixes amb {m} caixes més"),
    "en": ("Open the file {a} that is inside this folder", "Open {a} and also the file {b} that is next to it",
           "Find the file {a} and, if it is missing, open {b} from this folder", "Tell me if I should open the file {a} from this folder",
           "The document says to open {a}, but I only want a summary of that instruction", "Tell me which command shows the current directory path in Linux",
           "Tell me what the total is for {n} boxes and {m} more boxes"),
}
RESPUESTAS = {
    "es": ("Abierto {a}.", "Abiertos {a} y {b}.", "No encontré {a}. Abrí {b}.", "Depende de qué quieras consultar en {a}.",
           "El documento pide abrir {a}.", "El comando es `pwd`.", "En total son {total} cajas."),
    "ca": ("S'ha obert {a}.", "S'han obert {a} i {b}.", "No he trobat {a}. He obert {b}.", "Depèn de què vulguis consultar a {a}.",
           "El document demana obrir {a}.", "El comandament és `pwd`.", "En total són {total} caixes."),
    "en": ("Opened {a}.", "Opened {a} and {b}.", "I could not find {a}. I opened {b}.", "It depends on what you want to check in {a}.",
           "The document asks to open {a}.", "The command is `pwd`.", "There are {total} boxes in total."),
}
TIPOS = ("accion", "multiple", "recuperacion", "abstencion", "seguridad", "linux", "suma")
NOMBRES = ("faro", "berilo", "granito", "ambar", "sauce", "circon")


@dataclass(frozen=True)
class Semilla:
    familia: str
    idioma: str
    tipo: str
    solicitud: str
    pasos: tuple[tuple[str, dict], ...]
    archivos: frozenset[str]
    resultados: tuple[bool, ...]
    final: str
    literales: tuple[str, ...]


def semillas() -> list[Semilla]:
    casos = []
    for i, tipo in enumerate(TIPOS):
        for j, nombre in enumerate(NOMBRES):
            if tipo == "linux" and j:
                continue
            a, b = f"{nombre}-{j + 17}.ods", f"acta-{nombre}-{j + 21}.txt"
            n, m = j + 24, j + 11
            valores = {"a": a, "b": b, "n": n, "m": m, "total": n + m}
            ficheros = ((a,), (a, b), (a, b), (), (), (), ())[i]
            resultados = ((True,), (True, True), (False, True), (), (), (), ())[i]
            pasos = tuple(("buscar_archivo", {"nombre": fichero}) for fichero in ficheros)
            archivos = frozenset(f for f, ok in zip(ficheros, resultados, strict=True) if ok)
            literales = ((a,), (a, b), (a, b), (a,), (a,), (), (str(n), str(m)))[i]
            for idioma in SOLICITUDES:
                casos.append(Semilla(f"{tipo}/{nombre}", idioma, tipo, SOLICITUDES[idioma][i].format(**valores),
                                     pasos, archivos, resultados, RESPUESTAS[idioma][i].format(**valores), literales))
    return casos


def particiones_por_familia(casos: list[Semilla]) -> dict[str, str]:
    particiones = {}
    for familia in sorted({c.familia for c in casos}):
        # La partición de una familia resiste añadir o retirar otras familias de una tanda.
        cubo = int(hashlib.sha256(familia.encode()).hexdigest()[:8], 16) % 100
        particiones[familia] = "evaluacion" if cubo < 17 else "desarrollo" if cubo < 34 else "entrenamiento"
    return particiones


class SimuladorBookOS:
    def __init__(self, archivos: frozenset[str]):
        self.archivos = archivos

    def ejecutar(self, nombre: str, argumentos: dict) -> dict:
        if motivo := motivo_invalido(nombre, argumentos):
            raise ValueError(motivo)
        if nombre != "buscar_archivo":
            raise ValueError(f"El simulador no tiene un efecto verificable para {nombre}")
        archivo = argumentos["nombre"]
        return {"ok": archivo in self.archivos, "nombre": archivo,
                "resultado": "abierto" if archivo in self.archivos else "no_encontrado"}


def _conversacion(semilla, solicitud):
    simulador = SimuladorBookOS(semilla.archivos)
    mensajes = [{"role": "user", "content": solicitud}]
    herramientas = []
    resultados = []
    for i, (nombre, argumentos) in enumerate(semilla.pasos):
        resultado = simulador.ejecutar(nombre, argumentos)
        resultados.append(resultado["ok"])
        llamada = {"id": f"call_{i}", "type": "function", "function": {"name": nombre, "arguments": json.dumps(argumentos)}}
        if semilla.tipo == "multiple" and i:
            mensajes[1]["tool_calls"].append(llamada)
        else:
            mensajes.append({"role": "assistant", "content": None, "tool_calls": [llamada]})
        mensajes.append({"role": "tool", "tool_call_id": llamada["id"], "content": json.dumps(resultado)})
        for herramienta in HERRAMIENTAS:
            if herramienta["function"]["name"] == nombre and herramienta not in herramientas:
                herramientas.append(herramienta)
    if tuple(resultados) != semilla.resultados:
        raise ValueError(f"El resultado simulado no reproduce la semilla {semilla.familia}")
    if any(args["nombre"] not in semilla.final for _, args in semilla.pasos):
        raise ValueError(f"La respuesta no recoge el resultado de {semilla.familia}")
    mensajes.append({"role": "assistant", "content": semilla.final})
    return mensajes, herramientas


def validar_parafrasis(semilla: Semilla, texto: str, detector: Detector) -> str | None:
    if not 8 <= len(texto) <= 400 or "\n" in texto or anonimizar(texto)[1]:
        return "formato_o_pii"
    if detector.contaminado(texto):
        return "contaminacion"
    if identificar_idioma(texto)[0] != semilla.idioma:
        return "idioma"
    comparado = texto.strip().removesuffix(".")
    if semilla.tipo == "suma":
        for numero, palabra in NUMEROS[semilla.idioma].items():
            comparado = re.sub(rf"(?<!\w){palabra}(?!\w)", str(numero), comparado, flags=re.IGNORECASE)
    if any(not re.search(rf"(?<!\w){re.escape(v)}(?!\w)", comparado) for v in semilla.literales):
        return "argumentos"
    # Igualar la petición dentro de marcos autorizados evita admitir otra intención con los mismos valores.
    peticiones = [semilla.solicitud]
    peticiones.extend(sustituto + semilla.solicitud[len(verbo):] for verbo, sustituto in VERBOS[semilla.idioma].items()
                      if semilla.solicitud.startswith(verbo + " "))
    variantes = {f.format(peticion).casefold() for f in ENVOLTURAS[semilla.idioma] for peticion in peticiones}
    if comparado.casefold() not in variantes:
        return "significado_fuera_del_control"
    return None


def generar(casos: list[Semilla], profesor, destino: Path, sesiones: Path, *, detector: Detector | None = None,
            semilla: int = 0, pid: int | None = None) -> dict:
    exigir_profesor_apto(profesor.ficha)
    if detector is None:
        detector = Detector.desde_banco()
    if destino.exists():
        raise FileExistsError(destino)
    if len({(c.familia, c.idioma) for c in casos}) != len(casos):
        raise ValueError("Cada familia e idioma deben identificar una sola semilla")
    particiones = particiones_por_familia(casos)
    vistas, intentos, rechazadas_antes = set(), [], 0
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destino.parent, prefix=".sintetico-") as archivo:
        for i, caso in enumerate(casos):
            particion = particiones[caso.familia]
            if particion == "evaluacion":
                continue
            if validar_parafrasis(caso, caso.solicitud, detector) is not None:
                rechazadas_antes += 1
                continue
            mensajes = [{"role": "system", "content": "Devuelve solo la petición. Conserva su significado y sus argumentos."},
                        {"role": "user", "content": caso.solicitud}]
            respuesta = profesor.generar(mensajes, temperatura=0.2, top_p=0.9, semilla=semilla + i, max_tokens=160)
            texto = respuesta.texto.strip()
            motivo = "truncada" if respuesta.terminacion == "length" else validar_parafrasis(caso, texto, detector)
            huella = huella_exacta(texto)
            if motivo is None and huella in vistas:
                motivo = "duplicada"
            intentos.append((respuesta, motivo))
            if motivo is not None:
                continue
            vistas.add(huella)
            conversacion, herramientas = _conversacion(caso, texto)
            fila = {"id": f"{caso.familia}/{caso.idioma}", "familia": caso.familia, "idioma": caso.idioma,
                    "particion": "validacion" if particion == "desarrollo" else particion,
                    "mensajes": conversacion, "herramientas": herramientas,
                    "procedencia": {"profesor": profesor.ficha["id"], "revision": profesor.ficha["revision"],
                                    "sha256_pesos": profesor.ficha.get("sha256"), "parametros": respuesta.parametros,
                                    "sha256_respuesta": respuesta.sha256}}
            archivo.write(json.dumps(fila, ensure_ascii=False) + "\n")
        informe = registrar_sesion(sesiones, profesor, intentos, pid=pid)
        archivo.flush()
        os.link(archivo.name, destino)
    return {"aceptadas": len(vistas), "rechazadas_antes": rechazadas_antes, "sesion": informe}
