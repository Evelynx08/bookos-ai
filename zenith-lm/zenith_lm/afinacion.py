"""Precondiciones para un SFT nuevo; no reanuda el estado de preentrenamiento."""

import json
from pathlib import Path
import re

from .configuracion import ConfigZenith, PRESETS

ETIQUETAS_SFT = ("bookos", "instrucciones")


def validar_sha256(valor: str) -> str:
    if not isinstance(valor, str) or not re.fullmatch(r"[a-f0-9]{64}", valor):
        raise ValueError("Se necesita una huella SHA-256 hexadecimal de 64 caracteres")
    return valor


def validar_destinos(base: Path, salida: Path, espejo: Path | None) -> None:
    base = base.resolve(strict=True)
    destinos = (salida, espejo) if espejo is not None else (salida,)
    reales = []
    for destino in destinos:
        real = destino.resolve()
        if destino.exists() or destino.is_symlink() or base.is_relative_to(real):
            raise ValueError("El SFT nuevo necesita una salida y espejo nuevos, separados del punto original")
        if any(real.is_relative_to(anterior) or anterior.is_relative_to(real) for anterior in reales):
            raise ValueError("La salida y el espejo del SFT no pueden contenerse entre sí")
        reales.append(real)


def _archivo_en(directorio, nombre):
    if not isinstance(nombre, str) or not nombre or Path(nombre).name != nombre or nombre == "..":
        raise ValueError("Nombre de fragmento SFT inválido")
    ruta = directorio / nombre
    if not ruta.resolve().is_relative_to(directorio.resolve()) or not ruta.is_file():
        raise ValueError("El fragmento SFT falta o está fuera de su directorio")
    return ruta


def _validar_mascara(ruta, tokens):
    if type(tokens) is not int or tokens < 1 or ruta.stat().st_size != tokens:
        raise ValueError(f"Tamaño de máscara inválido: {ruta.name}")
    incluidos = omitidos = False
    with ruta.open("rb") as f:
        while bloque := f.read(1 << 20):
            if bloque.translate(None, b"\x00\x01"):
                raise ValueError(f"La máscara SFT sólo admite 0/1: {ruta.name}")
            incluidos |= b"\x01" in bloque
            omitidos |= b"\x00" in bloque
    if not (incluidos and omitidos):
        raise ValueError(f"La máscara SFT debe tener objetivos y contexto excluido: {ruta.name}")


def validar_corpus_sft(carpeta: Path, sha: str) -> None:
    """Comprueba marca de tokenizador y máscaras; el trainer coteja SHA de los fragmentos."""
    validar_sha256(sha)
    indice = json.loads((carpeta / "indice.json").read_text(encoding="utf-8"))
    if indice.get("tokenizador_sha256") != sha:
        raise ValueError("El índice SFT no identifica al tokenizador original")
    fragmentos = indice.get("fragmentos")
    if not isinstance(fragmentos, list) or not fragmentos:
        raise ValueError("Sin fragmentos SFT")
    for fragmento in fragmentos:
        if fragmento.get("corpus") not in ETIQUETAS_SFT or not fragmento.get("mascara"):
            raise ValueError("El SFT admite sólo conversaciones bookos/instrucciones con máscara")
        _archivo_en(carpeta, fragmento.get("archivo"))
        ruta = _archivo_en(carpeta, fragmento["mascara"])
        _validar_mascara(ruta, fragmento.get("tokens"))


def pesos_de_base(punto: dict, modelo: ConfigZenith, tensor_valido):
    """Recibe el punto YA comprobado y devuelve sólo sus pesos; nunca el resto del estado."""
    anterior = json.loads(punto["configuracion"])
    tipo = anterior["modelo"]
    config = PRESETS.get(tipo) if isinstance(tipo, str) else ConfigZenith(**tipo)
    if config != modelo:
        raise ValueError("La arquitectura del punto base no coincide con la del SFT")
    pesos = punto["pesos"]
    formas = modelo.formas()
    if not isinstance(pesos, dict) or pesos.keys() != formas.keys():
        raise ValueError("Los nombres de los pesos base no coinciden con la arquitectura")
    for nombre, forma in formas.items():
        p = pesos[nombre]
        if not tensor_valido(p) or tuple(p.shape) != forma:
            raise ValueError(f"Peso base inválido por forma o tipo: {nombre}")
    return pesos
