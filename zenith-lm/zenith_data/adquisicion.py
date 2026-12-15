"""Descarga controlada de archivos pequeños y fijados: HTTPS, revisión inmutable y SHA-256.

No hay descarga de corpus masivos: el tope por archivo es deliberadamente bajo. Nada se publica en
el destino hasta que el tamaño y la huella coinciden.
"""

import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from zenith_lm.procedencia import exigir_leible

MAXIMO_BYTES = 5 * 2 ** 20
# La URL debe llevar un commit completo en la ruta: una rama movería el contenido bajo la huella.
_COMMIT_EN_RUTA = re.compile(r"/[0-9a-f]{40}(?:/|$)")


class ErrorAdquisicion(ValueError):
    pass


class _SinRedireccion(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def descargar(fuente: dict, url: str, sha256_esperado: str, destino: Path,
              maximo_bytes: int = MAXIMO_BYTES, abrir=None) -> Path:
    """Descarga `url` si la fuente es legible y la URL está fijada. `abrir` permite sustituir la red."""
    exigir_leible(fuente)
    partes = urlsplit(url)
    if partes.scheme != "https" or not partes.hostname or partes.username or partes.password:
        raise ErrorAdquisicion("Solo se admite HTTPS sin credenciales en la URL")
    if not _COMMIT_EN_RUTA.search(partes.path):
        raise ErrorAdquisicion("La URL debe fijar un commit completo de 40 caracteres")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256_esperado):
        raise ErrorAdquisicion("Falta la huella SHA-256 esperada")
    revision = fuente["revision"]
    if revision.startswith("sha256:"):
        if revision != f"sha256:{sha256_esperado}":
            raise ErrorAdquisicion("La huella pedida no coincide con la revisión de la fuente")
    elif revision not in partes.path.split("/"):
        raise ErrorAdquisicion("El commit de la URL no coincide con la revisión de la fuente")
    if destino.exists():
        raise FileExistsError(destino)
    abrir = abrir or build_opener(_SinRedireccion()).open
    resumen, total = hashlib.sha256(), 0
    destino.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destino.parent, prefix=f".{destino.name}.") as salida:
        with abrir(Request(url, headers={"User-Agent": "zenith-data"}), timeout=30) as respuesta:
            while bloque := respuesta.read(1 << 16):
                total += len(bloque)
                if total > maximo_bytes:
                    raise ErrorAdquisicion(f"El archivo supera el tope de {maximo_bytes} bytes")
                resumen.update(bloque)
                salida.write(bloque)
        if resumen.hexdigest() != sha256_esperado:
            raise ErrorAdquisicion("La huella SHA-256 no coincide con la fijada")
        salida.flush()
        os.link(salida.name, destino)
    return destino
