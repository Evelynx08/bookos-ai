"""Identifica el código ejecutado y conserva las observaciones publicables."""

import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def huella_archivo(ruta):
    with ruta.open("rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def huella_codigo():
    rutas = [
        *RAIZ.joinpath("assistant").rglob("*.py"),
        *RAIZ.joinpath("zenith-lm").rglob("*.py"),
        RAIZ / "zenith-lm/docs/mediciones/cerrar_ciclo0.sh",
    ]
    # Las rutas y los digests delimitan los archivos aunque el árbol esté sin versionar.
    huella = hashlib.sha256()
    for ruta in sorted(rutas):
        huella.update(f"{ruta.relative_to(RAIZ)}\0{huella_archivo(ruta)}\n".encode())
    return huella.hexdigest()


@contextmanager
def registrar(ruta, casos, excluidas, huella_banco, codigo):
    reservados = Counter(c.idioma for c in casos if c.particion == "reservado" and c.clave not in excluidas)
    with ruta.open("x", encoding="utf-8", buffering=1) as archivo:
        def escribir(fila):
            archivo.write(json.dumps(fila, ensure_ascii=False) + "\n")

        escribir({"tipo": "inicio", "fecha": datetime.now().astimezone().isoformat(),
                  "huella_banco": huella_banco, "huella_codigo": codigo})
        completo = False
        try:
            yield escribir
            completo = True
        finally:
            escribir({"tipo": "fin", "estado": "completo" if completo else "interrumpido",
                      "reservados_no_publicados_por_pasada": dict(reservados) if completo else None})
