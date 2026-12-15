"""Deduplicación exacta y aproximada (MinHash + LSH por bandas) con memoria acotada.

El estado vive en SQLite: el índice crece en disco, no en RAM, y un proceso interrumpido lo
conserva. NumPy solo calcula las firmas de un documento a la vez.
"""

import hashlib
import re
import sqlite3

import numpy as np

PERMUTACIONES = 128
BANDAS = 16  # 16 bandas de 8 filas: umbral de Jaccard ≈ (1/16)^(1/8) ≈ 0,71
FILAS = PERMUTACIONES // BANDAS
UMBRAL = 0.8
TAMANO_SHINGLE = 5
_PALABRAS = re.compile(r"\w+", re.UNICODE)


def huella_exacta(texto: str) -> str:
    """Insensible a mayúsculas, signos y espacios: «Hola, mundo.» y «hola mundo» coinciden."""
    palabras = _PALABRAS.findall(texto.casefold())
    return hashlib.sha256(" ".join(palabras).encode()).hexdigest()


def _parametros() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0x5EED)  # fija: las firmas deben ser iguales entre ejecuciones
    a = rng.integers(1, 2 ** 63, size=PERMUTACIONES, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2 ** 63, size=PERMUTACIONES, dtype=np.uint64)
    return a, b


_A, _B = _parametros()


def firma(texto: str) -> np.ndarray:
    """Firma MinHash de 128 enteros uint64 sobre shingles de 5 palabras."""
    palabras = _PALABRAS.findall(texto.casefold())
    if len(palabras) < TAMANO_SHINGLE:
        shingles = [" ".join(palabras)]
    else:
        shingles = [" ".join(palabras[i:i + TAMANO_SHINGLE]) for i in range(len(palabras) - TAMANO_SHINGLE + 1)]
    base = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
                     for s in shingles], dtype=np.uint64)
    # El producto desborda uint64 a propósito: es aritmética módulo 2^64 de una familia multiplicativa.
    with np.errstate(over="ignore"):
        return (base[:, None] * _A[None, :] + _B[None, :]).min(axis=0)


def jaccard_estimado(f1: np.ndarray, f2: np.ndarray) -> float:
    return float(np.mean(f1 == f2))


class IndiceDuplicados:
    """Índice persistente sobre una conexión ajena: el canal confirma el índice y su progreso en la
    misma transacción, así que un corte nunca los deja desincronizados."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS exactos (huella TEXT PRIMARY KEY, doc TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS firmas (doc TEXT PRIMARY KEY, firma BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS bandas (banda INTEGER, clave BLOB, doc TEXT);
            CREATE INDEX IF NOT EXISTS bandas_idx ON bandas (banda, clave);
        """)

    def buscar(self, texto: str) -> tuple[str, str] | None:
        """(`exacto` | `aproximado`, documento original) o None si es nuevo."""
        fila = self.db.execute("SELECT doc FROM exactos WHERE huella = ?", (huella_exacta(texto),)).fetchone()
        if fila:
            return "exacto", fila[0]
        actual = firma(texto)
        candidatos = set()
        for banda, clave in enumerate(self._claves(actual)):
            candidatos.update(d for (d,) in self.db.execute(
                "SELECT doc FROM bandas WHERE banda = ? AND clave = ?", (banda, clave)))
        for doc in sorted(candidatos):
            [(blob,)] = self.db.execute("SELECT firma FROM firmas WHERE doc = ?", (doc,)).fetchall()
            if jaccard_estimado(actual, np.frombuffer(blob, dtype=np.uint64)) >= UMBRAL:
                return "aproximado", doc
        return None

    @staticmethod
    def _claves(f: np.ndarray) -> list[bytes]:
        return [f[i * FILAS:(i + 1) * FILAS].tobytes() for i in range(BANDAS)]

    def registrar(self, doc: str, texto: str) -> None:
        f = firma(texto)
        self.db.execute("INSERT OR IGNORE INTO exactos VALUES (?, ?)", (huella_exacta(texto), doc))
        self.db.execute("INSERT OR IGNORE INTO firmas VALUES (?, ?)", (doc, f.tobytes()))
        self.db.executemany("INSERT INTO bandas VALUES (?, ?, ?)",
                            [(i, clave, doc) for i, clave in enumerate(self._claves(f))])
