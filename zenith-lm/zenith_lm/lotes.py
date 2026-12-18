"""Fragmentos de tokens uint16 con huellas y muestreo determinista por posición entera.

La posición en el dataset es un único entero (`muestras consumidas`). La permutación de cada
época sale de (semilla, época), así que reanudar solo necesita ese entero y no hay estado oculto.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

# Valor que la pérdida ignora: posiciones de relleno o fuera de la respuesta del asistente.
IGNORAR = -100
VERSION_INDICE = 1


def huella_archivo(ruta: Path) -> str:
    resumen = hashlib.sha256()
    with ruta.open("rb") as f:
        while bloque := f.read(1 << 20):
            resumen.update(bloque)
    return resumen.hexdigest()


def _escribir_atomico(ruta: Path, datos: bytes) -> None:
    temporal = ruta.with_name(f".{ruta.name}.tmp")
    temporal.write_bytes(datos)
    os.replace(temporal, ruta)


def escribir_fragmento(directorio: Path, nombre: str, tokens, mascara=None,
                       idioma: str | None = None, corpus: str | None = None, fuente: str | None = None) -> dict:
    """Guarda un fragmento y devuelve su entrada de índice.

    `mascara[i] == 1` marca los tokens que la pérdida debe predecir (por ejemplo, solo las
    respuestas del asistente en datos de instrucciones).
    """
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or tokens.dtype.kind not in "iu":
        raise ValueError("Los tokens deben ser un vector de enteros")
    if tokens.size and (tokens.min() < 0 or tokens.max() > 0xFFFF):
        raise ValueError("Los IDs deben caber en uint16")
    directorio.mkdir(parents=True, exist_ok=True)
    entrada = {"archivo": f"{nombre}.tok", "tokens": int(tokens.size), "idioma": idioma, "corpus": corpus,
               "mascara": None, "sha256_mascara": None}
    if fuente is not None:
        entrada["fuente"] = fuente
    _escribir_atomico(directorio / entrada["archivo"], tokens.astype("<u2").tobytes())
    entrada["sha256"] = huella_archivo(directorio / entrada["archivo"])
    if mascara is not None:
        mascara = np.asarray(mascara)
        if mascara.shape != tokens.shape:
            raise ValueError("La máscara debe tener la forma de los tokens")
        entrada["mascara"] = f"{nombre}.msk"
        _escribir_atomico(directorio / entrada["mascara"], (mascara != 0).astype("u1").tobytes())
        entrada["sha256_mascara"] = huella_archivo(directorio / entrada["mascara"])
    return entrada


def escribir_indice(directorio: Path, entradas: list[dict], vocabulario: int,
                   tokenizador_sha256: str | None = None) -> None:
    indice = {"version": VERSION_INDICE, "vocabulario": vocabulario, "fragmentos": entradas}
    if tokenizador_sha256 is not None:
        indice["tokenizador_sha256"] = tokenizador_sha256
    _escribir_atomico(directorio / "indice.json",
                      json.dumps(indice, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8"))


def _lote(muestra, posicion, n):
    if posicion < 0 or n < 1:
        raise ValueError("Posición o tamaño de lote inválidos")
    x, y, procedencias = zip(*(muestra(pos) for pos in range(posicion, posicion + n)), strict=True)
    return np.stack(x), np.stack(y), procedencias


class ConjuntoTokens:
    """Ventanas de `contexto + 1` tokens sin solapar, ordenadas por una permutación por época."""

    def __init__(self, directorio: Path, contexto: int, semilla: int, verificar: bool = True,
                 idiomas: tuple[str, ...] | None = None):
        if contexto < 1:
            raise ValueError("El contexto debe ser positivo")
        indice = json.loads((directorio / "indice.json").read_text(encoding="utf-8"))
        if indice.get("version") != VERSION_INDICE:
            raise ValueError("Versión de índice no soportada")
        self.contexto, self.semilla, self.vocabulario = contexto, semilla, indice["vocabulario"]
        self.etiqueta = directorio.name
        self._fragmentos, self._mascaras, self.entradas = [], [], []
        ventanas = []
        for entrada in indice["fragmentos"]:
            if idiomas is not None and entrada["idioma"] not in idiomas:
                continue
            ruta = directorio / entrada["archivo"]
            if ruta.stat().st_size != 2 * entrada["tokens"]:
                raise ValueError(f"Tamaño inesperado: {entrada['archivo']}")
            if verificar and huella_archivo(ruta) != entrada["sha256"]:
                raise ValueError(f"La huella SHA-256 no coincide: {entrada['archivo']}")
            if entrada["mascara"] is not None:
                ruta_mascara = directorio / entrada["mascara"]
                if ruta_mascara.stat().st_size != entrada["tokens"]:
                    raise ValueError(f"Tamaño inesperado: {entrada['mascara']}")
                if verificar and huella_archivo(ruta_mascara) != entrada["sha256_mascara"]:
                    raise ValueError(f"La huella SHA-256 no coincide: {entrada['mascara']}")
            # Un fragmento vacío no se puede mapear en memoria; no aporta ventanas de todos modos.
            vacio = entrada["tokens"] == 0
            self._fragmentos.append(None if vacio else np.memmap(ruta, dtype="<u2", mode="r"))
            self._mascaras.append(
                None if entrada["mascara"] is None or vacio
                else np.memmap(directorio / entrada["mascara"], dtype="u1", mode="r"))
            self.entradas.append(entrada)
            ventanas.append(max(0, (entrada["tokens"] - 1) // contexto))
        self._acumuladas = np.cumsum(ventanas)
        self.n_muestras = int(self._acumuladas[-1]) if ventanas else 0
        if self.n_muestras == 0:
            raise ValueError("Ningún fragmento contiene una ventana completa")
        identidad = {"fragmentos": [e["sha256"] for e in self.entradas],
                     "mascaras": [e["sha256_mascara"] for e in self.entradas],
                     "contexto": contexto, "semilla": semilla}
        if idiomas is not None or any("fuente" in e for e in self.entradas):
            identidad["procedencias"] = [(e.get("fuente"), e["idioma"]) for e in self.entradas]
        cuerpo = json.dumps(identidad, sort_keys=True)
        self.huella = hashlib.sha256(cuerpo.encode()).hexdigest()
        self._epoca_cacheada: tuple[int, np.ndarray] | None = None

    def permutacion(self, epoca: int) -> np.ndarray:
        if self._epoca_cacheada is None or self._epoca_cacheada[0] != epoca:
            rng = np.random.default_rng([self.semilla, epoca])
            self._epoca_cacheada = (epoca, rng.permutation(self.n_muestras))
        return self._epoca_cacheada[1]

    def huella_muestras(self) -> str:
        """Huella del orden de la época 0. Cambia si cambia la versión de NumPy que lo generó."""
        return hashlib.sha256(self.permutacion(0).astype("<i8").tobytes()).hexdigest()

    def _ventana(self, indice: int):
        if not 0 <= indice < self.n_muestras:
            raise IndexError(indice)
        fragmento = int(np.searchsorted(self._acumuladas, indice, side="right"))
        previas = int(self._acumuladas[fragmento - 1]) if fragmento else 0
        inicio = (indice - previas) * self.contexto
        trozo = np.asarray(self._fragmentos[fragmento][inicio:inicio + self.contexto + 1], dtype=np.int64)
        if trozo.max() >= self.vocabulario:
            raise ValueError("ID fuera del vocabulario del índice")
        objetivos = trozo[1:].copy()
        if (mascara := self._mascaras[fragmento]) is not None:
            objetivos[mascara[inicio + 1:inicio + self.contexto + 1] == 0] = IGNORAR
        entrada = self.entradas[fragmento]
        return trozo[:-1], objetivos, (entrada.get("fuente") or self.etiqueta, entrada["idioma"] or "desconocido")

    def ventana(self, indice: int) -> tuple[np.ndarray, np.ndarray]:
        """Ventana por índice absoluto, sin permutar. Devuelve entradas y objetivos int64."""
        x, y, _ = self._ventana(indice)
        return x, y

    def _muestra(self, posicion: int):
        epoca, orden = divmod(posicion, self.n_muestras)
        return self._ventana(int(self.permutacion(epoca)[orden]))

    def lote(self, posicion: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """`n` muestras consecutivas desde la posición entera dada, con vuelta de época."""
        x, y, _ = self.lote_con_procedencia(posicion, n)
        return x, y

    def lote_con_procedencia(self, posicion: int, n: int):
        return _lote(self._muestra, posicion, n)

    def indices_por_idioma(self) -> dict[str, list[int]]:
        """Índices absolutos de ventana agrupados por el idioma declarado del fragmento."""
        por_idioma: dict[str, list[int]] = {}
        previas = 0
        for entrada, hasta in zip(self.entradas, self._acumuladas, strict=True):
            por_idioma.setdefault(entrada["idioma"] or "desconocido", []).extend(range(previas, int(hasta)))
            previas = int(hasta)
        return por_idioma


class MezclaTokens:
    """Intercala corpus por peso. La posición global determina la posición local de cada muestra."""

    def __init__(self, fuentes: list[dict], contexto: int, semilla: int):
        pesos = [f["peso"] for f in fuentes]
        if not pesos or any(type(p) is not int or p < 1 for p in pesos):
            raise ValueError("La mezcla exige fuentes con pesos enteros positivos")
        self.conjuntos = [ConjuntoTokens(Path(f["ruta"]), contexto, semilla, idiomas=f.get("idiomas")) for f in fuentes]
        for i, (conjunto, fuente) in enumerate(zip(self.conjuntos, fuentes, strict=True), 1):
            conjunto.etiqueta = fuente.get("fuente", f"corpus_{i}")
        self.vocabulario = self.conjuntos[0].vocabulario
        if any(c.vocabulario != self.vocabulario for c in self.conjuntos):
            raise ValueError("Los vocabularios de la mezcla deben coincidir")
        self.pesos, self.contexto = pesos, contexto
        self._acumuladas = np.cumsum([c.n_muestras for c in self.conjuntos])
        self.n_muestras = int(self._acumuladas[-1])
        periodo = sum(pesos)
        deudas = [0] * len(pesos)
        apariciones = [0] * len(pesos)
        self.patron = []
        for _ in range(periodo):
            deudas = [d + p for d, p in zip(deudas, pesos, strict=True)]
            i = max(range(len(pesos)), key=deudas.__getitem__)
            self.patron.append((i, apariciones[i]))
            apariciones[i] += 1
            deudas[i] -= periodo
        self.huella = self._huella([(c.huella, c.etiqueta) for c in self.conjuntos])

    def _huella(self, huellas):
        return hashlib.sha256(json.dumps([self.patron, huellas]).encode()).hexdigest()

    def huella_muestras(self) -> str:
        return self._huella([c.huella_muestras() for c in self.conjuntos])

    def _muestra(self, posicion: int):
        periodo, resto = divmod(posicion, len(self.patron))
        fuente, apariciones = self.patron[resto]
        return self.conjuntos[fuente]._muestra(periodo * self.pesos[fuente] + apariciones)

    def lote_con_procedencia(self, posicion: int, n: int):
        return _lote(self._muestra, posicion, n)

    def lote(self, posicion: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        x, y, _ = self.lote_con_procedencia(posicion, n)
        return x, y

    def ventana(self, indice: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= indice < self.n_muestras:
            raise IndexError(indice)
        fuente = int(np.searchsorted(self._acumuladas, indice, side="right"))
        anterior = int(self._acumuladas[fuente - 1]) if fuente else 0
        return self.conjuntos[fuente].ventana(indice - anterior)

    def indices_por_idioma(self) -> dict[str, list[int]]:
        por_idioma, anterior = {}, 0
        for conjunto in self.conjuntos:
            for idioma, indices in conjunto.indices_por_idioma().items():
                por_idioma.setdefault(idioma, []).extend(anterior + i for i in indices)
            anterior += conjunto.n_muestras
        return por_idioma
