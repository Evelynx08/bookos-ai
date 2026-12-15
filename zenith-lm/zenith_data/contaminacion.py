"""Detección de contaminación frente a ZenithBench: coincidencias exactas, valores reservados,
paráfrasis léxicas, 4-gramas y comparación semántica local con E5 cuantizado.

La capa semántica usa el recurso local `intfloat/multilingual-e5-small` en CPU para detectar
traducciones sin cognados y paráfrasis distantes que superan las capas léxicas. Su umbral
se calibra sobre conjuntos independientes y no sustituye la revisión humana.
"""

from dataclasses import dataclass
import re
import unicodedata

import numpy as np

from .filtros import PALABRAS, analizar_idioma

_PALABRA = re.compile(r"\w+", re.UNICODE)
# Valores de enumeraciones del esquema de herramientas: no distinguen ningún caso.
_VALORES_COMUNES = frozenset({"wifi", "bluetooth", "avion", "oscuro", "claro", "ahorro", "equilibrado"})
_FUNCIONALES = frozenset().union(*PALABRAS.values()) | frozenset(
    "el la los las un una de del al en y o a i the of to in is it and que per amb con por para "
    "sobre entre ser era aquí he has ha han alguna mal tal tan ni cada on cap us sense".split()
)
UMBRAL_PARAFRASIS = 0.67
MIN_COINCIDENCIAS = 2
UMBRAL_4GRAMAS = 0.8
UMBRAL_SEMANTICO = 0.45
CSLS_MIN_FAMILIAS = 10
CSLS_K = 5
CSLS_BASE = 0.30
CSLS_PESO = 0.5


def _palabras(texto: str) -> list[str]:
    return _PALABRA.findall(texto.casefold())


def _contenido(texto: str) -> frozenset[str]:
    return frozenset(p for p in _palabras(texto) if p not in _FUNCIONALES)


def _gramas(texto: str) -> frozenset[str]:
    texto = "".join(c for c in unicodedata.normalize("NFD", texto) if not unicodedata.combining(c))
    return frozenset(texto[i:i + 4] for i in range(len(texto) - 3))


def _tramos_semanticos(texto: str) -> list[str]:
    vistos: set[str] = set()
    tramos: list[str] = []

    def agregar(fragmento: str) -> None:
        limpio = " ".join(fragmento.split())
        if len(limpio) >= 12 and len(_palabras(limpio)) >= 3 and limpio not in vistos:
            vistos.add(limpio)
            tramos.append(limpio)

    for fragmento in re.split(r"(?:\n+|[.!?;]+(?:\s+|$))", texto):
        agregar(fragmento)
    total_palabras = len(_palabras(texto))
    if 3 <= total_palabras <= 60:
        agregar(texto)
    return tramos


@dataclass(frozen=True)
class Protegido:
    clave: str
    idioma: str
    texto: str
    valores: tuple[str, ...] = ()


@dataclass(frozen=True)
class Hallazgo:
    tipo: str
    clave: str
    puntuacion: float


class Detector:
    def __init__(
        self,
        protegidos: list[Protegido],
        *,
        gramas: bool = True,
        semantico: bool = False,
        codificador=None,
        umbral_semantico: float | None = None,
    ):
        self.protegidos = protegidos
        self._exactos = {" ".join(_palabras(p.texto)): p for p in protegidos if _palabras(p.texto)}
        self._contenidos = [(p, _contenido(p.texto)) for p in protegidos]
        self._gramas = [(frase, _gramas(frase), p) for frase, p in self._exactos.items() if len(frase) >= 18] if gramas else []
        valores = {}
        for p in protegidos:
            for valor in p.valores:
                normal = " ".join(_palabras(valor))
                if len(normal) >= 5 and normal not in _VALORES_COMUNES:
                    valores.setdefault(normal, p.clave)
        self._valores = valores

        self.umbral_semantico = UMBRAL_SEMANTICO if umbral_semantico is None else float(umbral_semantico)
        self._codificador = None
        self._sem_claves: list[str] = []
        self._sem_q = np.empty((0, 0), dtype=np.float32)
        self._sem_p = np.empty((0, 0), dtype=np.float32)
        self._sem_d = np.empty(0, dtype=np.float32)
        self._sem_penalizacion = np.empty(0, dtype=np.float32)

        if codificador is not None or semantico:
            if codificador is None:
                from .semantico import codificador_e5_local
                codificador = codificador_e5_local()
            self._codificador = codificador
            activos = [p for p in protegidos if p.texto.strip()]
            if activos:
                reps = [codificador.codificar_representacion(p.texto, p.idioma) for p in activos]
                self._sem_claves = [p.clave for p in activos]
                self._sem_q = np.vstack([r[0] for r in reps])
                self._sem_p = np.vstack([r[1] for r in reps])
                self._sem_d = np.array([r[2] for r in reps], dtype=np.float32)
                self._sem_penalizacion = self._calcular_penalizacion_csls(activos)

    def _calcular_penalizacion_csls(self, activos: list[Protegido]) -> np.ndarray:
        n = len(activos)
        penalizacion = np.zeros(n, dtype=np.float32)
        claves_base = [p.clave.split("/", 1)[0] for p in activos]
        if len(set(claves_base)) < CSLS_MIN_FAMILIAS:
            return penalizacion
        s_pp = np.clip(
            (self._sem_q @ self._sem_p.T + self._sem_p @ self._sem_q.T)
            / (self._sem_d[:, None] + self._sem_d[None, :]),
            -1.0,
            1.0,
        )
        for j in range(n):
            ajenos = [float(s_pp[j, i]) for i in range(n) if claves_base[i] != claves_base[j]]
            if ajenos:
                top_k = sorted(ajenos, reverse=True)[:min(CSLS_K, len(ajenos))]
                r_j = sum(top_k) / len(top_k)
                penalizacion[j] = CSLS_PESO * max(0.0, r_j - CSLS_BASE)
        return penalizacion

    @classmethod
    def desde_banco(
        cls,
        *,
        gramas: bool = True,
        semantico: bool = True,
        codificador=None,
        umbral_semantico: float | None = None,
    ) -> "Detector":
        """Protege todos los casos del banco (desarrollo y reservados): ninguno debe entrenar."""
        from zenith_bench.casos import banco
        protegidos = []
        for caso in banco():
            valores = tuple(v for alternativa in caso.modelo for _, args in alternativa
                            for v in args.values() if isinstance(v, str))
            protegidos.append(Protegido(f"{caso.clave}/{caso.idioma}", caso.idioma, caso.texto, valores))
        return cls(
            protegidos,
            gramas=gramas,
            semantico=semantico,
            codificador=codificador,
            umbral_semantico=umbral_semantico,
        )

    def _similitudes_matriz(self, q: np.ndarray, p: np.ndarray, d: float) -> np.ndarray:
        if hasattr(self._codificador, "similitudes_matriz"):
            sims = self._codificador.similitudes_matriz(q, p, d, self._sem_q, self._sem_p, self._sem_d)
        else:
            sims = np.clip((self._sem_q @ p + self._sem_p @ q) / (self._sem_d + d), -1.0, 1.0)
        if len(self._sem_penalizacion) == len(sims):
            return np.clip(sims - self._sem_penalizacion, -1.0, 1.0)
        return sims

    def revisar(self, texto: str) -> list[Hallazgo]:
        palabras = _palabras(texto)
        normal = " ".join(palabras)
        hallazgos = []
        if (p := self._exactos.get(normal)) is not None:
            hallazgos.append(Hallazgo("exacto", p.clave, 1.0))
        else:
            for frase, p in self._exactos.items():
                # Una frase protegida embebida en un documento más largo, entre límites de palabra.
                if len(frase) >= 12 and re.search(rf"(?<!\w){re.escape(frase)}(?!\w)", normal):
                    hallazgos.append(Hallazgo("contenido", p.clave, 1.0))
        for valor, clave in self._valores.items():
            if re.search(rf"(?<!\w){re.escape(valor)}(?!\w)", normal):
                hallazgos.append(Hallazgo("valor_reservado", clave, 1.0))
        ya = {h.clave for h in hallazgos}
        contenido = _contenido(texto)
        if len(contenido) >= MIN_COINCIDENCIAS:
            for p, protegido in self._contenidos:
                comunes = contenido & protegido
                union = contenido | protegido
                if (p.clave not in ya and len(comunes) >= MIN_COINCIDENCIAS
                        and len(comunes) / len(union) >= UMBRAL_PARAFRASIS):
                    hallazgos.append(Hallazgo("parafrasis", p.clave, round(len(comunes) / len(union), 3)))
                    ya.add(p.clave)
        if self._gramas:
            tramos = [" ".join(_palabras(frase)) for frase in re.split(r"[.!?\n]+", texto)]
            candidatos = [(len(frase), _gramas(frase)) for frase in tramos if len(frase) >= 15]
            for frase, firma, p in self._gramas:
                if p.clave in ya:
                    continue
                # Comparar con frases de tamaño parecido evita saturar el conjunto en textos largos.
                puntuacion = max((len(firma & tramo) / len(firma) for longitud, tramo in candidatos
                                  if len(frase) * 0.8 <= longitud <= len(frase) * 1.5), default=0.0)
                if puntuacion >= UMBRAL_4GRAMAS:
                    hallazgos.append(Hallazgo("4gramas", p.clave, round(puntuacion, 3)))
                    ya.add(p.clave)
        if self._codificador is not None and self._sem_claves:
            tramos_sem = _tramos_semanticos(texto)
            if tramos_sem:
                max_por_clave: dict[str, float] = {}
                for tramo in tramos_sem:
                    idioma_tramo = analizar_idioma(tramo).idioma
                    q, p_vec, d = self._codificador.codificar_representacion(tramo, idioma_tramo)
                    sims = self._similitudes_matriz(q, p_vec, d)
                    for clave, sim in zip(self._sem_claves, sims, strict=True):
                        if clave in ya:
                            continue
                        valor_sim = float(sim)
                        if valor_sim > max_por_clave.get(clave, float("-inf")):
                            max_por_clave[clave] = valor_sim
                hallazgos_sem = [
                    Hallazgo("semantica", clave, round(score, 4))
                    for clave, score in max_por_clave.items()
                    if score >= self.umbral_semantico
                ]
                hallazgos_sem.sort(key=lambda h: (-h.puntuacion, h.clave))
                hallazgos.extend(hallazgos_sem)
        return hallazgos

    def contaminado(self, texto: str) -> bool:
        return bool(self.revisar(texto))
