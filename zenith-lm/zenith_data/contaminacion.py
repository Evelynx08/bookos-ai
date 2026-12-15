"""Detección de contaminación frente a ZenithBench: coincidencias exactas, valores reservados y
paráfrasis cercanas.

Es una revisión automática léxica, no semántica en sentido estricto: sin un modelo de embeddings
obligatorio, una paráfrasis que no comparta palabras de contenido pasa. Su sensibilidad se mide en
las pruebas sobre fugas construidas a propósito y no debe presentarse como revisión humana.
"""

import re
from dataclasses import dataclass

from .filtros import PALABRAS

_PALABRA = re.compile(r"\w+", re.UNICODE)
# Valores de enumeraciones del esquema de herramientas: no distinguen ningún caso.
_VALORES_COMUNES = frozenset({"wifi", "bluetooth", "avion", "oscuro", "claro", "ahorro", "equilibrado"})
_FUNCIONALES = frozenset().union(*PALABRAS.values()) | frozenset(
    "el la los las un una de del al en y o a i the of to in is it and que per amb con por para".split())
UMBRAL_PARAFRASIS = 0.67
MIN_COINCIDENCIAS = 2


def _palabras(texto: str) -> list[str]:
    return _PALABRA.findall(texto.casefold())


def _contenido(texto: str) -> frozenset[str]:
    return frozenset(p for p in _palabras(texto) if p not in _FUNCIONALES)


@dataclass(frozen=True)
class Protegido:
    clave: str
    idioma: str
    texto: str
    valores: tuple[str, ...] = ()


@dataclass(frozen=True)
class Hallazgo:
    tipo: str  # exacto | contenido | valor_reservado | parafrasis
    clave: str
    puntuacion: float


class Detector:
    def __init__(self, protegidos: list[Protegido]):
        self.protegidos = protegidos
        self._exactos = {" ".join(_palabras(p.texto)): p for p in protegidos if _palabras(p.texto)}
        self._contenidos = [(p, _contenido(p.texto)) for p in protegidos]
        valores = {}
        for p in protegidos:
            for valor in p.valores:
                normal = " ".join(_palabras(valor))
                if len(normal) >= 5 and normal not in _VALORES_COMUNES:
                    valores.setdefault(normal, p.clave)
        self._valores = valores

    @classmethod
    def desde_banco(cls) -> "Detector":
        """Protege todos los casos del banco (desarrollo y reservados): ninguno debe entrenar."""
        from zenith_bench.casos import banco
        protegidos = []
        for caso in banco():
            valores = tuple(v for alternativa in caso.modelo for _, args in alternativa
                            for v in args.values() if isinstance(v, str))
            protegidos.append(Protegido(f"{caso.clave}/{caso.idioma}", caso.idioma, caso.texto, valores))
        return cls(protegidos)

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
        return hallazgos

    def contaminado(self, texto: str) -> bool:
        return bool(self.revisar(texto))
