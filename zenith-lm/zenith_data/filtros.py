"""Normalización, identificación de idioma ES/CA/EN, filtros de calidad y datos personales.

La identificación es heurística: cuenta palabras funcionales que no comparten las tres lenguas y
rasgos ortográficos propios. Sirve para encaminar y filtrar, no sustituye a un identificador
entrenado; su precisión solo se conoce sobre el conjunto pequeño de las pruebas.
"""

import re
import unicodedata

# Solo palabras que NO son válidas en otra de las tres lenguas (o casi): «de», «la», «en» o «per» se
# omiten a propósito porque aparecen en dos idiomas.
PALABRAS = {
    "es": frozenset("el los las del que con una por para también está están pero como más muy sobre entre "
                    "desde hasta cuando donde porque esto esta este ese esa son fue ser tiene hay sin".split()),
    "ca": frozenset("els les dels amb això aquest aquesta també però més molt sobre entre fins quan on "
                    "perquè són era ser té hi sense seva seu nostre vostre aquí allà doncs encara".split()),
    "en": frozenset("the and of to is that with for are was were this these those from have has not "
                    "but they their which would there been will can what when where because".split()),
}
# Rasgos de ortografía: dígrafos y letras que casi no existen fuera de su lengua.
RASGOS = {
    "es": re.compile(r"ñ|¿|¡|\b\w+ción\b|\b\w+ado\b"),
    "ca": re.compile(r"l·l|\bny\w*|\w+ix\b|\w*ç\w*|\b\w+ció\b|'\w|à|è|ò"),
    "en": re.compile(r"\b\w+ing\b|\b\w+ly\b|\bth\w+|'s\b|\bwh\w+"),
}
PALABRA = re.compile(r"[^\W\d_]+(?:['’·][^\W\d_]+)?", re.UNICODE)

CORREO = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
TELEFONO = re.compile(r"(?<![\w/.-])(?:\+\d{1,3}[\s.-]?)?(?:\d[\s.-]?){8,12}\d(?![\w/.-])")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
DOCUMENTO = re.compile(r"\b\d{8}[A-HJ-NP-TV-Z]\b|\b[XYZ]\d{7}[A-Z]\b")


def normalizar(texto: str) -> str:
    """NFC, saltos de línea Unix, sin controles salvo tabulador y salto, sin líneas en blanco de más."""
    texto = unicodedata.normalize("NFC", texto.replace("\r\n", "\n").replace("\r", "\n"))
    texto = "".join(c for c in texto if c in "\n\t" or unicodedata.category(c) != "Cc")
    texto = re.sub(r"[ \t]+\n", "\n", texto)
    return re.sub(r"\n{3,}", "\n\n", texto).strip()


def anonimizar(texto: str) -> tuple[str, int]:
    """Sustituye correos, teléfonos, IPv4 y documentos de identidad. Devuelve el texto y cuántos."""
    total = 0
    for patron, marca in ((CORREO, "<correo>"), (DOCUMENTO, "<documento>"),
                          (IPV4, "<ip>"), (TELEFONO, "<telefono>")):
        texto, n = patron.subn(marca, texto)
        total += n
    return texto, total


def identificar_idioma(texto: str) -> tuple[str | None, float]:
    """Idioma más probable y margen en [0, 1]; (None, 0) si no hay evidencia suficiente."""
    palabras = [p.casefold() for p in PALABRA.findall(texto)]
    if len(palabras) < 5:
        return None, 0.0
    puntos = {}
    for idioma, funcionales in PALABRAS.items():
        coincidencias = sum(p in funcionales for p in palabras) / len(palabras)
        rasgos = len(RASGOS[idioma].findall(texto.casefold())) / len(palabras)
        puntos[idioma] = coincidencias + 0.5 * min(rasgos, 0.2)
    (mejor, a), (_, b) = sorted(puntos.items(), key=lambda p: -p[1])[:2]
    if a < 0.04 or a < 1.3 * b:
        return None, 0.0
    return mejor, round(1 - b / a, 4)


def motivos_de_baja_calidad(texto: str, min_caracteres: int = 64, max_caracteres: int = 200_000) -> list[str]:
    motivos = []
    if len(texto) < min_caracteres:
        motivos.append("muy_corto")
    if len(texto) > max_caracteres:
        motivos.append("muy_largo")
    if not texto:
        return motivos
    if "�" in texto:
        motivos.append("caracteres_de_reemplazo")
    letras = sum(c.isalpha() for c in texto)
    if letras / len(texto) < 0.55:
        motivos.append("pocas_letras")
    palabras = PALABRA.findall(texto)
    if len(palabras) >= 50:
        if len({p.casefold() for p in palabras}) / len(palabras) < 0.2:
            motivos.append("vocabulario_repetitivo")
        if not 3 <= sum(map(len, palabras)) / len(palabras) <= 12:
            motivos.append("longitud_de_palabra_anomala")
    lineas = [l.strip() for l in texto.split("\n") if l.strip()]
    if len(lineas) >= 5 and len(set(lineas)) / len(lineas) < 0.7:
        motivos.append("lineas_repetidas")
    return motivos
