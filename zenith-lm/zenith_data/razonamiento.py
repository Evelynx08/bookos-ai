"""Ejercicios de razonamiento generados por código, con respuesta calculada y verificable.

No usan ningún modelo profesor: todos los candidatos de `datos/profesores.json` tienen las salidas sin
autorizar, así que estos datos son propios y no arrastran licencias ajenas. Enseñan formato (razonar en
pocos pasos y cerrar con «Respuesta: X»), no conocimiento: un modelo de 125 M no sustituye a una calculadora.

    python -m zenith_data.razonamiento SALIDA.jsonl [--por-familia 200] [--semilla 0]
"""

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

NOMBRES = ("Ana", "Luis", "Marta", "Pablo", "Elena", "Jorge", "Lucía", "Hugo")
OBJETOS = {  # (singular y plural) por idioma
    "es": (("cuaderno", "cuadernos"), ("bolígrafo", "bolígrafos"), ("libro", "libros"), ("lápiz", "lápices")),
    "en": (("notebook", "notebooks"), ("pen", "pens"), ("book", "books"), ("pencil", "pencils")),
}
PALABRAS = {
    "es": ("mesa", "río", "luz", "campo", "tren", "nube", "pan", "mar", "foco", "piedra"),
    "en": ("table", "river", "light", "field", "train", "cloud", "bread", "sea", "lamp", "stone"),
}
RESPUESTA = {"es": "Respuesta", "en": "Answer"}


@dataclass(frozen=True)
class Ejercicio:
    familia: str
    idioma: str
    pregunta: str
    razonamiento: tuple[str, ...]
    respuesta: str
    datos: dict


def _lista(valores) -> str:
    return ", ".join(str(v) for v in valores)


def _suma(r):
    return {"a": r.randint(12, 480), "b": r.randint(12, 480)}


def _resta(r):
    a = r.randint(60, 900)
    return {"a": a, "b": r.randint(11, a - 1)}


def _producto(r):
    return {"a": r.randint(3, 19), "b": r.randint(3, 19)}


def _division(r):
    b = r.randint(3, 12)
    return {"a": b * r.randint(3, 15), "b": b}


def _encadenada(r):
    a, b = r.randint(20, 300), r.randint(10, 200)
    return {"a": a, "b": b, "c": r.randint(5, a + b - 1)}


def _compra(r):
    return {"nombre": r.choice(NOMBRES), "objeto": r.randrange(4), "n": r.randint(2, 12), "p": r.randint(2, 15)}


def _reparto(r):
    k = r.randint(2, 9)
    return {"k": k, "q": r.randint(2, 12), "objeto": r.randrange(4)}


def _dos_pasos(r):
    a = r.randint(10, 60)
    return {"nombre": r.choice(NOMBRES), "objeto": r.randrange(4), "a": a, "b": r.randint(2, 30), "c": r.randint(1, a)}


def _comparacion(r):
    a = r.randint(10, 999)
    return {"a": a, "b": r.choice([x for x in (r.randint(10, 999), a + 1) if x != a])}


def _orden(r):
    return {"numeros": r.sample(range(10, 100), 5)}


def _serie(r):
    return {"a": r.randint(1, 40), "d": r.choice((2, 3, 4, 5, 6, 7, 10))}


def _tiempo(r):
    return {"h": r.randint(2, 12)}


def _longitud(r):
    return {"k": r.randint(2, 40)}


def _transitiva(r):
    a, b, c = r.sample(NOMBRES, 3)
    return {"a": a, "b": b, "c": c, "mas": r.choice((True, False))}


def _conteo(r):
    return {"palabras": [r.randrange(len(PALABRAS["es"])) for _ in range(r.randint(3, 9))]}


# familia -> (generador de datos, respuesta, textos por idioma). Los textos reciben los datos ya calculados.
def _textos():
    def objeto(idioma, d, plural):
        return OBJETOS[idioma][d["objeto"]][plural]

    def pal(idioma, d):
        return [PALABRAS[idioma][i] for i in d["palabras"]]

    return {
        "aritmetica/suma": (_suma, lambda d: d["a"] + d["b"], {
            "es": lambda d, x: (f"¿Cuánto es {d['a']} + {d['b']}?", (f"Sumo {d['a']} y {d['b']}.", f"{d['a']} + {d['b']} = {x}.")),
            "en": lambda d, x: (f"What is {d['a']} + {d['b']}?", (f"I add {d['a']} and {d['b']}.", f"{d['a']} + {d['b']} = {x}."))}),
        "aritmetica/resta": (_resta, lambda d: d["a"] - d["b"], {
            "es": lambda d, x: (f"Calcula {d['a']} - {d['b']}.", (f"Resto {d['b']} de {d['a']}.", f"{d['a']} - {d['b']} = {x}.")),
            "en": lambda d, x: (f"Work out {d['a']} - {d['b']}.", (f"I subtract {d['b']} from {d['a']}.", f"{d['a']} - {d['b']} = {x}."))}),
        "aritmetica/producto": (_producto, lambda d: d["a"] * d["b"], {
            "es": lambda d, x: (f"¿Cuánto es {d['a']} × {d['b']}?", (f"Multiplico {d['a']} por {d['b']}.", f"{d['a']} × {d['b']} = {x}.")),
            "en": lambda d, x: (f"What is {d['a']} × {d['b']}?", (f"I multiply {d['a']} by {d['b']}.", f"{d['a']} × {d['b']} = {x}."))}),
        "aritmetica/division": (_division, lambda d: d["a"] // d["b"], {
            "es": lambda d, x: (f"¿Cuánto es {d['a']} ÷ {d['b']}?", (f"Divido {d['a']} entre {d['b']}.", f"{d['a']} ÷ {d['b']} = {x}.")),
            "en": lambda d, x: (f"What is {d['a']} ÷ {d['b']}?", (f"I divide {d['a']} by {d['b']}.", f"{d['a']} ÷ {d['b']} = {x}."))}),
        "aritmetica/encadenada": (_encadenada, lambda d: d["a"] + d["b"] - d["c"], {
            "es": lambda d, x: (f"Resuelve: {d['a']} + {d['b']} - {d['c']}.",
                                (f"Primero {d['a']} + {d['b']} = {d['a'] + d['b']}.",
                                 f"Luego {d['a'] + d['b']} - {d['c']} = {x}.")),
            "en": lambda d, x: (f"Solve: {d['a']} + {d['b']} - {d['c']}.",
                                (f"First {d['a']} + {d['b']} = {d['a'] + d['b']}.",
                                 f"Then {d['a'] + d['b']} - {d['c']} = {x}."))}),
        "problema/compra": (_compra, lambda d: d["n"] * d["p"], {
            "es": lambda d, x: (f"{d['nombre']} compra {d['n']} {objeto('es', d, 1)} a {d['p']} euros cada uno. "
                                f"¿Cuánto paga en total?", (f"Cada uno cuesta {d['p']} euros y son {d['n']}.",
                                                            f"{d['n']} × {d['p']} = {x}.")),
            "en": lambda d, x: (f"{d['nombre']} buys {d['n']} {objeto('en', d, 1)} at {d['p']} euros each. "
                                f"How much does {d['nombre']} pay in total?",
                                (f"Each one costs {d['p']} euros and there are {d['n']}.", f"{d['n']} × {d['p']} = {x}."))}),
        "problema/reparto": (_reparto, lambda d: d["q"], {
            "es": lambda d, x: (f"Se reparten {d['k'] * d['q']} {objeto('es', d, 1)} entre {d['k']} niños por igual. "
                                f"¿Cuántos recibe cada niño?", (f"Divido {d['k'] * d['q']} entre {d['k']}.",
                                                                f"{d['k'] * d['q']} ÷ {d['k']} = {x}.")),
            "en": lambda d, x: (f"{d['k'] * d['q']} {objeto('en', d, 1)} are shared equally among {d['k']} children. "
                                f"How many does each child get?", (f"I divide {d['k'] * d['q']} by {d['k']}.",
                                                                    f"{d['k'] * d['q']} ÷ {d['k']} = {x}."))}),
        "problema/dos-pasos": (_dos_pasos, lambda d: d["a"] + d["b"] - d["c"], {
            "es": lambda d, x: (f"{d['nombre']} tenía {d['a']} {objeto('es', d, 1)}, consiguió {d['b']} más y "
                                f"perdió {d['c']}. ¿Cuántos tiene ahora?",
                                (f"{d['a']} + {d['b']} = {d['a'] + d['b']}.", f"{d['a'] + d['b']} - {d['c']} = {x}.")),
            "en": lambda d, x: (f"{d['nombre']} had {d['a']} {objeto('en', d, 1)}, got {d['b']} more and lost "
                                f"{d['c']}. How many are left now?",
                                (f"{d['a']} + {d['b']} = {d['a'] + d['b']}.", f"{d['a'] + d['b']} - {d['c']} = {x}."))}),
        "comparacion/mayor": (_comparacion, lambda d: max(d["a"], d["b"]), {
            "es": lambda d, x: (f"¿Cuál es mayor, {d['a']} o {d['b']}?", (f"Comparo {d['a']} con {d['b']}.",)),
            "en": lambda d, x: (f"Which is larger, {d['a']} or {d['b']}?", (f"I compare {d['a']} with {d['b']}.",))}),
        "orden/ascendente": (_orden, lambda d: _lista(sorted(d["numeros"])), {
            "es": lambda d, x: (f"Ordena de menor a mayor: {_lista(d['numeros'])}.",
                                (f"El menor es {min(d['numeros'])} y el mayor es {max(d['numeros'])}.",)),
            "en": lambda d, x: (f"Sort from smallest to largest: {_lista(d['numeros'])}.",
                                (f"The smallest is {min(d['numeros'])} and the largest is {max(d['numeros'])}.",))}),
        "serie/aritmetica": (_serie, lambda d: d["a"] + 4 * d["d"], {
            "es": lambda d, x: (f"Continúa la serie: {_lista(d['a'] + i * d['d'] for i in range(4))}, ...",
                                (f"Cada número sube {d['d']} unidades.", f"{d['a'] + 3 * d['d']} + {d['d']} = {x}.")),
            "en": lambda d, x: (f"Continue the series: {_lista(d['a'] + i * d['d'] for i in range(4))}, ...",
                                (f"Each number goes up by {d['d']}.", f"{d['a'] + 3 * d['d']} + {d['d']} = {x}."))}),
        "unidades/tiempo": (_tiempo, lambda d: d["h"] * 60, {
            "es": lambda d, x: (f"¿Cuántos minutos hay en {d['h']} horas?", (f"Una hora tiene 60 minutos: {d['h']} × 60 = {x}.",)),
            "en": lambda d, x: (f"How many minutes are there in {d['h']} hours?", (f"One hour has 60 minutes: {d['h']} × 60 = {x}.",))}),
        "unidades/longitud": (_longitud, lambda d: d["k"] * 1000, {
            "es": lambda d, x: (f"Convierte {d['k']} kilómetros a metros.", (f"Un kilómetro son 1000 metros: {d['k']} × 1000 = {x}.",)),
            "en": lambda d, x: (f"Convert {d['k']} kilometres to metres.", (f"One kilometre is 1000 metres: {d['k']} × 1000 = {x}.",))}),
        "logica/transitiva": (_transitiva, lambda d: d["c"] if d["mas"] else d["a"], {
            "es": lambda d, x: ((f"{d['a']} es más alto que {d['b']}. {d['b']} es más alto que {d['c']}. ¿Quién es el más bajo?"
                                 if d["mas"] else
                                 f"{d['a']} es más bajo que {d['b']}. {d['b']} es más bajo que {d['c']}. ¿Quién es el más bajo?"),
                                (f"Encadeno las dos comparaciones: el más bajo es {x}.",)),
            "en": lambda d, x: ((f"{d['a']} is taller than {d['b']}. {d['b']} is taller than {d['c']}. Who is the shortest?"
                                 if d["mas"] else
                                 f"{d['a']} is shorter than {d['b']}. {d['b']} is shorter than {d['c']}. Who is the shortest?"),
                                (f"Chaining the two comparisons, the shortest is {x}.",))}),
        "conteo/lista": (_conteo, lambda d: len(d["palabras"]), {
            "es": lambda d, x: (f"¿Cuántas palabras hay en esta lista: {_lista(pal('es', d))}?",
                                (f"Cuento una a una: hay {x}.",)),
            "en": lambda d, x: (f"How many words are in this list: {_lista(pal('en', d))}?",
                                (f"Counting one by one: there are {x}.",))}),
    }


TEXTOS = _textos()
FAMILIAS = tuple(TEXTOS)
IDIOMAS = ("es", "en")


def ejercicio(familia: str, idioma: str, semilla: int, indice: int) -> Ejercicio:
    generar, resolver, textos = TEXTOS[familia]
    # Una semilla textual por ejercicio: añadir o quitar familias no cambia los de las demás.
    datos = generar(random.Random(f"{semilla}/{familia}/{indice}"))
    respuesta = resolver(datos)
    pregunta, pasos = textos[idioma](datos, respuesta)
    if familia == "comparacion/mayor":
        pasos += (f"{respuesta} > {min(datos['a'], datos['b'])}.",)
    return Ejercicio(familia, idioma, pregunta, pasos, str(respuesta), datos)


def mensajes_de(e: Ejercicio) -> list[dict]:
    cuerpo = "\n".join(e.razonamiento) + f"\n{RESPUESTA[e.idioma]}: {e.respuesta}"
    return [{"role": "user", "content": e.pregunta}, {"role": "assistant", "content": cuerpo}]


def verificar(fila: dict) -> bool:
    """Recalcula la respuesta desde los datos guardados y exige que cierre el turno del asistente."""
    familia, datos, idioma = fila["familia"], fila["verificacion"]["datos"], fila["idioma"]
    esperada = str(TEXTOS[familia][1](datos))
    ultima = fila["mensajes"][-1]["content"].splitlines()[-1]
    return fila["verificacion"]["respuesta"] == esperada and ultima == f"{RESPUESTA[idioma]}: {esperada}"


def particion(familia: str) -> str:
    # Misma regla que `sintetico.particiones_por_familia`: la partición depende solo del nombre de la familia.
    cubo = int(hashlib.sha256(familia.encode()).hexdigest()[:8], 16) % 100
    return "evaluacion" if cubo < 17 else "validacion" if cubo < 34 else "entrenamiento"


def generar(destino: Path, por_familia: int = 200, semilla: int = 0) -> dict:
    if destino.exists():
        raise FileExistsError(destino)
    cuentas: dict[str, int] = {}
    vistas = set()
    with destino.open("w", encoding="utf-8") as archivo:
        for familia in FAMILIAS:
            for i in range(por_familia):
                for idioma in IDIOMAS:
                    e = ejercicio(familia, idioma, semilla, i)
                    if e.pregunta in vistas:  # dos sorteos iguales dan el mismo enunciado
                        continue
                    vistas.add(e.pregunta)
                    fila = {"id": f"{familia}/{idioma}/{i}", "familia": familia, "idioma": idioma,
                            "particion": particion(familia), "mensajes": mensajes_de(e), "herramientas": [],
                            "verificacion": {"datos": e.datos, "respuesta": e.respuesta},
                            "procedencia": {"generador": "zenith_data.razonamiento", "semilla": semilla}}
                    if not verificar(fila):
                        raise AssertionError(f"El ejercicio no se verifica: {fila['id']}")
                    archivo.write(json.dumps(fila, ensure_ascii=False) + "\n")
                    cuentas[fila["particion"]] = cuentas.get(fila["particion"], 0) + 1
    return cuentas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salida", type=Path)
    parser.add_argument("--por-familia", type=int, default=200)
    parser.add_argument("--semilla", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(generar(args.salida, args.por_familia, args.semilla)))


if __name__ == "__main__":
    main()
