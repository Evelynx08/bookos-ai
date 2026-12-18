"""Recogida local de ejemplos humanos. Guardar una fila no la aprueba."""

from collections import Counter
import fcntl

from . import admision_sft as admision
from .conversaciones import IM_END, tokenizar_conversacion
from .filtros import anonimizar, normalizar

TIPOS = ("bookos", "aclaracion", "abstencion", "prosa")


def leer(lote, nombre):
    datos = admision._leer(lote / nombre)
    return admision._jsonl(datos) if datos.strip() else []


def cobertura(lote):
    ejemplos = leer(lote, "candidatos.jsonl")
    reserva = Counter((f["idioma"], f["tipo"]) for f in leer(lote, "reserva.jsonl"))
    for idioma in ("es", "en"):
        familias = [f["familia"].casefold() for f in ejemplos if f["idioma"] == idioma]
        detalle = ", ".join(f"{tipo} {reserva[idioma, tipo]}" for tipo in TIPOS)
        print(f"{idioma.upper()} · {len(familias)} ejemplos en {len(set(familias))} familias · reserva · {detalle}")


def comprobar_turno(tok, mensajes):
    ids, mascara = tokenizar_conversacion(tok, mensajes)
    if len(mensajes) == 1:
        if len(ids) + 1 + len(tok.encode("assistant\n").ids) + 64 > 256:
            raise ValueError("La pregunta no deja 64 tokens de respuesta en el contexto de 256")
        return
    objetivos = ids[mascara.astype(bool)]
    if len(ids) + 1 > 256 or len(objetivos) > 64:
        raise ValueError("El turno excede 256 tokens o la respuesta supera 64 con el fin de turno")
    if len(objetivos) < 2 or objetivos[-1] != IM_END:
        raise ValueError("Falta la respuesta o su fin supervisado")


def guardar(lote, fila, vistos, tok):
    entrenamiento = "tipo" not in fila
    destino = "candidatos.jsonl" if entrenamiento else "reserva.jsonl"
    if not all(admision._id(fila[k]) for k in ("id", "familia")) or not admision._url_o_ref(fila["fuente"]):
        raise ValueError("Revisa el identificador, la familia y la referencia de origen")
    if entrenamiento:
        if (not admision._id(fila["tema"]) or not admision._texto(fila["autor"], 160)
                or admision._EXTERNO.search(admision._visible(fila["autor"]))
                or fila["familia"].casefold().startswith(("holdout/", "reservado/"))):
            raise ValueError("Revisa el tema, la autoría humana y la familia")
    textos = [fila["pregunta"]]
    if fila.get("tipo") != "prosa":
        textos.append(fila["respuesta"])
    for i, texto in enumerate(textos):
        if (not admision._texto(texto, 8192 if i else 2048) or not admision._normal(texto)
                or anonimizar(normalizar(texto))[1] or not admision._guia(texto, respuesta=entrenamiento and i == 1)):
            raise ValueError("Revisa texto, datos personales, marcas de control o afirmaciones de ejecución")
    if fila.get("tipo") != "prosa":
        mensajes = [dict(role="user", content=textos[0])]
        if entrenamiento:
            mensajes.append(dict(role="assistant", content=textos[1]))
        comprobar_turno(tok, mensajes)

    # El bloqueo cubre los dos ficheros para que dos terminales no crucen una familia.
    with (lote / "candidatos.jsonl").open("rb") as candado:
        fcntl.flock(candado, fcntl.LOCK_EX)
        if (lote / "revision.json").exists():
            raise ValueError("Ya hay una revisión. Archívala antes de ampliar el lote")
        candidatos = leer(lote, "candidatos.jsonl")
        reserva = leer(lote, "reserva.jsonl")
        for otra in candidatos + reserva + vistos:
            if (fila["id"].casefold() == otra["id"].casefold()
                    or admision._normal(textos[0]) == admision._normal(otra["pregunta"])):
                raise ValueError("Identificador o pregunta repetidos")
        firmas = [admision._similitud(admision._normal(t)) for t in textos]
        for otra in vistos + (reserva if entrenamiento else candidatos):
            if fila["familia"].casefold() == otra["familia"].casefold():
                raise ValueError("Familia compartida con otra partición")
            for campo in ("pregunta", "respuesta"):
                if campo in otra:
                    firma = admision._similitud(admision._normal(otra[campo]))
                    if any(f == firma or admision._cerca(f, firma) for f in firmas):
                        raise ValueError("Texto demasiado próximo a otra partición")
        ruta = lote / destino
        datos = admision._leer(ruta)
        linea = (b"" if not datos or datos.endswith(b"\n") else b"\n") + admision._canon(fila) + b"\n"
        cantidad = len(candidatos) if entrenamiento else len(reserva) + len(vistos)
        if len(datos) + len(linea) > admision._MAX_BYTES or cantidad >= admision._MAX_FILAS:
            raise ValueError("Se alcanzó el límite del lote")
        with ruta.open("ab") as archivo:
            archivo.write(linea)


def capturar(lote, idioma, tipo, vistos, tok):
    fila = dict(id=input("Identificador único · ").strip(), idioma=idioma,
                familia=input("Familia · ").strip(), fuente=input("Fuente HTTPS o local:referencia · ").strip())
    if tipo == "ejemplo":
        fila.update(tema=input("Tema · ").strip(), autor=input("Autor humano · ").strip(), origen="humano")
    else:
        fila["tipo"] = tipo
    fila["pregunta"] = input("Prosa retenida · " if tipo == "prosa" else "Pregunta · ").strip()
    if tipo != "prosa":
        fila["respuesta"] = input("Respuesta humana · " if tipo == "ejemplo" else "Rúbrica privada · ").strip()
    guardar(lote, fila, vistos, tok)
    print("Fila guardada sin aprobación.")
    cobertura(lote)
