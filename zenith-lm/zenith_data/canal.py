"""Canal de Zenith Data: limpieza, idioma, calidad, deduplicación, contaminación, tokenización y
fragmentos, con estado en SQLite para reanudar.

Garantía de reanudación: el progreso de una fuente solo avanza cuando todos los documentos
anteriores ya están en fragmentos escritos, y el índice de duplicados, las filas de documentos, los
fragmentos y el progreso se confirman en una única transacción. Si el proceso muere antes del
`commit`, la reanudación vuelve a procesar esos documentos de forma determinista y los fragmentos
se reescriben con el mismo nombre y contenido.

Cuatro recuentos de tokens, por documento: `original` (todo lo leído, tras normalizar), `unico`
(descartados los duplicados exactos y aproximados), `aceptado` (superó además idioma, calidad y
contaminación y está en un fragmento). Los `consumidos` los registra el entrenamiento.
"""

import gzip
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from zenith_lm.lotes import escribir_fragmento, escribir_indice, huella_archivo
from zenith_lm.procedencia import exigir_leible, obligaciones
from zenith_lm.tokenizador import ESPECIALES, cargar

from .contaminacion import Detector
from .conversaciones import tokenizar_conversacion
from .filtros import analizar_idioma, anonimizar, MAX_CARACTERES, motivos_de_baja_calidad, normalizar, segmentar_documento
from .similitud import IndiceDuplicados, huella_exacta

# Separa el preentrenamiento natural, las instrucciones sintéticas y la especialización en BookOS.
CORPUS = ("preentrenamiento", "instrucciones", "bookos")
PARTICIONES = ("entrenamiento", "validacion")
EOS = ESPECIALES.index("<|eos|>")
ESQUEMA = """
CREATE TABLE IF NOT EXISTS identidad (clave TEXT PRIMARY KEY, valor TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS progreso (fuente TEXT PRIMARY KEY, documentos INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS docs (
    fuente TEXT, doc TEXT, corpus TEXT, estado TEXT, motivo TEXT, idioma TEXT, particion TEXT,
    original INTEGER, unico INTEGER, aceptado INTEGER, pii INTEGER, fragmento TEXT, familia TEXT,
    PRIMARY KEY (fuente, doc));
CREATE TABLE IF NOT EXISTS fragmentos (nombre TEXT PRIMARY KEY, corpus TEXT, particion TEXT, entrada TEXT);
CREATE TABLE IF NOT EXISTS contadores (clave TEXT PRIMARY KEY, siguiente INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS fuentes (id TEXT PRIMARY KEY, revision TEXT, obligaciones TEXT);
CREATE TABLE IF NOT EXISTS familias (clave TEXT PRIMARY KEY, particion TEXT NOT NULL);
"""


def _leer_jsonl(archivo):
    for linea in archivo:
        if linea.strip():
            yield json.loads(linea)


def leer_jsonl(ruta: Path):
    with ruta.open(encoding="utf-8") as archivo:
        yield from _leer_jsonl(archivo)


def leer_jsonl_gz(ruta: Path):
    with gzip.open(ruta, "rt", encoding="utf-8") as archivo:
        yield from _leer_jsonl(archivo)


def leer_texto(ruta: Path):
    """Una línea no vacía por documento. El ID conserva el número de línea original."""
    with ruta.open(encoding="utf-8") as archivo:
        for numero, linea in enumerate(archivo, 1):
            if texto := linea.strip():
                yield {"id": str(numero), "texto": texto}


def particion_por_hash(clave: str, pct_validacion: int = 2) -> str:
    """Partición estable de una familia; la comparte la selección de datos del BPE."""
    return ("validacion" if int(huella_exacta(clave)[:8], 16) % 100 < pct_validacion
            else "entrenamiento")


class Canal:
    def __init__(self, salida: Path, ruta_tokenizador: Path, detector: Detector | None,
                 tam_fragmento: int = 1_000_000, pct_validacion: int = 2,
                 idiomas: tuple[str, ...] = ("es", "ca", "en")):
        self.salida, self.detector = salida, detector
        self.tam_fragmento, self.pct_validacion, self.idiomas = tam_fragmento, pct_validacion, idiomas
        salida.mkdir(parents=True, exist_ok=True)
        self.tokenizador = cargar(ruta_tokenizador)
        self.vocabulario = self.tokenizador.get_vocab_size()
        self.tokenizador_sha256 = huella_archivo(ruta_tokenizador)
        self.db = sqlite3.connect(salida / "estado.db")
        try:
            self.db.executescript(ESQUEMA)
            with self.db:
                anterior = self.db.execute(
                    "SELECT valor FROM identidad WHERE clave = 'tokenizador_sha256'").fetchone()
                if anterior is not None and anterior[0] != self.tokenizador_sha256:
                    raise ValueError("El estado de datos pertenece a otro tokenizador")
                if anterior is None:
                    if self.db.execute("SELECT EXISTS(SELECT 1 FROM progreso UNION ALL SELECT 1 FROM fragmentos)").fetchone()[0]:
                        raise ValueError("Estado antiguo sin identidad de tokenizador: usa otra salida para reconstruir")
                    self.db.execute("INSERT INTO identidad VALUES ('tokenizador_sha256', ?)",
                                    (self.tokenizador_sha256,))
        except BaseException:
            self.db.close()
            raise
        # Si el proceso murió tras confirmar la transacción y antes de escribir los índices, el disco
        # quedó por detrás de la base de datos; la base es la fuente de verdad.
        self._escribir_indices()
        self.indice = IndiceDuplicados(self.db)
        self._pendientes: dict[tuple[str, str, str], list] = defaultdict(list)
        self._filas: list[tuple] = []
        self._tokens_pendientes = 0

    def _particion(self, clave: str) -> str:
        return particion_por_hash(clave, self.pct_validacion)

    def _segmentos(self, fuente: str, item: dict):
        # `is not None` y no «o»: una familia vacía debe fallar, no dejar el documento sin proteger.
        familia = item["familia"] if item.get("familia") is not None else item.get("signatura")
        if familia is not None:
            if not isinstance(familia, str) or not normalizar(familia):
                raise ValueError("La familia o signatura debe ser texto")
            clave = normalizar(familia).casefold()
            explicita = item.get("particion")
            if explicita is not None and explicita not in PARTICIONES:
                raise ValueError(f"Partición desconocida: {explicita}")
            asignada = self.db.execute("SELECT particion FROM familias WHERE clave=?", (clave,)).fetchone()
            if asignada:
                particion = asignada[0]
                if explicita is not None and explicita != particion:
                    raise ValueError("La partición explícita contradice la familia o signatura")
            else:
                particion = explicita or self._particion(clave)
                self.db.execute("INSERT INTO familias VALUES (?, ?)", (clave, particion))
            item = {**item, "particion": particion, "clave_familia": clave}
        if item.get("mensajes") is not None:
            yield item
            return
        texto = normalizar(item["texto"])
        if len(texto) <= MAX_CARACTERES:
            yield {**item, "texto": texto}
            return
        particion = item.get("particion") or self._particion(f"{fuente}:{item['id']}")
        for numero, parte in enumerate(segmentar_documento(texto), 1):
            yield {**item, "texto": parte, "id": f"{item['id']}#segmento-{numero}", "particion": particion}

    def _evaluar(self, fuente: str, corpus: str, item: dict, idioma_declarado: str | None) -> tuple:
        doc = str(item["id"])
        mensajes = item.get("mensajes")
        if mensajes is not None:
            usuario = normalizar("\n".join(m["content"] for m in mensajes if m["role"] == "user" and m["content"]))
            texto = normalizar("\n".join(m["content"] or json.dumps(m.get("tool_calls"), sort_keys=True)
                                         for m in mensajes))
        else:
            usuario, texto = None, normalizar(item["texto"])
        texto, pii = anonimizar(texto)
        if mensajes is not None:
            # La conversación se tokeniza sin anonimizar sus mensajes: los generadores sintéticos no
            # introducen datos personales y alterar un JSON de herramienta lo invalidaría.
            ids, mascara = tokenizar_conversacion(self.tokenizador, mensajes, item.get("herramientas", ()))
            ids, mascara = np.append(ids, EOS), np.append(mascara, 0)
        else:
            ids = np.append(self.tokenizador.encode(texto).ids, EOS).astype(np.int64)
            mascara = None
        original = len(ids)
        base = {"fuente": fuente, "doc": doc, "corpus": corpus, "original": original, "pii": pii,
                "idioma": None, "particion": None, "familia": item.get("clave_familia")}

        def fila(estado, motivo, unico=0, aceptado=0, **extra):
            return {**base, "estado": estado, "motivo": motivo, "unico": unico, "aceptado": aceptado, **extra}

        if (duplicado := self.indice.buscar(texto)) is not None:
            return fila(f"duplicado_{duplicado[0]}", duplicado[1]), None
        self.indice.registrar(f"{fuente}:{doc}", texto)
        unico = original
        analizado = usuario if usuario is not None else texto
        if motivos := motivos_de_baja_calidad(analizado, min_caracteres=8 if usuario is not None else 64):
            return fila("rechazado", "calidad:" + ",".join(motivos), unico), None
        analisis = analizar_idioma(analizado)
        if analisis.estado != "monolingue":
            if analisis.estado in ("multilingue", "ambiguo") and analisis.idiomas:
                motivo = f"idioma_{analisis.estado}:{','.join(sorted(analisis.idiomas))}"
            elif analisis.motivo:
                motivo = f"idioma_{analisis.estado}:{analisis.motivo}"
            else:
                motivo = f"idioma_{analisis.estado}"
            return fila("rechazado", motivo, unico), None
        idioma = analisis.idioma
        if idioma not in self.idiomas:
            return fila("rechazado", "idioma_no_objetivo", unico, idioma=idioma), None
        if idioma_declarado and idioma != idioma_declarado:
            return fila("rechazado", f"idioma_discrepante:{idioma_declarado}", unico, idioma=idioma), None
        if self.detector and (hallazgos := self.detector.revisar(analizado)):
            return fila("rechazado", f"contaminacion:{hallazgos[0].tipo}", unico, idioma=idioma), None
        particion = item.get("particion") or self._particion(texto)
        if particion not in PARTICIONES:
            raise ValueError(f"Partición desconocida: {particion}")
        return (fila("aceptado", "", unico, original, idioma=idioma, particion=particion),
                (corpus, particion, idioma, ids, mascara))

    def procesar(self, fuente: dict, documentos: Iterable[dict], corpus: str,
                 idioma_declarado: str | None = None) -> None:
        """Procesa `documentos` (dicts con `id` y `texto` o `mensajes`) en un orden determinista."""
        exigir_leible(fuente)
        if corpus not in CORPUS:
            raise ValueError(f"Corpus desconocido: {corpus}")
        id_fuente = fuente["id"]
        anterior = self.db.execute("SELECT revision FROM fuentes WHERE id = ?", (id_fuente,)).fetchone()
        if anterior is not None and anterior[0] != fuente["revision"]:
            raise ValueError(f"La fuente {id_fuente} ya tiene progreso con otra revisión")
        self.db.execute("INSERT OR REPLACE INTO fuentes VALUES (?, ?, ?)",
                        (id_fuente, fuente.get("revision"), json.dumps(obligaciones(fuente), ensure_ascii=False)))
        fila = self.db.execute("SELECT documentos FROM progreso WHERE fuente = ?", (id_fuente,)).fetchone()
        hechos = fila[0] if fila else 0
        leidos = hechos
        try:
            for n, item in enumerate(documentos):
                if n < hechos:
                    continue
                # La unidad de progreso sigue siendo el documento de origen.
                for segmento in self._segmentos(id_fuente, item):
                    resultado, aceptado = self._evaluar(id_fuente, corpus, segmento, idioma_declarado)
                    self._filas.append(resultado)
                    if aceptado:
                        *clave, ids, mascara = aceptado
                        self._pendientes[tuple(clave)].append((resultado["doc"], ids, mascara))
                        self._tokens_pendientes += len(ids)
                leidos = n + 1
                # Un lote de rechazos también debe liberar sus filas aunque produzca cero tokens.
                if self._tokens_pendientes >= self.tam_fragmento or len(self._filas) >= 4096:
                    self._publicar(id_fuente, leidos)
            self._publicar(id_fuente, leidos)
        except BaseException:
            # Como si el proceso hubiera muerto aquí: lo no publicado se descarta y se rehace al reanudar.
            self.db.rollback()
            self._pendientes.clear()
            self._filas.clear()
            self._tokens_pendientes = 0
            raise

    def _publicar(self, id_fuente: str, leidos: int) -> None:
        asignados = {}
        for (corpus, particion, idioma), items in sorted(self._pendientes.items()):
            clave = f"{corpus}-{particion}-{idioma}"
            fila = self.db.execute("SELECT siguiente FROM contadores WHERE clave = ?", (clave,)).fetchone()
            numero = fila[0] if fila else 0
            nombre = f"{clave}-{numero:05d}"
            tokens = np.concatenate([i[1] for i in items])
            con_mascara = any(i[2] is not None for i in items)
            # Los documentos sin máscara entrenan completos dentro de un fragmento mixto.
            mascara = (np.concatenate([i[2] if i[2] is not None else np.ones(len(i[1]), np.uint8) for i in items])
                       if con_mascara else None)
            directorio = self.salida / "corpus" / corpus / particion
            entrada = escribir_fragmento(directorio, nombre, tokens, mascara, idioma=idioma, corpus=corpus,
                                         fuente=id_fuente)
            self.db.execute("INSERT OR REPLACE INTO fragmentos VALUES (?, ?, ?, ?)",
                            (nombre, corpus, particion, json.dumps(entrada, sort_keys=True)))
            self.db.execute("INSERT OR REPLACE INTO contadores VALUES (?, ?)", (clave, numero + 1))
            for doc, *_ in items:
                asignados[(id_fuente, doc)] = nombre
        self.db.executemany(
            "INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(f["fuente"], f["doc"], f["corpus"], f["estado"], f["motivo"], f["idioma"], f["particion"],
              f["original"], f["unico"], f["aceptado"], f["pii"], asignados.get((f["fuente"], f["doc"])),
              f["familia"])
             for f in self._filas])
        self.db.execute("INSERT OR REPLACE INTO progreso VALUES (?, ?)", (id_fuente, leidos))
        self.db.commit()
        self._pendientes.clear()
        self._filas.clear()
        self._tokens_pendientes = 0
        self._escribir_indices()

    def _escribir_indices(self) -> None:
        agrupadas = defaultdict(list)
        for corpus, particion, entrada in self.db.execute(
                "SELECT corpus, particion, entrada FROM fragmentos ORDER BY nombre"):
            agrupadas[(corpus, particion)].append(json.loads(entrada))
        for (corpus, particion), entradas in agrupadas.items():
            escribir_indice(self.salida / "corpus" / corpus / particion, entradas, self.vocabulario,
                            self.tokenizador_sha256)

    def auditar_particiones(self) -> list[str]:
        """Familias con algún documento aceptado fuera de la partición que se les asignó.

        Debe devolver `[]`: una traducción o un segmento a cada lado de la partición hace optimistas
        los bits por byte de validación (A3-5). Se compara contra `familias` y no contra los propios
        documentos para detectar también una fila alterada, no solo una mezcla.

        `[]` solo garantiza las familias declaradas: un documento sin `familia` ni `signatura` no
        entra en la auditoría. `informe()["aceptados_sin_familia"]` dice cuántos son.
        """
        return [clave for (clave,) in self.db.execute(
            "SELECT DISTINCT f.clave FROM familias f JOIN docs d ON d.familia = f.clave "
            "WHERE d.estado = 'aceptado' AND d.particion != f.particion ORDER BY f.clave")]

    def informe(self, consumidos: int | None = None) -> dict:
        """Recuentos por corpus, idioma, fuente y motivo. `consumidos` viene del punto de control."""
        def agregados(columnas: str, donde: str = "") -> list[dict]:
            consulta = (f"SELECT {columnas}, COUNT(*), SUM(original), SUM(unico), SUM(aceptado) "
                        f"FROM docs {donde} GROUP BY {columnas} ORDER BY {columnas}")
            nombres = [c.strip() for c in columnas.split(",")]
            return [dict(zip(nombres + ["documentos", "originales", "unicos", "aceptados"], fila, strict=True))
                    for fila in self.db.execute(consulta)]

        total = self.db.execute("SELECT COALESCE(SUM(original),0), COALESCE(SUM(unico),0), "
                                "COALESCE(SUM(aceptado),0) FROM docs").fetchone()
        return {
            "tokens": {"originales": total[0], "unicos": total[1], "aceptados": total[2],
                       "consumidos": consumidos},
            "por_corpus_e_idioma": agregados("corpus, idioma"),
            "por_fuente": agregados("fuente"),
            "por_particion": agregados("corpus, particion"),
            "por_estado_y_motivo": agregados("estado, motivo"),
            "aceptados_sin_familia": self.db.execute(
                "SELECT COUNT(*) FROM docs WHERE estado = 'aceptado' AND familia IS NULL").fetchone()[0],
            "fuentes": {i: {"revision": r, "obligaciones": json.loads(o)}
                        for i, r, o in self.db.execute("SELECT id, revision, obligaciones FROM fuentes")},
        }

    def cerrar(self) -> None:
        self.db.close()
