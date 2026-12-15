"""Codificador semántico local basado en intfloat/multilingual-e5-small (ONNX cuantizado).

Recurso auxiliar exclusivo de Zenith Data (`zenith_data`); permanece separado de los pesos
y del entrenamiento de Zenith (`zenith_lm`) y se mantiene únicamente en local.
"""

from collections import OrderedDict
import hashlib
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

RECURSO_E5_DIR = Path(__file__).resolve().parents[1] / ".recursos" / "e5-small"
RECURSO_E5_MODELO = "intfloat/multilingual-e5-small"
RECURSO_E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
RECURSO_E5_LICENCIA = "MIT"
SHA256_E5 = {
    "model_qint8_avx512_vnni.onnx": "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}

# Anclas neutras de dominio general para corregir la anisotropía y el desplazamiento por lengua de E5,
# totalmente independientes de ZenithBench, BookOS y los conjuntos de calibración o evaluación.
_ANCLAS_REFERENCIA = {
    "es": (
        "El tren regional sale de la estación central cada mañana.",
        "La lluvia de otoño llenó los embalses de la comarca.",
        "El carpintero midió la madera antes de cortar las tablas.",
        "Los estudiantes leyeron dos capítulos en la biblioteca municipal.",
        "La receta tradicional lleva aceite de oliva, ajo y pimentón.",
        "El puente de piedra cruza el río desde el siglo pasado.",
        "El médico recomendó descansar varios días y beber agua.",
        "Las semillas germinaron después de una semana de calor.",
        "El museo abrió una exposición sobre instrumentos musicales antiguos.",
        "La fábrica redujo el consumo eléctrico durante el invierno.",
        "El jardinero podó los árboles antes de las primeras heladas.",
        "El informe anual resume las actividades culturales del barrio.",
    ),
    "ca": (
        "El tren regional surt de l'estació central cada matí.",
        "La pluja de tardor va omplir els embassaments de la comarca.",
        "El fuster va mesurar la fusta abans de tallar els taulons.",
        "Els estudiants van llegir dos capítols a la biblioteca municipal.",
        "La recepta tradicional porta oli d'oliva, all i pebre vermell.",
        "El pont de pedra creua el riu des del segle passat.",
        "El metge va recomanar descansar diversos dies i beure aigua.",
        "Les llavors van germinar després d'una setmana de calor.",
        "El museu va obrir una exposició sobre instruments musicals antics.",
        "La fàbrica va reduir el consum elèctric durant l'hivern.",
        "El jardiner va podar els arbres abans de les primeres gelades.",
        "L'informe anual resumeix les activitats culturals del barri.",
    ),
    "en": (
        "The regional train leaves the central station every morning.",
        "Autumn rain filled the reservoirs across the valley.",
        "The carpenter measured the timber before cutting the boards.",
        "Students read two chapters in the public library.",
        "The traditional recipe uses olive oil, garlic, and paprika.",
        "The stone bridge has crossed the river since last century.",
        "The doctor advised resting for several days and drinking water.",
        "The seeds sprouted after a week of warm weather.",
        "The museum opened an exhibition on ancient musical instruments.",
        "The factory cut electricity consumption during the winter.",
        "The gardener pruned the trees before the first frost.",
        "The annual report summarizes the neighborhood cultural activities.",
    ),
}

_SUELO_AUTOSIMILITUD = 0.35
_MAX_CACHE = 8192
_CANDADO_SINGLETON = Lock()
_SINGLETONES: dict[Path, tuple[tuple[tuple[str, int, int], ...], "CodificadorE5"]] = {}


def _normalizar_vector(v: np.ndarray) -> np.ndarray:
    norma = float(np.linalg.norm(v))
    if norma <= 1e-12:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norma).astype(np.float32)


def _metadatos_archivos(directorio: Path) -> tuple[tuple[str, int, int], ...]:
    datos = []
    for nombre in sorted(SHA256_E5):
        ruta = directorio / nombre
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta el archivo del recurso E5 local: {ruta}")
        st = ruta.stat()
        datos.append((nombre, st.st_size, st.st_mtime_ns))
    return tuple(datos)


def verificar_recurso_e5(directorio: Path = RECURSO_E5_DIR) -> dict:
    """Comprueba la presencia y el SHA-256 exacto del modelo ONNX y del tokenizador locales."""
    archivos = {}
    for nombre, sha_esperado in SHA256_E5.items():
        ruta = directorio / nombre
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta el archivo del recurso E5 local: {ruta}")
        with ruta.open("rb") as f:
            sha_real = hashlib.file_digest(f, "sha256").hexdigest()
        if sha_real != sha_esperado:
            raise ValueError(f"SHA-256 inesperado en {ruta}: esperado {sha_esperado}, obtenido {sha_real}")
        archivos[nombre] = {"ruta": str(ruta), "bytes": ruta.stat().st_size, "sha256": sha_real}
    return {
        "modelo": RECURSO_E5_MODELO,
        "revision": RECURSO_E5_REVISION,
        "licencia": RECURSO_E5_LICENCIA,
        "directorio": str(directorio),
        "archivos": archivos,
    }


class CodificadorE5:
    """Codificador unitario determinista en CPU sobre ONNX Runtime con centrado por idioma."""

    def __init__(self, directorio: Path = RECURSO_E5_DIR, *, verificar: bool = True, max_cache: int = _MAX_CACHE):
        self.procedencia = verificar_recurso_e5(directorio) if verificar else {"directorio": str(directorio)}
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = 2
        opciones.inter_op_num_threads = 1
        self._sesion = ort.InferenceSession(
            str(directorio / "model_qint8_avx512_vnni.onnx"),
            opciones,
            providers=["CPUExecutionProvider"],
        )
        self._tokenizador = Tokenizer.from_file(str(directorio / "tokenizer.json"))
        self._tokenizador.enable_truncation(max_length=512)
        self._max_cache = max_cache
        self._cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._candado = Lock()

        # Medias de referencia por idioma para `query:` y `passage:`.
        self._mu_q = {
            idioma: np.mean([self._codificar_bruto("query: ", frase) for frase in frases], axis=0).astype(np.float32)
            for idioma, frases in _ANCLAS_REFERENCIA.items()
        }
        self._mu_p = {
            idioma: np.mean([self._codificar_bruto("passage: ", frase) for frase in frases], axis=0).astype(np.float32)
            for idioma, frases in _ANCLAS_REFERENCIA.items()
        }
        self._mu_q_global = np.mean(list(self._mu_q.values()), axis=0).astype(np.float32)
        self._mu_p_global = np.mean(list(self._mu_p.values()), axis=0).astype(np.float32)

    def _codificar_bruto(self, prefijo: str, texto: str) -> np.ndarray:
        clave = (prefijo, texto)
        with self._candado:
            if clave in self._cache:
                self._cache.move_to_end(clave)
                return self._cache[clave]
        cod = self._tokenizador.encode(prefijo + texto)
        ids = np.array([cod.ids], dtype=np.int64)
        mascara = np.array([cod.attention_mask], dtype=np.int64)
        tipos = np.zeros_like(ids)
        # Inferencia unitaria (batch_size=1): evita la deriva de cuantización dinámica al rellenar lotes.
        salida = self._sesion.run(None, {"input_ids": ids, "attention_mask": mascara, "token_type_ids": tipos})[0]
        vec = _normalizar_vector(salida[0].mean(axis=0))
        with self._candado:
            self._cache[clave] = vec
            if len(self._cache) > self._max_cache:
                self._cache.popitem(last=False)
        return vec

    def codificar_representacion(self, texto: str, idioma: str | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        """Devuelve `(q_centrado, p_centrado, autosimilitud)` normalizados para `texto`."""
        mu_q = self._mu_q.get(idioma, self._mu_q_global)
        mu_p = self._mu_p.get(idioma, self._mu_p_global)
        q = _normalizar_vector(self._codificar_bruto("query: ", texto) - mu_q)
        p = _normalizar_vector(self._codificar_bruto("passage: ", texto) - mu_p)
        autosim = max(float(np.dot(q, p)), _SUELO_AUTOSIMILITUD)
        return q, p, autosim

    def similitud(self, texto_a: str, texto_b: str, idioma_a: str | None = None, idioma_b: str | None = None) -> float:
        """Similitud semántica simétrica `sym_lang_self` en [-1, 1]."""
        qa, pa, da = self.codificar_representacion(texto_a, idioma_a)
        qb, pb, db = self.codificar_representacion(texto_b, idioma_b)
        puntuacion = (float(np.dot(qa, pb)) + float(np.dot(pa, qb))) / (da + db)
        return float(np.clip(puntuacion, -1.0, 1.0))

    @staticmethod
    def similitudes_matriz(
        q: np.ndarray, p: np.ndarray, d: float, Q: np.ndarray, P: np.ndarray, D: np.ndarray
    ) -> np.ndarray:
        """Similitud vectorizada de un candidato `(q, p, d)` contra una matriz `(Q, P, D)`."""
        if len(Q) == 0:
            return np.empty(0, dtype=np.float32)
        puntuaciones = (Q @ p + P @ q) / (D + d)
        return np.clip(puntuaciones, -1.0, 1.0)


def codificador_e5_local(directorio: Path = RECURSO_E5_DIR) -> CodificadorE5:
    """Devuelve la instancia compartida verificando cambios en disco del recurso local."""
    clave = directorio.resolve()
    actual = _metadatos_archivos(clave)
    with _CANDADO_SINGLETON:
        previo = _SINGLETONES.get(clave)
        if previo is None or previo[0] != actual:
            codificador = CodificadorE5(clave, verificar=True)
            _SINGLETONES[clave] = (actual, codificador)
            return codificador
        return previo[1]
