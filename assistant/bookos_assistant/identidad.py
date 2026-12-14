"""Nombre y perfil de voz locales; el audio de registro no se conserva."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlopen

MODELO = "nemo_en_titanet_small.onnx"
SHA256 = "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{MODELO}"
VERSION_RUNTIME = "1.13.8"
DIMENSIONES_VOZ = 192
# Al escuchar las frases duran 1,5–2 s y puntúan mucho menos. Medido con las
# muestras públicas cortadas a 1,8 s: con 0,6 se aceptaba el 57 % de la voz
# propia; con 0,45, el 96 %, y ninguna ajena (la más alta, 0,38). La voz real
# de la usuaria dio 0,34–0,61 con su micrófono (2026-11-06).
UMBRAL_ESCUCHA = 0.45
# 2: el perfil sale de decir la propia llamada («Oye Zenith»), como hacen Siri y
# Voice Match. El 1 se registraba leyendo frases largas y comparaba palabras
# distintas de las que se dicen al usarlo.
VERSION_PERFIL = 2


class ErrorIdentidad(RuntimeError):
    pass


def carpeta_datos() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "bookos-assistant"


def ruta_configuracion() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "bookos-assistant/identidad.json"


def normalizar_nombre(nombre: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", nombre.casefold()) if c.isalnum())


def validar_nombre(nombre: str) -> str:
    nombre = " ".join(nombre.split())
    if (not 2 <= len(nombre) <= 24 or sum(c.isalpha() for c in nombre) < 2
            or not all(c.isalpha() or c in " -" for c in nombre)):
        raise ErrorIdentidad("Elige un nombre de 2 a 24 caracteres, con letras, espacios o guiones.")
    if normalizar_nombre(nombre) in {"oye", "ok", "okey", "okay", "hola"}:
        raise ErrorIdentidad("Elige un nombre distinto de la palabra de activación.")
    return nombre


def extraer_orden(texto: str, nombre: str) -> str | None:
    # «Hola»: Whisper transcribió «Oye Zenith» como «Hola Zenith» con la voz de
    # la usuaria (2026-11-06). El nombre completo sigue siendo obligatorio.
    llamada = re.match(r"^\s*[¡¿\"']*\s*(?:oye|okey|okay|ok|hola)\b[\s,.:;!?¡¿-]+", texto, re.IGNORECASE)
    if llamada is None:
        return None
    candidatos = {normalizar_nombre(nombre)}
    if normalizar_nombre(nombre) == "zenith":
        candidatos.update(("cenit", "zenit", "senit"))
    if normalizar_nombre(nombre) == "gpt":
        candidatos.update(("gepete", "yipiti"))
    resto = texto[llamada.end():]
    # Comparar palabras completas evita despertar a «Paco» al decir «Pacorro».
    for palabra in re.finditer(r"[^\W_]+(?:-[^\W_]+)*", resto):
        candidato = normalizar_nombre(resto[:palabra.end()])
        if candidato in candidatos:
            return resto[palabra.end():].lstrip(" ,.:;!?¡¿-\"'")
        if len(candidato) > max(map(len, candidatos)):
            break
    return None


@dataclass
class Identidad:
    nombre: str = "Zenith"
    activacion: bool = False
    muestras: list[list[float]] = field(default_factory=list)

    @classmethod
    def cargar(cls) -> Identidad:
        ruta = ruta_configuracion()
        try:
            datos = json.loads(ruta.read_text())
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as error:
            raise ErrorIdentidad(f"No se pudo leer tu perfil de voz: {error}") from error
        try:
            if not isinstance(datos, dict) or not isinstance(datos.get("nombre"), str):
                raise ValueError("El formato del perfil no es válido.")
            if datos["version"] == 1:
                raise ValueError("Se registró con el método anterior. Vuelve a registrar tu voz diciendo tu llamada.")
            if datos["version"] != VERSION_PERFIL or datos["modelo_sha256"] != SHA256:
                raise ValueError("El perfil pertenece a otro modelo de voz.")
            nombre = validar_nombre(datos["nombre"])
            muestras = datos["muestras"]
            if type(datos["activacion"]) is not bool or not isinstance(muestras, list):
                raise ValueError("El formato del perfil no es válido.")
            if muestras:
                if (len(muestras) != 3 or any(
                    not isinstance(vector, list) or len(vector) != DIMENSIONES_VOZ
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector)
                    or sum(v * v for v in vector) < 1e-12
                    for vector in muestras
                )):
                    raise ValueError("Las muestras del perfil no son válidas.")
            if datos["activacion"] and not muestras:
                raise ValueError("Falta registrar tu voz.")
            return cls(nombre, datos["activacion"], muestras)
        except (KeyError, TypeError, ValueError) as error:
            raise ErrorIdentidad(f"No se puede utilizar tu perfil de voz: {error}") from error

    def guardar(self) -> None:
        if self.activacion and len(self.muestras) != 3:
            raise ErrorIdentidad("Registra las tres muestras de tu voz antes de activar la escucha.")
        ruta = ruta_configuracion()
        ruta.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        datos = {"version": VERSION_PERFIL, "modelo_sha256": SHA256, "nombre": validar_nombre(self.nombre),
                 "activacion": self.activacion, "muestras": self.muestras}
        temporal = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=ruta.parent, delete=False) as salida:
                temporal = Path(salida.name)
                json.dump(datos, salida, ensure_ascii=False, allow_nan=False)
                salida.write("\n")
            temporal.replace(ruta)
        finally:
            if temporal is not None:
                temporal.unlink(missing_ok=True)


def cargar_runtime():
    ruta = Path(os.environ.get("BOOKOS_RUNTIME_VOZ", carpeta_datos() / "runtime-voz" / VERSION_RUNTIME))
    if ruta.is_dir() and str(ruta) not in sys.path:
        sys.path.insert(0, str(ruta))
    try:
        return importlib.import_module("sherpa_onnx")
    except ImportError as error:
        raise ErrorIdentidad("Falta preparar el reconocimiento de tu voz.") from error


def identidad_preparada() -> bool:
    """Sin importar sherpa: decide si hay que pedir permiso para descargar."""
    runtime = Path(os.environ.get("BOOKOS_RUNTIME_VOZ", carpeta_datos() / "runtime-voz" / VERSION_RUNTIME))
    return (carpeta_datos() / "modelos" / MODELO).is_file() and (
        runtime.is_dir() or importlib.util.find_spec("sherpa_onnx") is not None
    )


def preparar_identidad() -> None:
    base = carpeta_datos()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    runtime = Path(os.environ.get("BOOKOS_RUNTIME_VOZ", base / "runtime-voz" / VERSION_RUNTIME))
    with tempfile.TemporaryDirectory(prefix=".identidad-", dir=base) as directorio:
        temporal = Path(directorio)
        try:
            cargar_runtime()
        except ErrorIdentidad:
            # El runtime ya es una dependencia opcional del proyecto. Se aísla
            # igual que preparar-voz.py, sin tocar los paquetes globales.
            subprocess.run([
                sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                "--target", str(temporal / "runtime"), f"sherpa-onnx=={VERSION_RUNTIME}",
            ], check=True, capture_output=True, timeout=300)
            runtime.parent.mkdir(parents=True, exist_ok=True)
            (temporal / "runtime").replace(runtime)
            importlib.invalidate_caches()
            cargar_runtime()
        destino = base / "modelos" / MODELO
        if destino.is_file() and huella_modelo(destino) == SHA256:
            return
        archivo = temporal / MODELO
        with urlopen(URL, timeout=30) as entrada, archivo.open("wb") as salida:
            while bloque := entrada.read(1024 * 1024):
                salida.write(bloque)
        if huella_modelo(archivo) != SHA256:
            raise ErrorIdentidad("El modelo descargado no coincide con la huella verificada.")
        destino.parent.mkdir(parents=True, exist_ok=True)
        archivo.replace(destino)


def huella_modelo(ruta: Path) -> str:
    with ruta.open("rb") as entrada:
        return hashlib.file_digest(entrada, "sha256").hexdigest()


class VerificadorVoz:
    def __init__(self, muestras: list[list[float]], modelo: Path | None = None) -> None:
        modelo = modelo or carpeta_datos() / "modelos" / MODELO
        if not modelo.is_file():
            raise ErrorIdentidad("Falta el modelo para reconocer tu voz. Abre la configuración del asistente.")
        if huella_modelo(modelo) != SHA256:
            raise ErrorIdentidad("El modelo de voz está dañado. Vuelve a prepararlo desde la configuración.")
        sherpa = cargar_runtime()
        import numpy as np

        configuracion = sherpa.SpeakerEmbeddingExtractorConfig(model=str(modelo), num_threads=2, provider="cpu")
        if not configuracion.validate():
            raise ErrorIdentidad("No se pudo abrir el modelo para reconocer tu voz.")
        self.extractor = sherpa.SpeakerEmbeddingExtractor(configuracion)
        self.bloqueo = threading.Lock()
        self.perfil = None
        if muestras:
            self.perfil = self._unitario(np.mean([self._unitario(m) for m in muestras], axis=0))
            if self.perfil.shape != (self.extractor.dim,):
                raise ErrorIdentidad("El perfil no corresponde al modelo de voz instalado.")

    @staticmethod
    def _unitario(vector):
        import numpy as np

        vector = np.asarray(vector, dtype=np.float32)
        norma = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or norma < 1e-6:
            raise ErrorIdentidad("No hay suficiente voz en la muestra. Vuelve a grabarla.")
        return vector / norma

    def extraer(self, pcm: bytes) -> list[float]:
        import numpy as np

        if len(pcm) < 32000:
            raise ErrorIdentidad("Habla durante al menos un segundo para reconocer tu voz.")
        muestras = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        with self.bloqueo:
            flujo = self.extractor.create_stream()
            flujo.accept_waveform(sample_rate=16000, waveform=muestras)
            flujo.input_finished()
            if not self.extractor.is_ready(flujo):
                raise ErrorIdentidad("No hay suficiente voz en la muestra. Vuelve a grabarla.")
            return self._unitario(self.extractor.compute(flujo)).tolist()

    def similitud(self, pcm: bytes) -> float:
        import numpy as np

        if self.perfil is None:
            raise ErrorIdentidad("Todavía no has registrado tu voz.")
        # En órdenes largas se comprueban también los extremos: promediar toda
        # la frase puede esconder un cambio de hablante después de la llamada.
        fragmentos = (pcm,) if len(pcm) <= 192000 else (pcm[:96000], pcm[-96000:])
        return min(float(np.dot(self.extraer(fragmento), self.perfil)) for fragmento in fragmentos)

    def verificar(self, pcm: bytes) -> bool:
        return self.similitud(pcm) >= UMBRAL_ESCUCHA

    @staticmethod
    def comprobar_registro(muestras: list[list[float]]) -> None:
        import numpy as np

        vectores = [VerificadorVoz._unitario(muestra) for muestra in muestras]
        # Las tomas son llamadas cortas, como al escuchar: mismo umbral.
        if any(float(np.dot(a, b)) < UMBRAL_ESCUCHA for i, a in enumerate(vectores) for b in vectores[i + 1:]):
            raise ErrorIdentidad("Esta frase no se parece a las anteriores. Repítela en un lugar tranquilo; si vuelve a pasar, repite también las otras.")
