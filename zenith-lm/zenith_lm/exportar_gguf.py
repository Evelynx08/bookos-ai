"""Exportación local GGUF v3 de Zenith, con pesos FP32 y embeddings atados."""

import json
import os
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from zenith_data.conversaciones import PLANTILLA_CHAT

from .configuracion import ConfigZenith
from .tokenizador import ESPECIALES, cargar

ALINEACION = 32
UINT32, INT32, FLOAT32, BOOL, CADENA, ARRAY = 4, 5, 6, 7, 8, 9


def _cadena(valor: str) -> bytes:
    datos = valor.encode("utf-8")
    return struct.pack("<Q", len(datos)) + datos


def _campo(archivo, tipo, valor):
    if tipo == CADENA:
        archivo.write(_cadena(valor))
    elif tipo == ARRAY:
        elemento, valores = valor
        archivo.write(struct.pack("<IQ", elemento, len(valores)))
        for v in valores:
            _campo(archivo, elemento, v)
    else:
        archivo.write(struct.pack({UINT32: "<I", INT32: "<i", FLOAT32: "<f", BOOL: "<?"}[tipo], valor))


def _alinear(offset: int) -> int:
    return (offset + ALINEACION - 1) // ALINEACION * ALINEACION


def exportar(ruta: Path, cfg: ConfigZenith, pesos: dict[str, np.ndarray], ruta_tokenizador: Path) -> None:
    cfg.exigir_c0("La exportación a GGUF qwen3")
    tokenizador = cargar(ruta_tokenizador)
    if tokenizador.get_vocab_size() != cfg.vocabulario:
        raise ValueError("El vocabulario del tokenizador no coincide con la configuración")
    modelo = json.loads(tokenizador.to_str())["model"]
    tokens = [tokenizador.id_to_token(i) for i in range(cfg.vocabulario)]
    fusiones = [" ".join(par) if isinstance(par, list) else par for par in modelo["merges"]]
    metadatos = {
        "general.architecture": (CADENA, "qwen3"),
        "general.name": (CADENA, "Zenith LM"),
        "general.alignment": (UINT32, ALINEACION),
        "general.file_type": (UINT32, 0),
        "qwen3.context_length": (UINT32, cfg.contexto),
        "qwen3.embedding_length": (UINT32, cfg.dim),
        "qwen3.block_count": (UINT32, cfg.capas),
        "qwen3.feed_forward_length": (UINT32, cfg.ffn),
        "qwen3.attention.head_count": (UINT32, cfg.cabezas),
        "qwen3.attention.head_count_kv": (UINT32, cfg.cabezas_kv),
        "qwen3.attention.key_length": (UINT32, cfg.dim_cabeza),
        "qwen3.attention.value_length": (UINT32, cfg.dim_cabeza),
        "qwen3.attention.layer_norm_rms_epsilon": (FLOAT32, cfg.epsilon),
        "qwen3.rope.dimension_count": (UINT32, cfg.dim_cabeza),
        "qwen3.rope.freq_base": (FLOAT32, cfg.theta),
        "tokenizer.ggml.model": (CADENA, "gpt2"),
        "tokenizer.ggml.pre": (CADENA, "qwen2"),
        "tokenizer.ggml.tokens": (ARRAY, (CADENA, tokens)),
        "tokenizer.ggml.merges": (ARRAY, (CADENA, fusiones)),
        "tokenizer.ggml.token_type": (ARRAY, (INT32, [3] * len(ESPECIALES) + [1] * (len(tokens) - len(ESPECIALES)))),
        "tokenizer.ggml.padding_token_id": (UINT32, 0),
        "tokenizer.ggml.bos_token_id": (UINT32, 1),
        "tokenizer.ggml.eos_token_id": (UINT32, 2),
        "tokenizer.ggml.add_bos_token": (BOOL, False),
        "tokenizer.ggml.add_eos_token": (BOOL, False),
        "tokenizer.ggml.normalizer.nfc": (BOOL, False),
        "tokenizer.chat_template": (CADENA, PLANTILLA_CHAT),
    }
    formas = cfg.formas()
    if pesos.keys() != formas.keys():
        raise ValueError("Los nombres de tensor no coinciden con la configuración")
    for nombre, forma in formas.items():
        matriz = pesos[nombre]
        if matriz.shape != forma or matriz.dtype != np.dtype("float32") or not np.isfinite(matriz).all():
            raise ValueError(f"Se necesita un tensor FP32 finito de forma {forma}: {nombre}")

    with NamedTemporaryFile(dir=ruta.parent, prefix=".zenith-") as archivo:
        archivo.write(struct.pack("<4sIQQ", b"GGUF", 3, len(formas), len(metadatos)))
        for clave, (tipo, valor) in metadatos.items():
            archivo.write(_cadena(clave) + struct.pack("<I", tipo))
            _campo(archivo, tipo, valor)
        offset = 0
        for nombre, forma in formas.items():
            archivo.write(_cadena(nombre) + struct.pack("<I", len(forma)))
            archivo.write(struct.pack(f"<{len(forma)}QIQ", *reversed(forma), 0, offset))
            offset = _alinear(offset + pesos[nombre].nbytes)
        archivo.write(bytes(_alinear(archivo.tell()) - archivo.tell()))
        for matriz in (pesos[nombre] for nombre in formas):
            archivo.write(memoryview(np.ascontiguousarray(matriz, dtype="<f4")).cast("B"))
            archivo.write(bytes(_alinear(matriz.nbytes) - matriz.nbytes))
        archivo.flush()
        # El destino solo se publica después de escribir todos los tensores.
        os.link(archivo.name, ruta)
