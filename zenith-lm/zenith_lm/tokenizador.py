"""BPE de bytes con el pretokenizador qwen2 que usa llama.cpp."""

import argparse
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

ESPECIALES = (
    "<|pad|>", "<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>",
    *(f"<|reservado_{i:02d}|>" for i in range(5, 32)),
)
PATRON = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def entrenar(textos: Iterable[str], ruta: Path, vocabulario: int = 32768) -> Tokenizer:
    if not len(ESPECIALES) + 256 <= vocabulario <= 65535:
        raise ValueError("El vocabulario debe cubrir el alfabeto de bytes y caber en uint16")
    tokenizador = Tokenizer(models.BPE())
    tokenizador.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATRON), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tokenizador.decoder = decoders.ByteLevel()
    tokenizador.train_from_iterator(textos, trainers.BpeTrainer(
        vocab_size=vocabulario, special_tokens=list(ESPECIALES),
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()), show_progress=False,
    ))
    contenido = tokenizador.to_str().encode("utf-8")
    ruta.write_bytes(contenido)
    _ruta_huella(ruta).write_text(sha256(contenido).hexdigest() + "\n", encoding="ascii")
    return cargar(ruta)


def _ruta_huella(ruta: Path) -> Path:
    return ruta.with_suffix(ruta.suffix + ".sha256")


def cargar(ruta: Path) -> Tokenizer:
    contenido = ruta.read_bytes()
    if sha256(contenido).hexdigest() != _ruta_huella(ruta).read_text(encoding="ascii").strip():
        raise ValueError("La huella SHA-256 del tokenizador no coincide")
    tokenizador = Tokenizer.from_str(contenido.decode("utf-8"))
    if any(tokenizador.token_to_id(t) != i for i, t in enumerate(ESPECIALES)):
        raise ValueError("IDs de control incompatibles")
    # tokenizers no serializa esta opción. La plantilla inserta los IDs de control aparte.
    tokenizador.encode_special_tokens = True
    return tokenizador


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("salida", type=Path)
    parser.add_argument("--vocabulario", type=int, default=32768)
    args = parser.parse_args()
    with args.corpus.open(encoding="utf-8", newline="") as corpus:
        tok = entrenar(corpus, args.salida, args.vocabulario)
    print(f"{tok.get_vocab_size()} tokens en {args.salida}")


if __name__ == "__main__":
    main()
