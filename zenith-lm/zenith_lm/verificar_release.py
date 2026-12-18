"""Verifica evidencia local de Zenith 125M (5.1, 5.2, 8.2); nunca publica, firma ni ejecuta pesos.

    python -m zenith_lm.verificar_release RAIZ release.json \
      --sha256-manifiesto DIGEST --repositorio URL --revision COMMIT [--exigir 5.1]

Manifiesto (JSON): version=1, modelo="125m", visibilidad="privada", origen=
{repositorio, revision}, artefactos={rol: {ruta, sha256}}. Roles: checkpoint,
tokenizador, gguf_f32, paridad, gguf_q8_0, gguf_q4_k_m, calidad_q8_0,
calidad_q4_k_m, licencia, paquete. Las rutas son relativas a RAIZ; el hash del
manifiesto se obtiene de un registro privado independiente. Declarar una ruta
no equivale a comprobar los derechos, la matemática, ni la autenticidad.

La prueba de paridad usa logits F32 cotejados con el checkpoint, tokenización
exacta, controles de sensibilidad y entradas ES/EN. La comparación cuantizada
exige un informe pareado sobre un conjunto fijado, con límites de degradación
preacordados en el manifiesto (politica_cuantizacion). Ver los fixtures del
módulo de pruebas para el esquema de evidencia. Nunca se reejecuta inferencia.
"""

from collections import Counter
from contextlib import contextmanager
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from urllib.parse import urlsplit

from .configuracion import PRESETS

_SHA = re.compile(r"[0-9a-f]{64}")
_REV = re.compile(r"[0-9a-f]{40}")
_ROLES = {
    "checkpoint", "tokenizador", "gguf_f32", "paridad", "gguf_q8_0", "gguf_q4_k_m",
    "calidad_q8_0", "calidad_q4_k_m", "licencia", "paquete",
}
_CUANTIZADOR = "https://github.com/ggml-org/llama.cpp"
# IDs y bloques de ggml: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
_TIPOS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 6: (32, 22), 8: (32, 34),
          12: (256, 144), 13: (256, 176), 14: (256, 210)}
_FORMATOS = {"f32": (0, 0, {0}), "q8_0": (7, 8, {0, 1, 8}),
             "q4_k_m": (15, 12, {0, 1, 2, 6, 8, 12, 13, 14})}
_UINT32, _FLOAT32, _CADENA, _ARRAY = 4, 6, 8, 9
_TAM_ESCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_JSON_MAX = 32 * 2**20
_GGUF_CABECERA_MAX = 32 * 2**20
_LIMITE_ARCHIVO = 64 * 2**30
_IDIOMAS = {"es", "en"}


class ErrorRelease(ValueError):
    """Evidencia inválida o inconsistente. No se debe promover el artefacto."""


def _exigir(condicion, mensaje):
    if not condicion:
        raise ErrorRelease(mensaje)


def _cadena_patron(patron, valor):
    return isinstance(valor, str) and patron.fullmatch(valor) is not None


def _url_https(valor):
    if not isinstance(valor, str):
        return False
    try:
        u = urlsplit(valor)
        return bool(u.scheme == "https" and u.hostname and u.path.strip("/")
                    and not (u.username or u.password or u.fragment or u.query))
    except ValueError:
        return False


def _claves_unicas(pares):
    objeto = {}
    for clave, valor in pares:
        _exigir(clave not in objeto, "JSON con clave repetida")
        objeto[clave] = valor
    return objeto


def _json(archivo):
    contenido = archivo.read(_JSON_MAX + 1)
    _exigir(len(contenido) <= _JSON_MAX, "JSON demasiado grande")
    try:
        datos = json.loads(contenido, object_pairs_hook=_claves_unicas)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as err:
        raise ErrorRelease("JSON inválido") from err
    _exigir(isinstance(datos, dict), "Se esperaba un objeto JSON")
    return datos


def _componentes(ruta):
    _exigir(isinstance(ruta, str) and 0 < len(ruta) < 1024 and "\\" not in ruta
            and not any(ord(c) < 32 or ord(c) == 127 for c in ruta), "Ruta no permitida")
    partes = ruta.split("/")
    _exigir(len(partes) <= 16 and all(p not in ("", ".", "..") for p in partes),
            "La ruta debe quedar bajo la raíz privada")
    return partes


@contextmanager
def _abrir_fijado(raiz_fd, ruta, digest):
    _exigir(_cadena_patron(_SHA, digest), "Falta un SHA-256 de 64 hexadecimales")
    partes = _componentes(ruta)
    fd = os.dup(raiz_fd)
    try:
        for componente in partes[:-1]:
            hijo = os.open(componente, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = hijo
        archivo_fd = os.open(partes[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(archivo_fd, "rb") as archivo:
            antes = os.fstat(archivo.fileno())
            _exigir(stat.S_ISREG(antes.st_mode) and antes.st_nlink == 1
                    and 0 < antes.st_size <= _LIMITE_ARCHIVO, "El archivo no es regular, único o de tamaño válido")
            _exigir(hashlib.file_digest(archivo, "sha256").hexdigest() == digest, "SHA-256 no coincide")
            archivo.seek(0)
            yield archivo, antes.st_size
            despues = os.fstat(archivo.fileno())
            _exigir((antes.st_size, antes.st_mtime_ns, antes.st_ctime_ns) ==
                    (despues.st_size, despues.st_mtime_ns, despues.st_ctime_ns),
                    "El archivo cambió durante la comprobación")
    except OSError as err:
        raise ErrorRelease("No se pudo abrir un archivo regular dentro de la raíz privada") from err
    finally:
        os.close(fd)


def _vocabulario(archivo, esperadas):
    datos = _json(archivo)
    _exigir(isinstance(datos.get("model"), dict) and datos["model"].get("type") == "BPE",
            "El tokenizador no declara BPE")
    vocab = datos["model"].get("vocab")
    _exigir(isinstance(vocab, dict) and len(vocab) == esperadas
            and all(type(i) is int and 0 <= i < esperadas for i in vocab.values())
            and len(set(vocab.values())) == esperadas, "Vocabulario incompatible")
    listas = datos["model"].get("merges")
    _exigir(isinstance(listas, list)
            and all(isinstance(m, str) or (isinstance(m, list) and len(m) == 2
                                          and all(isinstance(p, str) for p in m)) for m in listas),
            "Fusiones BPE incompatibles")
    tokens = tuple(sorted(vocab, key=vocab.__getitem__))
    _exigir(tokens[:5] == ("<|pad|>", "<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>"),
            "Tokens de control incompatibles")
    return tokens, tuple(m if isinstance(m, str) else " ".join(m) for m in listas)


class _Cabecera:
    def __init__(self, archivo, bytes_total):
        self.f = archivo
        self.limite = min(bytes_total, _GGUF_CABECERA_MAX)

    def leer(self, n):
        _exigir(0 <= n <= self.limite - self.f.tell(), "Cabecera GGUF truncada o demasiado grande")
        datos = self.f.read(n)
        _exigir(len(datos) == n, "GGUF truncado")
        return datos

    def struct(self, fmt):
        return struct.unpack("<" + fmt, self.leer(struct.calcsize("<" + fmt)))

    def cadena(self, interpretar=True):
        n, = self.struct("Q")
        _exigir(n <= 2**20, "Cadena GGUF demasiado grande")
        datos = self.leer(n)
        if interpretar:
            try:
                return datos.decode("utf-8")
            except UnicodeError as err:
                raise ErrorRelease("Cadena GGUF inválida") from err

    def valor(self, tipo, interpretar):
        if tipo == _CADENA:
            return self.cadena(interpretar)
        if tipo == _ARRAY:
            elemento, n = self.struct("IQ")
            _exigir(n <= 1_000_000, "Array GGUF demasiado grande")
            if elemento == _CADENA:
                if interpretar:
                    return tuple(self.cadena() for _ in range(n))
                for _ in range(n):
                    self.cadena(False)
            else:
                _exigir(elemento in _TAM_ESCALAR, "Array GGUF no admitido")
                self.leer(n * _TAM_ESCALAR[elemento])
            return None
        _exigir(tipo in _TAM_ESCALAR, "Tipo GGUF no admitido")
        dato = self.leer(_TAM_ESCALAR[tipo])
        if tipo == _UINT32:
            return int.from_bytes(dato, "little")
        if tipo == _FLOAT32:
            return struct.unpack("<f", dato)[0]
        return None


def _inspeccionar_gguf(archivo, bytes_total, formato, cfg, vocabulario):
    cab = _Cabecera(archivo, bytes_total)
    magic, version, n_tensores, n_metadatos = cab.struct("4sIQQ")
    formas = {n: d[::-1] for n, d in cfg.formas().items()}
    _exigir(magic == b"GGUF" and version == 3 and n_tensores == len(formas)
            and 0 < n_metadatos <= 1024, "Cabecera GGUF v3 de Zenith incompatible")
    tipo_archivo, tipo_principal, admitidos = _FORMATOS[formato]
    def f32(n):
        return struct.unpack("<f", struct.pack("<f", n))[0]

    esperados = {
        "general.architecture": (_CADENA, "qwen3"),
        "general.file_type": (_UINT32, tipo_archivo),
        "qwen3.context_length": (_UINT32, cfg.contexto),
        "qwen3.embedding_length": (_UINT32, cfg.dim),
        "qwen3.block_count": (_UINT32, cfg.capas),
        "qwen3.feed_forward_length": (_UINT32, cfg.ffn),
        "qwen3.attention.head_count": (_UINT32, cfg.cabezas),
        "qwen3.attention.head_count_kv": (_UINT32, cfg.cabezas_kv),
        "qwen3.attention.key_length": (_UINT32, cfg.dim_cabeza),
        "qwen3.attention.value_length": (_UINT32, cfg.dim_cabeza),
        "qwen3.attention.layer_norm_rms_epsilon": (_FLOAT32, f32(cfg.epsilon)),
        "qwen3.rope.dimension_count": (_UINT32, cfg.dim_cabeza),
        "qwen3.rope.freq_base": (_FLOAT32, f32(cfg.theta)),
        "tokenizer.ggml.model": (_CADENA, "gpt2"),
        "tokenizer.ggml.pre": (_CADENA, "qwen2"),
        "tokenizer.ggml.bos_token_id": (_UINT32, 1),
        "tokenizer.ggml.eos_token_id": (_UINT32, 2),
        "tokenizer.ggml.padding_token_id": (_UINT32, 0),
        "tokenizer.ggml.tokens": (_ARRAY, vocabulario[0]),
        "tokenizer.ggml.merges": (_ARRAY, vocabulario[1]),
    }
    visitados = set()
    alineacion = 32
    for _ in range(n_metadatos):
        clave, (tipo,) = cab.cadena(), cab.struct("I")
        _exigir(clave not in visitados, "Clave GGUF duplicada")
        visitados.add(clave)
        valor = cab.valor(tipo, clave in esperados)
        if clave in esperados:
            _exigir((tipo, valor) == esperados[clave], f"Metadato GGUF incompatible: {clave}")
        elif clave == "general.alignment":
            _exigir(tipo == _UINT32 and 8 <= valor <= 4096 and valor & (valor - 1) == 0,
                    "Alineación GGUF inválida")
            alineacion = valor
        elif clave == "general.quantization_version":
            _exigir(tipo == _UINT32 and valor > 0, "Versión de cuantización inválida")
    _exigir(esperados.keys() <= visitados, "Faltan metadatos de Zenith o del tokenizador")
    if formato != "f32":
        _exigir("general.quantization_version" in visitados, "Falta versión de cuantización GGUF")
    intervalos = []
    tipos = Counter()
    for _ in range(n_tensores):
        nombre, (ndim,) = cab.cadena(), cab.struct("I")
        _exigir(nombre in formas and 1 <= ndim <= 4, "Tensor GGUF no esperado o repetido")
        forma = cab.struct(f"{ndim}Q")
        tipo, desplazamiento = cab.struct("IQ")
        _exigir(formas.pop(nombre) == forma and tipo in admitidos and desplazamiento % alineacion == 0,
                "Dimensiones, tipo o posición de tensor incompatibles")
        bloque, tam = _TIPOS[tipo]
        _exigir(forma[0] % bloque == 0, "Tensor GGUF no admite el bloque de su tipo")
        intervalos.append((desplazamiento, desplazamiento + math.prod(forma) // bloque * tam))
        tipos[tipo] += 1
    inicio = (archivo.tell() + alineacion - 1) // alineacion * alineacion
    fin_previo = 0
    for a, b in sorted(intervalos):
        _exigir(fin_previo <= a and inicio + b <= bytes_total, "Tensores GGUF solapados o truncados")
        fin_previo = b
    _exigir(tipos[tipo_principal] > 0, "El tipo anunciado no aparece en los tensores")
    return {"bytes": bytes_total, "version": version, "tensores_por_tipo_ggml": dict(tipos)}


def _revision_motor(informe):
    motor = informe.get("motor")
    _exigir(isinstance(motor, dict) and motor.get("repositorio") == _CUANTIZADOR
            and _cadena_patron(_REV, motor.get("revision")), "Falta fijar el motor de referencia")


def _numero(valor, *, minimo=0):
    return type(valor) in (float, int) and minimo <= valor < math.inf


def _muestras_validas(diccionario):
    return isinstance(diccionario, dict) and diccionario.keys() == _IDIOMAS and all(
        type(n) is int and n > 0 for n in diccionario.values()
    )


def _paridad(informe, digests, cfg):
    _revision_motor(informe)
    _exigir(all(informe.get(f"{rol}_sha256") == digests[rol]
                for rol in ("checkpoint", "tokenizador", "gguf_f32")),
            "El informe de paridad pertenece a otros pesos o tokenizador")
    muestras = informe.get("muestras_por_idioma")
    error = informe.get("error_max_abs_logits")
    _exigir(_muestras_validas(muestras) and informe.get("tokenizacion_exacta") is True
            and informe.get("controles_plantilla_segmentada") == [3, 4, 3]
            and type(informe.get("logits_comparados")) is int
            and informe["logits_comparados"] >= sum(muestras.values()) * cfg.vocabulario
            and _numero(error) and error <= 1e-3
            and all(_numero(informe.get(k)) and informe[k] > 0.1
                    for k in ("delta_min_theta", "delta_min_sin_qk_norm")),
            "La evidencia de paridad no satisface logits, tokenización o controles")
    return {"muestras_por_idioma": muestras, "error_max_abs_logits": error}


def _calidad(informe, politica, digests, rol, ensayos):
    _revision_motor(informe)
    _exigir(informe.get("entrada_sha256") == digests["gguf_f32"]
            and informe.get("salida_sha256") == digests[rol]
            and informe.get("tokenizador_sha256") == digests["tokenizador"]
            and informe.get("formato") == rol.removeprefix("gguf_"),
            "La comparación cuantizada pertenece a otros archivos o formato")
    _exigir(isinstance(politica, dict) and _cadena_patron(_SHA, politica.get("evaluacion_sha256"))
            and politica["evaluacion_sha256"] == informe.get("evaluacion_sha256")
            and _numero(politica.get("delta_max_bpb")) and type(politica.get("muestras_minimas")) is int
            and politica["muestras_minimas"] > 0, "Política de cuantización ausente o incompatible")
    muestras = informe.get("muestras_por_idioma")
    antes, despues = informe.get("bpb_f32"), informe.get("bpb_cuantizado")
    _exigir(_muestras_validas(muestras) and min(muestras.values()) >= politica["muestras_minimas"]
            and isinstance(antes, dict) and isinstance(despues, dict)
            and antes.keys() == despues.keys() == _IDIOMAS
            and all(_numero(antes[i]) and _numero(despues[i]) for i in _IDIOMAS)
            and ensayos[rol]["bytes"] < ensayos["gguf_f32"]["bytes"],
            "Evidencia cuantizada incompleta o sin ahorro de tamaño")
    deltas = {i: despues[i] - antes[i] for i in sorted(_IDIOMAS)}
    _exigir(max(deltas.values()) <= politica["delta_max_bpb"],
            "Degradación de BPB sobre la tolerancia declarada")
    return {"muestras_por_idioma": muestras, "delta_bpb": deltas}


def verificar(raiz: Path, nombre_manifest, sha_manifest, repositorio, revision):
    _exigir(_url_https(repositorio) and _cadena_patron(_REV, revision), "Origen esperado sin fijar")
    try:
        raiz_fd = os.open(raiz, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as err:
        raise ErrorRelease("La raíz privada debe ser un directorio real") from err
    try:
        return _verificar(raiz_fd, nombre_manifest, sha_manifest, repositorio, revision)
    finally:
        os.close(raiz_fd)


def _verificar(raiz_fd, nombre_manifest, sha_manifest, repositorio, revision):
    with _abrir_fijado(raiz_fd, nombre_manifest, sha_manifest) as (archivo, _):
        m = _json(archivo)
    _exigir(type(m.get("version")) is int and m["version"] == 1 and m.get("modelo") == "125m"
            and m.get("visibilidad") == "privada"
            and m.get("origen") == {"repositorio": repositorio, "revision": revision},
            "Manifiesto no corresponde a Zenith 125M privado o al origen esperado")
    roles = m.get("artefactos")
    _exigir(isinstance(roles, dict) and roles.keys() <= _ROLES
            and all(isinstance(x, dict) and x.keys() == {"ruta", "sha256"} for x in roles.values()),
            "Roles o declaraciones de artefacto incompatibles")
    rutas = [_componentes(x["ruta"]) for x in roles.values()] + [_componentes(nombre_manifest)]
    _exigir(len({tuple(p) for p in rutas}) == len(rutas), "No se admiten rutas repetidas")
    cfg = PRESETS["125m"]
    sha = {k: v["sha256"] for k, v in roles.items()}
    artefactos, jsons = {}, {}
    vocab = None
    for rol in ("tokenizador", *sorted(roles.keys() - {"tokenizador"})):
        if rol not in roles:
            continue
        r = roles[rol]
        with _abrir_fijado(raiz_fd, r["ruta"], r["sha256"]) as (f, n):
            artefactos[rol] = {"bytes": n}
            if rol == "tokenizador":
                vocab = _vocabulario(f, cfg.vocabulario)
            elif rol.startswith("gguf_"):
                _exigir(vocab is not None and r["ruta"].endswith(".gguf"),
                        "Un GGUF exige su tokenizador fijado y extensión .gguf")
                artefactos[rol] = _inspeccionar_gguf(f, n, rol.removeprefix("gguf_"), cfg, vocab)
            elif rol == "paridad" or rol.startswith("calidad_"):
                jsons[rol] = _json(f)
    base = {"checkpoint", "tokenizador", "gguf_f32"}
    exportacion = "parcial" if base <= roles.keys() else "pendiente"
    detalles_paridad = None
    if "paridad" in jsons:
        _exigir(base <= roles.keys(), "La paridad no tiene todos sus artefactos")
        detalles_paridad = _paridad(jsons["paridad"], sha, cfg)
        exportacion = "evidencia_local_validada"
    cuantizados = {k for k in roles if k in {"gguf_q8_0", "gguf_q4_k_m"}}
    detalles_cuant = {}
    for calidad in ("calidad_q8_0", "calidad_q4_k_m"):
        if calidad not in jsons:
            continue
        rg = calidad.replace("calidad_", "gguf_", 1)
        _exigir(rg in cuantizados and detalles_paridad, "Faltan el GGUF candidato o una base con paridad")
        detalles_cuant[rg] = _calidad(jsons[calidad], m.get("politica_cuantizacion"), sha, rg,
                                     artefactos)
    return {
        "manifiesto_privado_sha256_verificado": True,
        "artefactos": artefactos,
        "5.1": {"estado": exportacion, "paridad_documentada": detalles_paridad,
                "faltan_artefactos": sorted(base - roles.keys())},
        "5.2": {"estado": "evidencia_local_validada" if detalles_cuant and detalles_cuant.keys() == cuantizados
                else ("parcial" if cuantizados else "pendiente"),
                "comparaciones_documentadas": detalles_cuant},
        "8.2": {"estado": "parcial" if {"licencia", "paquete"} & roles.keys() else "pendiente",
                "licencia_y_paquete_bytes_verificados": {"licencia", "paquete"} <= roles.keys(),
                "derechos_de_distribucion_verificados": False, "actualizaciones_firmadas_verificadas": False},
        "acciones": {"inferencia_reejecutada": False, "firmado": False, "publicado": False},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raiz", type=Path)
    parser.add_argument("manifiesto")
    parser.add_argument("--sha256-manifiesto", required=True)
    parser.add_argument("--repositorio", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--exigir", choices=("5.1", "5.2", "8.2"), action="append", default=[])
    args = parser.parse_args()
    try:
        informe = verificar(args.raiz, args.manifiesto, args.sha256_manifiesto, args.repositorio, args.revision)
    except ErrorRelease as err:
        parser.exit(2, f"Evidencia rechazada: {err}\n")
    print(json.dumps(informe, ensure_ascii=False, indent=2, sort_keys=True))
    raise SystemExit(1 if any(informe[n]["estado"] != "evidencia_local_validada" for n in args.exigir) else 0)


if __name__ == "__main__":
    main()
