"""Fixtures GGUF sintéticos. No descargan ni ejecutan modelos."""

import copy
import hashlib
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from zenith_lm.configuracion import ConfigZenith
from zenith_lm import verificar_release as release


CFG = ConfigZenith(256, 1, 4, 2, 64, 256, 32)
TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>",
          *(f"<|reservado_{i:02d}|>" for i in range(5, 32)))
REPO = "https://github.com/Evelynx08/bookos-ai"
REV = "44f6af0c384272310384513e8405e24d5870e1cb"
MOTOR = {"repositorio": "https://github.com/ggml-org/llama.cpp", "revision": "be" * 20}


def _u64(n):
    return struct.pack("<Q", n)


def _cadena(s):
    b = s.encode()
    return _u64(len(b)) + b


def _gguf(formato="f32", *, falso_tipo=False, solapar=False, vocabulario=TOKENS):
    entero = lambda x: struct.pack("<I", x)
    real = lambda x: struct.pack("<f", x)
    array = lambda items: struct.pack("<IQ", 8, len(items)) + b"".join(map(_cadena, items))
    tipo_archivo = release._FORMATOS[formato][0]
    meta = {
        "general.architecture": (8, _cadena("qwen3")),
        "general.file_type": (4, entero(tipo_archivo)),
        "qwen3.context_length": (4, entero(CFG.contexto)),
        "qwen3.embedding_length": (4, entero(CFG.dim)),
        "qwen3.block_count": (4, entero(CFG.capas)),
        "qwen3.feed_forward_length": (4, entero(CFG.ffn)),
        "qwen3.attention.head_count": (4, entero(CFG.cabezas)),
        "qwen3.attention.head_count_kv": (4, entero(CFG.cabezas_kv)),
        "qwen3.attention.key_length": (4, entero(CFG.dim_cabeza)),
        "qwen3.attention.value_length": (4, entero(CFG.dim_cabeza)),
        "qwen3.attention.layer_norm_rms_epsilon": (6, real(CFG.epsilon)),
        "qwen3.rope.dimension_count": (4, entero(CFG.dim_cabeza)),
        "qwen3.rope.freq_base": (6, real(CFG.theta)),
        "tokenizer.ggml.model": (8, _cadena("gpt2")),
        "tokenizer.ggml.pre": (8, _cadena("qwen2")),
        "tokenizer.ggml.bos_token_id": (4, entero(1)),
        "tokenizer.ggml.eos_token_id": (4, entero(2)),
        "tokenizer.ggml.padding_token_id": (4, entero(0)),
        "tokenizer.ggml.tokens": (9, array(vocabulario)),
        "tokenizer.ggml.merges": (9, array([])),
    }
    if formato != "f32":
        meta["general.quantization_version"] = (4, entero(2))
    metadata = b"".join(_cadena(k) + entero(tipo) + v for k, (tipo, v) in meta.items())
    formas = CFG.formas()
    cabecera = struct.pack("<4sIQQ", b"GGUF", 3, len(formas), len(meta)) + metadata
    offset = 0
    for nombre, forma in formas.items():
        forma = forma[::-1]
        tipo = 0
        if not falso_tipo and len(forma) > 1:
            tipo = release._FORMATOS[formato][1]
        bloque, tam = release._TIPOS[tipo]
        cabecera += _cadena(nombre) + struct.pack(f"<I{len(forma)}QIQ", len(forma), *forma,
                                                 tipo, 0 if solapar else offset)
        offset += math.prod(forma) // bloque * tam
        offset = (offset + 31) // 32 * 32
    return cabecera + bytes((-len(cabecera)) % 32 + offset)


class EvidenciaRelease(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.r = Path(tmp.name)
        preset = patch.dict(release.PRESETS, {"125m": CFG})
        preset.start()
        self.addCleanup(preset.stop)
        self.m = {
            "version": 1, "modelo": "125m", "visibilidad": "privada",
            "origen": {"repositorio": REPO, "revision": REV}, "artefactos": {},
        }

    def poner(self, rol, ruta, contenido):
        if not isinstance(contenido, bytes):
            contenido = json.dumps(contenido).encode()
        (self.r / ruta).write_bytes(contenido)
        digest = hashlib.sha256(contenido).hexdigest()
        self.m["artefactos"][rol] = {"ruta": ruta, "sha256": digest}
        return digest

    def verificar(self, *, clave=None, revision=REV):
        datos = json.dumps(self.m).encode()
        (self.r / "release.json").write_bytes(datos)
        return release.verificar(self.r, "release.json", clave or hashlib.sha256(datos).hexdigest(),
                                 REPO, revision)

    def cargar_base(self, **gguf):
        self.punto = self.poner("checkpoint", "estado.pt", b"checkpoint-sintetico")
        self.tok = self.poner("tokenizador", "tokenizer.json",
                              {"model": {"type": "BPE", "vocab": dict(zip(TOKENS, range(32))), "merges": []}})
        self.fp = self.poner("gguf_f32", "f32.gguf", _gguf(**gguf))

    def paridad(self):
        return {
            "motor": MOTOR,
            "checkpoint_sha256": self.punto, "tokenizador_sha256": self.tok, "gguf_f32_sha256": self.fp,
            "muestras_por_idioma": {"es": 4, "en": 4}, "tokenizacion_exacta": True,
            "logits_comparados": 256, "error_max_abs_logits": 0.0007,
            "controles_plantilla_segmentada": [3, 4, 3], "delta_min_theta": 0.2, "delta_min_sin_qk_norm": 0.3,
        }

    def test_sin_artefactos_o_evidencia_no_declara_etapa_cerrada(self):
        informe = self.verificar()
        self.assertTrue(all(informe[e]["estado"] == "pendiente" for e in ("5.1", "5.2", "8.2")))
        self.cargar_base()
        self.poner("gguf_q8_0", "q8.gguf", _gguf("q8_0"))
        self.poner("licencia", "LICENCIA.txt", b"licencia sintetica")
        self.poner("paquete", "modelo.zip", b"paquete sintetico")
        informe = self.verificar()
        self.assertTrue(all(informe[e]["estado"] == "parcial" for e in ("5.1", "5.2", "8.2")))
        self.assertTrue(informe["8.2"]["licencia_y_paquete_bytes_verificados"])
        self.assertFalse(informe["8.2"]["actualizaciones_firmadas_verificadas"])
        self.assertEqual(informe["acciones"], {"inferencia_reejecutada": False, "firmado": False, "publicado": False})

    def test_evidencia_fijada_matematica_y_cuantizada(self):
        self.cargar_base()
        self.poner("paridad", "paridad.json", self.paridad())
        self.m["politica_cuantizacion"] = {"evaluacion_sha256": "c" * 64,
                                          "delta_max_bpb": 0.03, "muestras_minimas": 100}
        for formato in ("q8_0", "q4_k_m"):
            quant = self.poner(f"gguf_{formato}", f"{formato}.gguf", _gguf(formato))
            informe = {
                "motor": MOTOR, "formato": formato, "tokenizador_sha256": self.tok,
                "entrada_sha256": self.fp, "salida_sha256": quant,
                "evaluacion_sha256": "c" * 64, "muestras_por_idioma": {"es": 100, "en": 100},
                "bpb_f32": {"es": 0.9, "en": 1.0}, "bpb_cuantizado": {"es": 0.91, "en": 1.02},
            }
            self.poner(f"calidad_{formato}", f"calidad-{formato}.json", informe)
        salida = self.verificar()
        self.assertEqual(salida["5.1"]["estado"], "evidencia_local_validada")
        self.assertEqual(salida["5.2"]["estado"], "evidencia_local_validada")
        self.assertEqual(salida["8.2"]["estado"], "pendiente")
        informe["bpb_cuantizado"]["en"] = 1.4
        self.poner("calidad_q4_k_m", "calidad-q4_k_m.json", informe)
        with self.assertRaisesRegex(release.ErrorRelease, "BPB"):
            self.verificar()

    def test_se_rechaza_manifiesto_alterado_origen_distinto_o_visibilidad_publica(self):
        with self.assertRaisesRegex(release.ErrorRelease, "SHA-256"):
            self.verificar(clave="a" * 64)
        with self.assertRaisesRegex(release.ErrorRelease, "origen"):
            self.verificar(revision="f" * 40)
        self.m["visibilidad"] = "publica"
        with self.assertRaisesRegex(release.ErrorRelease, "origen"):
            self.verificar()

    def test_descarta_rutas_fuera_de_la_carpeta_o_con_enlace(self):
        for ruta in ("../externo", "/tmp/basura", "a/../archivo", "a\\archivo", "a//b"):
            with self.subTest(ruta=ruta):
                self.m["artefactos"]["checkpoint"] = {"ruta": ruta, "sha256": "f" * 64}
                with self.assertRaises(release.ErrorRelease):
                    self.verificar()
        with TemporaryDirectory() as externo:
            p = Path(externo) / "sintetico"
            p.write_bytes(b"fixture")
            self.m["artefactos"]["checkpoint"] = {
                "ruta": "enlace", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            (self.r / "enlace").symlink_to(p)
            with self.assertRaisesRegex(release.ErrorRelease, "raíz privada"):
                self.verificar()

    def test_detecta_alteraciones_del_archivo_o_de_la_tabla_de_tensores(self):
        self.cargar_base()
        original = (self.r / "f32.gguf").read_bytes()
        (self.r / "f32.gguf").write_bytes(original[:-4096])
        with self.assertRaisesRegex(release.ErrorRelease, "SHA-256"):
            self.verificar()
        self.poner("gguf_f32", "f32.gguf", original[:-4096])
        with self.assertRaisesRegex(release.ErrorRelease, "truncados"):
            self.verificar()
        self.cargar_base(solapar=True)
        with self.assertRaisesRegex(release.ErrorRelease, "solapados"):
            self.verificar()

    def test_el_nombre_no_acredita_cuantizacion_ni_vocabulario(self):
        self.cargar_base()
        self.poner("gguf_q8_0", "q8.gguf", _gguf("q8_0", falso_tipo=True))
        with self.assertRaisesRegex(release.ErrorRelease, "no aparece"):
            self.verificar()
        del self.m["artefactos"]["gguf_q8_0"]
        self.cargar_base(vocabulario=(*TOKENS[:-1], "distinto"))
        with self.assertRaisesRegex(release.ErrorRelease, r"tokenizer.ggml.tokens"):
            self.verificar()

    def test_paridad_de_otro_modelo_o_sin_controles_no_autoriza(self):
        self.cargar_base()
        paridad = self.paridad()
        for variante in (dict(paridad, gguf_f32_sha256="b" * 64),
                         dict(paridad, error_max_abs_logits=0.01),
                         dict(paridad, muestras_por_idioma={"ca": 4, "en": 4})):
            with self.subTest(variante=variante):
                self.poner("paridad", "paridad.json", copy.deepcopy(variante))
                with self.assertRaisesRegex(release.ErrorRelease, "paridad"):
                    self.verificar()


if __name__ == "__main__":
    unittest.main()
