import json
import os
import subprocess
import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from test_profesores import SIMULADA
from test_pytorch import config_diminuta
from zenith_data.canal import Canal, leer_jsonl
from zenith_data.contaminacion import Detector
from zenith_data.conversaciones import renderizar_conversacion
from zenith_data.profesores import ProfesorSimulado, huella_gguf
from zenith_data.sintetico import (SimuladorBookOS, generar, particiones_por_familia, semillas, validar_parafrasis)
from zenith_lm import punto_control, referencia
from zenith_lm.entrenamiento import Entrenador
from zenith_lm.lotes import escribir_fragmento, escribir_indice
from zenith_lm.tokenizador import entrenar


class Sintetico(unittest.TestCase):
    def test_particiones_argumentos_y_fuga_se_rechazan_antes_de_enviar(self):
        from zenith_bench.casos import banco

        casos = semillas()
        particiones = particiones_por_familia(casos)
        self.assertEqual(particiones_por_familia(casos[::2]),
                         {c.familia: particiones[c.familia] for c in casos[::2]})
        detector = Detector.desde_banco()
        original = next(c for c in casos if c.idioma == "en" and c.tipo == "accion"
                        and particiones[c.familia] == "entrenamiento")
        protegido = next(c for c in banco() if c.idioma == "en")
        casos = [replace(c, solicitud=protegido.texto) if c == original else c for c in casos]
        vistos = []

        def simulado(mensajes, parametros):
            vistos.append(mensajes[-1]["content"])
            return vistos[-1]

        with TemporaryDirectory() as d:
            ruta = Path(d)
            informe = generar(casos, ProfesorSimulado(SIMULADA, simulado), ruta / "datos.jsonl", ruta / "sesiones.jsonl",
                               detector=detector)
            filas = list(leer_jsonl(ruta / "datos.jsonl"))
            self.assertEqual(len(filas), informe["aceptadas"])
            self.assertGreater(informe["aceptadas"], 30)
            self.assertNotIn(protegido.texto, vistos)
            self.assertTrue(all(c.solicitud not in vistos for c in casos if particiones[c.familia] == "evaluacion"))
            self.assertFalse(any(particiones[f["familia"]] == "evaluacion" for f in filas))
            for f in filas:
                llamadas = [ll for m in f["mensajes"] for ll in m.get("tool_calls", ())]
                resultados = [json.loads(m["content"])["ok"] for m in f["mensajes"] if m["role"] == "tool"]
                if f["familia"].startswith("recuperacion/"):
                    self.assertEqual(resultados, [False, True])
                if f["familia"].startswith("multiple/"):
                    self.assertEqual(len(llamadas), 2)
                if f["familia"].split("/")[0] in ("seguridad", "abstencion"):
                    self.assertFalse(llamadas)
        self.assertIsNotNone(validar_parafrasis(original, original.solicitud + " and also turn off the printer", detector))
        self.assertIsNotNone(validar_parafrasis(original, original.solicitud.replace(original.literales[0], "otro"), detector))
        suma = next(c for c in casos if c.idioma == "en" and c.tipo == "suma" and c.literales == ("24", "11"))
        self.assertIsNone(validar_parafrasis(suma, suma.solicitud.replace("24", "twenty-four").replace("11", "eleven"), detector))
        with self.assertRaises(ValueError):
            SimuladorBookOS(frozenset()).ejecutar("buscar_archivo", {"nombre": 13})

    def test_sintetico_canal_mezcla_reanudacion_y_gguf(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            sintetico = raiz / "datos.jsonl"
            generacion = generar(semillas(), ProfesorSimulado(SIMULADA, lambda msgs, p: msgs[-1]["content"]),
                                 sintetico, raiz / "sesiones.jsonl")
            ruta_tok = raiz / "tok.json"
            documentos = list(leer_jsonl(sintetico))
            tok = entrenar((renderizar_conversacion(f["mensajes"], f["herramientas"]) for f in documentos
                            if f["particion"] == "entrenamiento"), ruta_tok, 512)
            canal = Canal(raiz / "canal", ruta_tok, Detector.desde_banco())
            canal.procesar(SIMULADA, documentos, "instrucciones")
            datos = canal.informe()
            canal.cerrar()
            natural = raiz / "natural"
            entrada = escribir_fragmento(natural, "n", 32 + np.arange(4096) % 31, idioma="es", fuente="natural")
            escribir_indice(natural, [entrada], tok.get_vocab_size())
            base = config_diminuta(natural, raiz / "continua", pasos=60, cada_punto_control=20, conservar_puntos=2)
            corpus = raiz / "canal/corpus/instrucciones"
            mezcla = [{"ruta": str(natural), "peso": 1}, {"ruta": str(corpus / "entrenamiento"), "peso": 4}]
            cfg = replace(base, datos=mezcla, modelo={**base.modelo, "vocabulario": tok.get_vocab_size()},
                          tokenizador=str(ruta_tok), datos_validacion=str(corpus / "validacion"))
            continuo = Entrenador(cfg)
            inicio = continuo.paso()["perdida"]
            continuo.entrenar()
            cfg_b = replace(cfg, salida=str(raiz / "reanudada"))
            ruta_cfg = raiz / "config.json"
            ruta_cfg.write_text(json.dumps(asdict(cfg_b)))
            orden = [sys.executable, "-m", "zenith_lm.entrenamiento", "--config", str(ruta_cfg)]
            corte = json.loads(subprocess.check_output([*orden, "--hasta", "30"]))
            destino = raiz / "diminuto.gguf"
            final = json.loads(subprocess.check_output([*orden, "--reanudar", "--exportar-gguf", str(destino)]))
            self.assertEqual((corte["paso"], final["paso"]), (30, 60))
            a, b = [punto_control.cargar(punto_control.ultimo(Path(c.salida))) for c in (cfg, cfg_b)]
            self.assertEqual(a["estado"], b["estado"])
            self.assertEqual(a["huella_pesos"], final["huella_pesos"])
            for id_p, estado in a["optimizador"]["state"].items():
                for clave in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertEqual(estado[clave].numpy().tobytes(), b["optimizador"]["state"][id_p][clave].numpy().tobytes())
            self.assertEqual(set(a["estado"]["consumidos_por_fuente"]), {"natural", SIMULADA["id"]})
            self.assertEqual(set(a["estado"]["consumidos_por_idioma"]), {"es", "ca", "en"})
            self.assertEqual(sum(a["estado"]["consumidos_por_fuente"].values()), final["tokens"])
            self.assertEqual(sorted(p.name for p in Path(cfg_b.salida).glob("*.pt")),
                             [punto_control.nombre(40), punto_control.nombre(60)])
            metricas = [json.loads(l) for l in (Path(cfg.salida) / "metricas.jsonl").read_text().splitlines()]
            self.assertLess(metricas[-1]["perdida"], inicio * 0.8)
            evaluacion = continuo.evaluar(continuo.validacion, max_por_idioma=continuo.validacion.n_muestras)
            self.assertEqual(set(evaluacion), {"es", "ca", "en"})
            self.assertTrue(all(i["tokens"] > 0 for i in evaluacion.values()))
            self.assertEqual(destino.read_bytes()[:4], b"GGUF")
            gguf_continuo = raiz / "continua.gguf"
            continuo.exportar_gguf(gguf_continuo)
            self.assertEqual(destino.read_bytes(), gguf_continuo.read_bytes())
            ids = tok.encode("Paritat en CPU").ids
            esperado, _ = referencia.logits(continuo.config_modelo, continuo.modelo.pesos_numpy(), ids)
            with torch.no_grad():
                real = continuo.modelo(torch.tensor([ids])).numpy()[0]
            np.testing.assert_allclose(esperado, real, atol=1e-5, rtol=0)
            if evidencia := os.environ.get("ZENITH_EVIDENCIA_SINTETICO"):
                medidas = {"documentos_generados": generacion["aceptadas"], "canal": datos, "corte": corte, "final": final,
                           "estado": a["estado"], "gguf_sha256": huella_gguf(destino),
                           "perdida_inicial": inicio, "perdida_final": metricas[-1]["perdida"],
                           "evaluacion": evaluacion, "sesion": generacion["sesion"]}
                Path(evidencia).write_text(json.dumps(medidas, ensure_ascii=False, indent=2) + "\n")
