import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from zenith_lm.runtime_evidencia import HUMO, analizar, integrar, resumen


def datos(origen="fixture"):
    return {
        "version": 1,
        "origen": origen,
        "artefactos": {
            "commit": "a" * 40, "gguf_sha256": "b" * 64, "motor_sha256": "c" * 64,
            "tokenizador_sha256": "d" * 64, "carga_sha256": "e" * 64,
            "cuantizacion": "Q4_K_M",
        },
        "entorno": {
            "equipo": "fixture-local", "os": "Linux", "kernel": "prueba",
            "cpu": "CPU de prueba", "dispositivo": "GPU de prueba", "driver": "prueba",
            "backend_solicitado": "Vulkan", "backend_observado": "Vulkan",
            "alimentacion": "bateria", "perfil_energia": "balanceado",
            "contexto_tokens": 2048, "hilos": 4, "ttl_s": 30,
            "condicion_frio": "Proceso nuevo; page cache no verificada",
            "condicion_reposo": "Mismo brillo y sesión, después de estabilizar",
            "ambito_memoria": "motor_y_asistente", "brillo_pct": 35, "refresco_hz": 60,
        },
        "peticiones": [
            {"id": "p1", "fase": "frio", "estado": "ok", "ui_ms": 70, "primer_token_ms": 250,
             "decision_ms": 1000, "memoria": {"rss_bytes": 6_000, "pss_bytes": 4_000}},
            {"id": "p2", "fase": "caliente", "estado": "ok", "ui_ms": 40,
             "decision_ms": 450, "memoria": {"gpu_compartida_bytes": 1_000}},
            {"id": "p3", "fase": "caliente", "estado": "error", "decision_ms": 950},
        ],
        "potencia": {
            "ambito": "sistema_bateria", "sensor": "BAT/power_now", "max_hueco_s": 3,
            "reposo": [[0, 2], [1, 2], [2, 2]], "activo": [[0, 3], [1, 5], [2, 3]],
            "ordenes_activas": ["p2", "p3"],
        },
    }


class RuntimeEvidencia(unittest.TestCase):
    def test_rango_cercano(self):
        r = resumen(range(1, 21))
        self.assertEqual((r["p50"], r["p90"], r["p95"], r["max"]), (10, 18, 19, 20))
        self.assertIsNone(resumen([]))
        self.assertFalse(resumen(range(19))["muestra_p95_suficiente"])

    def test_separa_fases_contadores_y_ausencias(self):
        r = analizar(datos())
        self.assertEqual(r["latencia_ms"]["frio"]["decision_ms"]["p95"], 1000)
        self.assertEqual(r["latencia_ms"]["caliente"]["decision_ms"]["n"], 1)
        self.assertEqual(r["peticiones_por_fase"]["caliente"]["error"], 1)
        self.assertIsNone(r["latencia_ms"]["post_ttl"]["decision_ms"])
        self.assertIsNone(r["latencia_ms"]["caliente"]["asr_ms"])
        self.assertEqual(r["memoria_observada_bytes"]["frio"]["pss_bytes"]["max"], 4000)
        self.assertIsNone(r["memoria_observada_bytes"]["caliente"]["gpu_dedicada_bytes"])

    def test_integracion_mismo_ambito_y_coste_de_fallos(self):
        r = analizar(datos())["potencia"]
        self.assertEqual(r["activo"]["energia_j"], 8)
        self.assertEqual(r["energia_incremental_j"], 4)
        self.assertEqual(r["j_por_intento"], 2)
        self.assertEqual(r["j_por_orden_exitosa"], 4)
        self.assertEqual(r["fase"], "caliente")

    def test_energia_negativa_no_se_disfraza_de_cero(self):
        d = datos()
        d["potencia"]["activo"] = [[0, 1], [1, 1], [2, 1]]
        r = analizar(d)["potencia"]
        self.assertEqual(r["energia_incremental_j"], -2)
        self.assertTrue(r["incremento_no_positivo"])

    def test_energia_rechaza_huecos_dominio_y_ordenes_incoherentes(self):
        for traza in ([[1, 3], [2, 3]], [[0, 3], [0, 4]], [[0, 3], [5, 4]],
                      [[0, 3], [1, -3]], [[0, 3], [1, float("nan")]]):
            with self.subTest(traza=traza), self.assertRaises(ValueError):
                integrar(traza, 3)
        for entrada in (["p1", "p2"], ["p2", "p2"], ["no-reportada"]):
            d = datos()
            d["potencia"]["ordenes_activas"] = entrada
            with self.subTest(entrada=entrada), self.assertRaises(ValueError):
                analizar(d)
        d = datos()
        d["entorno"]["alimentacion"] = "red"
        with self.assertRaises(ValueError):
            analizar(d)

    def test_humo_y_ui_no_aprueban_fixtures_ni_fallback(self):
        d = datos()
        d["peticiones"] = [
            {"id": f"p{i}", "fase": "caliente", "estado": "ok", "ui_ms": 90, "decision_ms": 250}
            for i in range(20)
        ]
        d.pop("potencia")
        d["humo"] = {clave: {"estado": "ok", "evidencia": "registro.001"} for clave in HUMO}
        r = analizar(d)
        self.assertEqual(r["humo"]["estado"], "fixture_no_acredita")
        self.assertIsNone(r["objetivo_ui_p95_100_ms_observado"]["caliente"])
        d["origen"] = "hardware_declarado"
        r = analizar(d)
        self.assertEqual(r["humo"]["estado"], "humo_declarado_completo")
        self.assertTrue(r["objetivo_ui_p95_100_ms_observado"]["caliente"])
        self.assertFalse(r["publicacion_acreditada"])
        d["entorno"]["backend_observado"] = "CPU"
        r = analizar(d)
        self.assertFalse(r["backend_coincide"])
        self.assertEqual(r["humo"]["estado"], "no_conforme")
        self.assertIsNone(r["objetivo_ui_p95_100_ms_observado"]["caliente"])

    def test_humo_falta_evidencia_o_medicion(self):
        d = datos("hardware_declarado")
        d.pop("potencia")
        r = analizar(d)
        self.assertEqual(r["humo"]["estado"], "pendiente")
        self.assertIsNone(r["potencia"])
        d["humo"] = {"retorno_alias_previo": {"estado": "ok"}}
        with self.assertRaises(ValueError):
            analizar(d)

    def test_rechaza_huellas_contadores_y_campos_no_previstos(self):
        for grupo, clave, valor in (
            ("artefactos", "gguf_sha256", "main"), ("entorno", "hilos", True),
            ("entorno", "prompt", "texto"), ("entorno", "brillo_pct", 101),
        ):
            d = datos()
            d[grupo][clave] = valor
            with self.subTest(clave=clave), self.assertRaises(ValueError):
                analizar(d)
        d = datos()
        d["peticiones"][0]["decision_ms"] = 20
        with self.assertRaises(ValueError):
            analizar(d)
        d = datos()
        d["peticiones"].append(d["peticiones"][0])
        with self.assertRaises(ValueError):
            analizar(d)

    def test_cli_local_sin_red_y_json_ambiguo(self):
        mod = "zenith_lm.runtime_evidencia"
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        with tempfile.TemporaryDirectory() as carpeta:
            archivo = Path(carpeta) / "entrada.json"
            archivo.write_text(json.dumps(datos()), encoding="utf-8")
            cmd = [sys.executable, "-m", mod, str(archivo)]
            ok = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
            self.assertEqual(json.loads(ok.stdout)["origen"], "fixture")
            archivo.write_text('{"version":1,"version":2}', encoding="utf-8")
            malo = subprocess.run(cmd, capture_output=True, text=True, env=env)
            self.assertEqual(malo.returncode, 2)
            self.assertEqual(malo.stdout, "")


if __name__ == "__main__":
    unittest.main()
