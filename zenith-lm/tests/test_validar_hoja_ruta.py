from collections import Counter
import copy
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout, redirect_stderr

from zenith_lm import validar_hoja_ruta as v


class Preparacion(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ruta = Path(tmp.name)
        self.base, self.candidato = "a" * 64, "b" * 64
        self.casos = []
        for l in v.IDIOMAS:
            self.casos.extend([
                {"id": l + "-t", "idioma": l, "tipo": "prosa", "texto": "Dos líneas.\nÉ"},
                {"id": l + "-m", "idioma": l, "tipo": "manual", "texto": "Consulta breve"},
                {"id": l + "-a", "idioma": l, "tipo": "accion", "texto": "Una consulta",
                 "esperado": {"name": "demo", "arguments": {"n": 1}}},
            ])
        self.archivo = self.ruta / "casos.jsonl"
        self.archivo.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in self.casos),
                                encoding="utf-8")
        self.sha_casos = hashlib.sha256(self.archivo.read_bytes()).hexdigest()
        self.doc = {"version": 1, "dispositivo": "cpu", "decodificacion": "voraz",
                    "casos_sha256": self.sha_casos, "tokenizador_sha256": "c" * 64,
                    "nuevos": 64, "hilos": 1, "contexto_bpb": 32,
                    "antes": self.fase(self.base, buena_accion=False),
                    "despues": self.fase(self.candidato, buena_accion=True)}
        self.informe = self.escribir("informe.json", self.doc)
        self.rubrica = self.ruta / "rubrica.md"
        self.rubrica.write_text("Comprobar el criterio humano", encoding="utf-8")
        self.sha_rubrica = hashlib.sha256(self.rubrica.read_bytes()).hexdigest()
        self.revision = {"version": 1, "informe_sha256": hashlib.sha256(self.informe.read_bytes()).hexdigest(),
                         "rubrica_sha256": self.sha_rubrica, "revisiones": [
                             {"checkpoint_sha256": h, "id": l + "-m", "revisor": l + "-humano",
                              "aprobado": h == self.candidato}
                             for h in (self.base, self.candidato) for l in v.IDIOMAS]}
        self.f_revision = self.escribir("revision.json", self.revision)

    def fase(self, huella, *, buena_accion):
        grupos = Counter()
        ejemplos, bpb = [], {}
        for c in self.casos:
            lang, tipo = c["idioma"], c["tipo"]
            if tipo == "prosa":
                bt, nats = len(c["texto"].encode("utf-8")), 3.25
                bpb[lang] = {"bytes": bt, "tokens": 7, "nats": nats, "bpb": nats / (bt * math.log(2))}
                continue
            grupos[(lang, tipo)] += 1
            es_accion = tipo == "accion"
            salida = '<tool_call>{"name":"demo","arguments":{"n":1}}</tool_call>' if es_accion and buena_accion else "Texto"
            ejemplos.append({"id": c["id"], "idioma": lang, "tipo": tipo,
                             "formato": "chat" if es_accion else "completar", "texto": c["texto"],
                             "esperado": c.get("esperado"), "salida": salida,
                             "acierto": buena_accion if es_accion else None})
        return {"checkpoint_sha256": huella, "ejemplos": ejemplos, "prosa_bpb": bpb,
                "exactas_y_manuales": [{"idioma": l, "tipo": t, "n": n,
                                        "aciertos": (n if buena_accion else 0) if t == "accion" else None}
                                       for (l, t), n in grupos.items()]}

    def escribir(self, nombre, objeto):
        ruta = self.ruta / nombre
        ruta.write_text(json.dumps(objeto), encoding="utf-8")
        return ruta

    def cli(self, *args, informe=None, revision=None, fijar=True):
        parte = ["--casos", str(self.archivo), "--min-prosa", "1", "--min-bytes", "1",
                 "--min-manual", "1", "--min-acciones", "1"]
        if fijar:
            parte += ["--casos-sha256", self.sha_casos, "--base-sha256", self.base,
                      "--candidato-sha256", self.candidato]
        if informe:
            parte += ["--informe", str(informe)]
        if revision:
            parte += ["--rubrica", str(self.rubrica), "--revision", str(revision)]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = v.main([*parte, *map(str, args)])
        return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()

    def test_sin_artefactos_no_fabrica_resultados(self):
        code, r, _ = self.cli("--exigir", "2.3", "3.5")
        self.assertEqual(code, 1)
        self.assertEqual(r["metricas"], {})
        self.assertEqual(r["comparacion"], {})
        self.assertTrue(all(x["estado"] == "pendiente" for x in r["puertas"].values()))

    def test_scores_exactos_y_revision_son_pareados_no_aprobacion_del_producto(self):
        code, r, _ = self.cli("--exigir", "2.3", "3.5", informe=self.informe, revision=self.f_revision)
        self.assertEqual(code, 0)
        self.assertEqual(r["puertas"]["2.3"]["estado"], "evaluada")
        self.assertEqual(r["puertas"]["3.5"]["estado"], "evaluada")
        self.assertEqual(r["puertas"]["8.1"]["estado"], "pendiente")
        self.assertEqual(r["comparacion"]["es"]["accion"], {"n": 1, "mejoran": 1, "empeoran": 0})
        self.assertEqual(r["comparacion"]["en"]["manual_revisada_en_ambos"]["mejoran"], 1)
        self.assertEqual(r["metricas"]["antes"]["idiomas"]["en"]["manual"]["aprobadas"], 0)

    def test_evaluado_sin_revisores_no_da_aciertos_manuales(self):
        code, r, _ = self.cli("--exigir", "2.3", informe=self.informe)
        self.assertEqual(code, 1)
        self.assertNotIn("aprobadas", r["metricas"]["antes"]["idiomas"]["es"]["manual"])
        self.assertNotIn("manual_revisada_en_ambos", r["comparacion"]["es"])
        self.assertTrue(any("humana" in m for m in r["puertas"]["2.3"]["bloqueos"]))

    def test_mismo_punto_o_datos_no_pareados_se_rechazan(self):
        mutaciones = []
        m = copy.deepcopy(self.doc)
        m["despues"]["checkpoint_sha256"] = self.base
        mutaciones.append(m)
        m = copy.deepcopy(self.doc)
        m["despues"]["ejemplos"].pop()
        mutaciones.append(m)
        m = copy.deepcopy(self.doc)
        m["despues"]["ejemplos"][0]["id"] = m["despues"]["ejemplos"][1]["id"]
        mutaciones.append(m)
        m = copy.deepcopy(self.doc)
        m["despues"]["ejemplos"][0]["texto"] += " distinto"
        mutaciones.append(m)
        for i, doc in enumerate(mutaciones):
            with self.subTest(i=i):
                self.assertEqual(self.cli(informe=self.escribir("mutacion.json", doc))[0], 2)

    def test_no_confia_en_resultados_declarados_ni_bpb_suelto(self):
        for modificar in (
            lambda m: m["antes"]["exactas_y_manuales"][0].update(n=99),
            lambda m: m["antes"]["ejemplos"][1].update(acierto=True),
            lambda m: m["despues"]["prosa_bpb"]["es"].update(bytes=1),
            lambda m: m["despues"]["prosa_bpb"]["en"].update(bpb=1.0),
            lambda m: m.update(casos_sha256="e" * 64),
        ):
            m = copy.deepcopy(self.doc)
            modificar(m)
            self.assertEqual(self.cli(informe=self.escribir("mutacion.json", m))[0], 2)

    def test_parametros_minimos_bilingues_son_gates_y_hash_ajeno_no_basta(self):
        code, r, _ = self.cli("--exigir", "2.3", "--min-manual", "2",
                              informe=self.informe, revision=self.f_revision, fijar=False)
        self.assertEqual(code, 1)
        self.assertTrue(any("--casos-sha256" in m for m in r["puertas"]["2.3"]["bloqueos"]))
        for idioma in v.IDIOMAS:
            self.assertTrue(any(m.startswith(idioma + ":") for m in r["puertas"]["2.3"]["bloqueos"]))
        self.assertEqual(self.cli("--base-sha256", "d" * 64, informe=self.informe)[0], 2)

    def test_revision_no_admite_revisor_vacio_ni_otro_informe_o_rubrica(self):
        for clave in ("informe_sha256", "rubrica_sha256", "revisor"):
            m = copy.deepcopy(self.revision)
            if clave == "revisor":
                m["revisiones"][0][clave] = " "
            else:
                m[clave] = "f" * 64
            self.assertEqual(self.cli(informe=self.informe, revision=self.escribir("mala.json", m))[0], 2)

    def test_auditoria_externa_es_atestiguada_y_requiere_candidato_y_huellas(self):
        commit = "d" * 40
        e = {"version": 1, "commit": commit, "evidencias": []}
        for etapa, tipos in v.EXTERNAS.items():
            for tipo in tipos:
                acta = self.ruta / f"{tipo}.txt"
                acta.write_text(f"Acta sintética de {tipo}; no es una auditoría", encoding="utf-8")
                sha = hashlib.sha256(acta.read_bytes()).hexdigest()
                e["evidencias"].append({"etapa": etapa, "tipo": tipo, "archivo": acta.name, "sha256": sha,
                                        "checkpoint_sha256": self.candidato, "revisor": "revisora",
                                        "resultado": "aprobado"})
        archivo = self.escribir("externa.json", e)
        code, r, _ = self.cli("--exigir", "6.1", "8.1", "--commit", commit, "--evidencias", archivo,
                              informe=self.informe, revision=self.f_revision)
        self.assertEqual(code, 0)
        self.assertEqual(r["puertas"]["6.1"]["estado"], "atestiguada")
        self.assertEqual(r["puertas"]["8.1"]["estado"], "atestiguada")
        self.assertEqual(self.cli("--commit", commit, "--evidencias", archivo, fijar=False)[0], 2)
        previa, segunda = e["evidencias"][:2]
        segunda.update(archivo=previa["archivo"], sha256=previa["sha256"])
        otro = self.escribir("reutilizada.json", e)
        self.assertEqual(self.cli("--commit", commit, "--evidencias", otro)[0], 2)
        acta.write_text("informe cambiado", encoding="utf-8")
        self.assertEqual(self.cli("--commit", commit, "--evidencias", archivo)[0], 2)

    def test_rubrica_vacia_no_es_evidencia(self):
        self.rubrica.write_text(" \n\t", encoding="utf-8")
        self.revision["rubrica_sha256"] = hashlib.sha256(self.rubrica.read_bytes()).hexdigest()
        archivo = self.escribir("revision.json", self.revision)
        self.assertEqual(self.cli(informe=self.informe, revision=archivo)[0], 2)


if __name__ == "__main__":
    unittest.main()
