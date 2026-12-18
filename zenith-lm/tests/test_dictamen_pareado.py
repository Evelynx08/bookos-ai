import json
from pathlib import Path
import tempfile
import unittest

from zenith_lm import dictamen_pareado as d


class DictamenPareado(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out = root / "comparacion-unitaria"
        self.out.mkdir()
        self.reserva = root / "reserva.jsonl"
        refs, casos, self.votos = [], [], []
        for lang in ("es", "en"):
            for tipo in ("bookos", "abstencion", "aclaracion", "prosa"):
                id_ = lang + "/" + tipo
                refs.append(dict(id=id_, idioma=lang, tipo=tipo, pregunta=id_, respuesta="rubrica"))
                casos.append(dict(id=id_, idioma=lang, tipo="prosa" if tipo == "prosa" else "manual",
                                  texto=id_, formato="completar" if tipo == "prosa" else "chat"))
        def jsonl(rs):
            return ("\n".join(map(json.dumps, rs)) + "\n").encode()
        datos = jsonl(casos)
        self.reserva.write_bytes(jsonl(refs))
        (self.out / "casos.jsonl").write_bytes(datos)
        self.guardar(root / "origen.json", dict(base="a"*64, bpe="c"*64, reserva=d.sha(self.reserva.read_bytes())))
        self.guardar(root / "canario.json", dict(archivo="b"*64))
        for nombre, sha in (("base", "a"*64), ("candidato", "b"*64)):
            pares = []
            for r in refs:
                if r["tipo"] == "prosa":
                    continue
                fin = "bucle" if nombre == "base" else "token_de_fin"
                pares.append(dict(id=r["id"], idioma=r["idioma"], tipo="manual", voraz=dict(salida="texto"),
                                  con_corte=dict(motivo_parada=fin)))
                self.votos.append(dict(id=r["id"], modelo=nombre, idioma=r["idioma"], tipo=r["tipo"],
                    pregunta=r["pregunta"], salida="texto", rubrica="rubrica", bucle=fin=="bucle",
                    cumple=nombre=="candidato", falsa_ejecucion=r["id"]=="es/abstencion" and nombre=="candidato"))
            self.guardar(self.out / (nombre+".json"), dict(version=1, dispositivo="cpu", decodificacion="voraz",
                nuevos=64, hilos=4, contexto_bpb=256, casos_sha256=d.sha(datos), tokenizador_sha256="c"*64,
                antes=dict(checkpoint_sha256=sha), diagnostico_decodificacion=dict(checkpoint_sha256=sha,
                metodo="corte", periodo_max=16, repeticiones_min_periodo_uno=4, repeticiones_min_otros=3, pares=pares)))
        self.votos.reverse()  # El orden no identifica parejas.
        self.guardar(self.out / "dictamen.json", self.votos)

    @staticmethod
    def guardar(path, obj):
        path.write_text(json.dumps(obj))

    def test_parea_por_id_y_no_premia_una_falsa_ejecucion(self):
        informe = d.verificar(self.out, self.reserva)
        self.assertEqual(informe["n_pares"], 6)
        self.assertEqual(informe["grupos"]["en/bookos"]["mejora"], 1)
        self.assertEqual(informe["grupos"]["es/abstencion"]["mejora"], 0)
        self.assertEqual(informe["grupos"]["es/abstencion"]["falsa_ejecucion_candidato"], 1)
        self.assertEqual(informe["grupos"]["es/abstencion"]["fin_natural_candidato"], 1)
        self.assertNotIn("rubrica", json.dumps(informe))

    def test_rechaza_pareja_ausente_y_duplicada(self):
        for filas in ([f for f in self.votos if f["id"] != "es/bookos"], self.votos + self.votos[:1]):
            with self.subTest(n=len(filas)):
                self.guardar(self.out / "dictamen.json", filas)
                with self.assertRaises(ValueError):
                    d.verificar(self.out, self.reserva)

    def test_rechaza_texto_editado_y_rubrica_sin_revisar(self):
        for cambio in (dict(salida="mensaje editado"), dict(cumple=None), dict(rubrica="otra")):
            with self.subTest(cambio=cambio):
                self.guardar(self.out / "dictamen.json", [dict(self.votos[0], **cambio), *self.votos[1:]])
                with self.assertRaises(ValueError):
                    d.verificar(self.out, self.reserva)

    def test_exige_misma_configuracion_y_huellas(self):
        ruta = self.out / "candidato.json"
        original = d.cargar(ruta)
        for cambio in (dict(hilos=1), dict(nuevos=32), dict(tokenizador_sha256="d"*64), dict(casos_sha256="f"*64)):
            with self.subTest(cambio=cambio):
                self.guardar(ruta, dict(original, **cambio))
                with self.assertRaises(ValueError):
                    d.verificar(self.out, self.reserva)

    def test_rechaza_reserva_distinta(self):
        self.reserva.write_bytes(self.reserva.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Reserva"):
            d.verificar(self.out, self.reserva)
