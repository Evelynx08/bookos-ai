"""Solo fixtures sintéticos; estas frases no se usan como material de modelo real."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from zenith_data.empaquetar_sft import empaquetar
from zenith_lm.lotes import ConjuntoTokens, IGNORAR, huella_archivo
from zenith_lm.tokenizador import entrenar


class EmpaquetarSFT(unittest.TestCase):
    def _fixture(self, raiz, origen="humano"):
        ruta, tok = raiz / "admision", raiz / "tokenizer.json"
        ruta.mkdir()
        en = ("How should I inspect a file?", "Open its properties without changing anything.")
        es = ("¿Cómo reviso un archivo?", "Abre sus propiedades sin cambiar nada.")
        entrenar([*en, *es], tok, vocabulario=384)
        filas = [{"id": idioma, "idioma": idioma, "fuente_id": "fixture",
                  "particion": "entrenamiento", "origen": origen,
                  "mensajes": [{"role": "user", "content": p}, {"role": "assistant", "content": r}]}
                 for idioma, (p, r) in (("en", en), ("es", es))]
        data = ruta / "entrenamiento.jsonl"
        data.write_text("".join(json.dumps(f) + "\n" for f in filas), encoding="utf-8")
        reg = ruta / "informe.json"
        reg.write_text(json.dumps({"particion": "entrenamiento", "filas": 2, "fuentes": [{"id": "fixture"}],
                                   "salida_sha256": huella_archivo(data)}), encoding="utf-8")
        return ruta, tok, huella_archivo(reg)

    def test_fragmentos_enmascarados_y_huella(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            ruta, tok, sha = self._fixture(raiz)
            salida = raiz / "datos"
            resumen = empaquetar(ruta, sha, tok, 64, salida)
            self.assertEqual(resumen["por_idioma"], {"es": 1, "en": 1})
            conjunto = ConjuntoTokens(salida, 64, 0)
            self.assertEqual(conjunto.n_muestras, 2)
            for i in range(2):
                _, y = conjunto.ventana(i)
                self.assertEqual(y[0], IGNORAR)
                self.assertEqual(y[-1], IGNORAR)
                self.assertTrue(np.any(y != IGNORAR))
            indice = json.loads((salida / "indice.json").read_text())
            self.assertEqual(indice["tokenizador_sha256"], huella_archivo(tok))

    def test_admision_real_y_empaquetado_usan_el_mismo_contrato(self):
        from test_admision_sft import _fila, _reserva, _revision
        from zenith_data.admision_sft import main as admitir_local

        with TemporaryDirectory() as d:
            base = Path(d)
            es = _fila()
            en = dict(es, id="guia/bateria-en", idioma="en", pregunta="How can I check my battery percentage?",
                      respuesta="Open the battery card in the panel to see the percentage and status.")
            candidato, aprobado, reserva, admitido = (base / n for n in ("filas", "revision", "reserva", "admitido"))
            candidato.write_text("".join(json.dumps(f) + "\n" for f in (es, en)), encoding="utf-8")
            aprobado.write_text(json.dumps(_revision(es, en)), encoding="utf-8")
            reserva.write_text(json.dumps(_reserva()[0]) + "\n", encoding="utf-8")
            admitir_local([str(candidato), str(aprobado), str(reserva), str(admitido),
                           "--sha256-aprobaciones", huella_archivo(aprobado),
                           "--sha256-reservado", huella_archivo(reserva)])
            tok = base / "tok.json"
            entrenar([f[c] for f in (es, en) for c in ("pregunta", "respuesta")], tok, vocabulario=384)
            destino = base / "datos"
            resumen = empaquetar(admitido, huella_archivo(admitido / "informe.json"), tok, 128, destino)
            self.assertEqual(resumen["por_idioma"], {"es": 1, "en": 1})
            self.assertEqual(ConjuntoTokens(destino, 128, 0).n_muestras, 2)
            self.assertEqual(destino.stat().st_mode & 0o777, 0o700)
            self.assertTrue(all(f.stat().st_mode & 0o777 == 0o600 for f in destino.iterdir()))

    def test_sin_aprobacion_o_si_el_lote_cambia_no_publica(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            ruta, tok, sha = self._fixture(raiz)
            salida = raiz / "datos"
            with self.assertRaisesRegex(ValueError, "SHA-256 fijado"):
                empaquetar(ruta, "0" * 64, tok, 64, salida)
            with (ruta / "entrenamiento.jsonl").open("a") as f:
                f.write("{}\n")
            with self.assertRaisesRegex(ValueError, "lote de entrenamiento"):
                empaquetar(ruta, sha, tok, 64, salida)
            self.assertFalse(salida.exists())

    def test_no_promueve_profesores_en_la_ruta_humana(self):
        with TemporaryDirectory() as d:
            raiz = Path(d)
            ruta, tok, sha = self._fixture(raiz, origen="profesor_local")
            with self.assertRaisesRegex(ValueError, "solo humano"):
                empaquetar(ruta, sha, tok, 64, raiz / "datos")


if __name__ == "__main__":
    unittest.main()
