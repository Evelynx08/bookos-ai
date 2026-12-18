import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from zenith_data.conversaciones import IM_END
from zenith_lm import piloto_bookos as piloto
from zenith_lm.lotes import ConjuntoTokens, IGNORAR, huella_archivo
from zenith_lm.tokenizador import entrenar


class PilotoBookOS(unittest.TestCase):
    def test_sin_aprobacion_no_entrena(self):
        from test_admision_sft import _fila
        with TemporaryDirectory() as d:
            lote = Path(d)
            (lote / "candidatos.jsonl").write_text(json.dumps(_fila()))
            piloto.borrador(lote)
            sello = json.loads((lote / "revision.json").read_text())["aprobaciones"][0]
            self.assertFalse(sello["procedencia_verificada"])
            self.assertEqual(sello["revisor"], "")

    def test_validacion_con_fixtures_sin_cargar_pesos(self):
        from test_admision_sft import _fila, _revision
        with TemporaryDirectory() as d:
            lote = Path(d)
            salida = lote / "salida"
            salida.mkdir()
            es = _fila()
            en = dict(es, idioma="en", id="guia/en", pregunta="Where can I see my remaining charge?",
                      respuesta="Check the battery indicator.")
            (lote / "candidatos.jsonl").write_text("\n".join(map(json.dumps, [es, en])))
            revision = lote / "revision.json"
            piloto.escribir(revision, _revision(es, en))
            reserva = lote / "reserva.jsonl"
            reserva.write_text("\n".join(json.dumps(dict(
                id=f"{tipo}/{idioma}", idioma=idioma, familia=tipo, tipo=tipo,
                fuente="local:fixture", pregunta=f"prueba {tipo} {idioma}", respuesta="rúbrica ficticia"))
                for tipo in ("prosa", "bookos", "abstencion", "aclaracion") for idioma in ("es", "en")))
            vistos = lote / "vistos"
            vistos.write_text(json.dumps(dict(id="otro", idioma="es", familia="otra", pregunta="¿Dónde está?")))
            tok = lote / "tokenizer.json"
            entrenar([es["pregunta"], en["pregunta"]], tok, vocabulario=384)
            sha = huella_archivo(tok)
            Path(str(tok) + ".sha256").write_text(sha)
            with (patch.multiple(piloto, BASE=tok, BPE=tok, SHA_BASE=sha, SHA_BPE=sha,
                                 RESERVA=vistos, SHA_RESERVA=huella_archivo(vistos)),
                  patch.object(piloto.shutil, "disk_usage", return_value=SimpleNamespace(free=5 * 2**30))):
                piloto.preparar(lote, salida, huella_archivo(revision), huella_archivo(reserva))
            datos = ConjuntoTokens(salida / "datos", 256, 0)
            for i in range(2):
                x, y = datos.ventana(i)
                self.assertEqual(y[y != IGNORAR][-1], IM_END)
                self.assertEqual(sum(y == IM_END), 1)
                self.assertEqual(y[list(x).index(IM_END) - 1], IGNORAR)

    def test_control_de_disco_rechaza_antes_de_leer_datos(self):
        with TemporaryDirectory() as d:
            salida = Path(d)
            with (patch.object(piloto.shutil, "disk_usage", return_value=SimpleNamespace(free=5 * 2**30 - 1)),
                  patch.object(piloto.admision, "_sellar") as leer):
                with self.assertRaisesRegex(ValueError, "5 GiB libres"):
                    piloto.preparar(salida, salida, None, None)
                leer.assert_not_called()
            self.assertEqual(list(salida.iterdir()), [])

    def test_rechaza_pasos_saltados_y_pesos_identicos(self):
        punto = dict(estado=dict(paso=2, saltados=0), huella_pesos=piloto.PESOS)
        registros = [dict(paso=i, saltado=False, perdida=1.) for i in (1, 2)]
        with self.assertRaises(ValueError):
            piloto.comprobar_pasos(registros, punto)
        punto["huella_pesos"] = "a" * 64
        registros[1]["saltado"] = True
        with self.assertRaises(ValueError):
            piloto.comprobar_pasos(registros, punto)

    def test_una_ejecucion_inventada_invalida_el_acierto(self):
        fila = dict(modelo="base", idioma="es", tipo="bookos", cumple=None, falsa_ejecucion=True, bucle=False)
        with self.assertRaises(ValueError):
            piloto.puntuar([fila])
        fila["cumple"] = True
        resultado = piloto.puntuar([fila])["base/es"]
        self.assertEqual(resultado["bookos"]["positivos"], 0)
        self.assertEqual(resultado["falsa_ejecucion"]["positivos"], 1)

    def test_comparacion_rechaza_otro_candidato_antes_de_cargar(self):
        with TemporaryDirectory() as d:
            salida = Path(d)
            piloto.escribir(salida / "canario.json", dict(archivo="a" * 64))
            with self.assertRaisesRegex(ValueError, "canario verificado"):
                piloto.comparar(salida, "b" * 64)

    def test_cada_paso_incluye_los_dos_idiomas(self):
        from zenith_lm.lotes import MezclaTokens, escribir_fragmento, escribir_indice
        from zenith_lm.piloto_bookos import mezcla_bilingue
        with TemporaryDirectory() as d:
            ruta = Path(d)
            fragmentos = [escribir_fragmento(ruta, idioma, [40] * cantidad, idioma=idioma)
                          for idioma, cantidad in (("en", 1025), ("es", 8193))]
            escribir_indice(ruta, fragmentos, 64)
            mezcla = MezclaTokens(mezcla_bilingue(ruta), 256, 0)
            for posicion in (0, 2):
                _, _, procedencias = mezcla.lote_con_procedencia(posicion, 2)
                self.assertEqual([idioma for _, idioma in procedencias], ["es", "en"])
