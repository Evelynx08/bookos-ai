import unittest
from dataclasses import replace
from pathlib import Path

from zenith_lm.configuracion import ConfigZenith
from zenith_lm.diseno import (
    BRAZOS, GEOMETRIAS, PASO_FFN, TOLERANCIA_SIN_EMBEDDING, TOLERANCIA_TOTAL, ajustar_candidato,
    ajustar_ffn, recuento, tabla_candidatos, tabla_geometrias,
)


class Recuentos(unittest.TestCase):
    def test_coincide_con_formas_y_con_la_auditoria(self):
        # Las cuatro cifras de la derecha salen del recuento independiente de la auditoría 2.1 y del
        # Nivel −1, no de `formas()`.
        esperados = {"XS": 4_722_880, "S": 9_476_608, "125M-30L": 125_081_664, "125M-16L": 125_856_512}
        for nombre, cfg in GEOMETRIAS.items():
            with self.subTest(nombre=nombre):
                r = recuento(cfg)
                self.assertEqual(r.total, cfg.parametros())
                self.assertEqual(r.total, esperados[nombre])
                self.assertEqual(r.embedding + r.sin_embedding, r.total)

    def test_componentes_de_una_capa(self):
        # d=4, h=2, kv=1, dh=2, ffn=3: Q 4×4, K y V 2×4 cada una, O 4×4, QK-norm 2·2; normas 2·4; FFN 3·4·3.
        r = recuento(ConfigZenith(4, 1, 2, 1, 2, 3, 5))
        self.assertEqual((r.atencion_por_capa, r.normas_por_capa, r.ffn_por_capa), (16 + 8 + 8 + 16 + 4, 8, 36))
        self.assertEqual((r.embedding, r.norma_final), (20, 4))


class AjusteDeFfn(unittest.TestCase):
    def test_sin_extra_devuelve_el_ffn_del_control(self):
        for nombre, cfg in GEOMETRIAS.items():
            with self.subTest(nombre=nombre):
                ajuste = ajustar_ffn(cfg, 0)
                self.assertEqual((ajuste.ffn, ajuste.total), (cfg.ffn, cfg.parametros()))
                self.assertEqual(ajuste.desviacion_total, 0.0)

    def test_siempre_hay_un_multiplo_de_8_dentro_de_la_ventana(self):
        # Un paso de 64 no cumpliría esto; es la razón de fijar 8 (ver diseno.PASO_FFN).
        for nombre, cfg in GEOMETRIAS.items():
            for extra in (*range(-200_000, 0, 997), *range(1, 250_000, 997)):
                with self.subTest(nombre=nombre, extra=extra):
                    ajuste = ajustar_ffn(cfg, extra)
                    self.assertEqual(ajuste.ffn % PASO_FFN, 0)
                    self.assertLessEqual(abs(ajuste.desviacion_total), TOLERANCIA_TOTAL)
                    self.assertLessEqual(abs(ajuste.desviacion_sin_embedding), TOLERANCIA_SIN_EMBEDDING)

    def test_total_calculado_con_el_modulo_de_configuracion(self):
        # Contrasta el solver con `formas()`: un ConfigZenith con el d_ff elegido más `extra` por capa.
        for nombre, cfg in GEOMETRIAS.items():
            extra = 123_456 if cfg.dim > 200 else 40_000
            ajuste = ajustar_ffn(cfg, extra)
            con_ffn = replace(cfg, ffn=ajuste.ffn)
            self.assertEqual(ajuste.total, con_ffn.parametros() + cfg.capas * extra, nombre)

    def test_rechaza_lo_que_no_cabe(self):
        # Un extra mayor que todo el FFN obliga a d_ff mínimo y deja el total muy por encima.
        with self.assertRaises(ValueError):
            ajustar_ffn(GEOMETRIAS["XS"], 400_000)


class Candidatos(unittest.TestCase):
    def test_cada_brazo_es_iso_parametro_en_cada_geometria(self):
        # El total se mide con `formas()` del candidato ya ajustado, no con el recuento del solver.
        for nombre, control in GEOMETRIAS.items():
            for brazo, variante in BRAZOS.items():
                with self.subTest(geometria=nombre, brazo=brazo):
                    candidato, ajuste = ajustar_candidato(control, **variante)
                    self.assertEqual(candidato.ffn % PASO_FFN, 0)
                    self.assertEqual(candidato.parametros(), ajuste.total)
                    self.assertEqual(recuento(candidato).total, ajuste.total)
                    sin_emb = candidato.parametros() - candidato.vocabulario * candidato.dim
                    self.assertLessEqual(abs(candidato.parametros() / control.parametros() - 1), TOLERANCIA_TOTAL)
                    self.assertLessEqual(abs(sin_emb / (control.parametros() - control.vocabulario * control.dim) - 1),
                                         TOLERANCIA_SIN_EMBEDDING)

    def test_swa_y_nope_no_cambian_el_recuento(self):
        # Solo cambian la máscara y la rotación: mismo d_ff y mismos tensores que C0.
        for nombre, control in GEOMETRIAS.items():
            for brazo in ("C0+NoPE-global", "C0+SWA"):
                with self.subTest(geometria=nombre, brazo=brazo):
                    candidato, _ = ajustar_candidato(control, **BRAZOS[brazo])
                    self.assertEqual(candidato.formas().keys(), control.formas().keys())
                    self.assertEqual(candidato.ffn, control.ffn)

    def test_canon_d_hace_crecer_la_pendiente_de_d_ff(self):
        # Con Canon-D cada unidad de d_ff cuesta 3·d + k por capa, no 3·d: si el solver usara la
        # pendiente sin Canon-D, el total se pasaría de la tolerancia en la geometría de 125M.
        control = GEOMETRIAS["125M-16L"]
        a = recuento(replace(control, canon="D", ffn=2)).total - recuento(replace(control, canon="D", ffn=1)).total
        self.assertEqual(a, (3 * control.dim + control.nucleo_conv) * control.capas)


class Documento(unittest.TestCase):
    def test_tablas_en_la_documentacion(self):
        doc = (Path(__file__).resolve().parents[1] / "docs" / "10-iso-parametro.md").read_text(encoding="utf-8")
        self.assertIn(tabla_geometrias(), doc)
        self.assertIn(tabla_candidatos(), doc)


if __name__ == "__main__":
    unittest.main()
