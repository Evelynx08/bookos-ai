import os
from pathlib import Path
import runpy
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


LANZADOR = Path(__file__).resolve().parents[1] / "bookos-assistant"
LOCAL = "/usr/local/lib/bookos-assistant"
SISTEMA = "/usr/lib/bookos-assistant"


class PrioridadDeBibliotecas(unittest.TestCase):
    def _ejecutar_lanzador(self, preferida, disponibles):
        rutas_al_importar = []
        modulo = ModuleType("bookos_assistant.main")

        def iniciar():
            rutas_al_importar.extend(sys.path)
            return 0

        modulo.main = Mock(side_effect=iniciar)
        es_directorio = os.path.isdir

        def existe(ruta):
            if ruta in {preferida, LOCAL, SISTEMA}:
                return ruta in disponibles
            return es_directorio(ruta)

        with (
            patch.dict(os.environ, {"BOOKOS_ASSISTANT_LIB": preferida}),
            patch.object(sys, "path", sys.path.copy()),
            patch.dict(sys.modules, {"bookos_assistant.main": modulo}),
            patch("os.path.isdir", side_effect=existe),
            self.assertRaises(SystemExit) as salida,
        ):
            runpy.run_path(str(LANZADOR), run_name="__main__")
        self.assertEqual(salida.exception.code, 0)
        modulo.main.assert_called_once_with()
        return rutas_al_importar

    def test_la_biblioteca_explicita_prevalece_sobre_ambas_instalaciones(self):
        preferida = "/prueba/zenith-en-desarrollo"
        rutas = self._ejecutar_lanzador(preferida, {preferida, LOCAL, SISTEMA})
        self.assertLess(rutas.index(preferida), rutas.index(LOCAL))
        self.assertLess(rutas.index(LOCAL), rutas.index(SISTEMA))

    def test_sin_override_prevalece_la_instalacion_local(self):
        rutas = self._ejecutar_lanzador("", {LOCAL, SISTEMA})
        self.assertLess(rutas.index(LOCAL), rutas.index(SISTEMA))

    def test_un_override_inexistente_no_impide_la_instalacion_del_sistema(self):
        preferida = "/prueba/zenith-inexistente"
        rutas = self._ejecutar_lanzador(preferida, {SISTEMA})
        self.assertNotIn(preferida, rutas)
        self.assertEqual(rutas[0], SISTEMA)


if __name__ == "__main__":
    unittest.main()
