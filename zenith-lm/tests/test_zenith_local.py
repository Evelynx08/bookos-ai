import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest


class ZenithLocalTest(unittest.TestCase):
    def setUp(self):
        temporal = tempfile.TemporaryDirectory()
        self.addCleanup(temporal.cleanup)
        base = Path(temporal.name)
        self.home = base / "Casa con espacios"
        self.repo = base / "Proyecto con espacios"
        raiz = self.repo / "zenith-lm"
        self.script = raiz / "zenith-local.sh"
        (raiz / "zenith_lm").mkdir(parents=True)
        for modulo in ("evaluar_bookos.py", "consulta_bookos.py"):
            (raiz / "zenith_lm" / modulo).write_text("# módulo de prueba\n")
        shutil.copyfile(Path(__file__).resolve().parents[1] / "zenith-local.sh", self.script)

        self.punto = self.home / "Descargas/punto-00018840.pt"
        self.tok = self.home / "zenith-corpus/salida/tok/tokenizer.json"
        self.casos = self.home / "Descargas/zenith-bookos-v1/casos-evaluacion.jsonl"
        self.conocimiento = self.casos.with_name("conocimiento.jsonl")
        self.neutro = self.home / "Reservado neutral.jsonl"
        for archivo in (self.punto, self.tok, self.casos, self.conocimiento, self.neutro):
            archivo.parent.mkdir(parents=True, exist_ok=True)
            archivo.write_text("fixture, no hay pesos reales")
        for archivo in (self.punto, self.tok):
            archivo.with_name(archivo.name + ".sha256").write_text("a" * 64 + "\n")

        self.env = dict(os.environ, HOME=str(self.home), XDG_STATE_HOME=str(base / "Estado"))
        self.env["REGISTRO_ZENITH_PRUEBA"] = str(base / "invocaciones.jsonl")
        self.env["PYTHONPATH"] = str(base / "interferencia")
        self.registro = Path(self.env["REGISTRO_ZENITH_PRUEBA"])
        self.salidas = Path(self.env["XDG_STATE_HOME"]) / "zenith/evaluaciones"
        python = raiz / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "with open(os.environ['REGISTRO_ZENITH_PRUEBA'], 'a') as log:\n"
            "    print(json.dumps({'args': args, 'path': os.environ['PYTHONPATH']}), file=log)\n"
            "if os.environ.get('ZENITH_PRUEBA_FALLA'):\n"
            "    raise SystemExit(4)\n"
            "if '--salida' in args:\n"
            "    with Path(args[args.index('--salida')+1]).open('x') as out:\n"
            "        json.dump({'fixture': True}, out)\n"
            "else:\n"
            "    print('consulta de prueba')\n"
        )
        python.chmod(0o700)

    def ejecutar(self, *args, **env_extra):
        return subprocess.run(
            ["bash", str(self.script), *map(str, args)], cwd=self.home,
            env={**self.env, **env_extra}, text=True, capture_output=True,
        )

    def llamadas(self):
        return [json.loads(l)["args"] for l in self.registro.read_text().splitlines()]

    def test_comprobar_y_ayuda_sin_ejecutar_ni_escribir(self):
        ayuda = self.ejecutar("--help")
        self.assertEqual(ayuda.returncode, 0)
        self.assertIn("consulta", ayuda.stdout)
        comprobacion = self.ejecutar("evaluar", "--comprobar")
        self.assertEqual(comprobacion.returncode, 0, comprobacion.stderr)
        self.assertFalse(self.registro.exists())
        self.assertFalse(self.salidas.exists())

    def test_falta_huella_o_hilos_invalidos_se_detiene_antes_de_crear(self):
        self.punto.with_name(self.punto.name + ".sha256").unlink()
        error = self.ejecutar()
        self.assertEqual(error.returncode, 2)
        self.assertIn("huella original", error.stderr)
        self.assertEqual(self.ejecutar("--hilos", "09").returncode, 2)
        self.assertEqual(self.ejecutar("--nuevos", "257").returncode, 2)
        self.assertFalse(self.registro.exists())
        self.assertFalse(self.salidas.exists())

    @unittest.skipIf(os.geteuid() == 0, "la evaluación exige un usuario sin privilegios")
    def test_comparacion_once_y_dos_ejecuciones_no_sobrescriben(self):
        primero = self.ejecutar()
        segundo = self.ejecutar("evaluar")
        self.assertEqual(primero.returncode, 0, primero.stderr)
        self.assertEqual(segundo.returncode, 0, segundo.stderr)
        llamadas = self.llamadas()
        self.assertEqual(len(llamadas), 2)
        for args in llamadas:
            self.assertEqual(args[:3], ["-m", "zenith_lm.evaluar_bookos", "--comparar-bucles"])
            for opcion, valor in (("--antes", self.punto), ("--tokenizador", self.tok),
                                  ("--casos", self.casos), ("--nuevos", 64), ("--hilos", 4)):
                self.assertEqual(args[args.index(opcion) + 1], str(valor))
        informes = sorted(self.salidas.glob("125m-*/decodificacion-bookos.json"))
        self.assertEqual(len(informes), 2)
        for informe in informes:
            self.assertEqual(json.loads(informe.read_text()), {"fixture": True})
            self.assertEqual(stat.S_IMODE(informe.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(informe.stat().st_mode), 0o600)
        self.assertIn(f"{self.repo}/zenith-lm:{self.repo}/assistant", self.registro.read_text())

    @unittest.skipIf(os.geteuid() == 0, "la evaluación exige un usuario sin privilegios")
    def test_neutral_optativo_y_no_despues_de_fallo(self):
        igual = self.ejecutar("--casos-neutrales", self.casos)
        self.assertEqual(igual.returncode, 2)
        self.assertFalse(self.registro.exists())
        fallo = self.ejecutar("--casos-neutrales", self.neutro, ZENITH_PRUEBA_FALLA="1")
        self.assertEqual(fallo.returncode, 4)
        self.assertEqual(len(self.llamadas()), 1)
        bien = self.ejecutar("--casos-neutrales", self.neutro, "--hilos", 1, "--nuevos", 8)
        self.assertEqual(bien.returncode, 0, bien.stderr)
        self.assertEqual(len(self.llamadas()), 3)
        neutral = self.llamadas()[2]
        self.assertNotIn("--comparar-bucles", neutral)
        self.assertEqual(neutral[neutral.index("--casos") + 1], str(self.neutro))
        self.assertEqual(len(list(self.salidas.glob("125m-*/evaluacion-neutral.json"))), 1)

    def test_consulta_independiente_del_checkpoint_y_sin_informe(self):
        self.punto.unlink()
        self.tok.unlink()
        pregunta = "How do I inspect the panel?"
        r = self.ejecutar("consulta", "--idioma", "en", "--revision", "848ba1a", pregunta)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.llamadas(), [[
            "-m", "zenith_lm.consulta_bookos", "--conocimiento", str(self.conocimiento),
            "--idioma", "en", "--revision", "848ba1a", "--", pregunta,
        ]])
        self.assertFalse(self.salidas.exists())


if __name__ == "__main__":
    unittest.main()
