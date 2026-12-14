import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


class ArranqueDelAsistente(unittest.TestCase):
    def test_el_primer_atajo_abre_la_configuracion_sin_capturar_audio(self):
        codigo = textwrap.dedent("""
            from PySide6.QtCore import QTimer
            from PySide6.QtWidgets import QApplication
            from bookos_assistant import isla, main

            instancias = []
            errores = []
            abiertas = []
            original = main.Zenith

            class ProcesoDePrueba:
                @staticmethod
                def startDetached(programa, argumentos):
                    abiertas.append((programa, argumentos))
                    return True

            isla.QProcess = ProcesoDePrueba

            def crear():
                instancia = original()
                instancias.append(instancia)
                return instancia

            class AplicacionDePrueba(QApplication):
                def __init__(self, argumentos):
                    super().__init__(argumentos)
                    QTimer.singleShot(50, self.enviar_atajo)
                    QTimer.singleShot(500, self.comprobar)

                def enviar_atajo(self):
                    if abiertas:
                        errores.append('El servicio abrió Ajustes sin pedirlo.')
                    if not main.avisar_instancia(b'toggle'):
                        errores.append('No se pudo entregar el atajo por el socket.')

                def comprobar(self):
                    if abiertas != [('bookos-settings', ['--page', 'asistente'])]:
                        errores.append(f'El primer atajo no llevó a Ajustes: {abiertas}')
                    if instancias[0].grabador is not None:
                        errores.append('Se abrió el micrófono antes de registrar la voz.')
                    self.quit()

            main.Zenith = crear
            main.QApplication = AplicacionDePrueba
            import sys
            sys.argv = ['bookos-assistant', '--background']
            resultado = main.main()
            assert resultado == 0 and not errores, errores
        """)
        with tempfile.TemporaryDirectory() as carpeta:
            entorno = {
                **os.environ, "QT_QPA_PLATFORM": "offscreen", "XDG_RUNTIME_DIR": carpeta,
                "XDG_CONFIG_HOME": carpeta, "BOOKOS_STT_COMMAND": "false",
                "DBUS_SESSION_BUS_ADDRESS": "unix:path=/tmp/bookos-bus-de-pruebas-inexistente",
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
            }
            resultado = subprocess.run([sys.executable, "-c", codigo], env=entorno, capture_output=True, text=True, timeout=10)
        self.assertEqual(resultado.returncode, 0, resultado.stdout + resultado.stderr)


if __name__ == "__main__":
    unittest.main()
