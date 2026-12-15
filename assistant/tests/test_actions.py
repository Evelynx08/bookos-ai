import os
import subprocess
import unittest
from unittest.mock import patch

from bookos_assistant.actions import CENDRASSOS_INSTANCIAS, ejecutar, interpretar


class OrdenesDelSistema(unittest.TestCase):
    def test_al_numero_es_el_nivel_final_aunque_haya_verbo_de_direccion(self):
        casos = {
            "sube el brillo al 70": ("brillo", ("abs", 70)),
            "baja el brillo al treinta": ("brillo", ("abs", 30)),
            "Baja el volumen al 20": ("volumen", ("abs", 20)),
            "sube el volumen hasta el 80": ("volumen", ("abs", 80)),
            "baja el volumen a 5": ("volumen", ("abs", 5)),
            # Sin preposición o con «un», sigue siendo un cambio.
            "baja el brillo un 20%": ("brillo", ("rel", -20)),
            "baja el volumen veinte": ("volumen", ("rel", -20)),
            "sube el volumen a tope": ("volumen", ("abs", 100)),
        }
        for texto, esperado in casos.items():
            with self.subTest(texto=texto):
                self.assertEqual(interpretar(texto), esperado)

    def test_el_nombre_es_opcional_y_tolera_la_transcripcion(self):
        for orden in ("Zenith, abre Firefox", "cenit abre Firefox", "Senit: abre Firefox"):
            self.assertEqual(interpretar(orden), ("aplicacion", "firefox"), orden)

    def test_brillo_relativo_y_absoluto(self):
        casos = {
            "sube el brillo": ("rel", 10),
            "baja el brillo un 20%": ("rel", -20),
            "pon el brillo al 50": ("abs", 50),
            "brillo al máximo": ("abs", 100),
            "baja el brillo a la mitad": ("abs", 50),
        }
        for orden, esperado in casos.items():
            self.assertEqual(interpretar(orden), ("brillo", esperado), orden)

    def test_brillo_tolera_como_lo_escribe_whisper(self):
        casos = {
            "sube el brío máximo": ("abs", 100),
            "pon la pantalla más brillante": ("rel", 10),
            "más luz en la pantalla": ("rel", 10),
            "baja la luz de la pantalla": ("rel", -10),
            "súbele el brillo a tope": ("abs", 100),
        }
        for orden, esperado in casos.items():
            self.assertEqual(interpretar(orden), ("brillo", esperado), orden)

    def test_la_luz_sin_pantalla_no_es_brillo(self):
        self.assertNotEqual((interpretar("apaga la luz") or ("",))[0], "brillo")

    def test_volumen_y_silencio_sin_modelo(self):
        casos = {
            "sube el volumen": ("volumen", ("rel", 10)),
            "baja el volumen veinte": ("volumen", ("rel", -20)),
            "volumen al 40": ("volumen", ("abs", 40)),
            "pon la música más alta": ("volumen", ("rel", 10)),
            "silencia el portátil": ("silencio", True),
            "vuelve a poner el sonido": ("silencio", False),
        }
        for orden, esperado in casos.items():
            self.assertEqual(interpretar(orden), esperado, orden)

    def test_radios_y_energia_sin_modelo(self):
        casos = {
            "apaga el wifi": ("radio", ("wifi", False)),
            "activa el blutú": ("radio", ("bluetooth", True)),
            "modo avión": ("radio", ("avion", True)),
            "quita el modo avión": ("radio", ("avion", False)),
            "activa el ahorro de batería": ("energia", "ahorro"),
            "quita el ahorro": ("energia", "equilibrado"),
            "modo rendimiento": ("energia", "rendimiento"),
        }
        for orden, esperado in casos.items():
            self.assertEqual(interpretar(orden), esperado, orden)

    def test_buscar_archivo_conserva_el_nombre_tal_cual(self):
        casos = {
            "Busca un archivo llamado BookOS-HIG": "BookOS-HIG",
            "búscame la carpeta que se llama Descargas": "Descargas",
            "dónde está el documento HIG-IA.md": "HIG-IA.md",
            "Zenith, busca el archivo Presupuesto 2026.": "Presupuesto 2026",
        }
        for orden, nombre in casos.items():
            self.assertEqual(interpretar(orden), ("archivo", nombre), orden)
        # Sin «archivo», «carpeta»… es una búsqueda en internet y no se hace.
        self.assertIsNone(interpretar("busca recetas de lentejas"))

    def test_buscar_archivo_elige_el_nombre_exacto_fuera_de_carpetas_ocultas(self):
        import tempfile
        from pathlib import Path

        from bookos_assistant import actions

        with tempfile.TemporaryDirectory() as casa:
            rutas = [Path(casa, ".cache/BookOS-HIG"), Path(casa, "a/b/BookOS-HIG"), Path(casa, "x/BookOS-HIG-viejo.md")]
            for ruta in rutas:
                ruta.parent.mkdir(parents=True, exist_ok=True)
                ruta.write_text("")
            listado = subprocess.CompletedProcess([], 0, "\n".join(map(str, rutas)) + "\n/etc/BookOS-HIG\n", "")
            with (
                patch.object(actions.Path, "home", return_value=Path(casa)),
                patch.object(actions.shutil, "which", side_effect=lambda n: f"/usr/bin/{n}"),
                patch.object(actions.subprocess, "run", return_value=listado),
                patch.object(actions.subprocess, "Popen") as abrir,
            ):
                resultado = actions.buscar_archivo("bookos-hig")
        self.assertTrue(resultado.ejecutado)
        self.assertEqual(abrir.call_args.args[0], ["/usr/bin/bookos-explorer", str(rutas[1])])

    def test_la_web_de_bookos_es_la_oficial(self):
        for orden in ("abre la web de BookOS", "llévame a la página de bookos", "entra en bookos",
                      "abre la web de bucos", "abre la página de Wukos", "abre la web de book os"):
            self.assertEqual(interpretar(orden), ("url", "https://bookos.es/"), orden)
        self.assertNotEqual((interpretar("abre bookos-explorer") or ("",))[0], "url")

    def test_abre_algo_en_una_aplicacion_concreta(self):
        casos = {
            "abre youtube en firefox": (("url", "https://www.youtube.com/"), "firefox"),
            "abre la web de bucos en firefox": (("url", "https://bookos.es/"), "firefox"),
            "abre github.com en aether": (("url", "https://github.com"), "aether"),
            "abre HIG-IA.md en el bloc de notas": (("archivo", "HIG-IA.md"), "bloc de notas"),
            "abre el archivo escena.py con las notas": (("archivo", "escena.py"), "notas"),
        }
        for orden, esperado in casos.items():
            self.assertEqual(interpretar(orden), ("abrir_en", esperado), orden)
        # Sin una aplicación real detrás de «en», no es esta orden.
        self.assertIsNone(interpretar("pon la música en alto"))
        # Una web que no está en la tabla la resuelve el modelo, que conoce su dirección.
        self.assertIsNone(interpretar("abre la web de apple en firefox"))

    def test_el_navegador_es_el_predeterminado_del_sistema(self):
        import tempfile
        from pathlib import Path

        from bookos_assistant import actions

        with tempfile.TemporaryDirectory() as raiz:
            Path(raiz, "mimeapps.list").write_text("[Default Applications]\nx-scheme-handler/https=aether.desktop;\n")
            Path(raiz, "aether.desktop").write_text("[Desktop Entry]\nExec=/opt/aether/lanzar %u\n")
            with (
                patch.dict("os.environ", {"XDG_CONFIG_HOME": raiz}),
                patch.object(actions, "_carpetas_lanzadores", return_value=[Path(raiz)]),
            ):
                os.environ.pop("BOOKOS_ASSISTANT_BROWSER", None)
                self.assertEqual(actions._navegador(), "/opt/aether/lanzar")

    def test_apariencia_energia_captura_y_musica(self):
        casos = {
            "pon el modo oscuro": ("apariencia", ("tema", "oscuro")),
            "cambia a modo claro": ("apariencia", ("tema", "claro")),
            "tema automático": ("apariencia", ("tema", "automatico")),
            "quita la luz nocturna": ("apariencia", ("luz_nocturna", "no")),
            "activa el alto contraste": ("apariencia", ("alto_contraste", True)),
            "reduce las animaciones": ("apariencia", ("efectos", "reducidos")),
            "bloquea el portátil": ("energia_escritorio", "Lock"),
            "suspende el ordenador": ("energia_escritorio", "Suspend"),
            "haz una captura de pantalla": ("captura", None),
            "pausa la música": ("musica", "Pause"),
            "siguiente canción": ("musica", "Next"),
            "qué está sonando": ("consulta", "sonando"),
        }
        for orden, esperado in casos.items():
            self.assertEqual(interpretar(orden), esperado, orden)
        # «modo avión» y «modo ahorro» no son temas.
        self.assertEqual(interpretar("modo avión"), ("radio", ("avion", True)))
        self.assertEqual(interpretar("modo ahorro"), ("energia", "ahorro"))

    @patch("bookos_assistant.sistema._ejecutar", return_value="Unknown method SetAppearance or interface")
    def test_un_escritorio_antiguo_lo_dice_claro(self, _):
        from bookos_assistant import sistema

        resultado = sistema.apariencia("tema", "oscuro")
        self.assertFalse(resultado.ejecutado)
        self.assertIn("cierra sesión", resultado.mensaje)

    def test_dos_ordenes_en_una_frase_van_al_modelo(self):
        # Una regla solo haría la primera; el modelo emite las dos llamadas.
        for orden in ("baja el volumen y el brillo", "enciende el wifi y el bluetooth", "silencia las notificaciones"):
            self.assertIsNone(interpretar(orden), orden)

    def test_dos_ordenes_en_catalan_o_ingles_tambien_van_al_modelo(self):
        # Con solo «y», la regla encendía el wifi y perdía el Bluetooth.
        for orden in ("Activa la wifi i el Bluetooth.", "Obre el Firefox i activa el mode no molestar.",
                      "Silencia-ho i recorda'm d'aquí a 5 minuts que torni.",
                      "Mute it and remind me in 5 minutes to come back.", "Turn on Wi-Fi and Bluetooth."):
            self.assertIsNone(interpretar(orden), orden)

    def test_un_recordatorio_o_una_busqueda_con_otra_orden_van_al_modelo(self):
        # El recordatorio se tragaba «silencia» como parte de su texto.
        for orden in ("silencia y recuérdame en 5 minutos que vuelva",
                      "recuérdame en 10 minutos que llame a Ana y apaga el wifi",
                      "pon el brillo al 20, recuérdame en 1 hora que descanse",
                      "busca el archivo informe y sube el brillo",
                      "busca el archivo informe y luego abre firefox"):
            self.assertIsNone(interpretar(orden), orden)

    def test_una_y_dentro_del_texto_no_parte_la_orden(self):
        self.assertEqual(interpretar("recuérdame en 5 minutos que compre pan y leche"),
                         ("recordatorio", (300, "compre pan y leche")))
        self.assertEqual(interpretar("busca el archivo Notas y Recetas"), ("archivo", "Notas y Recetas"))

    def test_no_molestar_se_activa_y_se_quita(self):
        self.assertEqual(interpretar("activa el modo no molestar"), ("no_molestar", True))
        self.assertEqual(interpretar("quita el no molestar"), ("no_molestar", False))

    def test_recordatorio_conserva_tildes_y_mayusculas_del_texto(self):
        self.assertEqual(
            interpretar("Recuérdame llamar a Mamá en 10 minutos"),
            ("recordatorio", (600, "llamar a Mamá")),
        )
        self.assertEqual(
            interpretar("avísame en media hora de sacar la pizza"),
            ("recordatorio", (1800, "sacar la pizza")),
        )

    def test_recordatorio_a_una_hora_cae_en_las_proximas_24h(self):
        tipo, (segundos, texto) = interpretar("crea un recordatorio para comprar pan a las 17:30")
        self.assertEqual((tipo, texto), ("recordatorio", "comprar pan"))
        self.assertTrue(0 < segundos <= 24 * 3600)

    def test_recordatorio_sin_hora_pregunta_en_vez_de_inventarla(self):
        tipo, mensaje = interpretar("recuérdame comprar pan")
        self.assertEqual(tipo, "mensaje")
        self.assertIn("¿Para cuándo?", mensaje)

    @patch("bookos_assistant.sistema.subprocess.run")
    @patch("bookos_assistant.sistema._retroiluminacion", return_value=("intel_backlight", 180, 400))
    def test_brillo_llama_a_logind_con_el_valor_crudo(self, _, run):
        resultado = ejecutar("sube el brillo")
        self.assertTrue(resultado.ejecutado)
        self.assertEqual(
            run.call_args.args[0][-4:], ["ssu", "backlight", "intel_backlight", "220"]
        )

    @patch("bookos_assistant.sistema.subprocess.run")
    @patch("bookos_assistant.sistema._retroiluminacion", return_value=("intel_backlight", 180, 400))
    def test_el_brillo_por_voz_no_apaga_la_pantalla(self, _, run):
        ejecutar("brillo al mínimo")
        self.assertEqual(run.call_args.args[0][-1], "20")

    @patch("bookos_assistant.sistema.subprocess.run")
    def test_no_molestar_informa_del_estado_en_que_quedo(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout="b true\n", stderr="")
        resultado = ejecutar("no molestar")
        self.assertEqual(resultado.mensaje, "No molestar activado.")
        self.assertEqual(run.call_args.args[0][-2:], ["b", "true"])

    @patch("bookos_assistant.sistema.subprocess.run")
    def test_el_recordatorio_no_pasa_por_shell_ni_se_toma_por_opcion(self, run):
        resultado = ejecutar("recuérdame -rf en 2 minutos")
        orden = run.call_args.args[0]
        self.assertTrue(resultado.ejecutado)
        self.assertIn("--on-active=120s", orden)
        self.assertEqual(orden[-3:], ["--", "Recordatorio", "-rf"])
        self.assertNotIn("shell", run.call_args.kwargs)


class InterpretarOrdenes(unittest.TestCase):
    def test_llega_directamente_a_la_instancia_generica(self):
        self.assertEqual(
            interpretar(
                "Abre Firefox, entra a la web del Cendrassos y ve a la instancia genérica"
            ),
            ("url", CENDRASSOS_INSTANCIAS),
        )

    def test_tolera_el_nombre_propio_transcrito_foneticamente(self):
        self.assertEqual(
            interpretar("a la firefox y ve a la instancia genérica de sendrazos"),
            ("url", CENDRASSOS_INSTANCIAS),
        )

    def test_abre_una_aplicacion_conocida(self):
        self.assertEqual(interpretar("Abre Firefox"), ("aplicacion", "firefox"))

    def test_los_articulos_no_se_interpretan_como_nombre_de_aplicacion(self):
        casos = {
            "Abre el Firefox": "firefox",
            "Abre la aplicación Firefox": "firefox",
            "Abre los ajustes": "ajustes",
            "Abre las notas": "notas",
            "Abre un terminal": "terminal",
            "Abre una aplicación Firefox": "firefox",
        }
        for orden, nombre in casos.items():
            with self.subTest(orden=orden):
                self.assertEqual(interpretar(orden), ("aplicacion", nombre))

    def test_el_descriptor_navegador_no_oculta_el_nombre(self):
        self.assertEqual(
            interpretar("Abre el navegador Firefox"), ("aplicacion", "firefox")
        )

    def test_la_puntuacion_de_la_transcripcion_no_cambia_la_aplicacion(self):
        self.assertEqual(interpretar("Abre Firefox."), ("aplicacion", "firefox"))
        self.assertEqual(
            interpretar("Abre org.mozilla.firefox."),
            ("aplicacion", "org.mozilla.firefox"),
        )

    @patch("bookos_assistant.actions.subprocess.Popen")
    @patch("bookos_assistant.actions.shutil.which", side_effect=lambda nombre: f"/usr/bin/{nombre}")
    def test_abre_el_destino_local_de_las_ordenes_habituales(self, _, lanzar):
        casos = {
            "Abre el navegador Firefox": "/usr/bin/firefox",
            "Abre los ajustes": "/usr/bin/bookos-settings",
            "Abre el explorador de archivos": "/usr/bin/bookos-explorer",
        }
        with patch("bookos_assistant.agente.ejecutar") as modelo:
            for orden, ejecutable in casos.items():
                with self.subTest(orden=orden):
                    lanzar.reset_mock()
                    resultado = ejecutar(orden)
                    self.assertTrue(resultado.ejecutado)
                    lanzar.assert_called_once()
                    self.assertEqual(lanzar.call_args.args[0], [ejecutable])
            modelo.assert_not_called()

    @patch("bookos_assistant.actions.subprocess.Popen")
    @patch("bookos_assistant.actions.shutil.which", side_effect=lambda nombre: f"/usr/bin/{nombre}")
    def test_navegador_sin_nombre_usa_el_configurado(self, _, lanzar):
        with patch.dict("os.environ", {"BOOKOS_ASSISTANT_BROWSER": "vivaldi"}):
            resultado = ejecutar("Abre el navegador")
        self.assertTrue(resultado.ejecutado)
        lanzar.assert_called_once()
        self.assertEqual(lanzar.call_args.args[0], ["/usr/bin/vivaldi"])

    def test_conserva_una_url_explicita(self):
        self.assertEqual(
            interpretar("Entra en https://example.com/formulario."),
            ("url", "https://example.com/formulario"),
        )

    def test_no_convierte_texto_arbitrario_en_comando(self):
        self.assertIsNone(interpretar("borra todos mis documentos"))

    @patch("bookos_assistant.actions.subprocess.Popen")
    @patch("bookos_assistant.actions.shutil.which", return_value="/usr/bin/firefox")
    def test_la_url_se_lanza_como_argumento_y_no_como_shell(self, _, popen):
        resultado = ejecutar("entra en https://example.com/formulario")
        self.assertTrue(resultado.ejecutado)
        self.assertEqual(
            popen.call_args.args[0],
            ["/usr/bin/firefox", "--new-tab", "https://example.com/formulario"],
        )


if __name__ == "__main__":
    unittest.main()
