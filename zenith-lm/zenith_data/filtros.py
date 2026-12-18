"""Normalización, identificación detallada de idioma ES/CA/EN, filtros de calidad y datos personales.

La identificación combina análisis léxico con vocabularios exclusivos disjuntos, morfología,
ortografía, n-gramas de caracteres y detección de mezcla por segmentos e intrasentencial.
"""

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

ESTADOS_IDIOMA = ("monolingue", "multilingue", "ambiguo", "no_identificable")
IDIOMAS_OBJETIVO = ("es", "ca", "en")

# Solo palabras funcionales EXCLUSIVAS de cada idioma dentro de {es, ca, en}.
# Palabras compartidas como «el», «la», «de», «del», «al», «en», «que», «ser», «era», «sobre»,
# «entre», «on», «per», «cap», «us», «no», «si» se excluyen aquí a propósito.
PALABRAS = {
    "es": frozenset(
        "lo los las unos unas por para con sin desde hasta hacia según tras bajo mediante durante "
        "y pero sino aunque porque pues mientras cuando donde como cual cuales quien quienes cuyo cuya "
        "cuyos cuyas esto esta este estos estas ese esa eso esos esas aquel aquellos aquellas "
        "mis tus sus nuestro nuestra nuestros nuestras vuestro vuestra vuestros vuestras "
        "yo tú él nosotros nosotras vosotros vosotras ellos ellas mí conmigo contigo consigo "
        "soy eres somos sois fui fuiste fue fuimos fueron sido estoy estás está "
        "estamos estáis están estuve estuvo hay había hubo habrá habría hemos habéis tenido "
        "tiene tienen tengo tienes tenemos tenía tuve tuvo puedo puede pueden podemos podía pude "
        "debo debe deben debemos quiero quiere quieren queremos voy vamos muy más también tampoco "
        "ya aún todavía siempre nunca jamás ahí acá allá antes después luego ahora ayer hoy "
        "algo alguien alguno algunos algunas nada "
        "nadie ningún ninguno ninguna mucho mucha muchos muchas poco pocos pocas todo toda "
        "todos todas otro otra otros otras mismo misma mismos mismas".split()
    ),
    "ca": frozenset(
        "els les dels als pels pel amb això allò aquest aquesta aquests aquestes aquell aquells "
        "aquelles també però més molt molta molts moltes fins quan perquè són té seva seu "
        "seves seus meva meu meves meus teva teu teves teus nostre nostra nostres vostre vostra "
        "vostres allà doncs encara només avui ahir demà ara abans després llavors aleshores "
        "mentre malgrat segons sota damunt davant darrere gens res ningú algú tothom "
        "altre altra altres mateix mateixa mateixos mateixes poc pocs poques tot tota tots "
        "totes vull vols volem voleu volen puc podem podeu poden tinc tenim teniu tenen "
        "estic està estàs estem esteu estan sóc soc som sou vaig vam vau heu hem haver havia "
        "havien hagut hagi faig fas fent fem feu fer sigui siguin eren fóra sinó jo vós "
        "vosaltres nosaltres ells elles hom cadascú qualsevol quin quina quins quines què qui "
        "com ho li".split()
    ),
    "en": frozenset(
        "the and of to is that with for are was were this these those from have had not but "
        "they their them which would could should there been will can what when where why who whom "
        "whose how because into onto upon about above below between through during before after "
        "under over again further then once here some such only own same than too very just now "
        "all both each few more most other our ours your yours his her hers its my mine we you "
        "she it being having doing does did do may might must shall while until unless although "
        "though since whether if or as at by in out off up down back away still already never "
        "always often also either neither an".split()
    ),
}

# Vocabulario de contenido exclusivo entre {es, ca, en} (disjunto de PALABRAS y compartidas).
_LEXICO_EXCLUSIVO = {
    "es": frozenset(
        "abre abrir cierra cerrar dime decir pon poner ponme sube subir baja bajar enciende encender "
        "borra borrar elimina eliminar cambia cambiar guarda guardar envía escribe escribir lee leer "
        "lleva trae muestra enseña enseñar encuentra encontrar encuéntrame localiza localizar "
        "recuerda recuérdame olvida mueve mover quita quitar deja dejar sigue seguir empieza comienza "
        "termina necesito puedes debes archivo archivos fichero ficheros documento "
        "documentos ventana ventanas teclado ratón equipo ordenador teléfono mensaje mensajes "
        "correo correos contraseña configuración ajustes brillo volumen sonido silencio batería "
        "energía ahorro avión noche día días semana año años pronto lejos "
        "arriba abajo dentro fuera encima detrás delante junto nuevo nueva nuevos nuevas viejo "
        "vieja grande pequeño pequeña bueno buena mejor peor alto oscuro oscura siguiente "
        "seguro ejemplo ejemplos respuesta proyecto trabajo tiempo "
        "dinero agua luz ojo ojos mano manos calle ciudad mundo gente cosas vez veces parte "
        "nombre palabra palabras texto línea líneas página páginas botón enlace imagen canción "
        "película juego libro libros lista listas tabla datos resumen ayuda "
        "prueba pruebas cambio cambios paso pasos orden órdenes cuenta cuentas usuario usuarios "
        "sesión clave claves precio tienda compras porfa gracias adiós ostras cajón cajas "
        "caja reloj carpetas camino directorio comando mando resumir "
        "ruido auriculares zapatillas altura noticias madre "
        "blanco negro rojo roja azul verde amarillo amarilla cuchillo cuchillos mesa silla cocina "
        "mañana pantalón zapatos puerta".split()
    ),
    "ca": frozenset(
        "obre obrir tanca tancar digues dir posa apuja apujar abaixa abaixar engega engegar "
        "esborra esborrar suprimeix canvia canviar desa desar envia escriu escriure llegeix llegir "
        "mostra ensenya troba trobar troba'm localitza cercar recorda oblida enganxa mou "
        "moure treu treure deixa segueix comença necessito fitxer fitxers "
        "finestra finestres teclat ratolí ordinador missatge missatges correu correus contrasenya "
        "configuració paràmetres brillantor volum silenci bateria energia estalvi xarxa avió nit "
        "setmana anys matí tarda vespre aviat lluny amunt avall dins dintre costat nou vell vella "
        "grans petit petita petits petites millor pitjor clar fosc fosca següent darrer darrera "
        "últim exemple exemples resposta feina treball aigua llum ull ulls mà mans carrer "
        "ciutat món gent vegada vegades coses nom paraula paraules línia línies pàgina pàgines "
        "botó enllaç imatge cançó pel·lícula joc llibre llibres llista llistes taula dades "
        "resum ajuda prova canvi canvis passos ordres compte comptes usuari usuaris "
        "sessió clau claus preu botiga sisplau gràcies adéu ostres miqueta mica caixes caixa "
        "rellotge carpetes camí directori comandament soroll auriculars vambes "
        "canya alçada notícies".split()
    ),
    "en": frozenset(
        "open close tell say put turn switch raise lower dim mute unmute delete remove change "
        "save keep send write read bring take show find locate remind forget copy paste move "
        "leave follow start begin finish need want file files folder folders "
        "window keyboard mouse computer laptop phone message messages password settings "
        "brightness volume sound silence battery power energy saving network airplane night day "
        "days week month year years morning afternoon evening yesterday today tomorrow soon near "
        "far inside outside behind next new old big small little good better best worse worst "
        "high low bright dark last first sure safe example question answer project work time "
        "money water light eye eyes hand hands house street city country world people thing "
        "things way case point number name word words text line lines page pages button "
        "image video song music movie game book books note notes list table data report summary "
        "help test tests step steps command account user users session key keys value price "
        "store shop please thanks hello sorry boxes clock photos directory path noise "
        "fan headphones news mother mum nothing mind everything anything something".split()
    ),
}

# Palabras compartidas válidas entre ES/CA o entre las tres lenguas (no suman a un idioma concreto).
_COMPARTIDAS_ES_CA = frozenset(
    "el la de del al en un una a no si sí se me te que sobre entre contra ser era he has ha "
    "han mal tal tan ni o cada alguna aquí va vas van es cerca busca buscar activa activar "
    "desactiva desactivar apaga apagar silencia silenciar ajusta ajustar avisa avisar carpeta "
    "pantalla hora casa persona empresa sistema idioma música foto fotos vídeo menú pregunta "
    "ruta número hola molestar portàtil portátil nota compra valor forma manera primer primera "
    "claro solo enviar mostrar recordar posar portar copiar informar programa memoria poca "
    "acaba ventilador informe segura última sense".split()
)
_COMPARTIDAS_TRES = frozenset(
    "normal control total final local social general especial central real legal principal "
    "original animal hospital hotel doctor director actor color error motor radar radio "
    "patio piano plasma drama ideal manual digital global visual capital central natural "
    "cultural material personal original audio anterior document documents".split()
)
# Préstamos técnicos, marcas y términos de software: se excluyen de rasgos ortográficos y n-gramas.
_PRESTAMOS = frozenset(
    "wifi bluetooth internet web online email mail bash script linux terminal software hardware "
    "app apps chat click clic link login json pdf usb cpu gpu ram ssd podcast router server "
    "python rust java docker github firefox youtube amazon google twitter whatsapp gmail "
    "microsoft zoom slack phishing marketing parking ok zenith bookos windows macos android "
    "ios html css http https api url dns ssh git npm".split()
)
_RECONOCIDAS_COMPARTIDAS = _COMPARTIDAS_ES_CA | _COMPARTIDAS_TRES | _PRESTAMOS

# Competidores externos latinos (FR, DE, IT, PT) con palabras funcionales propias que no colisionan con ES/CA/EN.
_OTROS_IDIOMAS_PALABRAS = frozenset(
    "je il nous vous ils avec pour dans mais donc chez très être avoir "
    "faire c'est qu'il qu'on j'ai n'est aujourd'hui une du au aux sont "
    "der das und ist sind nicht ich wir sie ihr auf für mit von zu ein eine einen einer "
    "oder aber wenn weil dass wie sehr auch noch schon werden haben können "
    "gli della dello degli delle sono siamo siete hanno questo questa questi queste quello "
    "molto molti anche adesso oggi domani ciao grazie prego dove tutti essere avere "
    "não são você vocês muito muita muitos muitas também então agora hoje ontem amanhã "
    "obrigado obrigada isto isso aquilo eles elas nós minha sua nosso nossa "
    "fazer ter estão foi foram num numa".split()
)
_OTROS_DIACRITICOS = re.compile(r"[ßäöãõœêîôûù]|ção\b|ções\b")
_OTROS_CLITICOS = re.compile(r"\b(?:c|j|qu|n)['’][a-zàâéèêëîïôùûüç]+")

# Rasgos ortográficos y morfológicos.
RASGOS = {
    "es": re.compile(
        r"ñ|[á]|"
        r"\b\w+(?:ción|sión|ciones|siones|dad|dades|tad|tades|miento|mientos|mente|ando|iendo|"
        r"ábamos|íamos|ían|aba|aban|ísimo|ísima|ía|ías|amos|emos|imos|aron|ieron)\b"
    ),
    "ca": re.compile(
        r"l·l|ç|[àèòï]|"
        r"\b\w*ny[aeiouàèéíòóú]\w*|"
        r"\b(?:se|di|po|pu|ba|ca|pa|ta|fa|va|ga|ra|lu|ll|ju)ny\b|"
        r"\b(?:l|d|s|m|t|n)['’][a-záàéèíïóòúüh]+|"
        r"\w+['’](?:m|t|s|l|ls|n|ns)\b|"
        r"\w+-(?:me|te|se|lo|la|los|les|li|ho|hi|ne|nos|vos|en|el|els)\b|"
        r"\b\w+(?:ció|sió|cions|sions|tat|tats|atge|atges|ejar|eix|eixo|eixes|eixen|"
        r"àvem|àveu)\b"
    ),
    "en": re.compile(
        r"\b(?:i'm|i've|i'll|i'd|it's|that's|what's|who's|how's|where's|there's|here's|let's|"
        r"he's|she's|we're|you're|they're|don't|doesn't|didn't|can't|won't|wouldn't|couldn't|"
        r"shouldn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|i’m|it’s|don’t|can’t|won’t)\b|"
        r"\b[a-z]{3,}['’]s\b|"
        r"\b\w+(?:ing|tion|sion|ness|ful|less|ght|ough|ould|tch)\b|"
        r"\b(?:th|wh|sh)\w+"
    ),
}

# N-gramas de caracteres discriminativos (solo como señal de apoyo sobre palabras no préstamo).
_NGRAMAS_IDIOMA = {
    "es": ("ión", "mient", "ñ", "hue", "ueb", "uer", "cie", "sie", "tie", "vie", "bie", "pue", "fue", "bue", "cho", "cha", "che", "chi", "eza", "iza", "ajo", "ejo", "ojo", "ando", "iendo"),
    "ca": ("ció", "sió", "l·l", "tx", "tge", "tja", "tz", "eix", "aix", "oix", "uix", "què", "això", "à", "è", "ò", "ï", "ç", "atge"),
    "en": ("the", "ing", "ght", "oug", "tion", "sion", "wh", "sh", "ck", "ould", "ness", "tch", "kn", "wr", "eigh", "ight", "ful", "less"),
}

_BIGRAMAS_CA = re.compile(r"\b(?:hi\s+ha|hi\s+és|no\s+hi|per\s+a|des\s+de|si\s+us\s+plau)\b")
_PRONOMBRE_YO_EN = re.compile(r"(?:^|\s)I(?=\s+(?:am|have|had|will|would|can|could|should|do|did|don't|want|need|think|know|see|was|were|feel|like|only|just|'m|'ve|'ll|'d)\b|\s)")

_RE_CONTROL = re.compile(r"<\|[^|>]*\|>|<[a-z_]+>")
_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_ARCHIVO = re.compile(
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|es|cat|io|edu|gov|example|pdf|txt|ods|csv|tsv|json|xml|html|md|py|sh|blend|png|jpg|jpeg|gguf|onnx|zip|gz)\b",
    re.IGNORECASE,
)
_RE_RUTA = re.compile(r"(?<!\w)/(?:[\w.\-]+/)*[\w.\-]+")

PALABRA = re.compile(r"[^\W\d_]+(?:['’·-][^\W\d_]+)*", re.UNICODE)

CORREO = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
TELEFONO = re.compile(r"(?<![\w/.-])(?:\+\d{1,3}[\s.-]?)?(?:\d[\s.-]?){8,12}\d(?![\w/.-])")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
DOCUMENTO = re.compile(r"\b\d{8}[A-HJ-NP-TV-Z]\b|\b[XYZ]\d{7}[A-Z]\b")

# Umbrales calibrables sobre el conjunto de ajuste.
UMBRAL_MIN_EVIDENCIA = 0.28
UMBRAL_MIN_MONOLINGUE = 0.35
UMBRAL_MARGEN = 0.28
UMBRAL_MULTI_EXCL = 1.6
UMBRAL_MULTI_PROPORCION = 0.22
UMBRAL_NO_LATINA = 0.30


@dataclass(frozen=True)
class ResultadoIdioma:
    estado: str
    idioma: str | None
    idiomas: tuple[str, ...]
    margen: float
    puntuaciones: dict[str, float]
    motivo: str


_ELA_GEMINADA = str.maketrans({"ŀ": "l·", "Ŀ": "L·"})
# U+22C5 solo se confunde con el punt volat entre dos eles; en un producto escalar o una lista
# de símbolos matemáticos debe quedar intacto (la política conserva Unicode exacto en rutas y JSON).
_PUNTO_OPERADOR_ENTRE_ELES = re.compile(r"(?<=[^\W\d_][lL])⋅(?=[lL][^\W\d_])")


def normalizar(texto: str) -> str:
    """NFC, ela geminada con punt volat, saltos de línea Unix, sin controles salvo tabulador y salto,
    sin líneas en blanco de más.

    La ela geminada catalana tiene tres grafías en circulación: `l·l` (U+00B7), `ŀl` (U+0140, un solo
    carácter) y `l⋅l` (U+22C5). NFC solo lleva a U+00B7 la U+0387; las otras dos tokenizan y deduplican
    como palabras distintas de `col·legi`. NFKC solo uniría la U+0140 (U+22C5 no tiene descomposición
    de compatibilidad) y además destruiría ligaduras, superíndices y anchos completos, así que el
    mapa es explícito.
    """
    texto = texto.replace("\r\n", "\n").replace("\r", "\n").translate(_ELA_GEMINADA)
    # NFC antes que la regex: con la letra anterior descompuesta (`e` + U+0300) el lookbehind no la
    # vería como letra y una segunda pasada cambiaría el resultado.
    texto = _PUNTO_OPERADOR_ENTRE_ELES.sub("·", unicodedata.normalize("NFC", texto))
    texto = "".join(c for c in texto if c in "\n\t" or unicodedata.category(c) != "Cc")
    texto = re.sub(r"[ \t]+\n", "\n", texto)
    return re.sub(r"\n{3,}", "\n\n", texto).strip()


def anonimizar(texto: str) -> tuple[str, int]:
    """Sustituye correos, teléfonos, IPv4 y documentos de identidad. Devuelve el texto y cuántos."""
    total = 0
    for patron, marca in ((CORREO, "<correo>"), (DOCUMENTO, "<documento>"),
                          (IPV4, "<ip>"), (TELEFONO, "<telefono>")):
        texto, n = patron.subn(marca, texto)
        total += n
    return texto, total


def _limpiar_para_idioma(texto: str) -> str:
    limpio = unicodedata.normalize("NFC", texto)
    limpio = _RE_CONTROL.sub(" ", limpio)
    limpio = _RE_URL.sub(" ", limpio)
    limpio = CORREO.sub(" ", limpio)
    limpio = _RE_ARCHIVO.sub(" ", limpio)
    limpio = _RE_RUTA.sub(" ", limpio)
    return limpio


def _es_nombre_propio_interno(token: str, indice: int, hay_minusculas: bool) -> bool:
    if indice == 0 or not hay_minusculas:
        return False
    # Ignora acrónimos o gritos todo-mayúsculas; detecta nombres propios tipo «Col·laboració» o «Arxiu».
    return token[0].isupper() and not token.isupper() and any(c.islower() for c in token[1:])


def _rasgos_token(tok: str) -> tuple[tuple[str, ...], tuple[tuple[str, float], ...]]:
    morfologia = tuple(idioma for idioma, patron in RASGOS.items() if patron.search(tok))
    ortografia = []
    for idioma, gramas in _NGRAMAS_IDIOMA.items():
        aciertos = sum(1 for g in gramas if g in tok)
        if aciertos:
            ortografia.append((idioma, min(0.7, 0.35 * aciertos)))
    return morfologia, tuple(ortografia)


# La puntuación global y la de cada segmento reutilizan los mismos rasgos.
# Solo se conservan palabras cortas y el LRU acota memoria por proceso.
_RASGOS_TOKEN_CACHE = lru_cache(maxsize=8192)(_rasgos_token)
_MAX_CARACTERES_EN_CACHE = 64


def _puntuar_segmento(segmento: str) -> dict:
    tokens_orig = PALABRA.findall(segmento)
    tokens_norm = [t.casefold() for t in tokens_orig]
    n_tokens = len(tokens_norm)
    puntos = {idioma: 0.0 for idioma in IDIOMAS_OBJETIVO}
    exclusivos = {idioma: 0.0 for idioma in IDIOMAS_OBJETIVO}
    if n_tokens == 0:
        return {"puntos": puntos, "exclusivos": exclusivos, "n_tokens": 0, "compartidas": 0, "otros": 0.0}

    hay_minusculas = any(any(c.islower() for c in t) for t in tokens_orig)
    compartidas = 0
    tokens_no_prestamos = []

    for idx, (orig, tok) in enumerate(zip(tokens_orig, tokens_norm)):
        propio_interno = _es_nombre_propio_interno(orig, idx, hay_minusculas)
        if tok in _PRESTAMOS:
            compartidas += 1
            continue
        if tok in _COMPARTIDAS_ES_CA or tok in _COMPARTIDAS_TRES:
            compartidas += 1
        tokens_no_prestamos.append((idx, orig, tok, propio_interno))

        # Palabra «i» / «I» sensible a mayúscula.
        if tok == "i":
            if orig == "i" and not propio_interno:
                puntos["ca"] += 2.2
                exclusivos["ca"] += 2.2
            elif orig == "I":
                # «I» mayúscula solo suma a EN si hay pista verbal/contracción en el segmento.
                if _PRONOMBRE_YO_EN.search(segmento):
                    puntos["en"] += 1.8
                    exclusivos["en"] += 1.8
            continue

        for idioma in IDIOMAS_OBJETIVO:
            if tok in PALABRAS[idioma]:
                puntos[idioma] += 2.2
                if not propio_interno:
                    exclusivos[idioma] += 2.2
            elif tok in _LEXICO_EXCLUSIVO[idioma]:
                puntos[idioma] += 1.6
                if not propio_interno:
                    exclusivos[idioma] += 1.6

    texto_sin_prestamos = " ".join(tok for _, _, tok, _ in tokens_no_prestamos)
    texto_excl_propios = " ".join(tok for _, _, tok, propio in tokens_no_prestamos if not propio)

    # Bigramas exclusivos catalanes sobre texto en minúsculas sin préstamos.
    n_bi_ca = len(_BIGRAMAS_CA.findall(texto_sin_prestamos))
    if n_bi_ca:
        puntos["ca"] += 2.0 * n_bi_ca
        exclusivos["ca"] += 2.0 * len(_BIGRAMAS_CA.findall(texto_excl_propios))

    # Signos de apertura exclusivos del español en el segmento original.
    signos_es = segmento.count("¿") + segmento.count("¡")
    if signos_es:
        puntos["es"] += 1.4 * signos_es
        exclusivos["es"] += 1.4 * signos_es

    # Solo se reutilizan los rasgos del token normalizado, no sus puntos en
    # contexto (un nombre propio no suma a exclusivos). Mantener el orden de
    # las sumas evita variar los redondeos y el veredicto del documento.
    for _, _, tok, propio in tokens_no_prestamos:
        morfologia, ortografia = (
            _RASGOS_TOKEN_CACHE(tok) if len(tok) <= _MAX_CARACTERES_EN_CACHE else _rasgos_token(tok)
        )
        for idioma in morfologia:
            puntos[idioma] += 1.4
            if not propio:
                exclusivos[idioma] += 1.4
        for idioma, puntos_token in ortografia:
            puntos[idioma] += puntos_token

    # Puntuación de otros idiomas latinos (FR, DE, IT, PT).
    otros_tok = sum(1 for _, _, tok, _ in tokens_no_prestamos if tok in _OTROS_IDIOMAS_PALABRAS)
    otros_diac = len(_OTROS_DIACRITICOS.findall(texto_sin_prestamos))
    otros_clit = len(_OTROS_CLITICOS.findall(texto_sin_prestamos))
    otros = 2.2 * otros_tok + 1.8 * otros_diac + 1.8 * otros_clit

    escala = 1.0 / max(len(tokens_no_prestamos), 1)
    # Normalizamos por tokens no préstamo manteniendo también la masa absoluta en `exclusivos`.
    norm_puntos = (
        {idioma: round(puntos[idioma] * escala, 4) for idioma in IDIOMAS_OBJETIVO}
        if tokens_no_prestamos
        else {idioma: 0.0 for idioma in IDIOMAS_OBJETIVO}
    )
    return {
        "puntos": norm_puntos,
        "bruto": puntos,
        "exclusivos": exclusivos,
        "n_tokens": n_tokens,
        "compartidas": compartidas,
        "otros": round(otros * escala, 4),
    }


def _segmentos_de(texto: str) -> list[str]:
    partes = []
    for bloque in re.split(r"(?:\n+|[.!?]+(?:\s+|$))", texto):
        bloque = bloque.strip()
        if not bloque:
            continue
        sub = [s.strip() for s in bloque.split(";") if s.strip()]
        if len(sub) > 1 and all(len(PALABRA.findall(s)) >= 3 for s in sub):
            partes.extend(sub)
        else:
            partes.append(bloque)
    return partes


def analizar_idioma(texto: str) -> ResultadoIdioma:
    """Analiza el texto y distingue monolingüe ES/CA/EN, multilingüe, ambiguo o no identificable."""
    limpio = _limpiar_para_idioma(texto)
    letras = [c for c in limpio if c.isalpha()]
    total_letras = len(letras)
    palabras = PALABRA.findall(limpio)
    vacio_puntos = {idioma: 0.0 for idioma in IDIOMAS_OBJETIVO}

    if total_letras < 3 or not palabras:
        return ResultadoIdioma("no_identificable", None, (), 0.0, vacio_puntos, "texto_insuficiente")

    no_latinas = sum(1 for c in letras if "LATIN" not in unicodedata.name(c, ""))
    if no_latinas / total_letras > UMBRAL_NO_LATINA:
        return ResultadoIdioma("no_identificable", None, (), 0.0, vacio_puntos, "escritura_no_latina")

    global_info = _puntuar_segmento(limpio)
    puntos = global_info["puntos"]
    exclusivos = global_info["exclusivos"]
    ordenados = sorted(puntos.items(), key=lambda par: (-par[1], par[0]))
    (mejor, s1), (segundo, s2) = ordenados[:2]

    # Comprobar si domina otro idioma latino fuera de ES/CA/EN.
    if global_info["otros"] >= 0.40 and global_info["otros"] >= s1 * 0.95:
        return ResultadoIdioma("no_identificable", None, (), 0.0, puntos, "otro_idioma")

    # 1) Mezcla por segmentos independientes.
    segmentos = _segmentos_de(limpio)
    if len(segmentos) >= 2:
        por_idioma = {}
        total_seg_palabras = 0
        for seg in segmentos:
            info = _puntuar_segmento(seg)
            if info["n_tokens"] < 2:
                continue
            seg_ord = sorted(info["puntos"].items(), key=lambda par: (-par[1], par[0]))
            (seg_1, v1), (_, v2) = seg_ord[:2]
            seg_margen = (1.0 - v2 / v1) if v1 > 0 else 0.0
            if v1 >= UMBRAL_MIN_MONOLINGUE and seg_margen >= 0.30 and info["otros"] < v1 * 0.85:
                por_idioma[seg_1] = por_idioma.get(seg_1, 0) + info["n_tokens"]
                total_seg_palabras += info["n_tokens"]
        if len(por_idioma) >= 2 and total_seg_palabras > 0:
            orden_multi = sorted(por_idioma.items(), key=lambda par: (-par[1], par[0]))
            minor_palabras = orden_multi[1][1]
            if minor_palabras >= 2 and (minor_palabras / total_seg_palabras >= 0.15 or minor_palabras >= 3):
                idiomas_det = tuple(k for k, _ in orden_multi)
                return ResultadoIdioma("multilingue", None, idiomas_det, 0.0, puntos, "mezcla_segmentos")

    # 2) Mezcla intrasentencial con evidencia exclusiva de al menos dos idiomas objetivo.
    excl_ord = sorted(exclusivos.items(), key=lambda par: (-par[1], par[0]))
    (_, e1), (_, e2) = excl_ord[:2]
    if e2 >= UMBRAL_MULTI_EXCL and (e1 + e2) > 0 and (e2 / (e1 + e2)) >= UMBRAL_MULTI_PROPORCION:
        idiomas_det = tuple(k for k, v in excl_ord if v >= UMBRAL_MULTI_EXCL)
        return ResultadoIdioma("multilingue", None, idiomas_det, 0.0, puntos, "mezcla_intrasentencial")

    margen = round(1.0 - s2 / s1, 4) if s1 > 0 else 0.0

    # 3) Sin evidencia suficiente: distinguir vocabulario compartido ambiguo vs sin evidencia.
    if s1 < UMBRAL_MIN_EVIDENCIA:
        if global_info["compartidas"] > 0 and global_info["compartidas"] / max(global_info["n_tokens"], 1) >= 0.30:
            candidatos = ("es", "ca") if not any(t in _COMPARTIDAS_TRES or t in _PRESTAMOS for t in (p.casefold() for p in palabras)) else IDIOMAS_OBJETIVO
            return ResultadoIdioma("ambiguo", None, candidatos, margen, puntos, "vocabulario_compartido")
        return ResultadoIdioma("no_identificable", None, (), 0.0, puntos, "sin_evidencia")

    # 4) Evidencia suficiente, pero margen insuficiente frente al segundo idioma.
    if s1 < UMBRAL_MIN_MONOLINGUE or margen < UMBRAL_MARGEN:
        candidatos = tuple(k for k, v in ordenados if v > 0 and v >= s1 * 0.55)
        if len(candidatos) < 2:
            candidatos = (mejor, segundo)
        motivo = "vocabulario_compartido" if global_info["compartidas"] > 0 and s1 < UMBRAL_MIN_MONOLINGUE else "margen_insuficiente"
        return ResultadoIdioma("ambiguo", None, candidatos, margen, puntos, motivo)

    return ResultadoIdioma("monolingue", mejor, (mejor,), margen, puntos, "")


def identificar_idioma(texto: str) -> tuple[str | None, float]:
    """Idioma más probable y margen en [0, 1]; (None, 0) si no es monolingüe ES/CA/EN."""
    resultado = analizar_idioma(texto)
    if resultado.estado == "monolingue" and resultado.idioma is not None:
        return resultado.idioma, resultado.margen
    return None, 0.0


MAX_CARACTERES = 200_000
VENTANA_VOCABULARIO = 2_000
MIN_CARACTERES = 64


def segmentar_documento(texto: str):
    """Conserva el texto y evita el rechazo por longitud antes de tokenizar.

    Ningún segmento supera `MAX_CARACTERES` ni, salvo que el texto entero sea más corto, baja de
    `MIN_CARACTERES`: una cola menor la rechazaría el canal como `muy_corto` y se perdería el final
    del documento. Tampoco se corta entre una letra y su marca combinante.
    """
    inicio = 0
    while len(texto) - inicio > MAX_CARACTERES:
        # El límite deja siempre una cola aceptable; por eso no se funde la cola con el segmento
        # anterior, que ya estaría lleno y pasaría a `muy_largo`.
        # `_evaluar` normaliza cada segmento y `strip` le quita los blancos iniciales: la cola se mide
        # desde su primer carácter visible. Medido: 'a'*200000 + ' ' + 'b'*63 daba [200000, 64] en
        # bruto y [200000, 63] normalizado, rechazado como `muy_corto`.
        ultimo_visible = len(texto) - MIN_CARACTERES
        while texto[ultimo_visible].isspace():
            ultimo_visible -= 1
        # Buscar solo en la última mitad evita emitir fragmentos diminutos.
        medio = inicio + MAX_CARACTERES // 2
        # Con un blanco largo antes de una cola de menos de MIN_CARACTERES visibles, `ultimo_visible`
        # cae por detrás de `inicio` y el corte no avanzaba: el generador emitía '' sin fin (medido con
        # 'a'*10 + ' '*200000 + 'b'*30). Esa cola no puede cumplir el mínimo; se sacrifica ella, no el bucle.
        limite = max(min(inicio + MAX_CARACTERES, ultimo_visible), medio)
        corte = texto.rfind("\n\n", medio, limite)
        if corte == -1:
            corte = max(texto.rfind(" ", medio, limite), texto.rfind("\n", medio, limite))
        fin = limite if corte == -1 else corte + 1
        while fin > medio and unicodedata.category(texto[fin]).startswith("M"):
            fin -= 1
        yield texto[inicio:fin]
        inicio = fin
    yield texto[inicio:]


def motivos_de_baja_calidad(texto: str, min_caracteres: int = MIN_CARACTERES, max_caracteres: int = MAX_CARACTERES) -> list[str]:
    motivos = []
    if len(texto) < min_caracteres:
        motivos.append("muy_corto")
    if len(texto) > max_caracteres:
        motivos.append("muy_largo")
    if not texto:
        return motivos
    if "\ufffd" in texto:
        motivos.append("caracteres_de_reemplazo")
    letras = sum(c.isalpha() for c in texto)
    if letras / len(texto) < 0.55:
        motivos.append("pocas_letras")
    palabras = PALABRA.findall(texto)
    if len(palabras) >= 50:
        # Palabras únicas / totales cae con la longitud (ley de Heaps): en segmentos de ~30.000 palabras de
        # libros reales da 0,10–0,20 y en ventanas de 2.000, 0,22–0,39 (medido sobre 11 segmentos de DOAB,
        # que el umbral sobre el segmento entero descartaba: 77 % de los tokens del inglés de la muestra).
        # Se mide por ventanas de tamaño fijo y se usa la mediana; en textos cortos es la razón de siempre.
        n = min(len(palabras), VENTANA_VOCABULARIO)
        razones = sorted(len({p.casefold() for p in palabras[i:i + n]}) / n
                         for i in range(0, len(palabras) - n + 1, n))
        if razones[len(razones) // 2] < 0.2:
            motivos.append("vocabulario_repetitivo")
        if not 3 <= sum(map(len, palabras)) / len(palabras) <= 12:
            motivos.append("longitud_de_palabra_anomala")
    lineas = [l.strip() for l in texto.split("\n") if l.strip()]
    if len(lineas) >= 5 and len(set(lineas)) / len(lineas) < 0.7:
        motivos.append("lineas_repetidas")
    return motivos
