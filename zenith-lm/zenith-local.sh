#!/usr/bin/env bash
# Paso de recuperación local: comparar decodificadores del mismo punto, sin entrenar.
set -euo pipefail

uso() {
    cat <<'EOF'
Uso: bash zenith-lm/zenith-local.sh [evaluar] [opciones]
     bash zenith-lm/zenith-local.sh consulta [opciones] 'pregunta'

Para consultar la documentación local sin usar los pesos ni generar un informe:
  consulta --conocimiento ARCHIVO   Por defecto: ~/Descargas/zenith-bookos-v1/conocimiento.jsonl
  consulta --idioma es|en           Por defecto: es
  consulta --revision SHA           Opcional; fija la revisión de la documentación
  consulta --python EJECUTABLE      Por defecto: zenith-lm/.venv/bin/python

Compara en CPU dos estrategias de generación sobre el mismo Zenith LM 125M.
Usa la instalación local de Python. No entrena, descarga ni ejecuta herramientas.

  --punto ARCHIVO         Por defecto: ~/Descargas/punto-00018840.pt
  --tokenizador ARCHIVO   Por defecto: ~/zenith-corpus/salida/tok/tokenizer.json
  --casos ARCHIVO         Por defecto: ~/Descargas/zenith-bookos-v1/casos-evaluacion.jsonl
  --casos-neutrales ARCH. Tras la comparación, evalúa además este reservado local opcional.
  --python EJECUTABLE     Por defecto: zenith-lm/.venv/bin/python de este repositorio
  --salidas DIR           Por defecto: ~/.local/state/zenith/evaluaciones
                          (o $XDG_STATE_HOME/zenith/evaluaciones).
  --hilos N               Por defecto: 4 (1 a 64).
  --nuevos N              Por defecto: 64 (1 a 256).
  --comprobar             Comprueba rutas y huellas declaradas; no carga pesos ni crea salidas.
  -h, --help              Muestra esta ayuda.

Necesita los .sha256 originales junto al checkpoint y el tokenizador.
Cada ejecución crea un directorio privado nuevo. No sobrescribe informes.
EOF
}

error() {
    printf 'Zenith 125M: %s\n' "$*" >&2
    exit 2
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    uso
    exit 0
fi
: "${HOME:?No se encuentra el directorio personal}"
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
configurar_python() {
    [[ -f "$1" && -x "$1" ]] || error "no está el Python local, usa --python RUTA: $1"
    export PYTHONPATH="$repo/zenith-lm:$repo/assistant"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1
}

leerable() {
    [[ -f "$2" && -r "$2" && -s "$2" ]] || error "$1 no encontrado, ilegible o vacío: $2"
}

consulta() {
    local conocimiento="$HOME/Descargas/zenith-bookos-v1/conocimiento.jsonl"
    local idioma=es revision= python="$repo/zenith-lm/.venv/bin/python"
    local -a opciones
    while (( $# )); do
        case "$1" in
            -h|--help) uso; return 0 ;;
            --conocimiento|--idioma|--revision|--python)
                [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || error "falta el valor de $1"
                case "$1" in
                    --conocimiento) conocimiento=$2 ;;
                    --idioma) idioma=$2 ;;
                    --revision) revision=$2 ;;
                    --python) python=$2 ;;
                esac
                shift 2 ;;
            --) shift; break ;;
            -*) error "opción de consulta desconocida: $1 (usa --help)" ;;
            *) break ;;
        esac
    done
    [[ $# -eq 1 && -n "$1" ]] || error "escribe una pregunta entre comillas después de consulta"
    [[ "$idioma" == es || "$idioma" == en ]] || error "usa --idioma es o --idioma en"
    configurar_python "$python"
    leerable "conocimiento BookOS ya descomprimido" "$conocimiento"
    leerable "lector local del parche" "$repo/zenith-lm/zenith_lm/consulta_bookos.py"
    opciones=(--conocimiento "$conocimiento" --idioma "$idioma")
    if [[ -n "$revision" ]]; then
        opciones+=(--revision "$revision")
    fi
    exec "$python" -m zenith_lm.consulta_bookos "${opciones[@]}" -- "$1"
}

case "${1:-}" in
    consulta) shift; consulta "$@"; exit $? ;;
    evaluar) shift ;;
esac

punto="$HOME/Descargas/punto-00018840.pt"
tokenizador="$HOME/zenith-corpus/salida/tok/tokenizer.json"
casos="$HOME/Descargas/zenith-bookos-v1/casos-evaluacion.jsonl"
python="$repo/zenith-lm/.venv/bin/python"
salidas="${XDG_STATE_HOME:-$HOME/.local/state}/zenith/evaluaciones"
neutrales=
hilos=4
nuevos=64
comprobar=0

while (( $# )); do
    case "$1" in
        -h|--help) uso; exit 0 ;;
        --comprobar) comprobar=1; shift ;;
        --punto|--tokenizador|--casos|--casos-neutrales|--python|--salidas|--hilos|--nuevos)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || error "falta el valor de $1"
            case "$1" in
                --punto) punto=$2 ;;
                --tokenizador) tokenizador=$2 ;;
                --casos) casos=$2 ;;
                --casos-neutrales) neutrales=$2 ;;
                --python) python=$2 ;;
                --salidas) salidas=$2 ;;
                --hilos) hilos=$2 ;;
                --nuevos) nuevos=$2 ;;
            esac
            shift 2 ;;
        *) error "opción desconocida: $1 (usa --help)" ;;
    esac
done

[[ $hilos =~ ^[1-9][0-9]{0,1}$ && $hilos -le 64 ]] || error "--hilos debe estar entre 1 y 64"
[[ $nuevos =~ ^[1-9][0-9]{0,2}$ && $nuevos -le 256 ]] || error "--nuevos debe estar entre 1 y 256"
configurar_python "$python"

huella_declarada() {
    local archivo="$1.sha256" firma tamano
    leerable "archivo de huella original" "$archivo"
    # Esta comprobación solo lee el fichero pequeño de la huella, no los pesos.
    tamano=$(wc -c < "$archivo")
    (( tamano >= 64 && tamano <= 66 )) || error "se esperaba un SHA-256 sin nombre de archivo: $archivo"
    firma=$(<"$archivo")
    firma="${firma%$'\r'}"
    [[ "$firma" =~ ^[a-f0-9]{64}$ ]] || error "la huella debe contener solo un SHA-256 en minúsculas: $archivo"
}

leerable "checkpoint local" "$punto"
leerable "tokenizador local" "$tokenizador"
leerable "reservado BookOS ya descomprimido" "$casos"
huella_declarada "$punto"
huella_declarada "$tokenizador"
if [[ -n "$neutrales" ]]; then
    leerable "reservado neutral" "$neutrales"
    [[ ! "$neutrales" -ef "$casos" ]] || error "el reservado neutral debe ser distinto del reservado BookOS"
fi

# El evaluador compara dos políticas del mismo punto sin despachar herramientas.
leerable "evaluador del parche" "$repo/zenith-lm/zenith_lm/evaluar_bookos.py"

if (( comprobar )); then
    printf '%s\n' "Rutas y formato de las huellas presentes." \
        "No se comprobaron los bytes del checkpoint ni del tokenizador; el evaluador los comprueba al ejecutarse." \
        "No se creó ningún informe."
    exit 0
fi

(( EUID != 0 )) || error "no lo ejecutes con sudo: solo necesita tu entorno local"
umask 077
mkdir -p -- "$salidas"
lote=$(mktemp -d -- "$salidas/125m-XXXXXXXX")
printf 'Informes privados en: %s\n' "$lote"
comunes=(--antes "$punto" --tokenizador "$tokenizador" --nuevos "$nuevos" --hilos "$hilos")
"$python" -m zenith_lm.evaluar_bookos --comparar-bucles --casos "$casos" \
    --salida "$lote/decodificacion-bookos.json" "${comunes[@]}"
if [[ -n "$neutrales" ]]; then
    "$python" -m zenith_lm.evaluar_bookos --casos "$neutrales" \
        --salida "$lote/evaluacion-neutral.json" "${comunes[@]}"
fi
printf 'Evaluación local terminada: %s\n' "$lote"
