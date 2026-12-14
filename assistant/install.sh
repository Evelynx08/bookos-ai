#!/usr/bin/env bash
# Instala el asistente para todos los usuarios de una sesión BookOS.

set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "Hace falta root: sudo $0" >&2
    exit 1
fi

raiz="$(cd "$(dirname "$0")" && pwd)"
prefijo="${PREFIX:-/usr}"
lib="$prefijo/lib/bookos-assistant"

python3 -c 'import PySide6.QtWidgets' >/dev/null 2>&1 || {
    echo "Falta PySide6 para Python." >&2
    exit 1
}
command -v pw-record >/dev/null 2>&1 || {
    echo "Falta pw-record (PipeWire)." >&2
    exit 1
}
if ! python3 -c 'import faster_whisper' >/dev/null 2>&1; then
    echo "Aviso: falta faster-whisper; la entrada escrita funcionará, la voz no." >&2
    echo "Instálalo con: python3 -m pip install --user faster-whisper" >&2
fi

install -d "$lib/bookos_assistant"
install -m644 "$raiz"/bookos_assistant/*.py "$lib/bookos_assistant/"
install -d "$lib/bookos_assistant/assets"
install -m644 "$raiz"/bookos_assistant/assets/*.svg "$lib/bookos_assistant/assets/"
install -Dm755 "$raiz/bookos-assistant" "$prefijo/bin/bookos-assistant"
install -Dm755 "$raiz/bookos-assistant-configurar" "$prefijo/bin/bookos-assistant-configurar"

unidad_temporal="$(mktemp)"
sed "s|/usr/bin/bookos-assistant|$prefijo/bin/bookos-assistant|" \
    "$raiz/systemd/bookos-assistant.service" > "$unidad_temporal"
install -Dm644 "$unidad_temporal" \
    "$prefijo/lib/systemd/user/bookos-assistant.service"
rm -f -- "$unidad_temporal"
# Ajustes la activa por D-Bus si el servicio aún no está en marcha.
sed "s|/usr/bin/bookos-assistant|$prefijo/bin/bookos-assistant|" \
    "$raiz/systemd/org.bookos.Assistant.service" > "$unidad_temporal"
install -Dm644 "$unidad_temporal" \
    "$prefijo/share/dbus-1/services/org.bookos.Assistant.service"
rm -f -- "$unidad_temporal"

echo "Asistente instalado en $prefijo/bin/bookos-assistant"
echo "Actívalo con: systemctl --user enable --now bookos-assistant.service"
