#!/usr/bin/env bash
# BookOS Battery AI installer.
# Builds Rust binaries, installs them, sets up user, dirs, systemd units.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${PREFIX:-/usr/local}"
DATA_DIR="/var/lib/bookos-ai"
USER_NAME="bookos-ai"

need_root() { [[ $EUID -eq 0 ]] || { echo "run as root"; exit 1; }; }
need_root

# 1. user + dir
id -u "$USER_NAME" &>/dev/null || useradd --system --no-create-home --shell /usr/sbin/nologin "$USER_NAME"
install -d -o "$USER_NAME" -g "$USER_NAME" -m 0755 "$DATA_DIR"

# 2. logger
echo "== build logger =="
(cd "$ROOT/logger" && cargo build --release)
install -m 0755 "$ROOT/logger/target/release/bookos-battery-logger" "$PREFIX/bin/"

# 3. inference daemon
echo "== build inference =="
(cd "$ROOT/inference" && cargo build --release)
install -m 0755 "$ROOT/inference/target/release/bookos-battery-predict" "$PREFIX/bin/"

# 4. trainer wrapper
install -m 0755 "$ROOT/trainer/run.sh" "$PREFIX/bin/bookos-battery-train"
install -d "$PREFIX/share/bookos-ai/trainer"
install -m 0644 "$ROOT/trainer/"*.py "$ROOT/trainer/requirements.txt" "$PREFIX/share/bookos-ai/trainer/"
sed -i "s|^DIR=.*|DIR=\"$PREFIX/share/bookos-ai/trainer\"|" "$PREFIX/bin/bookos-battery-train"

# 5. dbus policy
install -m 0644 "$ROOT/inference/dbus-policy.conf" \
    /etc/dbus-1/system.d/org.bookos.BatteryAI.conf

# 6. systemd units
install -m 0644 "$ROOT/systemd/"*.service "$ROOT/systemd/"*.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now bookos-battery-logger.service
systemctl enable --now bookos-battery-trainer.timer
# predict service only starts once a model exists
if [[ -f "$DATA_DIR/model_meta.json" ]]; then
    systemctl enable --now bookos-battery-predict.service
else
    echo "model not trained yet; run: systemctl start bookos-battery-trainer.service"
    echo "then: systemctl enable --now bookos-battery-predict.service"
fi

# El asistente vive en la sesión del usuario; su instalador comparte este
# prefijo pero no lo activa para una cuenta concreta desde un proceso root.
PREFIX="$PREFIX" "$ROOT/assistant/install.sh"

echo "done. data dir: $DATA_DIR"
