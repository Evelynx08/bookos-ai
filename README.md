# BookOS Battery AI

On-device battery time-to-empty predictor inspired by Apple's stack.
Physics baseline + LightGBM residual + quantile heads, quantized to int8 ONNX,
served over D-Bus by a small Rust daemon.

## Architecture

```
┌──────────────────┐    every 30s    ┌──────────────────┐
│ bookos-battery-  │ ───────────────▶│ /var/lib/bookos- │
│ logger (Rust)    │                 │ ai/battery.db    │
└──────────────────┘                 └────────┬─────────┘
                                              │ daily
                                              ▼
                                     ┌──────────────────┐
                                     │ trainer (Python) │
                                     │ physics + LGBM   │
                                     │ + Optuna + ONNX  │
                                     └────────┬─────────┘
                                              │ model_*.onnx
                                              ▼
┌──────────────────┐   D-Bus         ┌──────────────────┐
│ widget Plasma /  │ ◀──────────────▶│ bookos-battery-  │
│ cualquier app    │  org.bookos     │ predict (Rust +  │
│                  │  .BatteryAI     │ ONNX Runtime)    │
└──────────────────┘                 └──────────────────┘
```

## Componentes

### `logger/` — Rust daemon
Muestrea cada 30s a SQLite (`/var/lib/bookos-ai/battery.db`):
nivel, estado, power_now, voltage, energy, CPU%, temp CPU, RAM, load,
brillo pantalla, AC online, hora/día.
Sin pandas/python en runtime: arranque instantáneo, RAM <5MB.

### `trainer/` — Python
1. `dataset.py` — segmenta sesiones de descarga reales, calcula target
   observado (no extrapolado), añade features de ventana (5/15/30 min) y
   cíclicas (hora, día semana).
2. `physics.py` — baseline `energy / power` corregido por nivel objetivo.
3. `train.py` — Optuna (40 trials) tune LightGBM sobre residual
   `(y_real - y_físico)`. Entrena además heads quantile p10/p90 para
   intervalo de confianza. Validación temporal (`TimeSeriesSplit`), no random.
4. `export_onnx.py` — convierte boosters a ONNX, cuantiza a int8.

Salidas en `/var/lib/bookos-ai/`:
- `model_median.onnx`, `model_p10.onnx`, `model_p90.onnx`
- `model_meta.json` — orden de features, versión, métricas

### `inference/` — Rust + ONNX Runtime + D-Bus
Daemon residente. Carga los 3 modelos una vez. Expone:

- `org.bookos.BatteryAI.Predict()` → `(median_min, p10_min, p90_min, confidence)`
- `org.bookos.BatteryAI.PredictDetailed()` → JSON

Predicción típica <2ms. RAM ~10MB total.

### `systemd/` — units
- `bookos-battery-logger.service` — daemon de muestreo (nice 15, ionice idle)
- `bookos-battery-trainer.service` + `.timer` — reentreno diario
- `bookos-battery-predict.service` — servicio D-Bus

Todas con `ProtectSystem=strict`, usuario sin login `bookos-ai`.

## Instalación

```bash
sudo ./install.sh
```

Requiere: `cargo`, `python3` con `venv`. El primer reentreno crea el venv
automáticamente.

## Consumo desde widget Plasma (QML)

```qml
DBusInterface {
    service: "org.bookos.BatteryAI"
    path:    "/org/bookos/BatteryAI"
    iface:   "org.bookos.BatteryAI"
    onPredict: (median, p10, p90, conf) => {
        label.text = `~${median} min  (${p10}–${p90})`
    }
}
```

## ¿Ralentiza el sistema?

- **Logger**: 1 lectura cada 30s, ~0.1% CPU pico. Invisible.
- **Trainer**: corre 1×/día vía timer, `Nice=19`, `ionice idle`. No interfiere.
- **Inferencia**: daemon residente ~10MB RAM, predict <2ms. Modelos cuantizados
  int8 ~50–200KB cada uno.
- **Widget**: solo hace llamada D-Bus, no carga Python ni XGBoost. Cero overhead.

## Comparación con script original

| Aspecto              | Original (`entrenar-bateria.py`) | Nuevo stack                       |
|----------------------|----------------------------------|-----------------------------------|
| Features             | 5                                | ~35 (incl. ventanas, cíclicas)    |
| Target               | Extrapolación lineal             | Observado real por sesión         |
| Validación           | `train_test_split` random        | `TimeSeriesSplit` temporal        |
| Tune                 | Hyperparams fijos                | Optuna 40 trials                  |
| Incertidumbre        | Ninguna                          | Intervalo p10–p90                 |
| Físico               | Ninguno                          | Baseline `energy/power`           |
| Runtime widget       | Carga `pkl` + XGBoost (~300MB)   | D-Bus call (~0 overhead)          |
| Inferencia           | ms + import lento                | <2ms, residente                   |
| Contexto sistema     | No                               | CPU, temp, brillo, AC, RAM, load  |

## Roadmap

- Online learning (`river`) para personalización por uso real.
- Capturar app foreground vía `KWindowSystem`.
- Federated update de pesos base sin subir datos personales.

## Asistente de voz

`assistant/` contiene el primer corte del asistente de sesión: interfaz BookOS,
captura por PipeWire, transcripción intercambiable, respuesta por texto o voz y
acciones tipadas para abrir aplicaciones y páginas. La integración del atajo
global vive en `bookos-desktop`.
