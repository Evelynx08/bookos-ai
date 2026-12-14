# entrenar_bateria.py
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Cargar datos
df = pd.read_csv("battery-20260502.csv",
                 names=["dia","hora","minuto","nivel","estado","power_now"],
                 on_bad_lines="skip")

# Limpiar
df["power_now"] = pd.to_numeric(df["power_now"], errors="coerce") / 1e6
df["nivel"]     = pd.to_numeric(df["nivel"],     errors="coerce")
df["hora"]      = pd.to_numeric(df["hora"],      errors="coerce")
df["minuto"]    = pd.to_numeric(df["minuto"],    errors="coerce")
df["dia"]       = pd.to_numeric(df["dia"],       errors="coerce")
df = df.dropna(subset=["nivel", "hora", "minuto", "dia"])
df = df[df["power_now"] > 0]
df = df[df["estado"] == "Discharging"]

# Feature: tiempo en minutos del día
df["tiempo_min"] = df["hora"] * 60 + df["minuto"]

# Calcular tasa de descarga real
df = df.sort_values(["dia", "tiempo_min"]).reset_index(drop=True)
df["delta_nivel"]  = df["nivel"].diff()
df["delta_tiempo"] = df["tiempo_min"].diff()

# Solo bajadas reales
df["tasa"] = df["delta_nivel"] / df["delta_tiempo"]
df = df[df["tasa"] < 0]

# Minutos hasta llegar a 10%
df["minutos_restantes"] = (df["nivel"] - 10) / df["tasa"].abs()
df = df[(df["minutos_restantes"] > 0) & (df["minutos_restantes"] < 600)]

features = ["nivel", "power_now", "hora", "dia", "tiempo_min"]
df = df.dropna(subset=features + ["minutos_restantes"])

X = df[features]
y = df["minutos_restantes"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05)
modelo.fit(X_train, y_train)

mae = mean_absolute_error(y_test, modelo.predict(X_test))
print(f"✓ Error medio: {mae:.1f} minutos")
print(f"✓ Datos entrenados: {len(X_train)} filas")

joblib.dump(modelo, "/var/lib/bookos-ai/modelo_bateria.pkl")
print("✓ Modelo guardado en /var/lib/bookos-ai/modelo_bateria.pkl")
