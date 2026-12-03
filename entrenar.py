# ==============================================================================
# ENTRENAMIENTO: EFICIENCIA DE LA VIGILANCIA DE OBLIGACIONES FISCALES (SAT)
# Datos: datos.gob.mx > Economia > SAT > "Vigilancia de obligaciones"
#   - numactporcont_sept26.csv  (numero de actos por canal, mensual)
#   - recadervigobl_sep26.csv   (recaudacion por canal, mensual)
# ==============================================================================

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

ACTOS_CSV = "numactporcont_sept26.csv"
RECAUDACION_CSV = "recadervigobl_sep26.csv"
MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]


def leer(ruta):
    df = pd.read_csv(ruta)
    df.columns = df.columns.str.strip().str.lower()
    df["mes_num"] = df["mes"].str.strip().str.capitalize().map(
        {m: i + 1 for i, m in enumerate(MESES)}
    )
    return df


print("1. Cargando los dos archivos del SAT...")
try:
    actos = leer(ACTOS_CSV)
    recaudacion = leer(RECAUDACION_CSV)
except FileNotFoundError as e:
    print(f"Error: no se encontro el archivo ({e}). Ejecuta el script en la carpeta del proyecto.")
    raise SystemExit(1)

# 2. Unir por anio y mes, y quedarnos con las columnas necesarias
a = actos[["ejercicio", "mes_num",
           "vigilancia_cumplimiento_correo_electronico",
           "vigilancia_cumplimiento_requerimientos",
           "vigilancia_cumplimiento_buzon_tributario",
           "vigilancia_cumplimiento_mensajes_sms",
           "vigilancia_cumplimiento_requerimientos_entidades",
           "vigilancia_cumplimiento_subtotal",
           "vigilancia_profunda_subtotal"]]
r = recaudacion[["ejercicio", "mes_num",
                 "vigilancia_cumplimiento_subtotal",
                 "vigilancia_profunda_subtotal"]]
df = a.merge(r, on=["ejercicio", "mes_num"], suffixes=("_act", "_rec"))

antes = len(df)
df = df.dropna().sort_values(["ejercicio", "mes_num"]).reset_index(drop=True)  # limpieza
print(f"   Meses unidos: {antes} | Meses usados tras dropna(): {len(df)}")

# 3. Variables
df["actos_total"] = df["vigilancia_cumplimiento_subtotal_act"] + df["vigilancia_profunda_subtotal_act"]
df["recaudacion_total"] = df["vigilancia_cumplimiento_subtotal_rec"] + df["vigilancia_profunda_subtotal_rec"]
df["actos_millones"] = df["actos_total"] / 1e6
df["p_correo"] = df["vigilancia_cumplimiento_correo_electronico"] / df["actos_total"]
df["p_requerimientos"] = df["vigilancia_cumplimiento_requerimientos"] / df["actos_total"]
df["p_buzon"] = df["vigilancia_cumplimiento_buzon_tributario"] / df["actos_total"]
df["p_sms"] = df["vigilancia_cumplimiento_mensajes_sms"] / df["actos_total"]
df["p_req_entidades"] = df["vigilancia_cumplimiento_requerimientos_entidades"] / df["actos_total"]
df["p_profunda"] = df["vigilancia_profunda_subtotal_act"] / df["actos_total"]

# Eficiencia = recaudacion por cada mil actos (en las unidades del dataset)
df["eficiencia"] = df["recaudacion_total"] / df["actos_total"] * 1000
umbral = float(df["eficiencia"].median())
df["eficiencia_alta"] = (df["eficiencia"] > umbral).astype(int)

FEATURES = ["p_correo", "p_requerimientos", "p_buzon", "p_sms",
            "p_req_entidades", "p_profunda", "actos_millones", "mes_num"]
X, y = df[FEATURES], df["eficiencia_alta"]

# 4. Division 80/20 y entrenamiento
print("2. Entrenando RandomForestClassifier...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
modelo = RandomForestClassifier(n_estimators=200, random_state=42)
modelo.fit(X_train, y_train)

precision = accuracy_score(y_test, modelo.predict(X_test))
cv = cross_val_score(
    RandomForestClassifier(n_estimators=200, random_state=42), X, y,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
).mean()
print(f"\n   Precision del modelo (Accuracy, 80/20): {precision * 100:.2f}%")
print(f"   Validacion cruzada de 5 pliegues:       {cv * 100:.2f}%")

# 5. Diagnostico honesto: entrenar con el pasado (<=2023) y probar con 2024-2026
tr, te = df[df["ejercicio"] <= 2023], df[df["ejercicio"] >= 2024]
m_t = RandomForestClassifier(n_estimators=200, random_state=42).fit(tr[FEATURES], tr["eficiencia_alta"])
acc_temporal = accuracy_score(te["eficiencia_alta"], m_t.predict(te[FEATURES]))
base_temporal = max(te["eficiencia_alta"].mean(), 1 - te["eficiencia_alta"].mean())
print("\n   [Diagnostico temporal] Entrenado hasta 2023, probado en 2024-2026:")
print(f"   Accuracy {acc_temporal * 100:.1f}% vs. responder siempre lo mismo {base_temporal * 100:.1f}%")
print("   -> El modelo describe la relacion canales-eficiencia, pero NO demuestra pronosticar el futuro.")

# 6. Exportar el modelo y los datos auxiliares de la app
ultimos = df.tail(12)
alta, baja = df[df["eficiencia_alta"] == 1], df[df["eficiencia_alta"] == 0]
cols_p = ["p_correo", "p_requerimientos", "p_buzon", "p_sms", "p_req_entidades", "p_profunda"]
paquete = {
    "modelo": modelo,
    "features": FEATURES,
    "umbral": umbral,
    "precision": float(precision),
    "cv": float(cv),
    "acc_temporal": float(acc_temporal),
    "base_temporal": float(base_temporal),
    "n_meses": int(len(df)),
    "periodo": f"{int(df.ejercicio.iloc[0])} a {int(df.ejercicio.iloc[-1])}",
    "importancias": dict(zip(FEATURES, map(float, modelo.feature_importances_))),
    "defaults": {c: float(ultimos[c].mean()) for c in cols_p} | {"actos_millones": float(ultimos["actos_millones"].mean())},
    "perfil_alta": {c: float(alta[c].mean()) for c in cols_p},
    "perfil_baja": {c: float(baja[c].mean()) for c in cols_p},
}
joblib.dump(paquete, "modelo_eficiencia.pkl")

df["fecha"] = pd.to_datetime(dict(year=df["ejercicio"], month=df["mes_num"], day=1))
df[["fecha", "ejercicio", "mes_num", "actos_total", "recaudacion_total", "eficiencia", "eficiencia_alta"]
   + cols_p].to_csv("datos_modelo.csv", index=False)

print("\n3. Listo: 'modelo_eficiencia.pkl' y 'datos_modelo.csv' creados.")
