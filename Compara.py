import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

# --- Cargar archivos (ajusta rutas si hace falta) ---
df1 = {
    "C - PM25.xlsx": pd.read_excel("C - PM25.xlsx"),
    "CP - PM10.xlsx": pd.read_excel("CP - PM10.xlsx"),
    "CP - PM25.xlsx": pd.read_excel("CP - PM25.xlsx"),
    "EG - PM25.xlsx": pd.read_excel("EG - PM25.xlsx"),
    "FO - PM25.xlsx": pd.read_excel("FO - PM25.xlsx"),
    "SJ - PM25.xlsx": pd.read_excel("SJ - PM25.xlsx")
}

df2 = {
    "C - PM25MCMC.xlsx": pd.read_excel("C - PM25MCMC.xlsx"),
    "CP - PM10MCMC.xlsx": pd.read_excel("CP - PM10MCMC.xlsx"),
    "CP - PM25MCMC.xlsx": pd.read_excel("CP - PM25MCMC.xlsx"),
    "EG - PM25MCMC.xlsx": pd.read_excel("EG - PM25MCMC.xlsx"),
    "FO - PM25MCMC.xlsx": pd.read_excel("FO - PM25MCMC.xlsx"),
    "SJ - PM25MCMC.xlsx": pd.read_excel("SJ - PM25MCMC.xlsx")
}

# --- Utilidades ---
def sanitize_filename(s):
    return re.sub(r'[^A-Za-z0-9_\-]+', '_', s)

def find_pm_column(df):
    for col in df.columns:
        if 'PM' in str(col).upper():
            return col
    # fallback: primera columna numérica
    numeric = df.select_dtypes(include=[np.number]).columns
    return numeric[0] if len(numeric) > 0 else df.columns[0]

def set_datetime_index_if_possible(df):
    df = df.copy()
    # 1) columnas ya datetime
    for col in df.columns:
        if np.issubdtype(df[col].dtype, np.datetime64):
            return df.set_index(col)
    # 2) columnas con nombre que sugiera fecha / hora
    for col in df.columns:
        name = str(col).lower()
        if any(k in name for k in ['date', 'fecha', 'time', 'hora', 'tiempo']):
            df[col] = pd.to_datetime(df[col], errors='coerce')
            if df[col].notna().sum() > 0:
                return df.set_index(col)
    return df

# --- Pares a comparar ---
pares = [
    ("C - PM25.xlsx", "C - PM25MCMC.xlsx"),
    ("CP - PM10.xlsx", "CP - PM10MCMC.xlsx"),
    ("CP - PM25.xlsx", "CP - PM25MCMC.xlsx"),
    ("EG - PM25.xlsx", "EG - PM25MCMC.xlsx"),
    ("FO - PM25.xlsx", "FO - PM25MCMC.xlsx"),
    ("SJ - PM25.xlsx", "SJ - PM25MCMC.xlsx")
]

# --- Loop que genera y guarda 6 imágenes separadas ---
for orig, imp in pares:
    try:
        df_orig = df1[orig].copy()
        df_imp  = df2[imp].copy()
    except KeyError as e:
        print(f"[SALTA] No encontré el archivo en los diccionarios: {e}")
        continue

    # intentar usar datetime index
    df_orig = set_datetime_index_if_possible(df_orig)
    df_imp  = set_datetime_index_if_possible(df_imp)

    col_orig = find_pm_column(df_orig)
    col_imp  = find_pm_column(df_imp)

    s_orig = df_orig[col_orig].astype(float)
    s_imp  = df_imp[col_imp].astype(float)

    # calcular rango y-limits (ignorar NaN)
    mins = [v for v in [s_orig.min(), s_imp.min()] if pd.notna(v)]
    maxs = [v for v in [s_orig.max(), s_imp.max()] if pd.notna(v)]
    if len(mins) == 0 or len(maxs) == 0:
        print(f"[SKIP] No hay datos numéricos en {orig} / {imp}")
        continue

    y_min = min(mins)
    y_max = max(maxs)
    rng = y_max - y_min
    pad = rng * 0.05 if rng > 0 else 1.0
    y_min -= pad
    y_max += pad

    # plot individual
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(s_orig.index, s_orig, label='Original', alpha=0.8)
    ax.plot(s_imp.index, s_imp, label='Imputado (MCMC)', alpha=0.8)
    ax.set_title(f"{orig}  —  {imp}")
    ax.set_xlabel("Fecha" if isinstance(s_orig.index, pd.DatetimeIndex) or isinstance(s_imp.index, pd.DatetimeIndex) else "Índice")
    ax.set_ylabel(f"{col_orig} / {col_imp}")
    ax.set_ylim(y_min, y_max)
    ax.legend()
    ax.grid(alpha=0.3)

    nombre_salida = f"Comparacion_{sanitize_filename(orig)}_vs_{sanitize_filename(imp)}.png"
    plt.tight_layout()
    plt.savefig(nombre_salida, dpi=300)
    plt.close(fig)
    print(f"[OK] Guardado: {nombre_salida}")
