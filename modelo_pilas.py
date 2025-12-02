"""
Script para modelar decaimiento de contaminantes de pilas (Funciones + Matrices).
Instrucciones:
 - Reemplaza los parámetros 'batches_example' por tus datos reales.
 - Requiere: numpy, pandas, matplotlib
 - Opcional: si quieres ajustar k desde datos reales, usa fit_k_from_data()
"""

import numpy as np
import pandas as pd
import math
import matplotlib.pyplot  as plt

# ---------- Funciones matemáticas ----------
def k_from_half_life(t_half_days):
    """Convertir vida media (días) a constante de decaimiento k (1/día)."""
    return math.log(2) / t_half_days

def exp_decay(C0, k, t_days):
    """C(t) = C0 * exp(-k * t_days). t_days puede ser array-like."""
    return C0 * np.exp(-k * np.array(t_days, dtype=float))

def time_to_threshold(C0, k, threshold):
    """Tiempo en días para que C(t) <= threshold. Si threshold>=C0 devuelve 0."""
    if threshold >= C0:
        return 0.0
    if k <= 0:
        return float('inf')
    return -math.log(threshold / C0) / k

def fit_k_from_data(times_days, concs):
    """
    Ajuste simple de primer orden por regresión lineal en ln(C).
    times_days: array-like (días desde t0)
    concs: concentraciones observadas (>0)
    Devuelve: (k_est, C0_est)
    """
    times = np.array(times_days, dtype=float)
    concs = np.array(concs, dtype=float)
    if np.any(concs <= 0):
        raise ValueError("Todas las concentraciones deben ser > 0 para aplicar ln().")
    slope, intercept = np.polyfit(times, np.log(concs), 1)  # ln C = intercept + slope * t
    k_est = -slope
    C0_est = np.exp(intercept)
    return k_est, C0_est

# ---------- Simulación por lotes (matrices) ----------
def simulate_batches(batches, days_array):
    """
    batches: lista de dicts con keys: 'id','type','C0','k' (k en 1/día)
    days_array: lista/array de días (por ejemplo: np.arange(0,365*3+1,30))
    Devuelve: DataFrame (filas=lotes, columnas=días) con concentraciones.
    """
    days = np.array(days_array, dtype=float)
    results = []
    for b in batches:
        C0 = float(b['C0'])
        k = float(b['k'])
        concs = exp_decay(C0, k, days)
        results.append(concs)
    mat = np.vstack(results)
    index = [f"{b['id']} ({b['type']})" for b in batches]
    cols = [f"d{int(d)}" for d in days]
    df = pd.DataFrame(mat, index=index, columns=cols)
    return df

# ---------- Ejemplo hipotético ----------
if __name__ == "__main__":
    # EJEMPLO: tres lotes/tipos con parámetros hipotéticos (reemplazar)
    batches = [
        {'id':'L1','type':'Alcalina','C0':100.0, 'k': k_from_half_life(3650)},   # vida media 10 años (ej.)
        {'id':'L2','type':'NiMH','C0':120.0, 'k': k_from_half_life(730)},       # vida media 2 años (ej.)
        {'id':'L3','type':'Litio','C0':90.0,  'k': k_from_half_life(1825)},     # vida media 5 años (ej.)
    ]

    # Simular 3 años en pasos de 30 días
    days = np.arange(0, 365*3+1, 30)
    df = simulate_batches(batches, days)

    # Mostrar en consola y guardar CSV
    print("Simulación (filas = lotes, columnas = días):")
    print(df.round(3))
    df.to_csv("simulacion_pilas.csv")
    print("CSV guardado: simulacion_pilas.csv")

    # Calcular días hasta umbral ejemplo (umbral = 10 unidades)
    threshold = 10.0
    for b in batches:
        t = time_to_threshold(b['C0'], b['k'], threshold)
        print(f"Lote {b['id']} ({b['type']}): días hasta {threshold} = {t:.1f} días")

    # Gráfico sencillo (matplotlib)
    plt.figure(figsize=(8,5))
    for idx, row in df.iterrows():
        plt.plot(days, row.values, label=idx)   # no se fijan colores (por defecto)
    plt.xlabel('Días desde ingreso')
    plt.ylabel('Concentración (unidades arbitrarias)')
    plt.title('Simulación de decaimiento (ejemplo hipotético)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
