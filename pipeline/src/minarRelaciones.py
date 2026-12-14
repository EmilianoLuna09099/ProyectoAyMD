import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import math
import time
from collections import defaultdict
from itertools import combinations
import argparse

import sys
import os

from fp_grow import fp_growth_itemsets_frecuentes

ruta_raiz = os.path.abspath('..')
if ruta_raiz not in sys.path:
    sys.path.append(ruta_raiz)

soportes = [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30,0.40, 0.50]
confianzas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

resultados = []
resultados_conf = []


def generar_reglas_asociacion(itemsets_frecuentes, min_confidence):
    """
    Fase 2: genera todas las reglas A => B a partir de los itemsets frecuentes
    que cumplan confianza >= min_confidence, calculando soporte, confianza y lift.
    """
    reglas = []

    for itemset, soporte_ab in itemsets_frecuentes.items():
        if len(itemset) < 2:
            continue

        # Todos los subconjuntos propios no vacíos como antecedente A
        for r in range(1, len(itemset)):
            for comb in combinations(itemset, r):
                antecedente = frozenset(comb)
                consecuente = itemset - antecedente

                soporte_a = itemsets_frecuentes[antecedente]
                soporte_b = itemsets_frecuentes[consecuente]
                confianza = soporte_ab / soporte_a

                if confianza >= min_confidence:
                    lift = confianza / soporte_b
                    reglas.append({
                        "antecedente": tuple(sorted(antecedente, key=str)),
                        "consecuente": tuple(sorted(consecuente, key=str)),
                        "soporte": soporte_ab,
                        "confianza": confianza,
                        "lift": lift
                    })

    return reglas

def experimentacion(transacciones):

    for sop in soportes:
        itemsets= fp_growth_itemsets_frecuentes(transacciones, sop)
        for conf in confianzas:

            reglas = generar_reglas_asociacion(itemsets, min_confidence=conf)
            reglas_lift = [r for r in reglas if r["lift"] > 1.0]
            t0 = time.perf_counter()

            t0 = time.perf_counter()
            freq_fpgrowth = fp_growth_itemsets_frecuentes(transacciones, min_support=sop)
            t_fpgrowth = time.perf_counter() - t0

            resultados.append({
                "min_support": sop,
                "num_itemsets": len(freq_fpgrowth),
                "tiempo_fpgrowth": t_fpgrowth,
                "min_confidence": conf,
                "reglas_totales": len(reglas),
                "reglas_filtradas": len(reglas_lift)
            })

    df_bench = pd.DataFrame(resultados)
    print(df_bench.to_string(index=False))


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--obras", default= "data/data-processed/transacciones.csv")
    a = ap.parse_args()

    df=pd.read_csv(a.obras)
    
    COL_TEMA = "Tema"          
    COL_COPIAS = "item_Copias"         
    COL_ANTIGUEDAD = "Antiguedad"
    COL_Prest_2022 = "item_Prest_2022"
    COL_Prest_2023 = "item_Prest_2023"
    COL_Prest_2024 = "item_Prest_2024"
    COL_Prest_2025 = "item_Prest_2025"
    COL_USO = "Uso"

    transacciones = []

    for _, fila in df.iterrows():
        canasta = [
            str(fila[COL_TEMA]).strip(),
            str(fila[COL_COPIAS]).strip(),
            str(fila[COL_ANTIGUEDAD]).strip(),
            str(fila[COL_Prest_2022]).strip(),
            str(fila[COL_Prest_2023]).strip(),
            str(fila[COL_Prest_2024]).strip(),
            str(fila[COL_Prest_2025]).strip(),
            str(fila[COL_USO]).strip()
        ]
        
        # Separar las habitaciones activas por coma
        hab_raw = str(fila[COL_USO]).strip()
        if hab_raw and hab_raw.lower() not in ("ninguna", "nan", "none"):
            habitaciones = [h.strip() for h in hab_raw.split(",") if h.strip()]
            canasta.extend(habitaciones)
        
        transacciones.append(canasta)
    experimentacion(transacciones)

if __name__ == "__main__":
    main()
    


