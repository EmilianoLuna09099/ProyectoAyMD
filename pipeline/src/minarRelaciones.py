import argparse
import sys
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fp_grow import fp_growth_itemsets_frecuentes

SOPORTES = [0.005, 0.01, 0.02, 0.05]
CONFIANZAS = [0.4, 0.5, 0.6, 0.7, 0.8]


def generar_reglas_asociacion(itemsets_frecuentes, min_confidence):
    reglas = []

    for itemset, soporte_ab in itemsets_frecuentes.items():
        if len(itemset) < 2:
            continue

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
                        "lift": lift,
                    })

    return reglas


def experimentacion(transacciones, soportes=SOPORTES, confianzas=CONFIANZAS):
    resultados = []

    for sop in soportes:
        t0 = time.perf_counter()
        itemsets = fp_growth_itemsets_frecuentes(transacciones, min_support=sop)
        t_fpgrowth = time.perf_counter() - t0

        for conf in confianzas:
            reglas = generar_reglas_asociacion(itemsets, min_confidence=conf)
            reglas_lift = [r for r in reglas if r["lift"] > 1.0]

            resultados.append({
                "min_support": sop,
                "min_obras": round(sop * len(transacciones)),
                "num_itemsets": len(itemsets),
                "tiempo_fpgrowth_s": round(t_fpgrowth, 3),
                "min_confidence": conf,
                "reglas_totales": len(reglas),
                "reglas_lift_gt1": len(reglas_lift),
            })

    df_bench = pd.DataFrame(resultados)
    print(df_bench.to_string(index=False))
    return df_bench


def cargar_transacciones(ruta_transacciones):
    df = pd.read_csv(ruta_transacciones)

    COL_TEMA = "item_Tema"
    COL_COLECCION = "item_Coleccion"
    COL_COPIAS = "item_Copias"
    COL_ANTIGUEDAD = "item_Antiguedad"
    COL_USO = "item_Uso"

    transacciones = []

    for _, fila in df.iterrows():
        canasta = [
            str(fila[COL_TEMA]).strip(),
            str(fila[COL_COLECCION]).strip(),
            str(fila[COL_COPIAS]).strip(),
            str(fila[COL_ANTIGUEDAD]).strip(),
            str(fila[COL_USO]).strip(),
        ]
        canasta = [x for x in canasta if x and x.lower() not in ("nan", "none", "<na>")]

        # Separar las habitaciones activas por coma
        hab_raw = str(fila[COL_USO]).strip()
        if hab_raw and hab_raw.lower() not in ("ninguna", "nan", "none"):
            habitaciones = [h.strip() for h in hab_raw.split(",") if h.strip()]
            canasta.extend(habitaciones)

        transacciones.append(canasta)

    return transacciones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--transacciones",
        default=str(PIPELINE_DIR / "salida_eda" / "reglas" / "transacciones.csv"),
    )
    a = ap.parse_args()

    transacciones = cargar_transacciones(a.transacciones)
    items_unicos = len({it for t in transacciones for it in t})
    print(f"Transacciones: {len(transacciones):,} | Items unicos: {items_unicos}\n")
    experimentacion(transacciones)


if __name__ == "__main__":
    main()

    


