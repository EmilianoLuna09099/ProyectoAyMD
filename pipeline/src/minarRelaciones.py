import argparse
import sys
import time
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SRC_DIR.parent
REPO_DIR = PIPELINE_DIR.parent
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


def filtrar_reglas_utiles(reglas, min_lift=1.0, margen_mejora=0.01):
    candidatas = [
        r for r in reglas
        if r["lift"] > min_lift
        and len(r["consecuente"]) == 1
        and r["consecuente"][0].startswith("USO=")
    ]

    conf_por_regla = {
        (frozenset(r["antecedente"]), r["consecuente"][0]): r["confianza"]
        for r in candidatas
    }

    filtradas = []
    for r in candidatas:
        ant = frozenset(r["antecedente"])
        cons = r["consecuente"][0]
        es_redundante = False
        for k in range(1, len(ant)):
            for sub in combinations(ant, k):
                conf_sub = conf_por_regla.get((frozenset(sub), cons))
                if conf_sub is not None and r["confianza"] <= conf_sub + margen_mejora:
                    es_redundante = True
                    break
            if es_redundante:
                break
        if not es_redundante:
            filtradas.append(r)

    filtradas.sort(key=lambda r: (-r["lift"], -r["confianza"], -r["soporte"]))
    return filtradas


def _reglas_a_dataframe(reglas, n_transacciones):
    filas = []
    for r in reglas:
        filas.append({
            "antecedente": ", ".join(r["antecedente"]),
            "consecuente": ", ".join(r["consecuente"]),
            "obras": round(r["soporte"] * n_transacciones),
            "soporte": round(r["soporte"], 5),
            "confianza": round(r["confianza"], 4),
            "lift": round(r["lift"], 4),
        })
    return pd.DataFrame(filas)


def graficar_dispersion(reglas_lift, reglas_utiles, ruta_img, min_support, min_confidence):
    ruta_img = Path(ruta_img)
    ruta_img.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))

    if reglas_lift:
        sop_all = [r["soporte"] * 100 for r in reglas_lift]
        conf_all = [r["confianza"] * 100 for r in reglas_lift]
        ax.scatter(
            sop_all,
            conf_all,
            c="#CBD5E1",
            s=28,
            alpha=0.6,
            label="Otras reglas (lift > 1)",
            zorder=2,
        )

    if reglas_utiles:
        sop = [r["soporte"] * 100 for r in reglas_utiles]
        conf = [r["confianza"] * 100 for r in reglas_utiles]
        lifts = [r["lift"] for r in reglas_utiles]
        sc = ax.scatter(
            sop,
            conf,
            c=lifts,
            cmap="viridis",
            s=65,
            edgecolors="#1E293B",
            linewidths=0.6,
            alpha=0.92,
            label="Reglas filtradas hacia USO",
            zorder=3,
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Lift")

        offsets = [
            (26, 26),
            (26, -18),
            (18, -14),
            (22, -4),
        ]
        for idx, r in enumerate(reglas_utiles[:4]):
            etiqueta = f"{', '.join(r['antecedente'])}\n-> {r['consecuente'][0]} (lift {r['lift']:.2f})"
            dx, dy = offsets[idx] if idx < len(offsets) else (10, 6)
            ax.annotate(
                etiqueta,
                (r["soporte"] * 100, r["confianza"] * 100),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.88),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8),
                zorder=4,
            )

    ax.set_xlabel("Soporte (% de obras)")
    ax.set_ylabel("Confianza (%)")
    ax.set_title(
        f"Reglas de asociación (soporte >= {min_support*100:.1f}%, confianza >= {min_confidence*100:.0f}%)"
    )
    ax.set_ylim(34, 105)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ruta_img, dpi=180)
    plt.close(fig)


def experimentacion(transacciones, soportes=SOPORTES, confianzas=CONFIANZAS):
    resultados = []
    cache_itemsets = {}

    for sop in soportes:
        t0 = time.perf_counter()
        itemsets = fp_growth_itemsets_frecuentes(transacciones, min_support=sop)
        t_fpgrowth = time.perf_counter() - t0
        cache_itemsets[sop] = itemsets

        for conf in confianzas:
            reglas = generar_reglas_asociacion(itemsets, min_confidence=conf)
            reglas_lift = [r for r in reglas if r["lift"] > 1.0]
            reglas_utiles = filtrar_reglas_utiles(reglas)

            resultados.append({
                "min_support": sop,
                "min_obras": round(sop * len(transacciones)),
                "num_itemsets": len(itemsets),
                "tiempo_fpgrowth_s": round(t_fpgrowth, 3),
                "min_confidence": conf,
                "reglas_totales": len(reglas),
                "reglas_lift_gt1": len(reglas_lift),
                "reglas_uso_filtradas": len(reglas_utiles),
            })

    return pd.DataFrame(resultados), cache_itemsets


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
    ap.add_argument(
        "--salida",
        default=str(PIPELINE_DIR / "salida_eda" / "reglas"),
    )
    ap.add_argument(
        "--img",
        default=str(REPO_DIR / "entregas" / "E3_entrega_final" / "img" / "fig_reglas_dispersion.png"),
    )
    ap.add_argument("--min-support", type=float, default=0.01)
    ap.add_argument("--min-confidence", type=float, default=0.4)
    a = ap.parse_args()

    transacciones = cargar_transacciones(a.transacciones)
    items_unicos = len({it for t in transacciones for it in t})
    print(f"Transacciones: {len(transacciones):,} | Items unicos: {items_unicos}")

    df_sens, cache_itemsets = experimentacion(transacciones)
    print("\nAnalisis de sensibilidad:")
    print(df_sens.to_string(index=False))

    itemsets_sel = cache_itemsets.get(a.min_support)
    if itemsets_sel is None:
        itemsets_sel = fp_growth_itemsets_frecuentes(transacciones, min_support=a.min_support)

    reglas_sel = generar_reglas_asociacion(itemsets_sel, min_confidence=a.min_confidence)
    reglas_lift = [r for r in reglas_sel if r["lift"] > 1.0]
    reglas_utiles = filtrar_reglas_utiles(reglas_sel)

    ruta_salida = Path(a.salida)
    ruta_salida.mkdir(parents=True, exist_ok=True)
    df_sens.to_csv(ruta_salida / "sensibilidad_reglas.csv", index=False)

    df_reglas = _reglas_a_dataframe(reglas_utiles, len(transacciones))
    df_reglas.to_csv(ruta_salida / "reglas_filtradas.csv", index=False)

    graficar_dispersion(reglas_lift, reglas_utiles, a.img, a.min_support, a.min_confidence)

    print(f"\nReglas filtradas hacia USO (soporte>={a.min_support}, conf>={a.min_confidence}): {len(df_reglas)}")
    if not df_reglas.empty:
        print(df_reglas.head(15).to_string(index=False))
    print(f"\nGrafica guardada en: {a.img}")


if __name__ == "__main__":
    main()

    


