import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SRC_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SRC_DIR.parent
REPO_DIR = PIPELINE_DIR.parent

SEMILLA = 42
UMBRALES = [0.05, 0.06, 0.07, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
COLS_NUM = ["num_copias", "num_adq_min", "prest_2022", "prest_2023", "prestamos_sala"]
COLS_CAT = ["subclase_lc", "codigo_coleccion"]
COLS_ENTRADA = COLS_NUM + COLS_CAT
COLS_OBJETIVO_ORIGEN = ["prest_2024", "prest_2025"]
COLS_PROHIBIDAS = {
    "prest_2024",
    "prest_2025",
    "prestamos_domicilio",
    "total_prestamos",
    "anios_activos",
    "fue_prestado",
    "solo_prestamo_sala",
    "prest_por_copia",
    "dias_prestamo_mediana",
    "tiene_candidato_p1",
}


def cargar_datos_clasificacion(ruta_obras):
    df = pd.read_csv(ruta_obras)
    requeridas = ["id_obra", *COLS_ENTRADA, *COLS_OBJETIVO_ORIGEN]
    faltan = [c for c in requeridas if c not in df.columns]
    if faltan:
        raise ValueError(f"Al archivo de obras le faltan columnas: {faltan}")

    prest_futuro = (
        pd.to_numeric(df["prest_2024"], errors="coerce").fillna(0)
        + pd.to_numeric(df["prest_2025"], errors="coerce").fillna(0)
    )
    y = (prest_futuro > 0).astype(int)
    y.name = "prestado_2024_2025"

    X = df[COLS_ENTRADA].copy()
    for col in COLS_NUM:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in COLS_CAT:
        X[col] = X[col].fillna("Sin_dato").astype(str).str.strip()

    fuga = set(X.columns) & COLS_PROHIBIDAS
    if fuga:
        raise ValueError(f"Columnas con fuga detectadas en X: {fuga}")

    return X, y, df["id_obra"]


def dividir_datos(X, y, test_size=0.20, semilla=SEMILLA):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=semilla,
    )


def graficar_balance_clases(y, y_train, y_test, ruta_img):
    ruta_img = Path(ruta_img)
    ruta_img.parent.mkdir(parents=True, exist_ok=True)

    etiquetas = [
        "Sin préstamo en 2024–2025\n(Clase 0: candidato a descarte)",
        "Con préstamo en 2024–2025\n(Clase 1: conservar)",
    ]
    conteos = [int((y == 0).sum()), int((y == 1).sum())]
    pcts = [c / len(y) * 100 for c in conteos]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    colores = ["#D97706", "#2563EB"]
    barras = axes[0].bar(etiquetas, conteos, color=colores, width=0.55, edgecolor="#1E293B", linewidth=0.7)
    for b, c, p in zip(barras, conteos, pcts):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            c + len(y) * 0.015,
            f"{c:,}\n({p:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    axes[0].set_ylim(0, max(conteos) * 1.22)
    axes[0].set_ylabel("Número de obras")
    axes[0].set_title(f"Distribución de la variable objetivo (n = {len(y):,})")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    conjuntos = [
        f"Entrenamiento\n(n = {len(y_train):,})",
        f"Prueba\n(n = {len(y_test):,})",
    ]
    pct_c1 = [float((y_train == 1).mean() * 100), float((y_test == 1).mean() * 100)]
    pct_c0 = [100 - p for p in pct_c1]

    axes[1].bar(conjuntos, pct_c0, color="#D97706", width=0.5, label="Clase 0 (sin préstamo)")
    axes[1].bar(conjuntos, pct_c1, bottom=pct_c0, color="#2563EB", width=0.5, label="Clase 1 (con préstamo)")
    for i, (p0, p1) in enumerate(zip(pct_c0, pct_c1)):
        axes[1].text(i, p0 / 2, f"{p0:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        axes[1].text(i, p0 + p1 / 2, f"{p1:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Proporción (%)")
    axes[1].set_title("Partición 80 / 20 (misma proporción)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(ruta_img, dpi=180, bbox_inches="tight")
    plt.close(fig)


def construir_preprocesador():
    prep_cat = OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=0.002,
        sparse_output=False,
    )
    return ColumnTransformer([
        ("num", StandardScaler(), COLS_NUM),
        ("cat", prep_cat, COLS_CAT),
    ])


def construir_candidatos(semilla=SEMILLA):
    return [
        (
            "Dummy (mayoria)",
            DummyClassifier(strategy="most_frequent"),
            {},
        ),
        (
            "Regresion Logistica",
            LogisticRegression(max_iter=1000, random_state=semilla),
            {"modelo__C": [0.1, 1.0, 10.0]},
        ),
        (
            "Bosque Aleatorio",
            RandomForestClassifier(n_estimators=120, random_state=semilla, n_jobs=-1),
            {"modelo__max_depth": [8, 12, 18], "modelo__min_samples_leaf": [15]},
        ),
    ]


def evaluar_modelos_cv(X_train, y_train, semilla=SEMILLA, n_splits=5):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    metricas = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    filas = []
    mejores_modelos = {}

    for nombre, estimador, grid in construir_candidatos(semilla):
        pipe = Pipeline([
            ("prep", construir_preprocesador()),
            ("modelo", estimador),
        ])

        if grid:
            gs = GridSearchCV(
                pipe,
                grid,
                scoring=metricas,
                refit="pr_auc",
                cv=cv,
                n_jobs=-1,
            )
            gs.fit(X_train, y_train)
            idx = gs.best_index_
            res = gs.cv_results_
            fila = {"modelo": nombre, "mejores_params": str(gs.best_params_)}
            for m in metricas:
                fila[f"{m}_media"] = round(float(res[f"mean_test_{m}"][idx]), 4)
                fila[f"{m}_de"] = round(float(res[f"std_test_{m}"][idx]), 4)
            mejores_modelos[nombre] = gs.best_estimator_
        else:
            scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=metricas, n_jobs=-1)
            fila = {"modelo": nombre, "mejores_params": "-"}
            for m in metricas:
                vals = scores[f"test_{m}"]
                fila[f"{m}_media"] = round(float(np.mean(vals)), 4)
                fila[f"{m}_de"] = round(float(np.std(vals)), 4)
            pipe.fit(X_train, y_train)
            mejores_modelos[nombre] = pipe

        filas.append(fila)

    df_cv = pd.DataFrame(filas).sort_values("pr_auc_media", ascending=False).reset_index(drop=True)
    return df_cv, mejores_modelos


def _imprimir_tabla_cv(df_cv):
    vista = pd.DataFrame({"modelo": df_cv["modelo"]})
    for m, etq in [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
    ]:
        vista[etq] = [
            f"{med:.4f} +- {de:.4f}"
            for med, de in zip(df_cv[f"{m}_media"], df_cv[f"{m}_de"])
        ]
    vista["mejores_params"] = df_cv["mejores_params"]
    print("\nComparativa en validacion cruzada (5 folds, solo entrenamiento):")
    print(vista.to_string(index=False))


def evaluar_umbrales(modelo, X_train, y_train, semilla=SEMILLA, n_splits=5, umbrales=UMBRALES):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semilla)
    probs = cross_val_predict(
        clone(modelo),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    filas = []
    for t in umbrales:
        pred = (probs >= t).astype(int)
        desc = pred == 0
        fn = int(((pred == 0) & (y_train == 1)).sum())
        fp = int(((pred == 1) & (y_train == 0)).sum())
        pct_descarte = float(desc.mean() * 100)
        error_descarte = float((fn / desc.sum() * 100) if desc.sum() > 0 else 0.0)
        filas.append({
            "umbral": float(t),
            "recall": round(float(recall_score(y_train, pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_train, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_train, pred, zero_division=0)), 4),
            "fn": fn,
            "fp": fp,
            "pct_descarte": round(pct_descarte, 2),
            "error_descarte_pct": round(error_descarte, 2),
            "certeza_descarte_pct": round(100.0 - error_descarte, 2),
        })
    return pd.DataFrame(filas)


def elegir_umbral(df_umbrales, recall_min=0.90, pct_descarte_min=15.0):
    cumplen = df_umbrales[
        (df_umbrales["recall"] >= recall_min)
        & (df_umbrales["pct_descarte"] >= pct_descarte_min)
    ]
    if not cumplen.empty:
        mejor = cumplen.sort_values(
            ["error_descarte_pct", "recall"],
            ascending=[True, False],
        ).iloc[0]
        return float(mejor["umbral"])

    alcanza_meta = df_umbrales[df_umbrales["pct_descarte"] >= pct_descarte_min]
    if not alcanza_meta.empty:
        mejor = alcanza_meta.sort_values("recall", ascending=False).iloc[0]
        return float(mejor["umbral"])

    return float(df_umbrales.iloc[0]["umbral"])


def graficar_umbrales(df_umbrales, umbral_sel, nombre_modelo, ruta_img):
    ruta_img = Path(ruta_img)
    ruta_img.parent.mkdir(parents=True, exist_ok=True)

    x = df_umbrales["umbral"]
    fila_sel = df_umbrales[df_umbrales["umbral"] == umbral_sel].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    axes[0].plot(x, df_umbrales["recall"] * 100, marker="o", color="#2563EB", lw=2.0, label="Recall (útiles protegidos)")
    axes[0].plot(x, df_umbrales["precision"] * 100, marker="s", color="#0D9488", lw=1.8, label="Precisión")
    axes[0].plot(x, df_umbrales["f1"] * 100, marker="^", color="#7C3AED", lw=1.8, label="F1")
    axes[0].axhline(90.0, color="#475569", linestyle=":", lw=1.2, label="Meta: proteger ≥ 90%")
    axes[0].axvline(umbral_sel, color="#1E293B", linestyle="--", lw=1.4, label=f"Umbral elegido = {umbral_sel:.2f}")
    axes[0].set_ylim(0, 105)
    axes[0].set_xlabel("Umbral de probabilidad para conservar")
    axes[0].set_ylabel("Porcentaje (%)")
    axes[0].set_title(f"Efecto del umbral ({nombre_modelo})")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0, frameon=False)

    axes[1].plot(x, df_umbrales["pct_descarte"], marker="o", color="#D97706", lw=2.0, label="% catálogo propuesto a descarte")
    axes[1].plot(x, df_umbrales["error_descarte_pct"], marker="s", color="#DC2626", lw=2.0, label="% error en descarte (útiles perdidos)")
    axes[1].axhline(15.0, color="#475569", linestyle=":", lw=1.2, label="Meta E0: 15% espacio")
    axes[1].axvline(umbral_sel, color="#1E293B", linestyle="--", lw=1.4)

    axes[1].scatter([umbral_sel], [fila_sel["pct_descarte"]], color="#D97706", edgecolor="#0F172A", zorder=5, s=55)
    axes[1].scatter([umbral_sel], [fila_sel["error_descarte_pct"]], color="#DC2626", edgecolor="#0F172A", zorder=5, s=55)

    axes[1].annotate(
        f"{fila_sel['pct_descarte']:.1f}% propuesto",
        (umbral_sel, fila_sel["pct_descarte"]),
        xytext=(24, 18),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#F59E0B", alpha=0.92),
        arrowprops=dict(arrowstyle="-", color="#92400E", lw=0.8),
        zorder=6,
    )
    axes[1].annotate(
        f"{fila_sel['error_descarte_pct']:.1f}% error",
        (umbral_sel, fila_sel["error_descarte_pct"]),
        xytext=(24, -4),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#EF4444", alpha=0.92),
        arrowprops=dict(arrowstyle="-", color="#991B1B", lw=0.8),
        zorder=6,
    )

    axes[1].set_ylim(0, 100)
    axes[1].set_xlabel("Umbral de probabilidad para conservar")
    axes[1].set_ylabel("Porcentaje (%)")
    axes[1].set_title("Impacto para la biblioteca")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0, frameon=False)

    fig.tight_layout()
    fig.savefig(ruta_img, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluar_en_prueba(modelo, X_test, y_test, umbral):
    probs = modelo.predict_proba(X_test)[:, 1]
    pred = (probs >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    desc = int(tn + fn)
    pct_descarte = (desc / len(y_test) * 100) if len(y_test) > 0 else 0.0
    error_descarte = (fn / desc * 100) if desc > 0 else 0.0

    metricas = {
        "umbral": round(float(umbral), 4),
        "n_test": int(len(y_test)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "obras_propuestas_descarte": desc,
        "pct_descarte": round(float(pct_descarte), 2),
        "error_descarte_pct": round(float(error_descarte), 2),
        "certeza_descarte_pct": round(float(100.0 - error_descarte), 2),
    }
    return metricas, probs


def calcular_importancia_variables(modelo):
    prep = modelo.named_steps["prep"]
    est = modelo.named_steps["modelo"]

    if hasattr(est, "feature_importances_"):
        pesos = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        pesos = np.abs(np.asarray(est.coef_[0], dtype=float))
    else:
        raise ValueError("El modelo seleccionado no expone importancia de variables.")

    n_num = len(COLS_NUM)
    cat_encoder = prep.named_transformers_["cat"]
    cat_nombres = cat_encoder.get_feature_names_out(COLS_CAT)

    agrupada = {}
    for i, col in enumerate(COLS_NUM):
        agrupada[col] = float(pesos[i])

    for col in COLS_CAT:
        agrupada[col] = 0.0
    for j, nombre_feat in enumerate(cat_nombres):
        for col in COLS_CAT:
            if nombre_feat.startswith(f"{col}_"):
                agrupada[col] += float(pesos[n_num + j])
                break

    total = sum(agrupada.values()) or 1.0
    filas = [
        {
            "variable": col,
            "importancia": round(val, 4),
            "importancia_pct": round(val / total * 100, 2),
        }
        for col, val in agrupada.items()
    ]
    return pd.DataFrame(filas).sort_values("importancia", ascending=False).reset_index(drop=True)


def graficar_evaluacion_prueba(y_test, probs_test, res_test, nombre_modelo, ruta_img):
    ruta_img = Path(ruta_img)
    ruta_img.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))

    cm = np.array([
        [res_test["tn"], res_test["fp"]],
        [res_test["fn"], res_test["tp"]],
    ])
    etiquetas_celda = [
        ["VN: acierto\n(descarte sin uso)", "FP: error barato\n(conserva sin uso)"],
        ["FN: error caro\n(descarta libro útil)", "VP: acierto\n(conserva libro útil)"],
    ]
    axes[0].imshow(cm, cmap="Blues")
    umbral_color = cm.max() * 0.55
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color_txt = "white" if val > umbral_color else "#0F172A"
            axes[0].text(
                j,
                i,
                f"{val:,}\n({val / total * 100:.1f}%)\n{etiquetas_celda[i][j]}",
                ha="center",
                va="center",
                color=color_txt,
                fontsize=8.6,
                fontweight="bold",
            )
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Descarte\n(0)", "Conservar\n(1)"])
    axes[0].set_yticklabels(["Sin préstamo\n(0)", "Con préstamo\n(1)"])
    axes[0].set_xlabel(f"Predicción (umbral = {res_test['umbral']:.2f})")
    axes[0].set_ylabel("Real 2024–2025")
    axes[0].set_title(f"Matriz de confusión en prueba (n = {total:,})")

    prec_c, rec_c, _ = precision_recall_curve(y_test, probs_test)
    tasa_base = float(np.mean(y_test))
    axes[1].plot(
        rec_c * 100,
        prec_c * 100,
        color="#2563EB",
        lw=2.2,
        label=f"{nombre_modelo} (PR-AUC = {res_test['pr_auc']:.3f}, ROC-AUC = {res_test['roc_auc']:.3f})",
    )
    axes[1].axhline(
        tasa_base * 100,
        color="#64748B",
        linestyle=":",
        lw=1.3,
        label=f"Línea base azar ({tasa_base * 100:.1f}%)",
    )
    rec_pt = res_test["recall"] * 100
    prec_pt = res_test["precision"] * 100
    axes[1].scatter([rec_pt], [prec_pt], color="#D97706", edgecolor="#0F172A", s=70, zorder=5)
    axes[1].annotate(
        f"Umbral {res_test['umbral']:.2f}\nRecall {rec_pt:.1f}% | Prec. {prec_pt:.1f}%",
        (rec_pt, prec_pt),
        xytext=(-120, 26),
        textcoords="offset points",
        fontsize=8.3,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#F59E0B", alpha=0.92),
        arrowprops=dict(arrowstyle="-", color="#92400E", lw=0.8),
        zorder=6,
    )
    axes[1].set_xlim(0, 103)
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("Recall — Libros útiles protegidos (%)")
    axes[1].set_ylabel("Precisión (%)")
    axes[1].set_title("Curva Precisión–Recall en prueba")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(ruta_img, dpi=180, bbox_inches="tight")
    plt.close(fig)


def graficar_importancia(df_imp, nombre_modelo, ruta_img):
    ruta_img = Path(ruta_img)
    ruta_img.parent.mkdir(parents=True, exist_ok=True)

    etiquetas = {
        "prest_2023": "Préstamos en 2023 (prest_2023)",
        "prest_2022": "Préstamos en 2022 (prest_2022)",
        "num_adq_min": "Antigüedad / núm. adquisición (num_adq_min)",
        "num_copias": "Número de copias (num_copias)",
        "subclase_lc": "Subclase temática LC (subclase_lc)",
        "prestamos_sala": "Préstamos en sala 2023 (prestamos_sala)",
        "codigo_coleccion": "Código de colección (codigo_coleccion)",
    }

    df_plot = df_imp.sort_values("importancia_pct", ascending=True)
    nombres = [etiquetas.get(v, v) for v in df_plot["variable"]]
    vals = df_plot["importancia_pct"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    barras = ax.barh(nombres, vals, color="#2563EB", edgecolor="#1E293B", linewidth=0.6, height=0.6)
    for b, val in zip(barras, vals):
        ax.text(
            val + vals.max() * 0.02,
            b.get_y() + b.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xlim(0, vals.max() * 1.18)
    ax.set_xlabel("Importancia relativa (%)")
    ax.set_title(f"Importancia de variables ({nombre_modelo})")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(ruta_img, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--obras",
        default=str(PIPELINE_DIR / "salida_eda" / "limpio" / "obras_limpio.csv"),
    )
    ap.add_argument(
        "--salida",
        default=str(PIPELINE_DIR / "salida_eda" / "clasificacion"),
    )
    ap.add_argument(
        "--img-dir",
        default=str(REPO_DIR / "entregas" / "E3_entrega_final" / "img"),
    )
    ap.add_argument("--test-size", type=float, default=0.20)
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    ap.add_argument("--umbral", type=float, default=None)
    a = ap.parse_args()

    X, y, ids = cargar_datos_clasificacion(a.obras)
    X_train, X_test, y_train, y_test = dividir_datos(X, y, test_size=a.test_size, semilla=a.semilla)

    ruta_balance = Path(a.img_dir) / "fig_clasif_balance.png"
    graficar_balance_clases(y, y_train, y_test, ruta_balance)

    print(f"Obras totales: {len(y):,} | Variables de entrada (hasta 2023): {len(COLS_ENTRADA)}")
    print(f"  Clase 1 (con prestamo 2024-2025): {int((y == 1).sum()):,} ({y.mean()*100:.1f}%)")
    print(f"  Clase 0 (sin prestamo 2024-2025): {int((y == 0).sum()):,} ({(1 - y.mean())*100:.1f}%)")
    print(f"Particion 80/20 (semilla={a.semilla}):")
    print(f"  Entrenamiento: {len(y_train):,} obras (Clase 1: {y_train.mean()*100:.2f}%)")
    print(f"  Prueba:        {len(y_test):,} obras (Clase 1: {y_test.mean()*100:.2f}%)")
    print(f"  Traslape entre indices train/test: {len(set(X_train.index) & set(X_test.index))}")

    df_cv, mejores_modelos = evaluar_modelos_cv(X_train, y_train, semilla=a.semilla)
    ruta_salida = Path(a.salida)
    ruta_salida.mkdir(parents=True, exist_ok=True)
    df_cv.to_csv(ruta_salida / "comparativa_cv.csv", index=False)
    _imprimir_tabla_cv(df_cv)

    nombre_ganador = str(df_cv.iloc[0]["modelo"])
    modelo_ganador = mejores_modelos[nombre_ganador]
    df_umbrales = evaluar_umbrales(modelo_ganador, X_train, y_train, semilla=a.semilla)
    umbral_auto = elegir_umbral(df_umbrales)
    umbral_sel = float(a.umbral) if a.umbral is not None else umbral_auto
    df_umbrales.to_csv(ruta_salida / "tabla_umbrales.csv", index=False)

    ruta_umbral_img = Path(a.img_dir) / "fig_clasif_umbral.png"
    graficar_umbrales(df_umbrales, umbral_auto if umbral_sel not in df_umbrales["umbral"].values else umbral_sel, nombre_ganador, ruta_umbral_img)

    print(f"\nAnalisis de umbral sobre {nombre_ganador} (validacion cruzada, sin tocar prueba):")
    print(df_umbrales.to_string(index=False))

    res_test, probs_test = evaluar_en_prueba(modelo_ganador, X_test, y_test, umbral_sel)
    df_imp = calcular_importancia_variables(modelo_ganador)
    df_imp.to_csv(ruta_salida / "importancia_variables.csv", index=False)

    ruta_eval_img = Path(a.img_dir) / "fig_clasif_evaluacion.png"
    ruta_imp_img = Path(a.img_dir) / "fig_clasif_importancia.png"
    graficar_evaluacion_prueba(y_test, probs_test, res_test, nombre_ganador, ruta_eval_img)
    graficar_importancia(df_imp, nombre_ganador, ruta_imp_img)

    metricas_json = {
        "config": {
            "semilla": int(a.semilla),
            "test_size": float(a.test_size),
            "n_obras": int(len(y)),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "variables_entrada": COLS_ENTRADA,
            "modelo_ganador": nombre_ganador,
            "umbral_seleccionado": float(umbral_sel),
        },
        "validacion_cruzada": df_cv.to_dict(orient="records"),
        "umbrales_validacion": df_umbrales.to_dict(orient="records"),
        "evaluacion_prueba": res_test,
        "importancia_variables": df_imp.to_dict(orient="records"),
    }
    ruta_metrics = ruta_salida / "metrics.json"
    with open(ruta_metrics, "w", encoding="utf-8") as f:
        json.dump(metricas_json, f, indent=2, ensure_ascii=False)

    print(f"\nEvaluacion unica en prueba ({nombre_ganador}, umbral={umbral_sel:.2f}, n={res_test['n_test']:,}):")
    print(
        f"  VN={res_test['tn']:,} | FP={res_test['fp']:,} | "
        f"FN={res_test['fn']:,} | VP={res_test['tp']:,}"
    )
    print(
        f"  Recall: {res_test['recall']:.4f} | Precision: {res_test['precision']:.4f} | "
        f"F1: {res_test['f1']:.4f} | ROC-AUC: {res_test['roc_auc']:.4f} | PR-AUC: {res_test['pr_auc']:.4f}"
    )
    print(
        f"  Propuesto a descarte: {res_test['obras_propuestas_descarte']:,} obras ({res_test['pct_descarte']:.2f}%) | "
        f"Error en descarte: {res_test['error_descarte_pct']:.2f}%"
    )
    print("\nImportancia de variables:")
    print(df_imp.to_string(index=False))
    print(f"\nMetricas JSON guardadas en: {ruta_metrics}")
    print(f"Graficas guardadas en: {ruta_eval_img} y {ruta_imp_img}")


if __name__ == "__main__":
    main()
