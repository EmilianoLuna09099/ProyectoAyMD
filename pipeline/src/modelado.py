import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SRC_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SRC_DIR.parent
REPO_DIR = PIPELINE_DIR.parent

SEMILLA = 42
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

    df_cv, _ = evaluar_modelos_cv(X_train, y_train, semilla=a.semilla)
    ruta_salida = Path(a.salida)
    ruta_salida.mkdir(parents=True, exist_ok=True)
    df_cv.to_csv(ruta_salida / "comparativa_cv.csv", index=False)
    _imprimir_tabla_cv(df_cv)
    print(f"\nComparativa guardada en: {ruta_salida / 'comparativa_cv.csv'}")
    print(f"Grafica guardada en: {ruta_balance}")


if __name__ == "__main__":
    main()
