import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graficas import C1, C2, DPI, PIPELINE_DIR, REPO_DIR, gini, leer, mapa_norm

UMBRAL_CORR = 0.85
SEMILLA_DEFAULT = 42


def _agrupar_top(serie, min_n=50, max_cats=15, etiqueta="Otras"):
    s = serie.fillna("(vacío)").astype(str)
    cnt = s.value_counts()
    validas = cnt[cnt >= min_n].head(max_cats).index
    return s.where(s.isin(validas), etiqueta)


def _cramers_v(tabla):
    chi2, p, dof, exp = chi2_contingency(tabla)
    n = tabla.to_numpy().sum()
    k = min(tabla.shape) - 1
    v = np.sqrt(chi2 / (n * k)) if n > 0 and k > 0 else np.nan
    pct_bajas = 100 * (exp < 5).mean()
    return chi2, p, dof, v, pct_bajas


def analisis_chi2(obras, salida):
    df = obras.copy()
    df["clase_g"] = _agrupar_top(df["clase_lc"], min_n=50, max_cats=15)
    df["subclase_g"] = _agrupar_top(df["subclase_lc"], min_n=50, max_cats=15)
    df["tema_g"] = _agrupar_top(df["tema_lc"], min_n=50, max_cats=15)
    df["coleccion_g"] = _agrupar_top(df["codigo_coleccion"], min_n=50, max_cats=10)
    df["quintil_adq"] = pd.qcut(
        df["num_adq_min"].rank(method="first"), 5,
        labels=["Q1 (más antiguo)", "Q2", "Q3", "Q4", "Q5 (más reciente)"],
    )
    df["grupo_copias"] = pd.cut(
        df["num_copias"], bins=[0, 1, 2, 5, np.inf],
        labels=["1", "2", "3-5", "6+"],
    )

    vars_cat = [
        ("clase_lc (agrupada)", "clase_g", "categórica"),
        ("subclase_lc (top 15)", "subclase_g", "categórica"),
        ("tema_lc (top 15)", "tema_g", "categórica"),
        ("codigo_coleccion (agrupada)", "coleccion_g", "categórica"),
        ("num_adq_min (quintiles)", "quintil_adq", "numérica discretizada"),
        ("num_copias (cubetas)", "grupo_copias", "numérica discretizada"),
    ]
    m = len(vars_cat)
    filas = []
    for nombre, col, tipo in vars_cat:
        tab = pd.crosstab(df[col], df["fue_prestado"])
        chi2, p, dof, v, pct_bajas = _cramers_v(tab)
        filas.append({
            "variable": nombre, "tipo": tipo, "categorias": tab.shape[0],
            "chi2": round(chi2, 2), "gl": int(dof),
            "p_valor": p, "p_bonferroni": min(1.0, p * m),
            "cramers_v": round(v, 4), "pct_celdas_esp_menor_5": round(pct_bajas, 2),
        })
    res = pd.DataFrame(filas).sort_values("cramers_v", ascending=False)
    res.to_csv(salida / "chi2_resultados.csv", index=False)

    # Pares entre categoricas (redundancia)
    pares = ["clase_g", "subclase_g", "tema_g", "coleccion_g", "quintil_adq", "grupo_copias"]
    mat = pd.DataFrame(index=pares, columns=pares, dtype=float)
    for i, a in enumerate(pares):
        for j, b in enumerate(pares):
            if i == j:
                mat.loc[a, b] = 1.0
            elif i < j:
                _, _, _, v, _ = _cramers_v(pd.crosstab(df[a], df[b]))
                mat.loc[a, b] = mat.loc[b, a] = round(v, 4)
    mat.to_csv(salida / "cramers_v_pares.csv")
    return res, mat


def analisis_correlacion(obras, salida, img_dir):
    cols = [
        "num_copias", "num_adq_min", "num_adq_max",
        "prestamos_domicilio", "prestamos_sala", "total_prestamos",
        "prest_por_copia", "anios_activos", "prest_2022",
        "prest_2023", "prest_2024", "prest_2025",
    ]
    num = obras[cols].apply(pd.to_numeric, errors="coerce")
    spear = num.corr(method="spearman")
    pears = num.corr(method="pearson")
    spear.round(4).to_csv(salida / "correlacion_spearman.csv")
    pears.round(4).to_csv(salida / "correlacion_pearson.csv")

    pares = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_s, r_p = spear.iloc[i, j], pears.iloc[i, j]
            if abs(r_s) >= UMBRAL_CORR or abs(r_p) >= UMBRAL_CORR:
                pares.append({
                    "var_1": cols[i], "var_2": cols[j],
                    "spearman": round(r_s, 4), "pearson": round(r_p, 4),
                })
    pares_df = pd.DataFrame(pares).sort_values("spearman", ascending=False) if pares else pd.DataFrame()
    pares_df.to_csv(salida / "correlacion_pares_altos.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    im = ax.imshow(spear.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(cols, fontsize=8.5)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = spear.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Correlación de Spearman (ρ)")
    ax.set_title("Matriz de correlación (Spearman) — variables numéricas por obra")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(img_dir / "fig_reduccion_correlacion.png", dpi=DPI)
    plt.close(fig)
    return spear, pares_df


def analisis_pca(obras, salida, img_dir):
    # Variables numericas sin objetivo (fue_prestado) ni redundancias exactas
    cols = [
        "num_copias", "num_adq_min", "prestamos_domicilio", "prestamos_sala",
        "anios_activos", "prest_2022", "prest_2023", "prest_2024", "prest_2025",
    ]
    X = obras[cols].apply(pd.to_numeric, errors="coerce").dropna()
    Z = StandardScaler().fit_transform(X.values)
    pca = PCA().fit(Z)

    var = pd.DataFrame({
        "componente": [f"PC{i + 1}" for i in range(len(cols))],
        "varianza_explicada_pct": np.round(100 * pca.explained_variance_ratio_, 2),
        "varianza_acumulada_pct": np.round(100 * np.cumsum(pca.explained_variance_ratio_), 2),
        "eigenvalor": np.round(pca.explained_variance_, 4),
    })
    loadings = pd.DataFrame(
        np.round(pca.components_.T, 4),
        index=cols,
        columns=[f"PC{i + 1}" for i in range(len(cols))],
    ).rename_axis("variable").reset_index()

    var.to_csv(salida / "pca_varianza.csv", index=False)
    loadings.to_csv(salida / "pca_loadings.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(1, len(cols) + 1)
    ax.bar(x, var["varianza_explicada_pct"], color=C1, alpha=0.85, label="Varianza individual (%)")
    ax.plot(x, var["varianza_acumulada_pct"], color=C2, marker="o", linewidth=2, label="Varianza acumulada (%)")
    ax.axhline(80, color="gray", linestyle="--", linewidth=1, label="Umbral 80 %")
    for xi, yi, ya in zip(x, var["varianza_explicada_pct"], var["varianza_acumulada_pct"]):
        ax.text(xi, yi + 1.5, f"{yi:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(var["componente"])
    ax.set_ylim(0, 108)
    ax.set_xlabel("Componente principal")
    ax.set_ylabel("Porcentaje de varianza explicada (%)")
    ax.set_title("PCA sobre variables numéricas estandarizadas (scree plot y varianza acumulada)")
    ax.legend(loc="center right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(img_dir / "fig_reduccion_pca.png", dpi=DPI)
    plt.close(fig)
    return var, loadings


def validar_muestra(obras, salida, n_muestra=2000, semilla=SEMILLA_DEFAULT):
    df = obras.copy()
    estrato = _agrupar_top(df["clase_lc"], min_n=100, max_cats=8) + "_" + df["fue_prestado"].astype(str)
    frac = min(1.0, n_muestra / len(df))
    rng = np.random.default_rng(semilla)
    idx = []
    for _, grp in df.groupby(estrato):
        k = max(1, int(round(len(grp) * frac)))
        idx.extend(rng.choice(grp.index.to_numpy(), size=min(k, len(grp)), replace=False))
    muestra = df.loc[sorted(idx)]

    filas = []
    for col in ("num_copias", "num_adq_min", "total_prestamos"):
        p_all = df[col].dropna()
        p_m = muestra[col].dropna()
        stat, pval = ks_2samp(p_all, p_m)
        filas.append({
            "variable": col, "prueba": "Kolmogorov-Smirnov",
            "estadistico": round(stat, 4), "p_valor": round(pval, 4),
            "media_poblacion": round(p_all.mean(), 3), "media_muestra": round(p_m.mean(), 3),
            "mediana_poblacion": round(p_all.median(), 3), "mediana_muestra": round(p_m.median(), 3),
        })
    for col in ("clase_lc", "codigo_coleccion", "fue_prestado"):
        if col == "fue_prestado":
            s_all = df[col].astype(str)
            s_m = muestra[col].astype(str)
        else:
            cnt = df[col].fillna("(vacío)").astype(str).value_counts()
            validas = cnt[cnt >= 250].head(10).index
            s_all = df[col].fillna("(vacío)").astype(str).where(df[col].fillna("(vacío)").astype(str).isin(validas), "Otras")
            s_m = muestra[col].fillna("(vacío)").astype(str).where(muestra[col].fillna("(vacío)").astype(str).isin(validas), "Otras")
        cats = s_all.unique()
        tab = pd.DataFrame({
            "poblacion": s_all.value_counts().reindex(cats, fill_value=0),
            "muestra": s_m.value_counts().reindex(cats, fill_value=0),
        })
        chi2, pval, _, _, _ = _cramers_v(tab)
        filas.append({
            "variable": col, "prueba": "Chi-cuadrada homogeneidad",
            "estadistico": round(chi2, 4), "p_valor": round(pval, 4),
            "media_poblacion": np.nan, "media_muestra": np.nan,
            "mediana_poblacion": np.nan, "mediana_muestra": np.nan,
        })
    val = pd.DataFrame(filas)
    val.to_csv(salida / "validacion_muestra.csv", index=False)
    return muestra, val


def comparar_antes_despues(acervo_crudo, prestamos_crudo, libros_limpio, prestamos_dom, salida, img_dir):
    ac_c = leer(acervo_crudo, ["CLASIFICACIÓN", "TÍTULO", "CÓDIGO COLECCIÓN", "TIPO ÍTEM", "NÚMERO ADQUISICIÓN"])
    pr_c = leer(prestamos_crudo, ["FECHA PRÉSTAMO", "FECHA DEVOLUCIÓN", "NÚMERO ADQUISICIÓN"])

    f_pre_c = pd.to_datetime(pr_c["FECHA PRÉSTAMO"], errors="coerce")
    f_dev_c = pd.to_datetime(pr_c["FECHA DEVOLUCIÓN"], errors="coerce")
    dias_c = (f_dev_c - f_pre_c).dt.days
    dias_c = dias_c[dias_c >= 0]
    m_c = f_pre_c.dropna().dt.floor("D").value_counts().sort_index().asfreq("D", fill_value=0).resample("MS").sum()

    f_pre_l = pd.to_datetime(prestamos_dom["FECHA PRÉSTAMO"], errors="coerce")
    dias_l = prestamos_dom["dias_prestamo"].dropna()
    m_l = f_pre_l.dropna().dt.floor("D").value_counts().sort_index().asfreq("D", fill_value=0).resample("MS").sum()

    k_c = ac_c["NÚMERO ADQUISICIÓN"].dropna().str.lstrip("0").drop_duplicates()
    uso_c = pr_c["NÚMERO ADQUISICIÓN"].dropna().str.lstrip("0").value_counts().reindex(k_c, fill_value=0)
    uso_l = libros_limpio["total_prestamos"]

    dn_c = ac_c.copy()
    for c in ("CLASIFICACIÓN", "TÍTULO", "CÓDIGO COLECCIÓN", "TIPO ÍTEM"):
        dn_c[c] = mapa_norm(dn_c[c])
    cop_c = dn_c.groupby(["CLASIFICACIÓN", "TÍTULO", "CÓDIGO COLECCIÓN", "TIPO ÍTEM"], dropna=False).size()
    cop_l = libros_limpio.groupby("id_obra").size()

    comp = pd.DataFrame([
        {
            "variable": "Ejemplares en acervo",
            "antes_n": len(ac_c), "despues_n": len(libros_limpio),
            "antes_resumen": f"{(uso_c == 0).mean() * 100:.1f} % sin préstamo | Gini = {gini(uso_c.values):.2f}",
            "despues_resumen": f"{(uso_l == 0).mean() * 100:.1f} % sin préstamo | Gini = {gini(uso_l.values):.2f}",
        },
        {
            "variable": "Copias por libro (obra)",
            "antes_n": len(cop_c), "despues_n": len(cop_l),
            "antes_resumen": f"media {cop_c.mean():.2f} · DE {cop_c.std():.2f} · máx {cop_c.max()} · Gini {gini(cop_c.values):.2f}",
            "despues_resumen": f"media {cop_l.mean():.2f} · DE {cop_l.std():.2f} · máx {cop_l.max()} · Gini {gini(cop_l.values):.2f}",
        },
        {
            "variable": "Días de préstamo (domicilio limpio)",
            "antes_n": len(dias_c), "despues_n": len(dias_l),
            "antes_resumen": f"mediana {dias_c.median():.1f} d (2023: 0.0 d) · media {dias_c.mean():.1f} d",
            "despues_resumen": f"mediana {dias_l.median():.1f} d (2023: 15.0 d) · media {dias_l.mean():.1f} d",
        },
        {
            "variable": "Préstamos mensuales (domicilio)",
            "antes_n": len(m_c.iloc[1:-1]), "despues_n": len(m_l.iloc[1:-1]),
            "antes_resumen": f"media {m_c.iloc[1:-1].mean():.1f} · máx {int(m_c.max())} (sep 2023)",
            "despues_resumen": f"media {m_l.iloc[1:-1].mean():.1f} · máx {int(m_l.max())} (feb 2020)",
        },
    ])
    comp.to_csv(salida / "antes_vs_despues.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(m_c.index, m_c.values, color="#a6a6a6", linestyle="--", linewidth=1.6,
            label="Antes (crudo: incluye Préstamo en Sala 2023 y lote mar-2024)")
    ax.plot(m_l.index, m_l.values, color=C1, marker="o", markersize=2.8, linewidth=1.8,
            label="Después (limpio domicilio: serie comparable para P4)")
    ax.set_xlabel("Fecha del préstamo")
    ax.set_ylabel("Préstamos por mes")
    ax.set_title("Verificación antes vs. después: serie mensual de préstamos (2020–2026)")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(img_dir / "fig_antes_despues_serie.png", dpi=DPI)
    plt.close(fig)
    return comp


def ejecutar_reduccion(limpio_dir, acervo_crudo=None, prestamos_crudo=None,
                       salida=None, img_dir=None, semilla=SEMILLA_DEFAULT):
    limpio_dir = Path(limpio_dir)
    salida = Path(salida)
    img_dir = Path(img_dir)
    salida.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    obras = pd.read_csv(limpio_dir / "obras_limpio.csv")
    libros = pd.read_csv(limpio_dir / "libros_limpio.csv")
    pr_dom = pd.read_csv(limpio_dir / "prestamos_domicilio_limpio.csv")

    chi2_df, _ = analisis_chi2(obras, salida)
    _, pares_df = analisis_correlacion(obras, salida, img_dir)
    var_pca, _ = analisis_pca(obras, salida, img_dir)
    _, val_m = validar_muestra(obras, salida, semilla=semilla)

    comp = None
    if acervo_crudo and prestamos_crudo and Path(acervo_crudo).exists() and Path(prestamos_crudo).exists():
        comp = comparar_antes_despues(acervo_crudo, prestamos_crudo, libros, pr_dom, salida, img_dir)

    print(f"Reducción completada en {salida}/")
    print("\n-- Chi2 + V de Cramér (vs. fue_prestado) --")
    print(chi2_df[["variable", "chi2", "gl", "p_bonferroni", "cramers_v"]].to_string(index=False))
    print("\n-- Pares con |r| >= 0.85 --")
    print(pares_df.to_string(index=False) if not pares_df.empty else "Ninguno")
    print("\n-- PCA varianza explicada --")
    print(var_pca.to_string(index=False))
    print("\n-- Validación de muestra estratificada (n=2,000) --")
    print(val_m[["variable", "prueba", "estadistico", "p_valor"]].to_string(index=False))
    if comp is not None:
        print("\n-- Antes vs. después --")
        print(comp.to_string(index=False))
    return chi2_df, var_pca, val_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limpio", default=str(PIPELINE_DIR / "salida_eda" / "limpio"))
    ap.add_argument("--acervo-crudo", default=str(PIPELINE_DIR / "data" / "Libros_Completos.csv"))
    ap.add_argument("--prestamos-crudo", default=str(PIPELINE_DIR / "data" / "Prestamo_Desde_2020.csv"))
    ap.add_argument("--salida", default=str(PIPELINE_DIR / "salida_eda" / "reduccion"))
    ap.add_argument("--img", default=str(REPO_DIR / "entregas" / "E2_eda_preparacion" / "img"))
    ap.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    a = ap.parse_args()
    ejecutar_reduccion(a.limpio, a.acervo_crudo, a.prestamos_crudo, a.salida, a.img, a.semilla)


if __name__ == "__main__":
    main()
