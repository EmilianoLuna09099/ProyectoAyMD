
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graficas_limpio import (LLAVE_LIBRO, asignar_tema, conteo, gini, leer,  
                          leer_catalogo, mapa_norm, top_share)

REPO_DIR = Path(__file__).resolve().parents[2]
PIPELINE_DIR = Path(__file__).resolve().parents[1]

COLS_ACERVO = LLAVE_LIBRO + ["NÚMERO ADQUISICIÓN", "CANTIDAD", "num_copias",
                             "veces_prestado", "copias_prestadas", "fue_prestado"]
COLS_PRESTAMOS = ["CREDENCIAL", "CATEGORÍA", "FECHA PRÉSTAMO", "FECHA VENCIMIENTO",
                  "FECHA DEVOLUCIÓN", "NÚMERO ADQUISICIÓN"]
DIAS_PENDIENTE = 365      # "sin devolucion" con vencimiento mas viejo que esto = vencido
MIN_PRESTAMOS_TENDENCIA = 100   # categorias con menos prestamos no se les calcula tendencia
SALIDA = Path("../salida_eda/medidasLimpias")
SUFIJO = "crudo"
HOY = pd.Timestamp.today().normalize()


# ----------------------------------------------------------------------------
# UTILIDADES
# ----------------------------------------------------------------------------
def guardar(df, nombre):
    SALIDA.mkdir(parents=True, exist_ok=True)
    df.to_csv(SALIDA / f"{nombre}_{SUFIJO}.csv", index=False)


def mostrar(titulo, df, cols=None, n=15):
    print(f"\n-- {titulo} --")
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    with pd.option_context("display.width", 230, "display.max_columns", 40):
        print(d.head(n).round(3).to_string(index=False))


def entropia_norm(frecuencias, K=None):
    """Entropia normalizada. K fijo permite comparar dos distribuciones sobre las mismas categorias."""
    f = np.asarray(frecuencias, dtype=float)
    K = K if K is not None else int((f > 0).sum())
    if f.sum() == 0 or K < 2:
        return np.nan
    p = f[f > 0] / f.sum()
    return float(-(p * np.log2(p)).sum() / np.log2(K))


def descr(x):
    """Localizacion, variabilidad y forma; con razones media/mediana y DE/IQR ya calculadas."""
    x = pd.Series(np.asarray(x, dtype=float)).dropna()
    if x.empty:
        return {}
    q1, q3 = x.quantile([.25, .75])
    med, iqr = x.median(), q3 - q1
    s, k = np.sort(x.values), int(len(x) * .10)
    trim = s[k:len(s) - k].mean() if len(s) - 2 * k > 0 else np.nan
    return {"n": len(x), "media": x.mean(), "mediana": med, "moda": x.mode().iloc[0],
            "media_recortada_10": trim, "q1": q1, "q3": q3, "p90": x.quantile(.9),
            "p99": x.quantile(.99), "min": x.min(), "max": x.max(), "rango": x.max() - x.min(),
            "varianza": x.var(), "de": x.std(), "iqr": iqr, "mad": (x - med).abs().median(),
            "cv": x.std() / x.mean() if x.mean() != 0 else np.nan,
            "asimetria": x.skew(), "curtosis": x.kurt(),
            "media_sobre_mediana": x.mean() / med if med != 0 else np.nan,
            "de_sobre_iqr": x.std() / iqr if iqr != 0 else np.nan,
            "pct_ceros": 100 * (x == 0).mean()}


# ----------------------------------------------------------------------------
# CONSTRUCCION DE LA TABLA A NIVEL EJEMPLAR (grano: un ejemplar fisico)
# ----------------------------------------------------------------------------
def tabla_ejemplares(ac, pr, cat):
    k = "NÚMERO ADQUISICIÓN"
    ej = ac.dropna(subset=[k]).copy()
    ej["_k"] = ej[k].str.lstrip("0")
    repetidos = int(ej["_k"].duplicated().sum())
    ej = ej.drop_duplicates("_k")
    ej["CLASE_LC"] = ej["CLASIFICACIÓN"].str.extract(r"^([A-Za-z])", expand=False).str.upper()
    ej["SUBCLASE_LC"] = ej["CLASIFICACIÓN"].str.extract(r"^([A-Za-z]+)", expand=False).str.upper()
    if cat is not None:
        ej["TEMA"] = asignar_tema(ej["CLASIFICACIÓN"], cat)
    pr["_k"] = pr[k].str.lstrip("0")
    cuenta = pr["_k"].value_counts()
    ej["n_prestamos"] = ej["_k"].map(cuenta).fillna(0).astype(int)
    ej["num_adq"] = pd.to_numeric(ej["_k"], errors="coerce")
    sin_par = int((~pr["_k"].dropna().isin(set(ej["_k"]))).sum())
    print(f"  ejemplares: {len(ej)} (NÚMERO ADQUISICIÓN repetido descartado: {repetidos}) | "
          f"préstamos sin ejemplar en el acervo: {sin_par}")
    return ej


# ----------------------------------------------------------------------------
# DIMENSIONES
# ----------------------------------------------------------------------------
def dim_numericas(variables):
    filas = [{"variable": n, "preguntas": p, **descr(x)} for n, (x, p) in variables.items()]
    t = pd.DataFrame(filas)
    guardar(t, "1_localizacion_variabilidad")
    mostrar("1. Localización y variabilidad (media vs. mediana, DE vs. IQR)", t,
            ["variable", "preguntas", "n", "media", "mediana", "moda", "media_recortada_10", "de",
             "iqr", "mad", "cv", "asimetria", "curtosis", "media_sobre_mediana", "de_sobre_iqr",
             "pct_ceros"], n=10)


def dim_por_grupo(pr, f_pre, dias):
    t = pd.DataFrame({"categoria": pr["CATEGORÍA"], "anio": f_pre.dt.year.astype("Int64"),
                      "dias": dias})
    t = t[t["dias"] >= 0]
    for g, nombre in (("categoria", "categoria_usuario"), ("anio", "anio_prestamo")):
        r = (t.dropna(subset=[g]).groupby(g)["dias"]
             .agg(n="size", media="mean", mediana="median", de="std",
                  iqr=lambda s: s.quantile(.75) - s.quantile(.25),
                  p90=lambda s: s.quantile(.9), maximo="max").reset_index())
        guardar(r, f"1b_dias_prestamo_por_{nombre}")
        mostrar(f"1b. Días reales de préstamo por {nombre} (medianas y dispersión)", r, n=12)


def dim_heterogeneidad(ej, pr):
    """Entropia normalizada de acervo vs. prestamos con las MISMAS categorias (mismo K),
    y tabla oferta-demanda por categoria (indice de uso = %prestamos / %ejemplares)."""
    niveles = [c for c in ["CLASE_LC", "SUBCLASE_LC", "TEMA", "TIPO ÍTEM", "CÓDIGO COLECCIÓN"]
               if c in ej]
    filas = []
    for col in niveles:
        g = (ej.dropna(subset=[col]).groupby(col)
             .agg(ejemplares=("_k", "size"), prestamos=("n_prestamos", "sum"),
                  ejemplares_sin_prestamo=("n_prestamos", lambda s: int((s == 0).sum()))))
        g["pct_ejemplares"] = 100 * g["ejemplares"] / g["ejemplares"].sum()
        g["pct_prestamos"] = 100 * g["prestamos"] / max(g["prestamos"].sum(), 1)
        g["indice_uso"] = g["pct_prestamos"] / g["pct_ejemplares"]
        g["prestamos_por_ejemplar"] = g["prestamos"] / g["ejemplares"]
        g["pct_ejemplares_sin_prestamo"] = 100 * g["ejemplares_sin_prestamo"] / g["ejemplares"]
        g = g.sort_values("ejemplares", ascending=False).reset_index()
        guardar(g, f"2_oferta_demanda_{col.replace(' ', '_')}")
        K = len(g)
        filas.append({"variable": col, "K_categorias": K,
                      "Hnorm_acervo": entropia_norm(g["ejemplares"], K),
                      "Hnorm_prestamos": entropia_norm(g["prestamos"], K),
                      "moda_acervo": g.loc[g["ejemplares"].idxmax(), col],
                      "prop_moda_acervo": g["ejemplares"].max() / g["ejemplares"].sum(),
                      "moda_prestamos": g.loc[g["prestamos"].idxmax(), col],
                      "prop_moda_prestamos": g["prestamos"].max() / max(g["prestamos"].sum(), 1)})
        mostrar(f"2. Oferta vs. demanda por {col} (ordenado por ejemplares)", g,
                [col, "ejemplares", "pct_ejemplares", "prestamos", "pct_prestamos", "indice_uso",
                 "prestamos_por_ejemplar", "pct_ejemplares_sin_prestamo"], n=12)
    # categoria de usuario (solo existe del lado de prestamos)
    u = pr["CATEGORÍA"].dropna().value_counts()
    filas.append({"variable": "CATEGORÍA (usuario)", "K_categorias": len(u),
                  "Hnorm_acervo": np.nan, "Hnorm_prestamos": entropia_norm(u.values),
                  "moda_prestamos": u.index[0], "prop_moda_prestamos": u.iloc[0] / u.sum()})
    h = pd.DataFrame(filas)
    guardar(h, "2_heterogeneidad_entropia")
    mostrar("2. Entropía normalizada: acervo vs. préstamos (mismas categorías)", h, n=10)


def dim_concentracion(ej, por_libro):
    unidades = {"Préstamos por ejemplar (con ceros)": ej["n_prestamos"].values,
                "Copias por libro": por_libro.values,
                "Ejemplares por subclase LC": ej.groupby("SUBCLASE_LC").size().values,
                "Préstamos por subclase LC": ej.groupby("SUBCLASE_LC")["n_prestamos"].sum().values}
    if "TEMA" in ej:
        unidades["Ejemplares por tema LC"] = ej.groupby("TEMA").size().values
        unidades["Préstamos por tema LC"] = ej.groupby("TEMA")["n_prestamos"].sum().values
    filas = [{"variable": n, "unidades": len(x), "gini": gini(x) if x.sum() else np.nan,
              "top10pct_acumula_pct": 100 * top_share(x) if x.sum() else np.nan,
              "top1pct_acumula_pct": 100 * top_share(x, .01) if x.sum() else np.nan,
              "pct_unidades_en_cero": 100 * (x == 0).mean()} for n, x in unidades.items()]
    t = pd.DataFrame(filas)
    guardar(t, "3_concentracion_gini")
    mostrar("3. Concentración (Gini y participación del top 10 %)", t, n=10)


def dim_por_anio(ej, pr, f_pre):
    """Gini y entropia POR AÑO. Los ejemplares 'expuestos' se aproximan con
    NÚMERO ADQUISICIÓN <= el maximo prestado hasta ese año (supone numeracion cronologica):
    un libro dado de alta en 2024 no pudo prestarse en 2021."""
    pr = pr.assign(_anio=f_pre.dt.year)
    subclase = ej.set_index("_k")["SUBCLASE_LC"]
    K = ej["SUBCLASE_LC"].nunique()
    meses = pr.assign(m=f_pre.dt.month).groupby("_anio")["m"].nunique()
    filas = []
    for y in sorted(pr["_anio"].dropna().unique()):
        sub = pr[pr["_anio"] == y]
        cnt = sub["_k"].value_counts()
        tope = pd.to_numeric(pr.loc[pr["_anio"] <= y, "_k"], errors="coerce").max()
        exp = ej[ej["num_adq"] <= tope]
        uso_exp = cnt.reindex(exp["_k"], fill_value=0).values
        uso_todos = cnt.reindex(ej["_k"], fill_value=0).values
        por_sub = sub["_k"].map(subclase).value_counts()
        filas.append({"anio": int(y), "meses_con_datos": int(meses.get(y, 0)), "prestamos": len(sub),
                      "ejemplares_expuestos_aprox": len(exp),
                      "pct_sin_prestamo_expuestos": 100 * (uso_exp == 0).mean(),
                      "gini_prest_por_ejemplar_todos": gini(uso_todos) if uso_todos.sum() else np.nan,
                      "gini_prest_por_ejemplar_expuestos": gini(uso_exp) if uso_exp.sum() else np.nan,
                      "gini_prest_por_subclase": gini(por_sub.values) if len(por_sub) else np.nan,
                      "Hnorm_subclase_prestamos": entropia_norm(por_sub.reindex(
                          ej["SUBCLASE_LC"].dropna().unique(), fill_value=0).values, K)})
    t = pd.DataFrame(filas)
    guardar(t, "3b_gini_entropia_por_anio")
    mostrar("3b. Gini y entropía por año (años con < 12 meses están incompletos)", t, n=12)


def p1_sin_devolucion(pr, f_pre, f_ven, f_dev):
    """P1: prestamos sin devolucion; 'candidato' = vencido hace mas de DIAS_PENDIENTE dias y es
    el ULTIMO prestamo del ejemplar (si despues se volvio a prestar, evidentemente aparecio)."""
    ultimo = f_pre.groupby(pr["_k"]).transform("max")
    sin = f_dev.isna() & f_pre.notna()
    venc = sin & (f_ven < HOY - pd.Timedelta(days=DIAS_PENDIENTE))
    cand = venc & (f_pre >= ultimo)
    d = pd.DataFrame({"anio": f_pre.dt.year.astype("Int64"), "sin": sin, "venc": venc,
                      "cand": cand, "k": pr["_k"]}).dropna(subset=["anio"])
    g = d.groupby("anio").agg(prestamos=("sin", "size"), sin_devolucion=("sin", "sum"),
                              vencidos_mas_de_1_anio=("venc", "sum"),
                              candidatos_no_localizables=("cand", "sum"))
    g["ejemplares_candidatos"] = d[d["cand"]].groupby("anio")["k"].nunique().reindex(g.index).fillna(0)
    g["pct_sin_devolucion"] = 100 * g["sin_devolucion"] / g["prestamos"]
    g = g.reset_index()
    total = g.drop(columns=["anio", "pct_sin_devolucion"]).sum()
    total["anio"] = "Total"
    total["pct_sin_devolucion"] = 100 * total["sin_devolucion"] / total["prestamos"]
    g = pd.concat([g.astype({"anio": object}), total.to_frame().T], ignore_index=True)
    guardar(g, "4_P1_sin_devolucion_por_anio")
    mostrar(f"4. P1: préstamos sin devolución (vencido = más de {DIAS_PENDIENTE} días)", g, n=15)


def p4_tendencia(ej, pr, f_pre, col):
    """P4: cuota de prestamos por categoria y año, y su pendiente (puntos porcentuales por año)
    usando solo años completos (12 meses con datos)."""
    cat = ej.set_index("_k")[col]
    t = pd.DataFrame({"anio": f_pre.dt.year, "cat": pr["_k"].map(cat)}).dropna()
    piv = t.groupby(["cat", "anio"]).size().unstack(fill_value=0)
    cuota = 100 * piv / piv.sum()
    meses = pr.assign(m=f_pre.dt.month, y=f_pre.dt.year).groupby("y")["m"].nunique()
    completos = [y for y in piv.columns if meses.get(y, 0) == 12]
    out = cuota.add_prefix("cuota_").assign(prestamos_total=piv.sum(axis=1))
    if len(completos) >= 3:
        out["pendiente_cuota_pp_por_anio"] = [np.polyfit(completos, cuota.loc[c, completos], 1)[0]
                                               for c in cuota.index]
        out["pendiente_prestamos_por_anio"] = [np.polyfit(completos, piv.loc[c, completos], 1)[0]
                                                for c in piv.index]
    out = out[out["prestamos_total"] >= MIN_PRESTAMOS_TENDENCIA].reset_index()
    if "pendiente_cuota_pp_por_anio" in out:
        out = out.sort_values("pendiente_cuota_pp_por_anio")
    guardar(out, f"5_P4_tendencia_{col.replace(' ', '_')}")
    mostrar(f"5. P4: tendencia de la cuota de préstamos por {col} (años completos: {completos}; "
            f"las que más pierden primero)", out,
            ["cat", "prestamos_total", "pendiente_cuota_pp_por_anio", "pendiente_prestamos_por_anio"],
            n=10)


def uso_por_decil(ej):
    """Antiguedad aproximada = decil de NÚMERO ADQUISICIÓN (supone numeracion cronologica)."""
    e = ej.dropna(subset=["num_adq"]).copy()
    e["decil"] = pd.qcut(e["num_adq"].rank(method="first"), 10, labels=False) + 1
    g = e.groupby("decil").agg(ejemplares=("_k", "size"), num_adq_min=("num_adq", "min"),
                               num_adq_max=("num_adq", "max"), prestamos=("n_prestamos", "sum"),
                               pct_sin_prestamo=("n_prestamos", lambda s: 100 * (s == 0).mean()))
    g["prestamos_por_ejemplar"] = g["prestamos"] / g["ejemplares"]
    g = g.reset_index()
    guardar(g, "6_uso_por_decil_adquisicion")
    mostrar("6. Uso por decil de NÚMERO ADQUISICIÓN (1 = más antiguos, 10 = más recientes)", g, n=10)


# ----------------------------------------------------------------------------
def dim_titulo(ac):
    """Uso por LIBRO (cada fila del acervo compactado), incluyendo los nunca prestados.
    Responde a la duda de si las copias sin uso inflan los ceros: compara el % de libros
    sin ningun prestamo con el % de ejemplares sin prestamo."""
    t = ac.copy()
    t["copias"] = pd.to_numeric(t["CANTIDAD"], errors="coerce").fillna(1)
    t["prestamos"] = pd.to_numeric(t["veces_prestado"], errors="coerce").fillna(0)
    filas = [("libros (filas del acervo compactado)", len(t)),
             ("ejemplares (suma de copias)", t["copias"].sum()),
             ("% de libros sin ningún préstamo", 100 * (t["prestamos"] == 0).mean())]
    if "copias_prestadas" in t:
        cp = pd.to_numeric(t["copias_prestadas"], errors="coerce").fillna(0)
        filas += [("% de libros con algunas copias prestadas y otras nunca",
                   100 * ((cp > 0) & (cp < t["copias"])).mean()),
                  ("% de ejemplares sin préstamo (desde copias_prestadas)",
                   100 * (1 - cp.sum() / t["copias"].sum()))]
    if t["prestamos"].sum() > 0:
        filas += [("Gini de préstamos por libro (con ceros)", gini(t["prestamos"].values)),
                  ("el 10 % de libros con más préstamos acumula (%)",
                   100 * top_share(t["prestamos"].values))]
    r = pd.DataFrame(filas, columns=["medida", "valor"])
    guardar(r, "7_titulo_resumen")
    mostrar("7. Uso por libro (nivel título), con ceros", r, n=12)

    t["grupo_copias"] = pd.cut(t["copias"], bins=[0, 1, 2, 5, 10, 20, np.inf],
                               labels=["1", "2", "3–5", "6–10", "11–20", "21 o más"])
    g = (t.groupby("grupo_copias", observed=False)
         .agg(libros=("prestamos", "size"), copias=("copias", "sum"), prestamos=("prestamos", "sum"),
              pct_libros_sin_prestamo=("prestamos", lambda s: 100 * (s == 0).mean() if len(s) else np.nan))
         .reset_index())
    g["prestamos_por_copia"] = np.where(g["copias"] > 0, g["prestamos"] / g["copias"].where(g["copias"] > 0), np.nan)
    guardar(g, "7_titulo_uso_por_numero_de_copias")
    mostrar("7b. Uso según el número de copias del libro (P3: ¿muchas copias, poco uso?)", g, n=8)

#str(PIPELINE_DIR / "data" / "Libros_Completos.csv")
#str(PIPELINE_DIR / "data" / "Prestamo_Desde_2020.csv")

def main():
    global SUFIJO
    ap = argparse.ArgumentParser()
    ap.add_argument("--acervo", default="../salida_eda/limpiado/acervo_compactado.csv")
    ap.add_argument("--prestamos", default="../salida_eda/limpiado/prestamos_compactados.csv")
    ap.add_argument("--catalogo", default=None)
    ap.add_argument("--sufijo", default="crudo")
    a = ap.parse_args()
    SUFIJO = a.sufijo

    if not (Path(a.acervo).exists() and Path(a.prestamos).exists()):
        print("Se necesitan --acervo y --prestamos existentes.")
        return
    ac, pr = leer(a.acervo, COLS_ACERVO), leer(a.prestamos, COLS_PRESTAMOS)
    cat = None
    if a.catalogo:
        try:
            cat = leer_catalogo(a.catalogo)
        except (FileNotFoundError, KeyError) as e:
            print("[catálogo omitido]", e)

    f_pre = pd.to_datetime(pr["FECHA PRÉSTAMO"], errors="coerce")
    f_ven = pd.to_datetime(pr["FECHA VENCIMIENTO"], errors="coerce")
    f_dev = pd.to_datetime(pr["FECHA DEVOLUCIÓN"], errors="coerce")
    dias = (f_dev - f_pre).dt.days
    print(f"Acervo: {len(ac)} filas | Préstamos: {len(pr)} filas | "
          f"días negativos (error): {int((dias < 0).sum())}")

    # Copias por libro (misma llave que graficas_eda.py / diagnostico_calidad.py)
    llave = [c for c in LLAVE_LIBRO if c in ac]
    dn = ac.copy()
    if "CANTIDAD" in dn:      # acervo ya compactado por la limpieza: se respeta su llave
        dn["CANTIDAD"] = pd.to_numeric(dn["CANTIDAD"], errors="coerce").fillna(1)
    else:
        for c in llave:
            dn[c] = mapa_norm(dn[c])
    por_libro = conteo(dn, llave)
    por_usuario = pr.groupby("CREDENCIAL").size()
    mensual = f_pre.dropna().dt.floor("D").value_counts().sort_index().asfreq("D", fill_value=0) \
        .resample("MS").sum().iloc[1:-1]     # sin primer/ultimo mes (pueden estar incompletos)

    k = "NÚMERO ADQUISICIÓN"
    ej = tabla_ejemplares(ac, pr, cat) if (k in ac and k in pr) else None

    variables = {"Días reales de préstamo (solo con devolución, ≥ 0)": (dias[dias >= 0], "P1, P4"),
                 "Copias por libro": (por_libro, "P3"),
                 "Préstamos por usuario": (por_usuario, "contexto"),
                 "Préstamos por mes (sin primer/último mes)": (mensual, "P4")}
    if ej is not None:
        variables = {"Préstamos por ejemplar (con ceros)": (ej["n_prestamos"], "P2, P3"),
                     **variables}
    if "veces_prestado" in ac:
        variables["Préstamos por libro (con ceros, nivel título)"] = (
            pd.to_numeric(ac["veces_prestado"], errors="coerce").fillna(0), "P2, P3")
    dim_numericas(variables)
    dim_por_grupo(pr, f_pre, dias)
    if "veces_prestado" in ac:
        dim_titulo(ac)
    if ej is not None:
        dim_heterogeneidad(ej, pr)
        dim_concentracion(ej, por_libro)
        dim_por_anio(ej, pr, f_pre)
        p1_sin_devolucion(pr, f_pre, f_ven, f_dev)
        for col in [c for c in ("SUBCLASE_LC", "TEMA") if c in ej]:
            p4_tendencia(ej, pr, f_pre, col)
        uso_por_decil(ej)
    else:
        print("\n[omitido] medidas a nivel ejemplar: falta NÚMERO ADQUISICIÓN en alguna fuente")
    print(f"\nTablas completas en {SALIDA}/")


if __name__ == "__main__":
    main()