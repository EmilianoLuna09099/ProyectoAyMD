"""
Graficas del EDA. Cada figura lleva en la propia imagen los indicadores que pide
la entrega: Gini y participacion del 10 % superior (Lorenz), entropia normalizada
(figuras de categorias), y media vs. mediana y desviacion estandar vs. IQR
(figuras de variables numericas y por grupo).

Sirve para datos crudos y limpios (antes vs. despues):

  python graficas_eda.py                                     # crudo
  python graficas_eda.py --acervo data/acervo_limpio.csv --prestamos data/prestamos_limpio.csv \
         --sufijo limpio
  python graficas_eda.py --catalogo data/catalogo_lc.csv     # agrega temas LC

Catalogo LC (opcional): un CSV con una fila por rango, cuyas columnas se declaran en
CATALOGO_COLS (ajusta los nombres si tu archivo usa otros):
  PREFIJO,INICIO,FIN,TEMA        p. ej.  QA,184,205,"Álgebra lineal"
Si no se pasa catalogo, las figuras de tema usan la subclase LC (las letras).
"""
import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENCODING = "utf-8-sig"
DPI = 150
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]

# Un "libro" = mismo titulo/clasificacion/coleccion/tipo (y autor, si esta en la llave).
# Debe coincidir con LLAVE_LIBRO de diagnostico_calidad.py. Si AUTOR sale de la llave,
# quitenlo en AMBOS scripts (los libros distintos bajaran porque se unen mas ejemplares).
LLAVE_LIBRO = ["CLASIFICACIÓN", "TÍTULO", "AUTOR", "CÓDIGO COLECCIÓN", "TIPO ÍTEM"]
COLS_ACERVO = LLAVE_LIBRO + ["NÚMERO ADQUISICIÓN", "CANTIDAD"]
COLS_PRESTAMOS = ["CREDENCIAL", "CATEGORÍA", "FECHA PRÉSTAMO", "FECHA DEVOLUCIÓN", "TÍTULO",
                  "NÚMERO ADQUISICIÓN"]
# NOMBRE y otras columnas personales nunca se leen.

CATALOGO_COLS = {"prefijo": "PREFIJO", "ini": "INICIO", "fin": "FIN", "tema": "TEMA"}

plt.rcParams.update({
    "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold",
})
C1, C2 = "#1f4e79", "#c0504d"   # contrastan tambien en escala de grises


# ----------------------------------------------------------------------------
# UTILIDADES
# ----------------------------------------------------------------------------
def leer(ruta, cols):
    df = pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding=ENCODING,
                     usecols=lambda c: c in cols)
    return df.apply(lambda s: s.str.strip()).replace("", pd.NA)


def leer_catalogo(ruta):
    c = pd.read_csv(ruta, dtype=str, encoding=ENCODING)
    m = CATALOGO_COLS
    faltan = [v for v in m.values() if v not in c.columns]
    if faltan:
        raise KeyError(f"al catálogo le faltan las columnas {faltan}; ajusta CATALOGO_COLS")
    out = pd.DataFrame({
        "prefijo": c[m["prefijo"]].str.strip().str.upper(),
        "ini": pd.to_numeric(c[m["ini"]], errors="coerce"),
        "fin": pd.to_numeric(c[m["fin"]], errors="coerce"),
        "tema": c[m["tema"]].str.strip()})
    out["fin"] = out["fin"].fillna(out["ini"])
    return out.dropna(subset=["prefijo", "ini", "fin", "tema"])


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[\s.,;:/]+$", "", s.strip())
    return " ".join(s.split())


def mapa_norm(serie):
    return serie.map({v: norm(v) for v in serie.dropna().unique()})


def conteo(df, cols):
    """Ejemplares (o registros) por grupo; si hay CANTIDAD, la suma."""
    g = df.groupby(cols, dropna=False)
    return g["CANTIDAD"].sum() if "CANTIDAD" in df else g.size()


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n, cum = len(x), np.cumsum(x)
    return (n + 1 - 2 * (cum / cum[-1]).sum()) / n


def lorenz(x):
    x = np.sort(np.asarray(x, dtype=float))
    c = np.insert(np.cumsum(x), 0, 0) / x.sum()
    return np.linspace(0, 1, len(c)), c


def top_share(x, prop=0.10):
    x = np.sort(np.asarray(x, dtype=float))[::-1]
    k = max(1, int(np.ceil(prop * len(x))))
    return x[:k].sum() / x.sum()


def entropia(frecuencias):
    f = np.asarray(frecuencias, dtype=float)
    f = f[f > 0]
    p = f / f.sum()
    H = -(p * np.log2(p)).sum()
    return H, (H / np.log2(len(f)) if len(f) > 1 else 0.0)


def fmt(x):
    return "—" if pd.isna(x) else f"{x:.3g}"


def etiqueta_stats(nombre, x):
    """Etiqueta de 3 lineas: nombre, media vs mediana, desv. estandar vs IQR."""
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    de = x.std(ddof=1) if len(x) > 1 else np.nan
    return (f"{nombre}\nmedia {fmt(x.mean())} · mediana {fmt(np.median(x))}\n"
            f"DE {fmt(de)} · IQR {fmt(q3 - q1)}")


def caja_texto(ax, texto, x=.98, y=.97, va="top", ha="right"):
    ax.text(x, y, texto, transform=ax.transAxes, ha=ha, va=va, fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=.9, edgecolor="gray"))


class Guardador:
    def __init__(self, carpeta, sufijo):
        self.carpeta, self.sufijo = Path(carpeta), sufijo
        self.carpeta.mkdir(parents=True, exist_ok=True)

    def __call__(self, fig, nombre):
        ruta = self.carpeta / f"{nombre}_{self.sufijo}.png"
        fig.tight_layout()
        fig.savefig(ruta, dpi=DPI)
        plt.close(fig)
        print("  guardada:", ruta)


def sin_vacios(serie):
    """Etiqueta los vacios y devuelve (serie con '(vacío)', serie sin vacios)."""
    s = serie.copy()
    s.index = s.index.map(lambda v: "(vacío)" if pd.isna(v) else v)
    return s, s.drop("(vacío)", errors="ignore")


# ----------------------------------------------------------------------------
# FIGURAS GENERICAS
# ----------------------------------------------------------------------------
def boxplot_horizontal(ax, datos, etiquetas, log=False):
    opciones = dict(patch_artist=True, widths=.6,
                    flierprops=dict(marker="o", markersize=2.5, alpha=.35, markerfacecolor=C2,
                                    markeredgecolor="none"),
                    medianprops=dict(color="black", linewidth=1.8))
    try:                                   # matplotlib >= 3.10
        bp = ax.boxplot(datos, orientation="horizontal", **opciones)
    except TypeError:                      # versiones anteriores
        bp = ax.boxplot(datos, vert=False, **opciones)
    for caja in bp["boxes"]:
        caja.set(facecolor="#9dc3e6", edgecolor=C1)
    ax.set_yticks(range(1, len(etiquetas) + 1))
    ax.set_yticklabels(etiquetas, fontsize=8)
    if log:
        ax.set_xscale("log")


def boxplot_series(series, xlabel, titulo, log=False):
    """Boxplot de varias series; la etiqueta de cada una trae media/mediana/DE/IQR."""
    datos = [np.asarray(s, dtype=float) for s in series.values()]
    etiquetas = [etiqueta_stats(n, d) for n, d in zip(series, datos)]
    fig, ax = plt.subplots(figsize=(9, 1.5 * len(datos) + 1.8))
    boxplot_horizontal(ax, datos, etiquetas, log)
    ax.set_xlabel(xlabel)
    ax.set_title(titulo)
    return fig


def boxplot_por_grupo(valores, grupos, xlabel, ylabel, titulo, top=8, log=False):
    """Boxplot de una variable numerica por grupo, ordenado por mediana."""
    t = pd.DataFrame({"g": grupos, "v": valores}).dropna()
    t = t[t["g"].isin(t["g"].value_counts().head(top).index)]
    orden = t.groupby("g")["v"].median().sort_values().index
    datos = [t.loc[t["g"] == g, "v"].values for g in orden]
    etiquetas = [etiqueta_stats(f"{g} (n={len(d)})", d) for g, d in zip(orden, datos)]
    fig, ax = plt.subplots(figsize=(9.5, 1.15 * len(datos) + 2))
    boxplot_horizontal(ax, datos, etiquetas, log)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    return fig


def barras_h(serie, titulo, xlabel, ylabel, top=15):
    """Barras horizontales ordenadas; la figura lleva entropia normalizada (sin vacios)."""
    con_vac, base = sin_vacios(serie)
    s = con_vac.sort_values(ascending=False)
    t = s.head(top)
    _, Hn = entropia(base.values)
    moda = base.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(t) + 2.3))
    ax.barh(range(len(t)), t.values[::-1], color=C1)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([str(i) for i in t.index][::-1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    caja_texto(ax, f"Entropía normalizada = {Hn:.2f}\nK = {len(base)} categorías\n"
                   f"Moda: {moda.index[0]} ({100 * moda.iloc[0] / moda.sum():.0f} %)",
               y=.04, va="bottom")
    return fig


def pareto(serie, titulo, xlabel, ylabel, top=15):
    """Pareto; la figura lleva entropia normalizada y participacion del top 3."""
    con_vac, base = sin_vacios(serie)
    s = con_vac.sort_values(ascending=False)
    acum = 100 * s.cumsum() / s.sum()
    _, Hn = entropia(base.values)
    top3 = acum.iloc[min(2, len(acum) - 1)]
    s, acum = s.head(top), acum.head(top)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(range(len(s)), s.values, color=C1)
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels([str(i) for i in s.index], rotation=45, ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax2 = ax.twinx()
    ax2.plot(range(len(s)), acum.values, color=C2, marker="o", linewidth=1.8)
    ax2.axhline(80, color="gray", linestyle=":", linewidth=1)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Porcentaje acumulado (%)")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    caja_texto(ax2, f"Entropía normalizada = {Hn:.2f}\nK = {len(base)} categorías\n"
                    f"3 primeras acumulan {top3:.0f} %", x=.98, y=.5, va="center")
    return fig


# ----------------------------------------------------------------------------
# ACERVO
# ----------------------------------------------------------------------------
def derivar_lc(df):
    df["CLASE_LC"] = df["CLASIFICACIÓN"].str.extract(r"^([A-Za-z])", expand=False).str.upper()
    df["SUBCLASE_LC"] = df["CLASIFICACIÓN"].str.extract(r"^([A-Za-z]+)", expand=False).str.upper()


def graficas_acervo(df, guardar):
    print("Acervo:", len(df), "filas")
    if "CANTIDAD" in df:
        df["CANTIDAD"] = pd.to_numeric(df["CANTIDAD"], errors="coerce").fillna(1)
    derivar_lc(df)

    # Libro = llave normalizada (mismo criterio que diagnostico_calidad.py)
    llave = [c for c in LLAVE_LIBRO if c in df]
    dn = df.copy()
    for c in llave:
        dn[c] = mapa_norm(dn[c])
    por_libro = conteo(dn, llave)
    por_subclase = conteo(df.dropna(subset=["SUBCLASE_LC"]), ["SUBCLASE_LC"])
    print(f"  {len(df)} ejemplares -> {len(por_libro)} libros distintos")

    # 1) Copias por libro: % de libros vs % de ejemplares
    bins = [0, 1, 2, 3, 4, 5, 10, 20, np.inf]
    labs = ["1", "2", "3", "4", "5", "6–10", "11–20", "21 o más"]
    cub = pd.cut(por_libro, bins=bins, labels=labs)
    libros = cub.value_counts().reindex(labs).fillna(0)
    ejem = por_libro.groupby(cub, observed=False).sum().reindex(labs).fillna(0)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(labs))
    ax.bar(x - .2, 100 * libros / libros.sum(), width=.4, color=C1, label="% de libros")
    ax.bar(x + .2, 100 * ejem / ejem.sum(), width=.4, color="#f4b183", edgecolor=C2,
           hatch="//", label="% de ejemplares")
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_xlabel("Copias (ejemplares) por libro")
    ax.set_ylabel("Porcentaje del total (%)")
    ax.set_title("Copias por libro: porcentaje de libros frente a porcentaje de ejemplares")
    ax.legend(loc="upper center")
    q1, q3 = por_libro.quantile([.25, .75])
    caja_texto(ax, (f"{len(por_libro):,} libros\n"
                    f"media {por_libro.mean():.2f} · mediana {por_libro.median():.0f}\n"
                    f"DE {por_libro.std():.2f} · IQR {q3 - q1:.0f}\n"
                    f"máximo {por_libro.max():.0f} copias\n"
                    f"Gini = {gini(por_libro.values):.2f}"))
    guardar(fig, "fig_acervo_copias_por_libro")

    # 2) Boxplot: copias por libro y ejemplares por subclase LC
    fig = boxplot_series({"Copias por libro": por_libro.values,
                          "Ejemplares por subclase LC": por_subclase.values},
                         "Ejemplares por unidad (escala logarítmica)",
                         "Pocos libros y subclases concentran muchos ejemplares", log=True)
    guardar(fig, "fig_acervo_boxplot_ejemplares")

    # 3) Pareto por clase LC y barras por coleccion / tipo
    fig = pareto(conteo(df, ["CLASE_LC"]), "Ejemplares por clase LC (diagrama de Pareto)",
                 "Clase LC (primera letra de la clasificación)", "Ejemplares")
    guardar(fig, "fig_acervo_pareto_clase")
    for col, nombre in [("CÓDIGO COLECCIÓN", "coleccion"), ("TIPO ÍTEM", "tipo")]:
        if col in df:
            fig = barras_h(conteo(df, [col]), f"Ejemplares por {col.lower()} (ordenado por frecuencia)",
                           "Ejemplares", col.title())
            guardar(fig, f"fig_acervo_barras_{nombre}")

    return {"Copias por libro": por_libro.values}


# ----------------------------------------------------------------------------
# TEMA LC (catalogo) y USO POR EJEMPLAR
# ----------------------------------------------------------------------------
def asignar_tema(clasif, cat):
    """Prefijo (letras) + numero de la clasificacion contra los rangos del catalogo.
    Si varios rangos cubren el mismo numero gana el mas angosto (mas especifico)."""
    pref = clasif.str.extract(r"^([A-Za-z]+)", expand=False).str.upper()
    num = pd.to_numeric(clasif.str.extract(r"^[A-Za-z]+\s*(\d+(?:\.\d+)?)", expand=False),
                        errors="coerce").values
    tema = np.full(len(clasif), None, dtype=object)
    posiciones = {p: np.where(pref.values == p)[0] for p in pref.dropna().unique()}
    cat = cat.assign(ancho=cat["fin"] - cat["ini"]).sort_values("ancho", ascending=False)
    for r in cat.itertuples():            # de lo ancho a lo angosto: lo angosto sobrescribe
        idx = posiciones.get(r.prefijo)
        if idx is None:
            continue
        n = num[idx]
        tema[idx[(n >= r.ini) & (n <= r.fin)]] = r.tema
    return pd.Series(tema, index=clasif.index)


def graficas_tema(ac, pr, cat, guardar):
    """Ejemplares, prestamos y prestamos por ejemplar segun el tema (o subclase) LC."""
    if "CLASIFICACIÓN" not in ac:
        return
    if cat is not None:
        tema, fuente = asignar_tema(ac["CLASIFICACIÓN"], cat), "tema del catálogo LC"
    else:
        tema, fuente = ac["SUBCLASE_LC"], "subclase LC (letras)"
    sin = int(tema.isna().sum())
    print(f"  {fuente}: {sin} ejemplares sin tema asignado ({100 * sin / len(ac):.1f} %)")

    tmp = pd.DataFrame({"tema": tema})
    if "CANTIDAD" in ac:
        tmp["CANTIDAD"] = ac["CANTIDAD"]
    ej = conteo(tmp.dropna(subset=["tema"]), ["tema"])
    top = ej.sort_values(ascending=False).head(15).index
    _, Hn = entropia(ej.values)

    prest = None
    k = "NÚMERO ADQUISICIÓN"
    if pr is not None and k in ac and k in pr:
        m = (pd.DataFrame({"k": ac[k].str.lstrip("0"), "t": tema})
             .dropna(subset=["k"]).drop_duplicates("k").set_index("k")["t"])
        prest = pr[k].str.lstrip("0").map(m).value_counts()

    paneles = [("Ejemplares", ej.reindex(top).values)]
    if prest is not None:
        p = prest.reindex(top).fillna(0).values
        paneles += [("Préstamos", p), ("Préstamos por ejemplar", p / ej.reindex(top).values)]
    fig, axes = plt.subplots(1, len(paneles), figsize=(4.6 * len(paneles) + 2, 6),
                             sharey=True, squeeze=False)
    for ax, (nombre, vals) in zip(axes[0], paneles):
        ax.barh(range(len(top)), vals[::-1], color=C1)
        ax.set_xlabel(nombre)
    axes[0][0].set_yticks(range(len(top)))
    axes[0][0].set_yticklabels([str(t)[:38] for t in top][::-1], fontsize=8)
    axes[0][0].set_ylabel("Tema" if cat is not None else "Subclase LC")
    caja_texto(axes[0][0], f"Entropía normalizada = {Hn:.2f}\nK = {len(ej)} temas\n"
                           f"Sin tema: {100 * sin / len(ac):.1f} % de ejemplares",
               y=.04, va="bottom", x=.98)
    fig.suptitle(f"Ejemplares y préstamos por {fuente} (los 15 con más ejemplares)",
                 fontweight="bold")
    guardar(fig, "fig_tema_ejemplares_prestamos")


def graficas_uso(ac, pr, guardar):
    """Prestamos por ejemplar fisico. Los nunca prestados cuentan como 0: sin ellos el
    Gini se subestima y se oculta lo que interesa para P2-P4."""
    k = "NÚMERO ADQUISICIÓN"
    if k not in ac or k not in pr:
        print("  [omitido] uso por ejemplar: falta NÚMERO ADQUISICIÓN en alguna fuente")
        return {}
    llave_ac = ac[k].dropna().str.lstrip("0").drop_duplicates()
    llave_pr = pr[k].dropna().str.lstrip("0")
    sin_par = (~llave_pr.isin(set(llave_ac))).sum()
    print(f"  ejemplares: {len(llave_ac)} | préstamos sin ejemplar en el acervo: {sin_par}")
    uso = llave_pr.value_counts().reindex(llave_ac, fill_value=0)
    print(f"  ejemplares con 0 préstamos: {(uso == 0).mean() * 100:.1f} %")

    cubetas = uso.clip(upper=5).value_counts().sort_index()
    etiquetas = [str(i) if i < 5 else "5 o más" for i in cubetas.index]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(range(len(cubetas)), cubetas.values, color=C1)
    for i, v in enumerate(cubetas.values):
        ax.text(i, v, f"{100 * v / len(uso):.1f} %", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(cubetas)))
    ax.set_xticklabels(etiquetas)
    ax.set_xlabel("Número de préstamos del ejemplar en todo el periodo")
    ax.set_ylabel("Ejemplares")
    ax.set_title("Ejemplares según su número de préstamos (incluye los nunca prestados)")
    q1, q3 = uso.quantile([.25, .75])
    caja_texto(ax, (f"{len(uso):,} ejemplares\nmedia {uso.mean():.2f} · mediana {uso.median():.0f}\n"
                    f"DE {uso.std():.2f} · IQR {q3 - q1:.0f}\nGini (con ceros) = {gini(uso.values):.2f}"))
    guardar(fig, "fig_uso_ejemplares_por_prestamos")
    return {"Préstamos por ejemplar (con ceros)": uso.values}


# ----------------------------------------------------------------------------
# PRESTAMOS
# ----------------------------------------------------------------------------
def graficas_prestamos(df, guardar):
    print("Préstamos:", len(df), "filas")
    f_pre = pd.to_datetime(df["FECHA PRÉSTAMO"], errors="coerce")
    f_dev = pd.to_datetime(df["FECHA DEVOLUCIÓN"], errors="coerce")
    print(f"  fechas de préstamo no válidas o vacías: {int(f_pre.isna().sum())}")

    por_usuario = df.groupby("CREDENCIAL").size()
    por_titulo = df.groupby("TÍTULO").size()

    # Boxplot: prestamos por usuario y por titulo
    fig = boxplot_series({"Préstamos por usuario": por_usuario.values,
                          "Préstamos por título": por_titulo.values},
                         "Préstamos por unidad (escala logarítmica)",
                         "Pocos usuarios y títulos concentran muchos préstamos", log=True)
    guardar(fig, "fig_prestamos_boxplot_conteos")

    # Usuarios que piden prestado, por categoria de usuario
    cat_usuario = df.groupby("CREDENCIAL")["CATEGORÍA"].first()   # primera categoria no vacia
    fig = barras_h(cat_usuario.fillna("(vacío)").value_counts(),
                   "Usuarios distintos que piden prestado, por categoría de usuario",
                   "Usuarios distintos", "Categoría de usuario")
    guardar(fig, "fig_prestamos_usuarios_categoria")
    fig = boxplot_por_grupo(por_usuario, cat_usuario, "Préstamos por usuario (escala logarítmica)",
                            "Categoría de usuario",
                            "Préstamos por usuario según su categoría (ordenado por mediana)",
                            log=True)
    guardar(fig, "fig_prestamos_boxplot_usuario_categoria")

    # Pareto de prestamos por categoria de usuario
    fig = pareto(df["CATEGORÍA"].fillna("(vacío)").value_counts(),
                 "Préstamos por categoría de usuario (diagrama de Pareto)",
                 "Categoría de usuario", "Préstamos")
    guardar(fig, "fig_prestamos_pareto_categoria")

    # Duracion del prestamo por categoria (solo prestamos con devolucion registrada)
    dias = (f_dev - f_pre).dt.days
    if dias.notna().any():
        fig = boxplot_por_grupo(dias, df["CATEGORÍA"], "Días entre préstamo y devolución",
                                "Categoría de usuario",
                                "Duración del préstamo por categoría de usuario (ordenado por mediana)")
        guardar(fig, "fig_prestamos_boxplot_dias_categoria")

    # Serie de tiempo
    diario = f_pre.dropna().dt.floor("D").value_counts().sort_index().asfreq("D", fill_value=0)
    mensual = diario.resample("MS").sum()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    a1.plot(diario.index, diario.values, color="#9dc3e6", linewidth=.7, label="Diario")
    a1.plot(diario.index, diario.rolling(7).mean(), color=C1, linewidth=1.6,
            label="Media móvil 7 días")
    desplazamientos = [(0, 14), (-70, 30), (70, 30)]
    for (fecha, v), desp in zip(diario.nlargest(3).items(), desplazamientos):
        a1.annotate(f"{fecha:%d-%m-%Y}: {v}", (fecha, v), xytext=desp,
                    textcoords="offset points", ha="center", fontsize=8,
                    arrowprops=dict(arrowstyle="-", color="gray"))
    a1.set_ylim(0, diario.max() * 1.35)
    a1.set_ylabel("Préstamos por día")
    a1.set_title("Préstamos diarios y 3 días pico (fecha: préstamos)")
    a1.legend(loc="upper right")
    a2.plot(mensual.index, mensual.values, color=C2, marker="o", markersize=3, linewidth=1.5)
    a2.set_ylabel("Préstamos por mes")
    a2.set_xlabel("Fecha del préstamo")
    a2.set_title("Préstamos mensuales")
    guardar(fig, "fig_prestamos_serie_tiempo")

    # Estacionalidad: mapa de calor año x mes y promedio por dia de la semana
    m = mensual.iloc[1:-1]       # primer y ultimo mes pueden estar incompletos
    tabla = (m.groupby([m.index.year, m.index.month]).sum().unstack()
               .reindex(columns=range(1, 13)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8),
                                 gridspec_kw={"width_ratios": [1.6, 1]})
    if not tabla.empty:
        im = a1.imshow(tabla.values, aspect="auto", cmap="Blues")
        a1.set_xticks(range(12))
        a1.set_xticklabels(MESES)
        a1.set_yticks(range(len(tabla)))
        a1.set_yticklabels(tabla.index)
        tope = np.nanmax(tabla.values)
        for i in range(tabla.shape[0]):
            for j in range(12):
                v = tabla.values[i, j]
                if not np.isnan(v):
                    a1.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.6 * tope else "black")
        fig.colorbar(im, ax=a1, label="Préstamos en el mes")
    a1.grid(False)
    a1.set_xlabel("Mes del año")
    a1.set_ylabel("Año")
    a1.set_title("Préstamos por mes y año (vacío = sin datos o mes incompleto)")
    prom_dia = diario.groupby(diario.index.dayofweek).mean().reindex(range(7))
    a2.bar(range(7), prom_dia.values, color=C1)
    a2.set_xticks(range(7))
    a2.set_xticklabels(DIAS)
    a2.set_xlabel("Día de la semana")
    a2.set_ylabel("Préstamos promedio por día")
    a2.set_title("Préstamos promedio por día de la semana")
    guardar(fig, "fig_prestamos_estacionalidad")

    return {"Préstamos por usuario": por_usuario.values, "Préstamos por título": por_titulo.values}


# ----------------------------------------------------------------------------
# LORENZ (cada curva lleva Gini y participacion del 10 % superior)
# ----------------------------------------------------------------------------
def fig_lorenz(series, guardar):
    estilos = ["-", "--", "-.", ":", (0, (5, 1))]
    colores = [C1, C2, "#4d4d4d", "#7f9f3f", "#b8860b"]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], color="gray", linewidth=1, label="Igualdad perfecta")
    for i, (nombre, x) in enumerate(series.items()):
        xs, ys = lorenz(x)
        ax.plot(xs, ys, linestyle=estilos[i % 5], color=colores[i % 5], linewidth=2,
                label=f"{nombre}\nGini = {gini(x):.2f} · el 10 % superior acumula "
                      f"{100 * top_share(x):.0f} %")
    ax.set_xlabel("Proporción acumulada de unidades (de menor a mayor)")
    ax.set_ylabel("Proporción acumulada del total")
    ax.set_title("Curvas de Lorenz: concentración de ejemplares y préstamos")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_aspect("equal")
    guardar(fig, "fig_lorenz")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acervo", default="../data/Todos los libros del acervo de la Biblioteca - ColeccionesBibliotecaL7F.csv")
    ap.add_argument("--prestamos", default="../data/Préstamos desde 2020 - 2026.csv")
    ap.add_argument("--catalogo", default=None, help="CSV del catálogo LC (opcional)")
    ap.add_argument("--salida", default="salida_eda/img")
    ap.add_argument("--sufijo", default="crudo", help="crudo | limpio | ...")
    a = ap.parse_args()

    guardar = Guardador(a.salida, a.sufijo)
    ac = leer(a.acervo, COLS_ACERVO) if Path(a.acervo).exists() else None
    pr = leer(a.prestamos, COLS_PRESTAMOS) if Path(a.prestamos).exists() else None
    cat = None
    if a.catalogo:
        try:
            cat = leer_catalogo(a.catalogo)
        except (FileNotFoundError, KeyError) as e:
            print("[catálogo omitido]", e)
    if ac is None:
        print("[omitido] no existe", a.acervo)
    if pr is None:
        print("[omitido] no existe", a.prestamos)

    lorenz_series = {}
    if ac is not None:
        lorenz_series.update(graficas_acervo(ac, guardar))
    if pr is not None:
        lorenz_series.update(graficas_prestamos(pr, guardar))
    if ac is not None:
        print("Tema / subclase LC:")
        graficas_tema(ac, pr, cat, guardar)
    if ac is not None and pr is not None:
        print("Uso por ejemplar:")
        lorenz_series.update(graficas_uso(ac, pr, guardar))
    if lorenz_series:
        fig_lorenz(lorenz_series, guardar)


if __name__ == "__main__":
    main()