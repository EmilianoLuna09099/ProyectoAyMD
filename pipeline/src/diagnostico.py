
import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ENCODING = "utf-8-sig"
SALIDA = Path("salida_eda/calidad")
HOY = pd.Timestamp.today().normalize()
FECHA_MIN = pd.Timestamp("1990-01-01")  
LLAVE_LIBRO = ["CLASIFICACIÓN", "TÍTULO", "AUTOR", "CÓDIGO COLECCIÓN", "TIPO ÍTEM"]
REGEX_LC = r"^[A-Z]{1,3}\s?\d{1,4}(\.\d+)?"   
DIAS_PENDIENTE = 365                          

REGISTRO = []


def reg(ds, problema, col, n, total, nota=""):
    REGISTRO.append({"dataset": ds, "problema": problema, "variable": col,
                     "n_afectados": int(n), "pct": round(100 * n / total, 3) if total else np.nan,
                     "nota": nota, "decision": "(pendiente)", "justificacion": ""})


def guardar(df, nombre, mostrar=10):
    SALIDA.mkdir(parents=True, exist_ok=True)
    df.to_csv(SALIDA / f"{nombre}.csv", index=False)
    print(f"\n-- {nombre} ({len(df)} filas) --")
    if mostrar and len(df):
        print(df.head(mostrar).to_string(index=False))


def leer(ruta, excluir=()):
    df = pd.read_csv(ruta, dtype=str, keep_default_na=False, encoding=ENCODING,
                     usecols=lambda c: c not in set(excluir))
    return df.apply(lambda s: s.str.strip()).replace("", pd.NA)


def norm(s):
    """minusculas, sin acentos, sin puntuacion final de catalogo, espacios simples."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[\s.,;:/]+$", "", s.strip())
    return " ".join(s.split())


def mapa_norm(serie):
    return serie.map({v: norm(v) for v in serie.dropna().unique()})


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n, cum = len(x), np.cumsum(x)
    return (n + 1 - 2 * (cum / cum[-1]).sum()) / n


def variantes(df, col, ds):
    """Textos distintos que son el mismo una vez normalizados."""
    tmp = pd.DataFrame({"original": df[col], "norm": mapa_norm(df[col])}).dropna().drop_duplicates()
    g = tmp.groupby("norm")["original"].agg(
        n_formas="nunique", ejemplos=lambda x: " || ".join(sorted(x)[:4]))
    g = g[g["n_formas"] > 1].sort_values("n_formas", ascending=False)
    reg(ds, "variantes de escritura del mismo texto", col,
        (g["n_formas"] - 1).sum(), tmp["original"].nunique(),
        nota=f"{len(g)} textos con más de una forma")
    guardar(g.reset_index(), f"{ds}_variantes_{col.lower().replace(' ', '_')}", mostrar=8)


def diag_acervo(df):
    ds, n = "acervo", len(df)
    print(f"\n{'=' * 70}\nACERVO: {n} ejemplares\n{'=' * 70}")

    # Faltantes y patrones de faltantes
    for c in df.columns:
        reg(ds, "valor vacío", c, df[c].isna().sum(), n)
    p = pd.Series("", index=df.index)
    for c in df.columns:
        p = p.where(~df[c].isna(), p + c + "; ")
    patron = (p.replace("", "(completo)").value_counts()
              .rename_axis("columnas_vacias").reset_index(name="filas"))
    patron["pct"] = (100 * patron["filas"] / n).round(3)
    guardar(patron, "acervo_patrones_faltantes")

    # Identificadores
    for c in ("MATRIZ", "NÚMERO ADQUISICIÓN"):
        if c in df:
            s = df[c].dropna()
            reg(ds, "identificador repetido", c, s.duplicated().sum(), n)
            reg(ds, "identificador no numérico", c, (~s.str.fullmatch(r"\d+")).sum(), n)
    if "NÚMERO ADQUISICIÓN" in df:
        num = pd.to_numeric(df["NÚMERO ADQUISICIÓN"], errors="coerce").dropna().astype("int64")
        if len(num):
            huecos = (num.max() - num.min() + 1) - num.nunique()
            reg(ds, "huecos en la numeración de adquisición", "NÚMERO ADQUISICIÓN", huecos,
                num.max() - num.min() + 1, nota=f"rango {num.min()}–{num.max()}")

    reg(ds, "fila completa duplicada (incluye MATRIZ)", "(todas)", df.duplicated().sum(), n)
    dn = df.copy()
    for c in LLAVE_LIBRO:
        dn[c] = mapa_norm(dn[c])
    cr = df.groupby(LLAVE_LIBRO, dropna=False).size()
    no = dn.groupby(LLAVE_LIBRO, dropna=False).size()
    reg(ds, "ejemplares que se pliegan en un libro (llave cruda)", "llave libro", n - len(cr), n)
    reg(ds, "ejemplares que se pliegan en un libro (llave normalizada)", "llave libro",
        n - len(no), n, nota=f"{len(no)} libros distintos")
    guardar(pd.DataFrame({"concepto": ["ejemplares", "libros (llave cruda)", "libros (llave normalizada)",
                                        "libros extra unidos solo por normalizar"],
                          "valor": [n, len(cr), len(no), len(cr) - len(no)]}), "acervo_colapso")

    copias = no.value_counts().sort_index().rename_axis("copias").reset_index(name="n_libros")
    copias["pct_libros"] = (100 * copias["n_libros"] / len(no)).round(3)
    copias["ejemplares"] = copias["copias"] * copias["n_libros"]
    copias["pct_ejemplares"] = (100 * copias["ejemplares"] / n).round(3)
    guardar(copias, "acervo_distribucion_copias", mostrar=12)
    guardar(pd.Series({
        "libros": len(no), "copias_media": no.mean(), "copias_mediana": no.median(),
        "copias_max": no.max(), "pct_libros_con_1_copia": 100 * (no == 1).mean(),
        "gini_copias_por_libro": gini(no.values)}, name="valor").round(4)
        .rename_axis("medida").reset_index(), "acervo_resumen_copias", mostrar=10)
    top = no.sort_values(ascending=False).head(15).reset_index(name="copias")
    guardar(top, "acervo_libros_mas_copias", mostrar=5)

    for c in ("TÍTULO", "AUTOR"):
        variantes(df, c, ds)
        reg(ds, "puntuación de catálogo al final del texto (. , / : ;)", c,
            df[c].str.contains(r"[.,;:/]$", na=False).sum(), df[c].notna().sum())

    clas = df["CLASIFICACIÓN"].dropna()
    mala = clas[~clas.str.upper().str.match(REGEX_LC)]
    reg(ds, "clasificación que no tiene forma LC", "CLASIFICACIÓN", len(mala), len(clas))
    guardar(mala.drop_duplicates().head(50).to_frame("ejemplos_clasificacion_invalida"),
            "acervo_clasificacion_invalida", mostrar=5)

    for c, corto in (("CÓDIGO COLECCIÓN", "coleccion"), ("TIPO ÍTEM", "tipo")):
        t = df[c].value_counts(dropna=False).rename_axis(c).reset_index(name="n")
        guardar(t, f"acervo_catalogo_{corto}", mostrar=8)
        reg(ds, "categorías que difieren solo por mayúsculas, acentos o espacios", c,
            df[c].nunique() - mapa_norm(df[c]).nunique(), df[c].nunique())

    por_col = (df.drop(columns="CÓDIGO COLECCIÓN").isna().astype(float).mul(100)
               .groupby(df["CÓDIGO COLECCIÓN"]).mean().round(2))
    por_col["n"] = df.groupby("CÓDIGO COLECCIÓN").size()
    guardar(por_col.sort_values("n", ascending=False).reset_index().head(30),
            "acervo_faltantes_por_coleccion", mostrar=6)
    num = pd.to_numeric(df["NÚMERO ADQUISICIÓN"], errors="coerce")
    if num.notna().sum() > 20:
        bloque = pd.qcut(num.rank(method="first"), 10, labels=False)
        pb = df.isna().astype(float).mul(100).groupby(bloque).mean().round(2)
        pb.index.name = "decil_adquisicion"
        guardar(pb.reset_index(), "acervo_faltantes_por_decil_adquisicion", mostrar=10)


def diag_prestamos(df, acervo=None):
    ds, n = "prestamos", len(df)
    print(f"\n{'=' * 70}\nPRÉSTAMOS: {n} registros\n{'=' * 70}")

    for c in df.columns:
        nota = ("probable préstamo aún no devuelto (cero estructural, no dato ausente)"
                if c == "FECHA DEVOLUCIÓN" else "")
        reg(ds, "valor vacío", c, df[c].isna().sum(), n, nota)

    # Duplicados
    reg(ds, "fila completa duplicada", "(todas)", df.duplicated().sum(), n)
    clave = [c for c in ("CREDENCIAL", "NÚMERO ADQUISICIÓN", "FECHA PRÉSTAMO") if c in df]
    reg(ds, "mismo usuario, mismo ejemplar y mismo día (casi duplicado)", " + ".join(clave),
        df.duplicated(subset=clave).sum(), n)

    fechas = [c for c in ("FECHA PRÉSTAMO", "FECHA VENCIMIENTO", "FECHA DEVOLUCIÓN") if c in df]
    f = {c: pd.to_datetime(df[c], errors="coerce") for c in fechas}
    for c in fechas:
        reg(ds, "texto que no se puede leer como fecha", c, (df[c].notna() & f[c].isna()).sum(), n)
        reg(ds, "fecha en el futuro", c, (f[c] > HOY).sum(), n)
        reg(ds, f"fecha anterior a {FECHA_MIN:%Y}", c, (f[c] < FECHA_MIN).sum(), n)
        if f[c].notna().any():
            print(f"  rango {c}: {f[c].min():%Y-%m-%d} a {f[c].max():%Y-%m-%d}")
    p, v, d = f["FECHA PRÉSTAMO"], f.get("FECHA VENCIMIENTO"), f.get("FECHA DEVOLUCIÓN")
    if d is not None:
        reg(ds, "devolución anterior al préstamo", "FECHA DEVOLUCIÓN", (d < p).sum(), n)
    if v is not None:
        reg(ds, "vencimiento anterior al préstamo", "FECHA VENCIMIENTO", (v < p).sum(), n)

    # No devueltos
    if d is not None and v is not None:
        sin_dev = d.isna()
        viejos = sin_dev & (v < HOY - pd.Timedelta(days=DIAS_PENDIENTE))
        reg(ds, "sin devolución registrada", "FECHA DEVOLUCIÓN", sin_dev.sum(), n)
        reg(ds, f"sin devolución y vencido hace más de {DIAS_PENDIENTE} días", "FECHA DEVOLUCIÓN",
            viejos.sum(), n, nota="posible extravío o devolución no registrada")

    if d is not None:
        dias = (d - p).dt.days.dropna()
        if len(dias):
            q1, q3 = dias.quantile([.25, .75])
            lim = q3 + 1.5 * (q3 - q1)
            reg(ds, "duración atípica alta (regla IQR)", "días de préstamo", (dias > lim).sum(),
                len(dias), nota=f"límite = {lim:.0f} días; decidir si es error o valor legítimo")
            reg(ds, "duración negativa", "días de préstamo", (dias < 0).sum(), len(dias))
            mad = (dias - dias.median()).abs().median()
            if mad > 0:
                z = 0.6745 * (dias - dias.median()) / mad
                reg(ds, "duración atípica (z robusto > 3.5)", "días de préstamo",
                    (z.abs() > 3.5).sum(), len(dias))

    pu = df.groupby("CREDENCIAL").size()
    q1, q3 = pu.quantile([.25, .75])
    lim = q3 + 1.5 * (q3 - q1)
    atip = pu[pu > lim]
    top1 = pu.sort_values(ascending=False).head(max(1, int(0.01 * len(pu)))).sum()
    reg(ds, "usuarios con número de préstamos atípico (IQR)", "CREDENCIAL", len(atip), len(pu),
        nota=(f"concentran {100 * atip.sum() / n:.1f} % de los préstamos; "
              f"el 1 % de usuarios con más préstamos acumula {100 * top1 / n:.1f} %"))

    if "CATEGORÍA" in df:
        t = df["CATEGORÍA"].value_counts(dropna=False).rename_axis("CATEGORÍA").reset_index(name="n")
        guardar(t, "prestamos_catalogo_categoria", mostrar=10)
        reg(ds, "categorías que difieren solo por mayúsculas, acentos o espacios", "CATEGORÍA",
            df["CATEGORÍA"].nunique() - mapa_norm(df["CATEGORÍA"]).nunique(), df["CATEGORÍA"].nunique())

    # Faltantes por año
    anio = p.dt.year
    por_anio = df.isna().astype(float).mul(100).groupby(anio).mean().round(2)
    por_anio["n"] = df.groupby(anio).size()
    por_anio.index.name = "año_préstamo"
    guardar(por_anio.reset_index(), "prestamos_faltantes_por_anio", mostrar=15)

    # Llaves que no coinciden con el acervo
    if acervo is not None and "NÚMERO ADQUISICIÓN" in df and "NÚMERO ADQUISICIÓN" in acervo:
        ref = set(acervo["NÚMERO ADQUISICIÓN"].dropna().str.lstrip("0"))
        pa = df["NÚMERO ADQUISICIÓN"]
        sin_par = pa.notna() & ~pa.str.lstrip("0").isin(ref)
        reg(ds, "préstamo cuyo NÚMERO ADQUISICIÓN no existe en el acervo", "NÚMERO ADQUISICIÓN",
            sin_par.sum(), pa.notna().sum(),
            nota="llave de unión con el acervo; comparado sin ceros a la izquierda")
        dup_ref = acervo["NÚMERO ADQUISICIÓN"].dropna().duplicated().sum()
        reg(ds, "NÚMERO ADQUISICIÓN repetido en el acervo (la unión multiplicaría filas)",
            "NÚMERO ADQUISICIÓN", dup_ref, len(acervo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acervo", default="../data/Todos los libros del acervo de la Biblioteca - ColeccionesBibliotecaL7F.csv")
    ap.add_argument("--prestamos", default="../data/Préstamos desde 2020 - 2026.csv")
    a = ap.parse_args()

    acervo = leer(a.acervo) if Path(a.acervo).exists() else None
    if acervo is not None:
        diag_acervo(acervo)
    if Path(a.prestamos).exists():
        # NOMBRE (dato personal) nunca se carga
        diag_prestamos(leer(a.prestamos, excluir=["NOMBRE"]), acervo)

    if not REGISTRO:
        print("No se encontró ningún archivo. Revisa --acervo y --prestamos.")
        return
    r = pd.DataFrame(REGISTRO)
    SALIDA.mkdir(parents=True, exist_ok=True)
    r.to_csv(SALIDA / "registro_limpieza_preliminar.csv", index=False)
    print(f"\n{'=' * 70}\nREGISTRO PRELIMINAR (problemas con al menos un caso)\n{'=' * 70}")
    with pd.option_context("display.max_colwidth", 70, "display.width", 200):
        print(r[r["n_afectados"] > 0].sort_values("pct", ascending=False)
              [["dataset", "problema", "variable", "n_afectados", "pct"]].to_string(index=False))
    print(f"\nGuardado en {SALIDA}/registro_limpieza_preliminar.csv")


if __name__ == "__main__":
    main()