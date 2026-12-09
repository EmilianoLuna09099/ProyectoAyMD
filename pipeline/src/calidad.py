import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graficas import (
    LLAVE_LIBRO, PIPELINE_DIR, asignar_tema, gini, leer,
    leer_catalogo, mapa_norm, normalizar_columnas,
)

COLS_ACERVO = ["MATRIZ", "CLASIFICACIÓN", "TÍTULO", "AUTOR",
               "NÚMERO ADQUISICIÓN", "CÓDIGO COLECCIÓN", "TIPO ÍTEM"]
COLS_PRESTAMOS = ["CATEGORÍA", "FECHA PRÉSTAMO", "FECHA VENCIMIENTO",
                  "FECHA DEVOLUCIÓN", "TÍTULO", "NÚMERO ADQUISICIÓN"]

FECHA_MIN = pd.Timestamp("1990-01-01")
REGEX_LC = r"^[A-Z]{1,3}\s?\d{1,4}(\.\d+)?"
REGEX_CTRL = r"[\x00-\x1f]"
DIAS_PENDIENTE = 365


def _reg(registro, ds, cat, problema, col, n, total, nota=""):
    registro.append({
        "dataset": ds, "categoria": cat, "problema": problema, "variable": col,
        "n_afectados": int(n), "pct": round(100 * n / total, 3) if total else np.nan,
        "nota": nota, "decision": "(pendiente)", "justificacion": "",
    })


def _guardar(df, salida, nombre, mostrar=8):
    if salida is not None:
        salida.mkdir(parents=True, exist_ok=True)
        df.to_csv(salida / f"{nombre}.csv", index=False)
    print(f"\n-- {nombre} ({len(df)} filas) --")
    if mostrar and len(df):
        print(df.head(mostrar).to_string(index=False))


def _variantes(df, col, ds, registro, salida):
    tmp = pd.DataFrame({"original": df[col], "norm": mapa_norm(df[col])}).dropna().drop_duplicates()
    g = tmp.groupby("norm")["original"].agg(
        n_formas="nunique", ejemplos=lambda x: " || ".join(sorted(x)[:4]))
    g = g[g["n_formas"] > 1].sort_values("n_formas", ascending=False)
    _reg(registro, ds, "inconsistencias", "variantes de escritura del mismo texto", col,
         (g["n_formas"] - 1).sum(), tmp["original"].nunique(),
         nota=f"{len(g)} textos con más de una forma")
    _guardar(g.reset_index(), salida, f"{ds}_variantes_{col.lower().replace(' ', '_')}", mostrar=8)


def _contar_ctrl(df):
    return sum(int(df[c].astype("string").str.contains(REGEX_CTRL, regex=True, na=False).sum())
               for c in df.columns)


def auditar_acervo(df, catalogo=None, salida=None):
    df = normalizar_columnas(df.copy())
    registro, ds, n = [], "acervo", len(df)
    print(f"\n{'=' * 70}\nACERVO: {n:,} ejemplares\n{'=' * 70}")

    # Faltantes y patrones
    for c in df.columns:
        nota = "descartada en E1" if c == "AUTOR" else ""
        _reg(registro, ds, "faltantes", "valor vacío", c, df[c].isna().sum(), n, nota)

    p = pd.Series("", index=df.index)
    for c in df.columns:
        p = p.where(~df[c].isna(), p + c + "; ")
    patron = (p.replace("", "(completo)").value_counts()
              .rename_axis("columnas_vacias").reset_index(name="filas"))
    patron["pct"] = (100 * patron["filas"] / n).round(3)
    _guardar(patron, salida, "acervo_patrones_faltantes", mostrar=10)

    for grp, corto in (("CÓDIGO COLECCIÓN", "coleccion"), ("TIPO ÍTEM", "tipo_item")):
        if grp in df:
            por_g = (df.drop(columns=grp).isna().astype(float).mul(100)
                     .groupby(df[grp], dropna=False).mean().round(2))
            por_g["n"] = df.groupby(grp, dropna=False).size()
            _guardar(por_g.sort_values("n", ascending=False).reset_index().head(30),
                     salida, f"acervo_faltantes_por_{corto}", mostrar=8)

    if "NÚMERO ADQUISICIÓN" in df:
        num = pd.to_numeric(df["NÚMERO ADQUISICIÓN"], errors="coerce")
        if num.notna().sum() > 20:
            bloque = pd.qcut(num.rank(method="first"), 10, labels=False) + 1
            pb = df.isna().astype(float).mul(100).groupby(bloque).mean().round(2)
            pb.index.name = "decil_adquisicion"
            _guardar(pb.reset_index(), salida, "acervo_faltantes_por_decil_adquisicion", mostrar=10)

    # Identificadores y duplicados
    for c in ("MATRIZ", "NÚMERO ADQUISICIÓN"):
        if c in df:
            s = df[c].dropna()
            _reg(registro, ds, "duplicados", "identificador repetido", c, s.duplicated().sum(), n)
            _reg(registro, ds, "tipos_rangos", "identificador no numérico", c,
                 (~s.str.fullmatch(r"\d+")).sum(), n)

    if "NÚMERO ADQUISICIÓN" in df:
        num = pd.to_numeric(df["NÚMERO ADQUISICIÓN"], errors="coerce").dropna().astype("int64")
        if len(num):
            huecos = int((num.max() - num.min() + 1) - num.nunique())
            _reg(registro, ds, "tipos_rangos", "huecos en numeración de adquisición",
                 "NÚMERO ADQUISICIÓN", huecos, int(num.max() - num.min() + 1),
                 nota=f"rango {num.min()}–{num.max()}")

    _reg(registro, ds, "duplicados", "fila completa duplicada", "(todas)", df.duplicated().sum(), n)

    llave = [c for c in LLAVE_LIBRO if c in df]
    dn = df.copy()
    for c in llave:
        dn[c] = mapa_norm(dn[c])
    cr = df.groupby(llave, dropna=False).size()
    no = dn.groupby(llave, dropna=False).size()
    _reg(registro, ds, "duplicados", "ejemplares por obra (llave cruda sin AUTOR)",
         "LLAVE_LIBRO", n - len(cr), n, nota=f"{len(cr):,} obras")
    _reg(registro, ds, "duplicados", "ejemplares por obra (llave normalizada sin AUTOR)",
         "LLAVE_LIBRO", n - len(no), n, nota=f"{len(no):,} obras")
    _guardar(pd.DataFrame({
        "concepto": ["ejemplares", "libros (llave cruda)", "libros (llave normalizada)",
                     "libros extra unidos por normalizar"],
        "valor": [n, len(cr), len(no), len(cr) - len(no)],
    }), salida, "acervo_colapso", mostrar=6)

    q1, q3 = no.quantile([0.25, 0.75])
    lim_copias = q3 + 1.5 * (q3 - q1)
    _reg(registro, ds, "atipicos", "obras con copias atípicas altas (IQR)", "copias_por_libro",
         (no > lim_copias).sum(), len(no), nota=f"límite={lim_copias:.1f}, máx={int(no.max())}")

    copias = no.value_counts().sort_index().rename_axis("copias").reset_index(name="n_libros")
    copias["pct_libros"] = (100 * copias["n_libros"] / len(no)).round(3)
    copias["ejemplares"] = copias["copias"] * copias["n_libros"]
    copias["pct_ejemplares"] = (100 * copias["ejemplares"] / n).round(3)
    _guardar(copias, salida, "acervo_distribucion_copias", mostrar=10)
    _guardar(pd.Series({
        "libros": len(no), "copias_media": no.mean(), "copias_mediana": no.median(),
        "copias_max": no.max(), "pct_libros_con_1_copia": 100 * (no == 1).mean(),
        "gini_copias_por_libro": gini(no.values),
    }, name="valor").round(4).rename_axis("medida").reset_index(), salida, "acervo_resumen_copias", mostrar=10)
    _guardar(no.sort_values(ascending=False).head(15).reset_index(name="copias"),
             salida, "acervo_libros_mas_copias", mostrar=5)

    # Texto, categorías y caracteres de control
    if "TÍTULO" in df:
        _variantes(df, "TÍTULO", ds, registro, salida)
        _reg(registro, ds, "inconsistencias", "puntuación final de catálogo (. , / : ;)",
             "TÍTULO", df["TÍTULO"].str.contains(r"[.,;:/]$", na=False).sum(), df["TÍTULO"].notna().sum())

    for c, corto in (("CÓDIGO COLECCIÓN", "coleccion"), ("TIPO ÍTEM", "tipo")):
        if c in df:
            t = df[c].value_counts(dropna=False).rename_axis(c).reset_index(name="n")
            _guardar(t, salida, f"acervo_catalogo_{corto}", mostrar=10)
            _reg(registro, ds, "inconsistencias", "categorías con variantes de escritura",
                 c, df[c].nunique() - mapa_norm(df[c]).nunique(), df[c].nunique())

    _reg(registro, ds, "tipos_rangos", "celdas con caracteres de control", "(todas)", _contar_ctrl(df), n)

    # Formato LC y cruce con Catalogo_LC
    if "CLASIFICACIÓN" in df:
        clas = df["CLASIFICACIÓN"].dropna()
        mala = clas[~clas.str.upper().str.match(REGEX_LC)]
        _reg(registro, ds, "tipos_rangos", "clasificación sin formato LC", "CLASIFICACIÓN", len(mala), len(clas))
        _guardar(mala.value_counts().head(50).rename_axis("clasificacion_invalida").reset_index(name="n"),
                 salida, "acervo_clasificacion_invalida", mostrar=8)

        if catalogo is not None:
            tema = asignar_tema(df["CLASIFICACIÓN"], catalogo)
            con_lc = df["CLASIFICACIÓN"].fillna("").str.upper().str.match(REGEX_LC)
            sin_total = tema.isna()
            sin_con_lc = con_lc & tema.isna()
            _reg(registro, ds, "llaves", "ejemplares sin tema en Catalogo_LC (total)",
                 "CLASIFICACIÓN -> Catalogo_LC", sin_total.sum(), n,
                 nota=f"cobertura={100 * (~sin_total).mean():.2f}%")
            _reg(registro, ds, "llaves", "formato LC válido fuera de rangos de Catalogo_LC",
                 "CLASIFICACIÓN -> Catalogo_LC", sin_con_lc.sum(), int(con_lc.sum()))
            ej_sin = (df.loc[sin_con_lc, ["CLASIFICACIÓN", "TIPO ÍTEM", "CÓDIGO COLECCIÓN"]]
                      .assign(prefijo=lambda d: d["CLASIFICACIÓN"].str.extract(r"^([A-Za-z]+)", expand=False).str.upper())
                      .value_counts(["prefijo", "CLASIFICACIÓN", "TIPO ÍTEM"]).head(50).reset_index(name="n"))
            _guardar(ej_sin, salida, "acervo_sin_tema_lc", mostrar=10)

    return registro


def auditar_prestamos(df, acervo=None, salida=None):
    df = normalizar_columnas(df.copy())
    if acervo is not None:
        acervo = normalizar_columnas(acervo)
    registro, ds, n = [], "prestamos", len(df)
    hoy = pd.Timestamp.today().normalize()
    print(f"\n{'=' * 70}\nPRÉSTAMOS: {n:,} registros\n{'=' * 70}")

    for c in df.columns:
        nota = "cero estructural (no devuelto, P1)" if c == "FECHA DEVOLUCIÓN" else ""
        _reg(registro, ds, "faltantes", "valor vacío", c, df[c].isna().sum(), n, nota)

    # Duplicados y colisiones de grano DW
    _reg(registro, ds, "duplicados", "fila completa duplicada", "(todas)", df.duplicated().sum(), n)
    clave_dia = [c for c in ("NÚMERO ADQUISICIÓN", "FECHA PRÉSTAMO") if c in df]
    if len(clave_dia) == 2:
        _reg(registro, ds, "duplicados", "mismo ejemplar y mismo día (casi-duplicado)",
             " + ".join(clave_dia), df.duplicated(subset=clave_dia).sum(), n)

    clave_grano = [c for c in ("NÚMERO ADQUISICIÓN", "FECHA PRÉSTAMO", "FECHA DEVOLUCIÓN") if c in df]
    if len(clave_grano) == 3:
        dup_grano = int(df.duplicated(subset=clave_grano).sum())
        _reg(registro, ds, "duplicados", "colisión en grano de Hecho_Prestamo",
             " + ".join(clave_grano), dup_grano, n, nota="evaluar sk_prestamo o deduplicar")
        if dup_grano > 0:
            _guardar(df[df.duplicated(subset=clave_grano, keep=False)].sort_values(clave_grano).head(40),
                     salida, "prestamos_colisiones_grano_dw", mostrar=8)

    # Fechas y atípicos
    fechas = [c for c in ("FECHA PRÉSTAMO", "FECHA VENCIMIENTO", "FECHA DEVOLUCIÓN") if c in df]
    f = {c: pd.to_datetime(df[c], errors="coerce") for c in fechas}
    for c in fechas:
        _reg(registro, ds, "tipos_rangos", "texto no interpretable como fecha", c,
             (df[c].notna() & f[c].isna()).sum(), n)
        _reg(registro, ds, "tipos_rangos", "fecha en el futuro", c, (f[c] > hoy).sum(), n)
        _reg(registro, ds, "tipos_rangos", f"fecha anterior a {FECHA_MIN:%Y}", c, (f[c] < FECHA_MIN).sum(), n)
        if f[c].notna().any():
            print(f"  rango {c}: {f[c].min():%Y-%m-%d} a {f[c].max():%Y-%m-%d}")

    p, v, d = f.get("FECHA PRÉSTAMO"), f.get("FECHA VENCIMIENTO"), f.get("FECHA DEVOLUCIÓN")
    if p is not None and d is not None:
        _reg(registro, ds, "tipos_rangos", "devolución anterior al préstamo", "FECHA DEVOLUCIÓN", (d < p).sum(), n)
    if p is not None and v is not None:
        _reg(registro, ds, "tipos_rangos", "vencimiento anterior al préstamo", "FECHA VENCIMIENTO", (v < p).sum(), n)
    if d is not None and v is not None:
        sin_dev = d.isna()
        viejos = sin_dev & (v < hoy - pd.Timedelta(days=DIAS_PENDIENTE))
        _reg(registro, ds, "faltantes", "sin devolución registrada", "FECHA DEVOLUCIÓN", sin_dev.sum(), n)
        _reg(registro, ds, "faltantes", f"sin devolución y vencido > {DIAS_PENDIENTE} días",
             "FECHA DEVOLUCIÓN", viejos.sum(), n, nota="candidatos P1")

    if p is not None and d is not None:
        dias = (d - p).dt.days.dropna()
        if len(dias):
            _reg(registro, ds, "tipos_rangos", "duración negativa", "días de préstamo", (dias < 0).sum(), len(dias))
            _reg(registro, ds, "atipicos", "duración igual a 0 días (mismo día / sala)",
                 "días de préstamo", (dias == 0).sum(), len(dias))
            q1, q3 = dias.quantile([0.25, 0.75])
            lim = q3 + 1.5 * (q3 - q1)
            _reg(registro, ds, "atipicos", "duración atípica alta (IQR)", "días de préstamo",
                 (dias > lim).sum(), len(dias), nota=f"límite={lim:.0f} d, máx={dias.max():.0f} d")
            mad = (dias - dias.median()).abs().median()
            if mad > 0:
                z = 0.6745 * (dias - dias.median()) / mad
                _reg(registro, ds, "atipicos", "duración atípica (z robusto > 3.5)",
                     "días de préstamo", (z.abs() > 3.5).sum(), len(dias))

    if "CATEGORÍA" in df:
        t = df["CATEGORÍA"].value_counts(dropna=False).rename_axis("CATEGORÍA").reset_index(name="n")
        _guardar(t, salida, "prestamos_catalogo_categoria", mostrar=15)
        _reg(registro, ds, "inconsistencias", "categorías con variantes de escritura",
             "CATEGORÍA", df["CATEGORÍA"].nunique() - mapa_norm(df["CATEGORÍA"]).nunique(), df["CATEGORÍA"].nunique())

    _reg(registro, ds, "tipos_rangos", "celdas con caracteres de control", "(todas)", _contar_ctrl(df), n)

    if p is not None:
        anio = p.dt.year
        por_anio = df.isna().astype(float).mul(100).groupby(anio).mean().round(2)
        por_anio["n"] = df.groupby(anio).size()
        por_anio.index.name = "año_préstamo"
        _guardar(por_anio.reset_index(), salida, "prestamos_faltantes_por_anio", mostrar=15)

    # Cruce con acervo
    if acervo is not None and "NÚMERO ADQUISICIÓN" in df and "NÚMERO ADQUISICIÓN" in acervo:
        ref = set(acervo["NÚMERO ADQUISICIÓN"].dropna().str.lstrip("0"))
        pa = df["NÚMERO ADQUISICIÓN"]
        sin_par = pa.notna() & ~pa.str.lstrip("0").isin(ref)
        _reg(registro, ds, "llaves", "préstamo sin ejemplar en el acervo",
             "NÚMERO ADQUISICIÓN", sin_par.sum(), pa.notna().sum())
        dup_ref = acervo["NÚMERO ADQUISICIÓN"].dropna().str.lstrip("0").duplicated().sum()
        _reg(registro, ds, "llaves", "NÚMERO ADQUISICIÓN repetido en el acervo",
             "NÚMERO ADQUISICIÓN", dup_ref, len(acervo))

    return registro


def auditar_calidad(acervo=None, prestamos=None, catalogo=None, salida=None):
    registro = []
    if acervo is not None:
        registro.extend(auditar_acervo(acervo, catalogo=catalogo, salida=salida))
    if prestamos is not None:
        registro.extend(auditar_prestamos(prestamos, acervo=acervo, salida=salida))
    res = pd.DataFrame(registro)
    if salida is not None and not res.empty:
        salida.mkdir(parents=True, exist_ok=True)
        res.to_csv(salida / "registro_limpieza_preliminar.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acervo", default=str(PIPELINE_DIR / "data" / "Libros_Completos.csv"))
    ap.add_argument("--prestamos", default=str(PIPELINE_DIR / "data" / "Prestamo_Desde_2020.csv"))
    ap.add_argument("--catalogo", default=str(PIPELINE_DIR / "data" / "Catalogo_LC.csv"))
    ap.add_argument("--salida", default=str(PIPELINE_DIR / "salida_eda" / "calidad"))
    a = ap.parse_args()

    salida = Path(a.salida)
    acervo = leer(a.acervo, COLS_ACERVO) if Path(a.acervo).exists() else None
    prestamos = leer(a.prestamos, COLS_PRESTAMOS) if Path(a.prestamos).exists() else None
    cat = None
    if a.catalogo and Path(a.catalogo).exists():
        try:
            cat = leer_catalogo(a.catalogo)
        except (FileNotFoundError, KeyError) as e:
            print("[catálogo omitido]", e)

    if acervo is None and prestamos is None:
        print("No se encontró ningún archivo. Revisa --acervo y --prestamos.")
        return

    r = auditar_calidad(acervo=acervo, prestamos=prestamos, catalogo=cat, salida=salida)
    print(f"\n{'=' * 70}\nREGISTRO PRELIMINAR (problemas con n_afectados > 0)\n{'=' * 70}")
    with pd.option_context("display.max_colwidth", 70, "display.width", 200, "display.max_rows", 100):
        print(r[r["n_afectados"] > 0]
              .sort_values(["dataset", "categoria", "pct"], ascending=[True, True, False])
              [["dataset", "categoria", "problema", "variable", "n_afectados", "pct"]]
              .to_string(index=False))
    print(f"\nGuardado en {salida}/registro_limpieza_preliminar.csv")


if __name__ == "__main__":
    main()
