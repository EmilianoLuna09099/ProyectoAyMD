import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graficas import (
    LLAVE_LIBRO, PIPELINE_DIR, asignar_tema, leer, leer_catalogo, mapa_norm,
)

COLS_ACERVO = ["MATRIZ", "CLASIFICACIÓN", "TÍTULO", "AUTOR",
               "NÚMERO ADQUISICIÓN", "CÓDIGO COLECCIÓN", "TIPO ÍTEM"]
COLS_PRESTAMOS = ["CATEGORÍA", "FECHA PRÉSTAMO", "FECHA VENCIMIENTO",
                  "FECHA DEVOLUCIÓN", "TÍTULO", "NÚMERO ADQUISICIÓN"]

MIN_CATEGORIA = 100
DIAS_PENDIENTE = 365
FECHA_LOTE_VENC = pd.Timestamp("2025-03-17")
FECHA_LOTE_INI = pd.Timestamp("2024-03-15")
FECHA_LOTE_FIN = pd.Timestamp("2024-03-17")


def _reg(registro, ds, regla, variable, n_afectados, total, decision, justificacion):
    registro.append({
        "dataset": ds,
        "regla": regla,
        "variable": variable,
        "n_afectados": int(n_afectados),
        "pct": round(100 * n_afectados / total, 3) if total else 0.0,
        "decision": decision,
        "justificacion": justificacion,
    })


def _limpiar_titulo(serie):
    limpio = serie.str.replace(r"[\s.,;:/]+$", "", regex=True)
    return limpio.str.replace(r"\s+", " ", regex=True).str.strip()


def limpiar_datos(acervo_ruta, prestamos_ruta, catalogo_ruta=None, salida=None,
                  fecha_corte=None):
    ruta_salida = Path(salida)
    ruta_salida.mkdir(parents=True, exist_ok=True)
    hoy = pd.Timestamp(fecha_corte).normalize() if fecha_corte else pd.Timestamp.today().normalize()
    registro = []

    ac = leer(acervo_ruta, COLS_ACERVO)
    pr = leer(prestamos_ruta, COLS_PRESTAMOS)
    cat = leer_catalogo(catalogo_ruta) if catalogo_ruta and Path(catalogo_ruta).exists() else None
    n_ac0, n_pr0 = len(ac), len(pr)

    # --- Acervo ---
    no_libros = ac["TIPO ÍTEM"] != "Libros"
    _reg(registro, "acervo", "filtrar TIPO ÍTEM = Libros", "TIPO ÍTEM",
         no_libros.sum(), n_ac0, "eliminar",
         "Revistas, Tesis, Tablets y Modem tienen 0 préstamos y concentran 100 % de vacíos en CLASIFICACIÓN/MATRIZ")
    ac = ac[~no_libros].copy()

    tit_vacio = ac["TÍTULO"].isna()
    if tit_vacio.any() and "AUTOR" in ac:
        ac.loc[tit_vacio, "TÍTULO"] = ac.loc[tit_vacio, "AUTOR"].fillna("Sin título")
    _reg(registro, "acervo", "recuperar título desplazado a AUTOR", "TÍTULO",
         tit_vacio.sum(), len(ac), "imputar desde AUTOR",
         "El único registro de Libros con título vacío contenía el título en la columna AUTOR")

    if "AUTOR" in ac:
        _reg(registro, "acervo", "descartar columna AUTOR", "AUTOR",
             ac["AUTOR"].isna().sum(), len(ac), "eliminar columna",
             "47.4 % de vacíos en catálogo crudo (24.7 % en Libros); descartada en E1")
        ac = ac.drop(columns=["AUTOR"])

    tit_antes = ac["TÍTULO"].copy()
    ac["TÍTULO"] = _limpiar_titulo(ac["TÍTULO"])
    n_tit_mod = int((tit_antes != ac["TÍTULO"]).sum())
    _reg(registro, "acervo", "limpiar puntuación final de catálogo (. , ; : /)", "TÍTULO",
         n_tit_mod, len(ac), "transformar",
         "Unifica variantes tipográficas de catálogo sin perder información semántica")

    clas_mala = ac["CLASIFICACIÓN"] == "QA.7676O63 D465"
    ac.loc[clas_mala, "CLASIFICACIÓN"] = "QA76.76 O63 D465"
    _reg(registro, "acervo", "corregir signatura LC mal formada", "CLASIFICACIÓN",
         clas_mala.sum(), len(ac), "corregir",
         "Punto desplazado en QA.7676O63 D465; corregido a formato LC estándar QA76.76 O63 D465")

    ac["_k"] = ac["NÚMERO ADQUISICIÓN"].str.lstrip("0")
    ac["num_adq"] = pd.to_numeric(ac["_k"], errors="coerce")
    ac["PREFIJO_LC"] = ac["CLASIFICACIÓN"].str.extract(r"^([A-Za-z]+)", expand=False).str.upper()
    ac["CLASE_LC"] = ac["CLASIFICACIÓN"].str.extract(r"^([A-Za-z])", expand=False).str.upper()
    ac["SUBCLASE_LC"] = ac["PREFIJO_LC"]
    if cat is not None:
        tema = asignar_tema(ac["CLASIFICACIÓN"], cat)
        sin_tema = tema.isna()
        _reg(registro, "acervo", "etiquetar ejemplares fuera de rangos Catalogo_LC", "TEMA",
             sin_tema.sum(), len(ac), "etiquetar como Sin tema LC",
             "Conserva los registros con formato LC válido cuyo rango no aparece en el catálogo")
        ac["TEMA"] = tema.fillna("Sin tema LC")
    else:
        ac["TEMA"] = ac["SUBCLASE_LC"].fillna("Sin tema LC")

    llave = [c for c in LLAVE_LIBRO if c in ac]
    clave_obra = pd.DataFrame({c: mapa_norm(ac[c]).fillna("") for c in llave}).agg("||".join, axis=1)
    obras_unicas = pd.Index(sorted(clave_obra.unique()))
    ac["id_obra"] = obras_unicas.get_indexer(clave_obra) + 1
    ac["total_copias_titulo"] = ac.groupby("id_obra")["_k"].transform("size")
    ac = ac.sort_values(["num_adq", "_k"], na_position="last").reset_index(drop=True)
    ac["sk_libro"] = np.arange(1, len(ac) + 1)

    # --- Préstamos ---
    dups = pr.duplicated()
    _reg(registro, "prestamos", "eliminar filas completamente duplicadas", "(todas)",
         dups.sum(), n_pr0, "eliminar",
         "Registros idénticos en todas las columnas; distorsionan el grano de Hecho_Prestamo")
    pr = pr[~dups].copy()

    f_pre = pd.to_datetime(pr["FECHA PRÉSTAMO"], errors="coerce")
    f_ven = pd.to_datetime(pr["FECHA VENCIMIENTO"], errors="coerce")
    f_dev = pd.to_datetime(pr["FECHA DEVOLUCIÓN"], errors="coerce")

    es_lote = (
        (pr["CATEGORÍA"] == "Investigador")
        & (f_ven == FECHA_LOTE_VENC)
        & (f_pre >= FECHA_LOTE_INI) & (f_pre <= FECHA_LOTE_FIN)
        & (f_dev == f_pre)
    )
    _reg(registro, "prestamos", "excluir lote masivo atípico 15-17 mar 2024", "CATEGORÍA + fechas",
         es_lote.sum(), len(pr), "eliminar",
         "Carga masiva en fin de semana (3,308 el domingo 17) con vencimiento 2025-03-17 y duración 0 días; 0 impacto en P1")
    pr = pr[~es_lote].copy()
    f_pre, f_ven, f_dev = f_pre[~es_lote], f_ven[~es_lote], f_dev[~es_lote]

    pr["es_prestamo_sala"] = pr["CATEGORÍA"] == "Préstamo en Sala"
    _reg(registro, "prestamos", "separar Préstamo en Sala con bandera", "es_prestamo_sala",
         pr["es_prestamo_sala"].sum(), len(pr), "conservar con bandera",
         "Registrado casi solo en 2023 pero cubre 2,560 ejemplares usados solo en sala; incluir en P2/P3 y filtrar en P4")

    conteo_cat = pr["CATEGORÍA"].value_counts()
    raras = conteo_cat[conteo_cat < MIN_CATEGORIA].index.tolist()
    es_rara = pr["CATEGORÍA"].isin(raras)
    pr.loc[es_rara, "CATEGORÍA"] = "Otros"
    _reg(registro, "prestamos", f"agrupar categorías con < {MIN_CATEGORIA} préstamos en Otros", "CATEGORÍA",
         es_rara.sum(), len(pr), "reagrupar",
         f"Agrupa {', '.join(sorted(raras))} sin perder préstamos reales ni romper pruebas chi2")

    venc_mal = f_ven.notna() & f_pre.notna() & (f_ven < f_pre)
    pr["vencimiento_inconsistente"] = venc_mal
    f_ven = f_ven.mask(venc_mal)
    _reg(registro, "prestamos", "anular FECHA VENCIMIENTO anterior al préstamo", "FECHA VENCIMIENTO",
         venc_mal.sum(), len(pr), "anular con indicador",
         "116 ocurren en Préstamo en Sala devueltos el mismo día; se anula vencimiento inválido conservando bandera")

    pr["FECHA PRÉSTAMO"] = f_pre.dt.strftime("%Y-%m-%d")
    pr["FECHA VENCIMIENTO"] = f_ven.dt.strftime("%Y-%m-%d")
    pr["FECHA DEVOLUCIÓN"] = f_dev.dt.strftime("%Y-%m-%d")
    pr["anio_prestamo"] = f_pre.dt.year.astype("Int64")
    pr["dias_prestamo"] = (f_dev - f_pre).dt.days
    pr["_k"] = pr["NÚMERO ADQUISICIÓN"].str.lstrip("0")

    sin_dev = f_dev.isna() & f_pre.notna()
    ultimo_pre = f_pre.groupby(pr["_k"]).transform("max")
    pr["candidato_p1"] = (
        sin_dev & f_ven.notna()
        & (f_ven < hoy - pd.Timedelta(days=DIAS_PENDIENTE))
        & (f_pre >= ultimo_pre)
    )
    _reg(registro, "prestamos", "conservar FECHA DEVOLUCIÓN vacía como cero estructural (P1)",
         "FECHA DEVOLUCIÓN", sin_dev.sum(), len(pr), "conservar",
         f"{int(pr['candidato_p1'].sum())} candidatos P1 vencidos > {DIAS_PENDIENTE} días; resto son préstamos vigentes")

    if "TÍTULO" in pr:
        pr["TÍTULO"] = _limpiar_titulo(pr["TÍTULO"])
    pr = pr.sort_values(["FECHA PRÉSTAMO", "_k", "FECHA DEVOLUCIÓN"], na_position="last").reset_index(drop=True)
    pr["sk_prestamo"] = np.arange(1, len(pr) + 1)

    # --- Cruce exacto por NÚMERO ADQUISICIÓN ---
    pr_dom = pr[~pr["es_prestamo_sala"]]
    pr_sal = pr[pr["es_prestamo_sala"]]
    ac["prestamos_domicilio"] = ac["_k"].map(pr_dom["_k"].value_counts()).fillna(0).astype(int)
    ac["prestamos_sala"] = ac["_k"].map(pr_sal["_k"].value_counts()).fillna(0).astype(int)
    ac["total_prestamos"] = ac["prestamos_domicilio"] + ac["prestamos_sala"]
    ac["fue_prestado"] = ac["total_prestamos"] > 0
    ac["es_candidato_p1"] = ac["_k"].isin(set(pr.loc[pr["candidato_p1"], "_k"]))
    ac["ultimo_anio_prestamo"] = ac["_k"].map(pr.groupby("_k")["anio_prestamo"].max()).astype("Int64")

    # --- Vista agregada por obra única (P2, P3, reducción y E3) ---
    med_dias = pr_dom.dropna(subset=["dias_prestamo"]).groupby("_k")["dias_prestamo"].median()
    ac["_med_dias_ej"] = ac["_k"].map(med_dias)
    anios_ej = pr_dom.groupby("_k")["anio_prestamo"].nunique()
    ac["_anios_ej"] = ac["_k"].map(anios_ej).fillna(0).astype(int)
    for y in (2022, 2023, 2024, 2025):
        cy = pr_dom.loc[pr_dom["anio_prestamo"] == y, "_k"].value_counts()
        ac[f"prest_{y}"] = ac["_k"].map(cy).fillna(0).astype(int)

    obras = (
        ac.groupby("id_obra", as_index=False)
        .agg(
            titulo=("TÍTULO", "first"),
            clasificacion=("CLASIFICACIÓN", "first"),
            clase_lc=("CLASE_LC", "first"),
            subclase_lc=("SUBCLASE_LC", "first"),
            tema_lc=("TEMA", "first"),
            codigo_coleccion=("CÓDIGO COLECCIÓN", "first"),
            num_copias=("_k", "size"),
            num_adq_min=("num_adq", "min"),
            num_adq_max=("num_adq", "max"),
            prestamos_domicilio=("prestamos_domicilio", "sum"),
            prestamos_sala=("prestamos_sala", "sum"),
            total_prestamos=("total_prestamos", "sum"),
            tiene_candidato_p1=("es_candidato_p1", "any"),
            dias_prestamo_mediana=("_med_dias_ej", "median"),
            anios_activos=("_anios_ej", "max"),
            prest_2022=("prest_2022", "sum"),
            prest_2023=("prest_2023", "sum"),
            prest_2024=("prest_2024", "sum"),
            prest_2025=("prest_2025", "sum"),
        )
    )
    obras["fue_prestado"] = obras["total_prestamos"] > 0
    obras["solo_prestamo_sala"] = (obras["prestamos_sala"] > 0) & (obras["prestamos_domicilio"] == 0)
    obras["prest_por_copia"] = (obras["total_prestamos"] / obras["num_copias"]).round(4)

    # --- Validaciones automáticas (asserts) ---
    assert ac["NÚMERO ADQUISICIÓN"].notna().all() and ac["_k"].is_unique, "NÚMERO ADQUISICIÓN no es único en libros_limpio"
    assert ac["TÍTULO"].notna().all() and ac["CLASIFICACIÓN"].notna().all(), "Faltantes inesperados en libros_limpio"
    assert pr["sk_prestamo"].notna().all() and pr["sk_prestamo"].is_unique, "sk_prestamo no es único"
    assert set(pr["_k"]).issubset(set(ac["_k"])), "Existen préstamos huérfanos sin ejemplar en libros_limpio"
    assert (pr["dias_prestamo"].dropna() >= 0).all(), "Existen duraciones de préstamo negativas"
    assert int(ac["total_prestamos"].sum()) == len(pr), "Inconsistencia de suma entre libros_limpio y prestamos_limpio"
    assert int(obras["total_prestamos"].sum()) == len(pr), "Inconsistencia de suma entre obras_limpio y prestamos_limpio"

    ac_out = ac.drop(columns=["_k", "_med_dias_ej", "_anios_ej", "prest_2022", "prest_2023", "prest_2024", "prest_2025"])
    pr_out = pr.drop(columns=["_k"])
    pr_dom_out = pr_out[~pr_out["es_prestamo_sala"]]
    reg_df = pd.DataFrame(registro)

    ac_out.to_csv(ruta_salida / "libros_limpio.csv", index=False)
    pr_out.to_csv(ruta_salida / "prestamos_limpio.csv", index=False)
    pr_dom_out.to_csv(ruta_salida / "prestamos_domicilio_limpio.csv", index=False)
    obras.to_csv(ruta_salida / "obras_limpio.csv", index=False)
    reg_df.to_csv(ruta_salida / "registro_limpieza.csv", index=False)

    print(f"Limpieza completada en {ruta_salida}/")
    print(f"  libros_limpio: {len(ac_out):,} ejemplares | obras_limpio: {len(obras):,} títulos únicos")
    print(f"  prestamos_limpio: {len(pr_out):,} ({len(pr_dom_out):,} domicilio + {int(pr_out['es_prestamo_sala'].sum()):,} sala)")
    print(f"  candidatos P1 (> {DIAS_PENDIENTE} d sin devolución): {int(pr_out['candidato_p1'].sum()):,}")
    return ac_out, pr_out, obras, reg_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acervo", default=str(PIPELINE_DIR / "data" / "Libros_Completos.csv"))
    ap.add_argument("--prestamos", default=str(PIPELINE_DIR / "data" / "Prestamo_Desde_2020.csv"))
    ap.add_argument("--catalogo", default=str(PIPELINE_DIR / "data" / "Catalogo_LC.csv"))
    ap.add_argument("--salida", default=str(PIPELINE_DIR / "salida_eda" / "limpio"))
    a = ap.parse_args()
    limpiar_datos(a.acervo, a.prestamos, a.catalogo, a.salida)


if __name__ == "__main__":
    main()
