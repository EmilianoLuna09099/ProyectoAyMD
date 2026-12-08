
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from heterogeneidad import medidas_categoricas
from heterogeneidad import descr_numerica

BASE_DIR = Path(__file__).resolve().parent.parent

ENCODING = "utf-8-sig"        
SALIDA = Path("salida_eda")
TOP_K = 20                      
SALT = os.environ.get("EDA_SALT", "cambiar-esta-sal") 

CONFIG = {
    "acervo": {
        "ruta": BASE_DIR / "data" / "Todos los libros del acervo de la Biblioteca - ColeccionesBibliotecaL7F.csv",
        "omitir": [],                               
        "solo_calidad": ["MATRIZ", "NÚMERO ADQUISICIÓN"],  
        "pseudonimizar": [],
    },
    "prestamos": {
        "ruta": BASE_DIR / "data" / "Préstamos desde 2020 - 2026.csv",
        "omitir": ["NOMBRE"],                           
        "solo_calidad": ["NÚMERO ADQUISICIÓN"],
        "pseudonimizar": ["CREDENCIAL", "NÚMERO CUENTA"], 
        "fechas": ["FECHA PRÉSTAMO", "FECHA VENCIMIENTO", "FECHA DEVOLUCIÓN"],
    },
}

def cargar(cfg):
    omitir = set(cfg["omitir"])
    df = pd.read_csv(cfg["ruta"], dtype=str, keep_default_na=False,
                     usecols=lambda c: c not in omitir, encoding=ENCODING)
    df = df.apply(lambda s: s.str.strip()).replace("", pd.NA)
    return df


def pseudonimizar(df, cols):
    for c in cols:
        mapa = {v: hashlib.sha256((SALT + v).encode()).hexdigest()[:10]
                for v in df[c].dropna().unique()}
        df[c] = df[c].map(mapa)
    return df


def derivadas(nombre, df):
    cat, num, extra_calidad = [], [], {}
    if nombre == "acervo":

        df["CLASE_LC"] = df["CLASIFICACIÓN"].str.extract(r"^([A-Za-z])", expand=False).str.upper()
        df["SUBCLASE_LC"] = df["CLASIFICACIÓN"].str.extract(r"^([A-Za-z]+)", expand=False).str.upper()
        cat = ["CLASE_LC", "SUBCLASE_LC"]
    
    
    if nombre == "prestamos":
        dt = {}
        for c in CONFIG[nombre]["fechas"]:
            dt[c] = pd.to_datetime(df[c], errors="coerce")
            # fechas presentes pero que no se pudieron leer
            extra_calidad[f"{c}: texto no interpretable como fecha"] = int(
                (df[c].notna() & dt[c].isna()).sum())
        p, v, d = dt["FECHA PRÉSTAMO"], dt["FECHA VENCIMIENTO"], dt["FECHA DEVOLUCIÓN"]
        df["AÑO_PRÉSTAMO"] = p.dt.year.astype("string")
        df["AÑO_MES_PRÉSTAMO"] = p.dt.strftime("%Y-%m")
        df["DEVUELTO"] = np.where(df["FECHA DEVOLUCIÓN"].isna(), "No", "Sí")
        df["DIAS_PLAZO"] = (v - p).dt.days
        df["DIAS_PRESTAMO_REAL"] = (d - p).dt.days
        cat = ["AÑO_PRÉSTAMO", "AÑO_MES_PRÉSTAMO", "DEVUELTO"]
        num = ["DIAS_PLAZO", "DIAS_PRESTAMO_REAL"]
        # fechas imposibles (orden incoherente)
        extra_calidad["devolución anterior al préstamo"] = int((d < p).sum())

        extra_calidad["vencimiento anterior al préstamo"] = int((v < p).sum())
    return df, cat, num, extra_calidad



def analizar(nombre, cfg):
    
    df = cargar(cfg)
    df = pseudonimizar(df, cfg["pseudonimizar"])
    originales = list(df.columns)
    n = len(df)

    vacios = df[originales].isna().sum()
    faltantes = pd.DataFrame({"columna": vacios.index, "vacios": vacios.values,
                              "pct_vacios": (100 * vacios.values / n).round(2)})

    calidad = {"filas": n, "filas_completamente_duplicadas": int(df.duplicated().sum())}
    for c in cfg["solo_calidad"]:
        s = df[c].dropna()
        calidad[f"{c}: valores_unicos"] = int(s.nunique())
        calidad[f"{c}: repetidos"] = int(s.duplicated().sum())
        calidad[f"{c}: % solo digitos"] = round(100 * s.str.fullmatch(r"\d+").mean(), 2)

    df, cat_der, num_der, extra = derivadas(nombre, df)
    calidad.update(extra)
    calidad = pd.Series(calidad, name="valor")


    excluir = set(cfg["solo_calidad"]) | set(cfg.get("fechas", []))
    cat_cols = [c for c in originales if c not in excluir] + cat_der
    SALIDA.mkdir(exist_ok=True)
    filas = []
    for c in cat_cols:
        vc, m = medidas_categoricas(df[c])
        if not m:
            continue
        filas.append({"variable": c, **m})
        vc.head(TOP_K).rename_axis("categoria").reset_index(name="frecuencia").assign(
            proporcion=lambda t: (t["frecuencia"] / m["n_no_vacios"]).round(5)
        ).to_csv(SALIDA / f"frecuencias_{nombre}_{c}.csv", index=False)
    resumen = pd.DataFrame(filas)
    print("\n-- Resumen por variable categorica --")
    print(resumen.round(4).to_string(index=False))

    numericas = pd.DataFrame({c: descr_numerica(df[c]) for c in num_der}).T
    if not numericas.empty:
        print("\n-- Numericas derivadas --")
        print(numericas.round(3).to_string())

    faltantes.to_csv(SALIDA / f"faltantes_{nombre}.csv", index=False)
    calidad.to_csv(SALIDA / f"calidad_{nombre}.csv")
    resumen.to_csv(SALIDA / f"resumen_categoricas_{nombre}.csv", index=False)
    if not numericas.empty:
        numericas.to_csv(SALIDA / f"numericas_{nombre}.csv")
    return df


if __name__ == "__main__":
    SALIDA.mkdir(exist_ok=True)
    for nombre, cfg in CONFIG.items():
        if Path(cfg["ruta"]).exists():
            analizar(nombre, cfg)
        else:
            print(f"[omitido] No existe {cfg['ruta']}")
    print(f"\nResultados guardados en {SALIDA}/")