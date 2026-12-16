import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_DIR = Path(__file__).resolve().parent.parent
COLUMNAS_REQUERIDAS = [
    "codigo_coleccion",
    "num_copias",
    "num_adq_min",
    "prestamos_domicilio",
    "prestamos_sala",
]
NIVELES_LC = ["clase_lc", "subclase_lc", "tema_lc"]


def _etiquetas_cortes(cortes):
    limites = [0, *cortes]
    etiquetas = [
        str(hi) if hi == lo + 1 else f"{lo + 1}-{hi}"
        for lo, hi in zip(limites[:-1], limites[1:])
    ]
    return etiquetas + [f"{cortes[-1] + 1}+"]


def crear_transacciones_reglas(
    df_obras,
    nivel_lc="subclase_lc",
    cortes_copias=(1, 2, 5),
    n_grupos_antiguedad=5,
    umbral_uso_alto=None,
    uso_por_copia=True,
):
    requeridas = [*COLUMNAS_REQUERIDAS, nivel_lc]
    faltan = [c for c in requeridas if c not in df_obras.columns]
    if faltan:
        raise ValueError(f"Al archivo de obras le faltan columnas: {faltan}")

    df = df_obras.copy()
    if "id_obra" in df.columns:
        df = df.set_index("id_obra")

    df["Tema"] = df[nivel_lc].astype("string").str.strip().replace("", pd.NA)
    df["Coleccion"] = df["codigo_coleccion"].astype("string").str.strip().replace("", pd.NA)

    copias = pd.to_numeric(df["num_copias"], errors="coerce")
    df["Copias"] = pd.cut(
        copias,
        bins=[0, *cortes_copias, np.inf],
        labels=_etiquetas_cortes(cortes_copias),
    ).astype("string")

    adq = pd.to_numeric(df["num_adq_min"], errors="coerce")
    df["Antiguedad"] = pd.qcut(
        adq.rank(method="first"),
        n_grupos_antiguedad,
        labels=[f"Q{i}" for i in range(1, n_grupos_antiguedad + 1)],
    ).astype("string")

    dom = pd.to_numeric(df["prestamos_domicilio"], errors="coerce").fillna(0)
    sala = pd.to_numeric(df["prestamos_sala"], errors="coerce").fillna(0)
    intensidad = dom / copias if uso_por_copia else dom
    if umbral_uso_alto is None:
        umbral_uso_alto = float(intensidad[dom > 0].median())
    df["intensidad_uso"] = intensidad
    df["Uso"] = np.select(
        [(dom == 0) & (sala == 0), (dom == 0) & (sala > 0), intensidad > umbral_uso_alto],
        ["Sin_prestamo", "Solo_sala", "Domicilio_alto"],
        default="Domicilio_bajo",
    )
    df["Uso"] = pd.Series(df["Uso"], index=df.index).astype("string")

    df.attrs["umbral_uso_alto"] = umbral_uso_alto
    columnas = ["Tema", "Coleccion", "Copias", "Antiguedad", "Uso"]
    auxiliares = ["num_copias", "prestamos_domicilio", "prestamos_sala", "intensidad_uso"]
    return df[columnas + auxiliares]


def _columnas_items(df, nivel_lc):
    prefijos = {
        "Tema": nivel_lc.replace("_lc", "").upper(),
        "Coleccion": "COLECCION",
        "Copias": "COPIAS",
        "Antiguedad": "ANTIGUEDAD",
        "Uso": "USO",
    }
    return {c: p for c, p in prefijos.items() if c in df.columns}


def agregar_columnas_items(df_transa, nivel_lc="subclase_lc", prefijo_col="item_"):
    df_out = df_transa.copy()
    for col, pref in _columnas_items(df_out, nivel_lc).items():
        col_item = f"{prefijo_col}{col}"
        df_out[col_item] = (pref + "=" + df_out[col].astype("string")).where(df_out[col].notna())
    return df_out


def guardar_input_reglas(
    df_transa,
    ruta_salida=PIPELINE_DIR / "salida_eda" / "reglas" / "transacciones.csv",
):
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    df_transa.to_csv(ruta_salida, index=True)
    print(f"Dataset guardado: {ruta_salida} ({len(df_transa):,} transacciones)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--obras",
        default=str(PIPELINE_DIR / "salida_eda" / "limpio" / "obras_limpio.csv"),
    )
    ap.add_argument(
        "--salida",
        default=str(PIPELINE_DIR / "salida_eda" / "reglas" / "transacciones.csv"),
    )
    ap.add_argument("--nivel-lc", default="subclase_lc", choices=NIVELES_LC)
    ap.add_argument("--umbral-uso-alto", type=float, default=None)
    a = ap.parse_args()

    obras = pd.read_csv(a.obras)
    transa = crear_transacciones_reglas(
        obras,
        nivel_lc=a.nivel_lc,
        umbral_uso_alto=a.umbral_uso_alto,
    )
    transa = agregar_columnas_items(transa, a.nivel_lc)
    guardar_input_reglas(transa, a.salida)


if __name__ == "__main__":
    main()
