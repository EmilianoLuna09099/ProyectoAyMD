import argparse
import re
import unicodedata
from pathlib import Path

import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from graficas import PIPELINE_DIR

def limpiar_datos(acervo=None, prestamos=None, salida=None):
    #sys.path.append("../..")

    if acervo is None or prestamos is None or salida is None:
        raise ValueError("Debes proporcionar las rutas de acervo, prestamos y salida.")

    ruta_salida = Path(salida)
    ruta_salida.mkdir(parents=True, exist_ok=True)

    df_acervo = pd.read_csv(acervo)
    df_prestamos = pd.read_csv(prestamos)

    columnas_libro = ["CLASIFICACIÓN","TÍTULO"]

    df_acervo["NÚMERO ADQUISICIÓN"] = df_acervo["NÚMERO ADQUISICIÓN"].astype(str).str.strip()
    df_prestamos["NÚMERO ADQUISICIÓN"] = df_prestamos["NÚMERO ADQUISICIÓN"].astype(str).str.strip()


    sinTabletModel = df_acervo[df_acervo["TÍTULO"] == "Dispositivo electrónico"].index
    df_acervo = df_acervo.drop(sinTabletModel)

    conteo_por_adq = df_prestamos["NÚMERO ADQUISICIÓN"].value_counts()

    df_acervo["veces_prestado"] = (
        df_acervo["NÚMERO ADQUISICIÓN"].map(conteo_por_adq).fillna(0).astype(int)
    )

    df_acervo["fue_prestado"] = df_acervo["veces_prestado"] > 0

    acervo_compacto = (
        df_acervo.groupby(columnas_libro, as_index=False, dropna=False)
        .agg(
            num_copias=("NÚMERO ADQUISICIÓN", "nunique"),
            veces_prestado=("veces_prestado", "sum"),
        )
    )

    acervo_compacto["fue_prestado"] = acervo_compacto["veces_prestado"] > 0

    df_prestamos["en_acervo"] = df_prestamos["FECHA DEVOLUCIÓN"].notna()

    conteo_prestamos = df_prestamos["TÍTULO"].value_counts()


    noEnAcervo=  df_prestamos[df_prestamos["FECHA DEVOLUCIÓN"].isna()][
    "TÍTULO"].value_counts()


    categorias_otros = [
        "Staff",
        "InterBibliotecario",
        "Externo",
        "Estudiante ENCIT",
    ]

    prestamos_limpios = df_prestamos.copy()
    prestamos_limpios["CATEGORÍA"] = prestamos_limpios["CATEGORÍA"].replace(
        categorias_otros, "Otros"
    )

    ruta_acervo_out = ruta_salida / "acervo_compactado.csv"
    ruta_prestamos_out = ruta_salida / "prestamos_compactados.csv"

    acervo_compacto.to_csv(ruta_acervo_out, index=False)
    prestamos_limpios.to_csv(ruta_acervo_out if False else ruta_prestamos_out, index=False)

    print(f"Archivos guardados en: {ruta_salida}")
    return acervo_compacto, prestamos_limpios

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acervo", default=str(PIPELINE_DIR / "data" / "Libros_Completos.csv"))
    ap.add_argument("--prestamos", default=str(PIPELINE_DIR / "data" / "Prestamo_Desde_2020.csv"))
    ap.add_argument("--catalogo", default=str(PIPELINE_DIR / "data" / "Catalogo_LC.csv"))
    ap.add_argument("--salida", default=str(PIPELINE_DIR / "salida_eda" / "limpiado"))
    a = ap.parse_args()

    limpiar_datos(a.acervo, a.prestamos, a.salida)


if __name__ == "__main__":
    main()