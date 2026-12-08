import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

def gini(x):
    """Gini de concentracion de una variable no negativa."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    cum = np.cumsum(x)
    return (n + 1 - 2 * (cum / cum[-1]).sum()) / n


def entropiaMetod(frecuencias):
    f = np.asarray(frecuencias, dtype=float)
    p = f / f.sum()
    entropia = -(p * np.log2(p)).sum()
    entropiaNormalizada = entropia / np.log2(len(f)) if len(f) > 1 else 0.0
    return entropia, entropiaNormalizada


def mad(x):
    x = np.asarray(x, dtype=float)
    return np.median(np.abs(x - np.median(x)))


def media_recortada(x, prop=0.10):
    x = np.sort(np.asarray(x, dtype=float))
    k = int(len(x) * prop)
    return x[k:len(x) - k].mean() if len(x) - 2 * k > 0 else np.nan


def descr_numerica(s):
    """Localizacion, variabilidad y forma de una serie numerica."""
    x = s.dropna().astype(float)
    if len(x) == 0:
        return {}
    q1, q3 = x.quantile(.25), x.quantile(.75)
    return {
        "n": len(x), "media": x.mean(), "mediana": x.median(),
        "moda": x.mode().iloc[0], "media_recortada_10": media_recortada(x),
        "q1": q1, "q3": q3, "min": x.min(), "max": x.max(), "rango": x.max() - x.min(),
        "varianza": x.var(), "desv_std": x.std(), "iqr": q3 - q1, "mad": mad(x),
        "coef_var": x.std() / x.mean() if x.mean() != 0 else np.nan,
        "asimetria": x.skew(), "curtosis": x.kurt(),
    }


def medidas_categoricas(serie):

    vc = serie.dropna().value_counts()

    if vc.empty:
        return vc, {}

    f = vc.values.astype(float)
    n, k = f.sum(), len(f)
    entropia, entropiaNorm = entropiaMetod(f)
    top10 = f[: max(1, int(np.ceil(0.10 * k)))].sum() / n
    q1, q3 = np.quantile(f, [.25, .75])
    return vc, {
        "n_no_vacios": int(n), "n_categorias": k,
        "moda": vc.index[0], "freq_moda": int(f[0]), "prop_moda": f[0] / n,
        "entropia_bits": entropia, "entropia_norm": entropiaNorm,
        "gini_frecuencias": gini(f), "top10pct_cats_participacion": top10,
        "freq_media": f.mean(), "freq_mediana": np.median(f),
        "freq_moda_de_freq": pd.Series(f).mode().iloc[0],
        "freq_desv_std": f.std(ddof=1) if k > 1 else np.nan,
        "freq_iqr": q3 - q1, "freq_mad": mad(f),
        "freq_min": f.min(), "freq_max": f.max(),
        "freq_asimetria": pd.Series(f).skew(), "freq_curtosis": pd.Series(f).kurt(),
        "cats_con_freq_1": int((f == 1).sum()),
    }
