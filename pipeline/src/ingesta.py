from pathlib import Path

import yaml

PIPELINE_DIR = Path(__file__).resolve().parents[1]


def cargar_config(ruta=None):
    archivo = Path(ruta) if ruta else PIPELINE_DIR / "config.yaml"
    with open(archivo, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolver_ruta(relativa):
    p = Path(relativa)
    return p if p.is_absolute() else (PIPELINE_DIR / p).resolve()


def resolver_entradas_locales(cfg, usar_muestra=False, acervo=None, prestamos=None, catalogo=None):
    base = resolver_ruta(cfg["rutas"]["muestra"] if usar_muestra else cfg["rutas"]["datos"])
    arch = cfg["archivos"]
    rutas = {
        "acervo": Path(acervo).resolve() if acervo else base / arch["acervo"],
        "prestamos": Path(prestamos).resolve() if prestamos else base / arch["prestamos"],
        "catalogo": Path(catalogo).resolve() if catalogo else base / arch["catalogo"],
    }
    for nombre, ruta in rutas.items():
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontró el archivo de {nombre}: {ruta}")
    return rutas
