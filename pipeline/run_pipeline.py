import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from calidad import COLS_ACERVO as CAL_AC, COLS_PRESTAMOS as CAL_PR, auditar_calidad
from graficas import leer, leer_catalogo
from ingesta import cargar_config, resolver_entradas_locales, resolver_ruta
from limpiado import limpiar_datos
from reduccion import ejecutar_reduccion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--sample", action="store_true", help="Ejecuta sobre pipeline/data/sample/")
    ap.add_argument("--acervo", default=None)
    ap.add_argument("--prestamos", default=None)
    ap.add_argument("--catalogo", default=None)
    ap.add_argument("--salida-base", default=None)
    a = ap.parse_args()

    t0 = time.perf_counter()
    cfg = cargar_config(a.config)
    semilla = int(cfg.get("semilla", 42))
    entradas = resolver_entradas_locales(cfg, a.sample, a.acervo, a.prestamos, a.catalogo)

    base_out = Path(a.salida_base).resolve() if a.salida_base else None
    if base_out is not None:
        out_cal = base_out / "calidad"
        out_lim = base_out / "limpio"
        out_red = base_out / "reduccion"
        out_img = base_out / "img"
    elif a.sample:
        out_cal = ROOT / "salida_sample" / "calidad"
        out_lim = ROOT / "salida_sample" / "limpio"
        out_red = ROOT / "salida_sample" / "reduccion"
        out_img = ROOT / "salida_sample" / "img"
    else:
        out_cal = resolver_ruta(cfg["rutas"]["salida_calidad"])
        out_lim = resolver_ruta(cfg["rutas"]["salida_limpio"])
        out_red = resolver_ruta(cfg["rutas"]["salida_reduccion"])
        out_img = resolver_ruta(cfg["rutas"]["salida_img"])

    modo = "MUESTRA" if a.sample else "COMPLETO"
    print(f"=== Pipeline E2 ({modo}) | semilla={semilla} ===")
    print(f"Entradas: {entradas['acervo'].parent}")

    # 1. Diagnóstico de calidad
    ac_raw = leer(entradas["acervo"], CAL_AC)
    pr_raw = leer(entradas["prestamos"], CAL_PR)
    cat = leer_catalogo(entradas["catalogo"])
    print(f"[1/3 Calidad] acervo={len(ac_raw):,} | prestamos={len(pr_raw):,} | catalogo={len(cat):,}")
    auditar_calidad(acervo=ac_raw, prestamos=pr_raw, catalogo=cat, salida=out_cal)

    # 2. Limpieza y tablas analíticas
    print("[2/3 Limpieza]")
    libros, prestamos, obras, reg = limpiar_datos(
        entradas["acervo"], entradas["prestamos"], entradas["catalogo"], salida=out_lim
    )
    assert len(libros) > 0 and len(obras) > 0 and len(reg) > 0

    # 3. Reducción de dimensionalidad y verificación antes vs. después
    print("[3/3 Reducción y verificación]")
    ejecutar_reduccion(
        out_lim, entradas["acervo"], entradas["prestamos"],
        salida=out_red, img_dir=out_img, semilla=semilla,
    )

    dt = time.perf_counter() - t0
    print(f"\n=== Pipeline finalizado en {dt:.1f} s | salidas en {out_lim.parent} ===")


if __name__ == "__main__":
    main()
