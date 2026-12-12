# Pipeline de Preparación de Datos — Proyecto AyMD (Biblioteca FC)

Pipeline reproducible de extremo a extremo para auditar calidad, limpiar datos sin PII, ejecutar reducción de dimensionalidad ($\chi^2$, correlación, PCA) y verificar resultados antes vs. después.

## 1. Requisitos e instalación

Python 3.10+ (probado en Python 3.11 / Conda). Desde la raíz del repositorio:

```bash
python -m venv .venv && source .venv/bin/activate   # o activa tu entorno conda
pip install -r pipeline/requirements.txt
```

## 2. Autenticación (BigQuery)

El repositorio nunca almacena credenciales ni archivos `.json`. Para interactuar con BigQuery (`e1-aymd.eq01_staging` y `e1-aymd.eq01_dw`), autentica localmente con Google Cloud ADC:

```bash
gcloud auth application-default login
gcloud config set project e1-aymd
```

## 3. Ejecución

### Modo muestra (sin descargar datos completos ni autenticar BigQuery)

Corre sobre la muestra estratificada sin PII incluida en `pipeline/data/sample/` (`2,125` registros de acervo, `2,711` préstamos y `Catalogo_LC.csv`):

```bash
python pipeline/run_pipeline.py --sample
```

- **Tiempo aproximado:** `~1–2 segundos`.
- **Salidas:** `pipeline/salida_sample/` (`calidad/`, `limpio/`, `reduccion/`, `img/`).

### Modo completo (datos locales)

Coloca los CSV de `eq01_staging` en `pipeline/data/` (ignorada por `.gitignore`) o pasa sus rutas explícitas:

```bash
python pipeline/run_pipeline.py \
  --acervo ruta/a/Libros_Completos.csv \
  --prestamos ruta/a/Prestamo_Desde_2020.csv \
  --catalogo ruta/a/Catalogo_LC.csv
```

- **Tiempo aproximado:** `~10–15 segundos` sobre el catálogo completo (`153,276` ejemplares y `170,899` préstamos).
- **Salidas:** `pipeline/salida_eda/calidad/`, `pipeline/salida_eda/limpio/`, `pipeline/salida_eda/reduccion/` y figuras actualizadas en `entregas/E2_eda_preparacion/img/`.

## 4. Estructura de módulos (`pipeline/src/`)

- `ingesta.py`: lectura de `config.yaml` y resolución de entradas locales o de muestra.
- `graficas.py`: utilidades compartidas (`leer()`, normalización de columnas, `asignar_tema()`) y generación de las 10 figuras de EDA.
- `medidas.py`: cálculo de las 4 dimensiones descriptivas, Gini, entropía normalizada, P1 y P4.
- `calidad.py`: auditoría en 6 categorías y exportación de los 5 CSV esenciales de diagnóstico.
- `limpiado.py`: reglas justificadas de limpieza, asserts de integridad y generación de `libros_limpio.csv`, `prestamos_limpio.csv`, `obras_limpio.csv` y `registro_limpieza.csv`.
- `reduccion.py`: $\chi^2$ + V de Cramér, correlaciones Spearman/Pearson, PCA, validación KS/$\chi^2$ de la muestra y comparación antes vs. después.
