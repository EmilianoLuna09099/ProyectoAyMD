# Proyecto Almacenes y Minería de Datos — Biblioteca FC (UNAM)

Sitio web del proyecto (Quarto / GitHub Pages):
https://emilianoluna09099.github.io/ProyectoAyMD/

## Integrantes
- José Adolfo Vázquez Dávila
- Oscar Figueroa Bobadilla
- Emiliano Luna Campos

## Entregas
- **E0 (`entregas/E0_comprension_negocio/`):** comprensión del negocio, entrevista, preguntas P1–P4 (v2), criterios de éxito y riesgos.
- **E1 (`entregas/E1_arquitectura_dw/`):** arquitectura en capas (`eq01_staging` → `eq01_dw` → `eq01_mart`), esquema estrella, DDL y consultas SQL en BigQuery.
- **E2 (`entregas/E2_eda_preparacion/` y `pipeline/`):** análisis exploratorio (estadística en 4 dimensiones, Gini, entropía y hallazgos), limpieza con registro automático, reducción de dimensionalidad ($\chi^2$, correlación y PCA), pipeline reproducible, ajustes `E1 v2`, trazabilidad y decisiones en lenguaje no técnico.

## Ejecución rápida del pipeline (modo muestra, sin PII ni credenciales)

```bash
pip install -r pipeline/requirements.txt
python pipeline/run_pipeline.py --sample
```

Consulta [pipeline/README.md](pipeline/README.md) para instrucciones completas de autenticación en BigQuery y ejecución sobre el dataset completo.
