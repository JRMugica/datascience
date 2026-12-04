# Data Science con Python y Databricks

Material con fines educativos. **En construcción:** se irán añadiendo módulos.

El repositorio tiene dos partes:

| Carpeta | Qué es | Dónde se ejecuta |
|---|---|---|
| `apuntes/` | Notebooks **autocontenidos**: cada uno carga sus propios datos y se puede ejecutar por separado. | Jupyter, Google Colab o Databricks |
| `databricks/` | Serie **encadenada** de MLOps en Databricks: catálogo de datos, MLflow y registro de modelos. | Databricks |

## Contenido

**`apuntes/01_fundamentos`**

| Notebook | Tema |
|---|---|
| `01_numpy` | Arrays, vectorización, máscaras y agregaciones |
| `02_pandas` | DataFrames: selección, filtrado, agrupación y lectura/escritura |
| `03_tablas_dinamicas` | `pivot_table`, `crosstab` y formatos ancho y largo |
| `04_merge_join_concat` | Tipos de join y concatenación de tablas |
| `05_introduccion_ml` | Qué es el machine learning y la API de scikit-learn |

**`apuntes/02_evaluacion`**

| Notebook | Tema |
|---|---|
| `01_metricas_regresion` | R², MSE, RMSE, MAE, MAPE, errores por segmento e intervalos de predicción |
| `02_metricas_clasificacion` | Matriz de confusión, precisión, recall, ROC y PR-AUC, multiclase, lift |
| `03_division_train_test` | Train/test, validación cruzada, `GroupKFold`, datos temporales y data drift |
| `04_fitting_modelo` | Sesgo y varianza, sobreajuste y curvas de aprendizaje |
| `05_seleccion_modelo` | Búsqueda de hiperparámetros: grid, random, halving y bayesiana |
| `06_fuga_de_informacion` | Los tipos más habituales de fuga de información y cómo evitarlos |
| `07_de_probabilidad_a_decision` | Calibración, umbral según el coste y capacidad limitada |
| `08_incertidumbre_y_comparacion` | Intervalos con bootstrap, comparación de modelos y validación cruzada anidada |

**`databricks/`** (se ejecutan en orden)

| Notebook | Tema |
|---|---|
| `00_setup` | Crea el catálogo, los esquemas y las tablas: histórico, pacientes nuevos y diagnósticos |
| `01_experimentos_y_registro` | Experimentos con MLflow, umbral de decisión y registro del modelo en Unity Catalog |
| `02_prediccion_por_lotes` | Predicción por lotes, evaluación en SQL y dashboard |
| `03_puntuar_lotes` | Versión mínima de la predicción, para ejecutarla como job |

## Cómo empezar

**En local o en Colab:** instala las dependencias con `pip install -r requirements.txt` y abre cualquier notebook de `apuntes/`.

**En Databricks** (también en la [Free Edition](https://www.databricks.com/learn/free-edition), gratuita):

1. En **Workspace**, crea un **Git folder** con la URL de este repositorio.
2. Ejecuta los notebooks de `databricks/` en orden. Si no tienes permiso para crear catálogos, se usa el catálogo `workspace`.

## Estructura

```
├── apuntes/          # notebooks autocontenidos, por módulos (cada módulo con su img/)
└── databricks/       # serie MLOps en Databricks
```
