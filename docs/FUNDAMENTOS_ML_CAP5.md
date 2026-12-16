# Fundamentos de Machine Learning · Capítulo 5

Seis Blueprints, uno por módulo del capítulo «Machine Learning» (*AI in Finance*, §Learning → §Cross-Validation). Aparecen en **Biblioteca / ejemplos → Categoría «Fundamentos ML · Capítulo 5»**, numerados 1–6. Los módulos 1–2 reutilizan herramientas existentes; los módulos 3–6 añaden cuatro herramientas nuevas (paleta `19 / FUNDAMENTOS ML · CAP. 5`).

Los datos son EUR/USD mensual (`EURUSD=X`, vía yfinance) con una feature artificial −2…2 sin poder explicativo: el capítulo trata el *proceso* de aprendizaje, no el pronóstico del tipo de cambio. Sin internet, elige `synthetic` en Market Data (otra escala de precios: resultados ilustrativos).

| # | Blueprint | Qué enseña | Herramientas |
| --- | --- | --- | --- |
| 1 | `cap5-1-datos` | Aprender (T, P, E), serie mensual y conjunto de muestra (Fig. 5-1, 5-2) | source → curve_data → center → plot ×2 |
| 2 | `cap5-2-exito` | Éxito = MSE: OLS grado 5, curva de aprendizaje OLS, red 1→256→1 y su MSE por época | source → curve_data → curve_fit ×2 → plot ×4 |
| 3 | `cap5-3-capacidad` | Capacidad: grado OLS 1…11; redes 1×256 (769 parám.) y 3×256 (132 353) | source → curve_data → **cap5_capacity** |
| 4 | `cap5-4-evaluacion` | TR/VA/TE, partición aleatoria vs cronológica, sobreajuste OLS, early stopping, test una vez | source → curve_data → **cap5_evaluation** |
| 5 | `cap5-5-sesgo-varianza` | Alto sesgo (grado 1) frente a alta varianza (grado 9): MSE, R², sesgo, varianza | source → curve_data → **cap5_biasvar** |
| 6 | `cap5-6-validacion-cruzada` | K-Fold (5), K-Fold barajado y TimeSeriesSplit; OLS por grado y redes de baja/alta capacidad | source → curve_data → **cap5_crossval** |

## Herramientas nuevas

Entrada y salida `frame` (Monthly Curve Data). Cada una publica su informe (tabla, métricas y gráficos). Código: `backend/engine/nodes/fundamentals_nodes.py`.

| Herramienta | Parámetros principales | Garantía |
| --- | --- | --- |
| `cap5_capacity` | `ols_degrees`, `dnn_configs` (`1x256,3x256`), `epochs` | Es ajuste en muestra: el MSE baja con la capacidad, no prueba generalización |
| `cap5_evaluation` | `split` (`chronological`/`random`), `val_ratio`, `test_ratio`, `degrees`, `patience`, `monitor` | Centrado con la media de **TR**; VA elige grado y checkpoint; TE se mide una vez. `random` avisa de mirada al futuro. Añade la columna `Split` |
| `cap5_biasvar` | `points`, `low_degree`, `high_degree` | TR = posiciones pares, VA = impares de los primeros puntos |
| `cap5_crossval` | `scheme` (`kfold`/`kfold_shuffle`/`timeseries`), `folds`, `degrees`, `dnn`, `clip_r2` | Compara esquemas con OLS de grado `focus_degree`; el R² se recorta sólo en los gráficos |

## Diferencias con el libro

- PyTorch y scikit-learn, no Keras: arquitecturas, optimizador (RMSprop, minibatch 32) y épocas equivalentes; pesos, tiempos y MSE no son idénticos.
- La evaluación recentra el objetivo con TR (el libro lo centra con toda la muestra): se comprueba por test que cambiar TE no altera la elección.
- `early stopping` se monitoriza por `val_loss` por defecto (el libro usa `loss`; está disponible como opción).
- Añadido respecto al libro: comparación K-Fold barajado vs `TimeSeriesSplit`, que cuantifica la fuga de futuro que el libro sólo advierte.

## Organización de la biblioteca

Cada ejemplo lleva `category` (grupo) y `area` (subgrupo). La interfaz filtra por categoría, área y texto, y agrupa la lista bajo cada categoría. `python scripts/organize_library.py` clasifica y ordena las entradas y falla si aparece un área sin categoría; `python scripts/build_fundamentals_blueprints.py` regenera estos seis Blueprints.

| Categoría | Entradas |
| --- | --- |
| Fundamentos ML · Capítulo 5 | 6 |
| Datos y estadística | 9 |
| Notebook EUR/USD | 4 |
| Deep Learning · Unidades 2–10 | 12 |
| Machine learning clásico y taxonomía | 16 |
| Series temporales y yFinance | 1 |
| Portafolios y riesgo | 1 |
| Laya y Polymarket | 8 |

Pruebas: `backend/tests/test_fundamentals.py` y, en `test_library.py`, la ejecución de los seis Blueprints.
