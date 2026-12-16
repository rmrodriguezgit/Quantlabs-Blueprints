# Fundamentos de Machine Learning · Capítulo 5

Seis Blueprints, uno por módulo del capítulo «Machine Learning» (*AI in Finance*, §Learning → §Cross-Validation). Aparecen en **Biblioteca / ejemplos → Categoría «Fundamentos ML · Capítulo 5»**, numerados 1–6. Los módulos 1–2 reutilizan herramientas existentes; los módulos 3–6 añaden cuatro herramientas nuevas (paleta `19 / FUNDAMENTOS ML`).

Los datos son EUR/USD mensual (`EURUSD=X`, vía yfinance) con una feature artificial −2…2 sin poder explicativo: el capítulo trata el *proceso* de aprendizaje, no el pronóstico del tipo de cambio. Sin internet, elige `synthetic` en Market Data (otra escala de precios: resultados ilustrativos).

| # | Blueprint | Qué enseña | Herramientas |
| --- | --- | --- | --- |
| 1 | `cap5-1-datos` | Aprender (T, P, E), serie mensual y conjunto de muestra (Fig. 5-1, 5-2) | source → curve_data → center → plot ×2 |
| 2 | `cap5-2-exito` | Éxito = MSE: OLS (recta), Evaluador de polinomios en grado 5 y red 1→256→1 con su MSE por época | source → curve_data → ols + poly_evaluator + curve_fit (red) → plot ×2 |
| 3 | `cap5-3-capacidad` | Capacidad: recta OLS, polinomios de grado 1,3,5,7,9,11 y redes 1×256 (769 parám.) y 3×256 (132 353) | source → curve_data → **ols** · **poly_evaluator** (grados explícitos) · **dnn_capacity** |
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

## Herramientas OLS

Tres herramientas independientes (paleta `19 / FUNDAMENTOS ML`, código en `backend/engine/nodes/ols_nodes.py`), con recetas en «Machine learning clásico y taxonomía» → «Regresión OLS». Todas reportan MAE, MSE, RMSE y R²; con evaluación `temporal`, TR ajusta y TE se mide una vez (los coeficientes se calculan con statsmodels).

| Herramienta | Qué hace | Receta |
| --- | --- | --- |
| **OLS** | Recta `y = b0 + b1·x` con un solo regresor (por defecto la coordenada −2…2 y el cierre mensual); coeficientes con error estándar, t y p-valor, R² ajustado y p-valor de F. Añade `OLS_Fit` y `OLS_Residual` | `ols-simple-mensual` |
| **OLS múltiple** | `y(t+1) ~ varios rasgos`; coeficientes, beta estandarizada, VIF (multicolinealidad), línea base (media de TR); rechaza colinealidad perfecta y objetivo entre los rasgos. Añade `OLS_Prediction` y `Split` | `ols-multiple-mensual` |
| **Evaluador de polinomios** | Compara los grados 1…N (por defecto 1–10): parámetros, MAE, MSE, RMSE y R² por grado y conjunto; VA elige el grado por RMSE | `ols-evaluador-polinomios` |

**Alineadas con QL-EconometricsIA.** `OLS` y `OLS múltiple` adoptan lo que ya hacía allí «Regresión OLS» / «OLS múltiple»: covarianza `nonrobust` o `HC3` (cambia errores estándar, t, p-valor e IC, no los coeficientes), IC 95 % por coeficiente, AIC/BIC, tabla opcional de bondad de ajuste (STC = SEC + SRC, R² = SEC/STC), rechazo explícito de matriz sin rango completo, decisión del contraste de la pendiente en lenguaje llano (`ols`) y contraste opcional de un coeficiente con alternativa y valor bajo H₀ (`ols_multiple`). Se añaden diagnósticos de Durbin-Watson, Breusch-Pagan y RESET sobre las filas de ajuste. Lo propio de este estudio —partición temporal TR/VA/TE, MAE/MSE/RMSE/R² por conjunto, línea base y VIF— no existía allí.

La regresión simple es siempre una recta: los grados superiores se estudian en el evaluador. En temporal, los grados altos extrapolan muy mal en TE; los gráficos del evaluador recortan el error a 10× el mínimo de VA y la tabla guarda los valores exactos. Antes de crearlas se revisó el catálogo: `curve_fit` ajusta un único grado por nodo, `cap5_capacity` sólo da MSE y `ml_train` «Linear» no expone coeficientes ni VIF.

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
| Machine learning clásico y taxonomía | 19 |
| Series temporales y yFinance | 1 |
| Portafolios y riesgo | 1 |
| Laya y Polymarket | 8 |

Pruebas: `backend/tests/test_fundamentals.py` y, en `test_library.py`, la ejecución de los seis Blueprints.
