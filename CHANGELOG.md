# Changelog

## v0.11.1 — 2026-12-16

- yfinance Data (y demás gráficos de estudio): desaparece la «media móvil N» sobre Close y Volumen; sólo la pérdida por época (muy ruidosa) la conserva.
- Volumen y precio intradía: eje x por categorías con pocas marcas legibles (antes 885 fechas amontonadas) y sin huecos de noche/fin de semana; las barras intradía de Plot llevan hora (AAAA-MM-DD HH:MM) y ya no comparten etiqueta.
- Velas: en intradía abren en las últimas 120 barras con eje por categorías.

## v0.11.0 — 2026-12-16

- Nuevo tipo de gráfico **candlestick** (velas japonesas) en el nodo Plot (fuente «columns», requiere Open/High/Low/Close): velas verdes/rojas más las columnas elegidas (Close, EMA, SMA, VWAP, Bollinger…) como líneas finas. Con más de 150 barras se abre en las últimas 120 para que las velas se lean; se puede alejar y desplazar.
- Ejemplos con velas: «VWAP / MACD / EMA / SMA / BB», Market Data intradía (yfinance) y Control de calidad de datos.
- Revisión de ejemplos con el mismo problema de escalas: «Retornos diarios y acumulados» pasa a dos gráficos (el retorno diario y el acumulado no comparten escala).

## v0.10.5 — 2026-12-16

- Paleta de los gráficos Plot más viva y con tonos alternados (azul, naranja, menta, rosa, amarillo, violeta, coral, cian): las series consecutivas se distinguen.
- Carátulas (tooltips) legibles en todos los gráficos, Plotly y Recharts: fondo oscuro, texto claro y borde azul (antes fondo blanco con texto gris). En modo unificado la fecha aparece una sola vez.

## v0.10.4 — 2026-12-16

- Gráficos Plot de columnas, precios y capital: ya no añaden la «media móvil N» sobre cada serie (con 700 filas duplicaba cada indicador con una versión suavizada y atenuaba la original). La media móvil queda sólo para gráficos de estudio ruidosos (pérdida por época).
- Ejemplo «VWAP / MACD / EMA / SMA / BB»: dos gráficos —precio con EMA 20, SMA 50, VWAP 20 y Bollinger 20±2σ; y MACD con señal e histograma, que no comparten escala con el precio— y explicación de cómo calcula cada indicador Technical Features.

## v0.10.3 — 2026-12-16

- Sesgo y varianza: la curva que sale de la ventana ya no se recorta a una pared vertical (se corta); los diagnósticos esperados pasan de «Éxito» a «Info»; razones enormes se muestran como «más de un millón de veces».
- Validación cruzada: el gráfico de R² mediano (plano en el umbral −10) se sustituye por «1 − R²» en escala log con la línea de la media, mediana y peor pliegue por modelo; los polinomios se llaman «Polinomio»; la comparación barajado/temporal muestra ambos R²; la lectura aclara cuando la mejor mediana sigue siendo negativa.
- Los gráficos Plotly se reajustan al ancho de su contenedor (panel del Blueprint/divisor) y aceptan huecos (null) en las curvas.

## v0.10.2 — 2026-12-16

Revisión del reporte de Cap. 5 · 4 (inconsistencias encontradas y corregidas):
- Evaluador de polinomios: «Grados comparados» contaba 21 en vez de 6; la conclusión decía que AIC/BIC «no contradicen» el grado elegido cuando daban 21 y 9 (ahora explica que se calculan sólo en TR y manda la validación); las cautelas ya no incluyen texto de la pendiente de OLS ni de Keras.
- «Brecha TR → VA» (OLS y polinomio) ya no marca Éxito si R² de VA ≤ 0.
- Figura de curvas: las colas fuera de ventana se cortan y se marcan los límites TR | VA | TE.
- Redes DNN: sin gráfico «capacidad frente a error» con una sola red; la media móvil del MSE ya no salta al inicio; se marca la mejor época (pesos restaurados) y se añade columna «Mejor época»; el siguiente paso ya no sugiere activar la evaluación temporal cuando ya lo está.

## v0.10.1 — 2026-12-16

- Cap. 5 · 4 Evaluación se separa en tres herramientas independientes: **OLS** (recta), **Evaluador de polinomios** (grados 1,5,9,13,17,21, TR/VA/TE 50/25/25) y **Redes DNN · capacidad** (2x256 con early stopping sobre VA).
- Los modelos polinómicos ya no se llaman «OLS»: «Polinomio grado N» en Capacidad, Evaluación, Validación cruzada y en las recetas de notebook (OLS = sólo grado 1).
- La lista explícita de grados admite hasta 21.

## v0.10.0 — 2026-12-16

- Nueva herramienta independiente **Redes DNN · capacidad** (`dnn_capacity`): redes densas ReLU `capasxunidades` (por defecto `1x256,3x256`) con MAE, MSE, RMSE y R² por partición, curva aprendida por red, capacidad frente a error, MSE por época y reporte estructurado; evaluación in_sample o temporal.
- El **Evaluador de polinomios** admite una lista explícita de grados (`1,3,5,7,9,11`) además del rango mínimo–máximo.
- Cap. 5 · 3 Capacidad se separa en tres herramientas: **OLS** (sólo la recta, grado 1), **Evaluador de polinomios** (1,3,5,7,9,11) y **Redes DNN · capacidad** (1x256, 3x256). `cap5_capacity` sigue disponible como herramienta.

## v0.9.4 — 2026-12-16

- Corrección: el tipo `LinesData` vive en `types/blueprint.ts`; la v0.9.3 lo importaba desde un componente y rompía las suites `test:library` y `test:graph`.

## v0.9.3 — 2026-12-16

- «Red · datos y curva» y «Red · MSE por época» muestran la misma figura que el reporte del modelo (precio real, curva de la red, media móvil de la pérdida), tanto en el panel del Blueprint como en el reporte.

## v0.9.2 — 2026-12-16

- Reporte sin redundancias: se elimina el bloque «Síntesis» (cada chequeo conserva su «qué significa»), la lectura ya no repite el veredicto ni el resumen de chequeos, la ecuación aparece una sola vez, la tarjeta «Pendiente» y el cálculo del contraste no se repiten, la curva de aprendizaje pasa de tabla a figura y se retira el gráfico duplicado. Cierre con «Cautelas» sin duplicados y sin repetir los siguientes pasos; «Conceptos usados» omite lo que ya define «Cómo leer las tablas».
- Reporte imprimible: los pasos Plot cuyo gráfico ya está en el reporte del modelo se sustituyen por una referencia; las figuras llevan título.

## v0.9.1 — 2026-12-16

- Los nodos Plot (por ejemplo «Red · datos y curva» y «Red · MSE por época») usan el mismo motor Plotly que las figuras del reporte: ejes rotulados, leyenda, zoom, hover unificado y título legible en el Reporte imprimible. Las series largas y ruidosas añaden media móvil y escala log automática.

## v0.9.0 — 2026-12-15

- Regresión OLS: tres herramientas independientes con MAE, MSE, RMSE y R²: **OLS** (recta simple), **OLS múltiple** (coeficientes, beta, VIF, contraste de un coeficiente) y **Evaluador de polinomios** (grados 1–10, AIC/BIC, F secuencial, parsimonia). Covarianza HC3, IC 95 %, bondad de ajuste STC/SEC/SRC y diagnósticos (Durbin-Watson, Breusch-Pagan, RESET), siguiendo QL-EconometricsIA. Tres recetas nuevas; 60 entradas en la biblioteca.
- Reporte estructurado compartido (Pregunta y datos → Método → Resultados → Diagnóstico → Síntesis → Validación → Conclusión) con chequeos de estado, glosario, fórmulas, ecuación estimada y «Lectura de los resultados» (veredicto, interpretación numérica y resumen de chequeos). Se muestra en el panel del Blueprint y en el Reporte imprimible con el diseño de QL-EconometricsIA.
- Reportes nuevos para la red 1→256 ReLU→1 (`curve_fit`) y para las cuatro herramientas `cap5_*` (capacidad, evaluación, sesgo-varianza, validación cruzada).
- Gráficos con Plotly (`plotly.js-dist-min`): curvas de cada grado con leyenda por color y fichas para ocultar, curva aprendida y MSE por época de la red, y gráficos de estudio con ejes rotulados, escala log y recorte automáticos. Los gráficos duplicados por el reporte se ocultan.
- Cap. 5 · 2 Éxito usa las herramientas OLS y Evaluador de polinomios en lugar del nodo «OLS grado 5».

## v0.8.0 — 2026-12-15

- Capítulo 5 · Machine Learning: seis Blueprints (datos, éxito, capacidad, evaluación, sesgo-varianza y validación cruzada) y cuatro herramientas nuevas `cap5_*`. [Guía](docs/FUNDAMENTOS_ML_CAP5.md).
- Biblioteca organizada por categorías (8 grupos): filtro por categoría, área y texto, y lista agrupada. `scripts/organize_library.py` clasifica y ordena; 57 entradas.

## v0.7.1 — 2026-11-03

- Technical Features muestra LogReturn, CumulativeLogReturn y Volatility como salidas automáticas y todas las columnas previstas; período de volatilidad configurable.
- Inspector distingue el nombre de la receta del tipo real de herramienta y avisa si falta la entrada frame.
- Contador final reconciliado con la ejecución completa cuando los últimos eventos IPC llegan después del resultado.
- Prevalidación de entradas obligatorias antes de descargar o entrenar; diagnóstico explícito de nodos desconectados. Validación OHLCV y precios positivos.


## v0.7.0 — 2026-11-02

- Reingeniería: registro común de contratos para motor, recomendaciones y validación, comprobado contra todo el catálogo.
- Classical ML: Ridge, ElasticNet, Random Forest, Histogram Boosting, SVR, KNN y baseline; selección sólo VA, evaluación TE una vez y salida compatible con Plot/Backtest/Risk.
- DL: Transformer con posiciones y ventanas históricas, AdamW y RMSprop. RL Trading Agent reutiliza Double DQN/Q-learning auditados.
- Data Quality causal, Quant Features de riesgo móvil y histogramas configurables. Seis recetas nuevas: 26 herramientas y 27 diseños, sin nuevas dependencias.


## v0.6.0 — 2026-11-02

- Biblioteca común: Select Columns, Resample, Numeric Coordinate, Center Columns y Scale Columns, reutilizables con los nodos existentes. Búsqueda y orden por área en paleta; herramientas de cada receta visibles.
- Dos recetas nuevas: mensual/coordenada/centrado/Scatter sin entrenador, y escalado auditable. Se conservan los 19 ejemplos previos: 21 recetas y 22 tipos de nodo.
- Monthly Curve Data reutiliza remuestreo y coordenada comunes. Los pines azules identifican informes, particiones, modelos y backtests.
- Escalado/centrado conservan originales y registran filas/fechas de ajuste; Preparation, Curve Fitting y Learning Experiment rechazan columnas ajustadas fuera del tramo de entrenamiento.


## v0.5.9 — 2026-11-02

- Ejemplo de infografía Keras 1 → Dense 256 ReLU → salida lineal 1, con arquitectura conectable, MSE/RMSprop y 769 parámetros.
- Infografía original incorporada sin edición; blueprint JSON individual e integrado en biblioteca (19 diseños, 11 imágenes).
- Datos mensuales EUR/USD y tres gráficos: cierre, muestra centrada/ajuste y pérdida por época; ejecución con motor PyTorch.


## v0.5.8 — 2026-11-02

- Compatibilidad de contenido para pines azules: informes Curve Fitting/Learning Experiment se conectan a Plot, no a Risk Metrics, Deep Learning ni Backtest.
- Preparación alimenta Deep Learning; modelos alimentan Backtest y Risk Metrics; backtests alimentan Risk Metrics. Menú, arrastre, JSON y motor rechazan conexiones incompatibles antes de entrenar.


## v0.5.7 — 2026-11-02

- Puntos Scatter pequeños (área 12 px², radio aproximado 2 px), sin borde y opacidad 0.8 para evitar bandas gruesas por superposición.
- Líneas de Plot reducidas a 1.1 px; no modifica datos ni entrenamiento.


## v0.5.6 — 2026-11-02

- Scatter con X vacío detecta Coordinate en Monthly Curve Data y coordinate en informes Curve Fitting, conservando X explícita y fechas en líneas.
- Monitor de épocas muestra «sin validación separada» cuando no hay pérdida VA, en lugar de undefined.


## v0.5.5 — 2026-11-02

- Doble clic o Enter en conectores: alternativas compatibles existentes y creación de nodos conectados desde salidas.
- Desconexión por enlace, conector o nodo completo sin eliminar nodos; clic en cable muestra Desconectar.
- Validación compartida con arrastre: tipos, ciclos, entradas ocupadas y entradas exclusivas; acciones desactivadas durante ejecución.


## v0.5.4 — 2026-11-01

- Ver JSON, Editar, Guardar y Borrar en cada ejemplo incluido y personal. Editor con validación de grafo y protección de cambios pendientes.
- Cambios locales a plantillas incluidas sin duplicarlas; actualización de diseños personales y opción de usar el lienzo actual.
- Papelera recuperable para ejemplos incluidos y personales; restauración conserva nombre, parámetros y conexiones.
- Persistencia con recuperación del estado anterior si falla una escritura; pruebas de JSON, almacenamiento y acciones de biblioteca.

## v0.5.3 — 2026-10-31

- New en barra y File → New (⌘N / Ctrl+N): lienzo vacío persistente, archivo automático del diseño actual en Personal y ejecución bloqueada mientras esté vacío.

- Herramientas faltantes del notebook: Swish en Network Layer y conexión de arquitecturas moradas al entrenador Curve Fitting; sincronización de entradas 1 / grado polinómico.
- Resumen de capas ejecutadas, formas y parámetros en el informe de curvas, conservando estados BatchNorm y aleatoriedad.
- Plot con puntos, puntos + curva suave de 300 coordenadas, eje X numérico seleccionable, Y logarítmica y descarte inicial del historial.
- Las tres fichas existentes exponen la arquitectura de alta capacidad; se mantienen 18 fichas y se reutilizan los cálculos de datos, escalado, regularización y entrenamiento.


## v0.5.2 — 2026-10-31

- Auditoría de escalado por nodo: método, ámbito/filas de ajuste, centro/divisor y estadísticas antes/después; distingue X, y, columnas constantes y ramas sin escalado.
- Corrección del checkbox normalize en polinomios: ahora puede desactivar realmente StandardScaler. Todas las redes de la ficha temporal EUR/USD se normalizan; las fichas originales conservan sus opciones.
- Ajuste explícito de PolynomialFeatures con TR, validación de matrices finitas/nombres de escalador y métricas de curvas tras invertir el centrado.
- Pruebas de límites temporales, columnas constantes, ventanas sin duplicación, folds HPO, objetivo en unidades originales e invariancia al cambiar −2…2 por −1…1.


## v0.5.1 — 2026-10-31

- Blueprint del notebook documentado EUR/USD: fuente de 15 años, cierre mensual y coordenada artificial; siete ramas OLS/neuronales con benchmark conjunto.
- Tres fichas: inicio rápido, épocas/arquitecturas originales y evaluación temporal separada. Biblioteca ampliada a 18 diseños.
- Nodos Monthly Curve Data y Curve Fitting / Benchmark: activaciones, optimizadores, L2, ReduceLR, épocas y protocolos configurables.
- Métricas vectoriales sin broadcasting, RMSE en pips y tiempos; guías, mapa de celdas y notebook acompañante ejecutable con el motor del proyecto.


## v0.5.0 — 2026-10-31

- Biblioteca integrada con diez infografías originales y 15 blueprints ejecutables, organizados por área.
- Cargar/editar/ejecutar, guardar copias personales, archivar el diseño anterior e importar/exportar un diseño o la colección completa; formato JSON versionado compatible con grafos anteriores.
- Nodo Learning Experiment: comparación de SGD/RMSprop/AdamW, regularización/dirección, HPO temporal, CNN de dos capas, LSTM/GRU/bidireccionales, PCA/AE/DAE, CVAE/cGAN/cDCGAN multiactivo y Double DQN.
- Protocolos intradía en bps separados del objetivo close-to-close anterior; selección por validación, costes explícitos y aislamiento de test.
- Informes por experimento con tablas, métricas y gráficos seleccionables desde Plot; dimensiones de entrada visibles y derivadas de características.
- Corrección de los estados finales bidireccionales en el entrenador general.
- Guía de uso, alcance y procedencia; hashes SHA256 de imágenes, pruebas de todas las plantillas, persistencia/importación y ausencia de selección con test.


## v0.4.1 — 2026-10-31

- Panel de indicadores del portafolio completo con 11 tarjetas y selector de cartera; pesos y referencia visibles.
- Métricas de cartera, activos y benchmark separadas en la API, conservando la tabla anterior y compatibilidad con resultados previos.
- Explicaciones para Sharpe, Sortino y OLS no definidos.
- Validación del retorno agregado frente a promedios incorrectos y prueba de renderizado de todas las tarjetas.


## v0.4.0 — 2026-10-31

- Plot con títulos, origen, identificación de nodo, paleta de ocho colores, colores por serie y leyendas personalizadas. Cambios de presentación inmediatos sin reentrenar.
- Nodos Portfolio Data, Portfolio / Markowitz y Risk Metrics, con pines de portafolio independientes.
- Hasta 20 activos, benchmark, pesos personalizados, Markowitz de máximo Sharpe y mínima varianza, pesos iguales y evaluación temporal separada.
- ROI, CAGR, VaR/CVaR histórico, Sharpe, Sortino, alpha/beta OLS, volatilidad y drawdown, con convenciones visibles.
- Estimación de covarianza con shrinkage o muestra, límite de peso, rebalanceo diario o buy-and-hold, costes de entrada/rebalanceo/salida.
- Panel de métricas/pesos y gráficos de equity, log-retorno acumulado, drawdown, precios y pesos.


## v0.3.1 — 2026-10-31

- Columna CumulativeLogReturn calculada como la suma acumulada de los LogReturn retenidos tras el calentamiento.
- Disponible en Plot y en la selección de características de entrada.


## v0.3.0 — 2026-10-31

- Monitor de ejecución con nodo activo, tiempo transcurrido, filas disponibles, progreso por nodos y pérdidas por época. Electron y navegador reciben eventos WebSocket.
- Corrección de diagnóstico para EURUSD=X y otros activos sin volumen: VWAP produce un mensaje explícito para desactivarlo en lugar de eliminar silenciosamente todas las filas.
- Errores de preparación con cantidades de filas, secuencias, divisiones y recomendaciones concretas; se distingue ejecución detenida de cálculo activo.
- Resumen visible de arquitectura y selección de características. Entrada sincronizada automáticamente y comprobación previa de incompatibilidades.
- Nodo Plot configurable: datos/indicadores, TR/VA/TE, pronósticos, pérdidas, equity y señales, con líneas, áreas o barras.
- Ejemplo completo de red 16 → 64 ReLU → 32 ReLU → 1 con gráficos de indicadores y pérdidas.
- README con banner, badges y enlace a versión etiquetada en GitHub.

## v0.2.0 — 2026-10-31

- Indicadores seleccionables y configurables: VWAP, SMA, EMA, MACD, RSI y bandas de Bollinger.
- Selección de características de entrada; arquitectura compuesta por Network Input, capas y Network Output.
- Duplicación, ramificaciones, unión de características y ejemplo 16 → 64 → 32 → 1.

## v0.1.0 — 2026-10-31

- Base Electron/React/Python con lienzo Blueprint, modelos PyTorch, API, backtest, importación y exportación JSON.
