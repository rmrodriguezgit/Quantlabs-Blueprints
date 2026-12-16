"""Genera las recetas de las tres herramientas OLS: OLS (recta), OLS múltiple y Evaluador de polinomios.

Uso:  python scripts/build_ols_blueprints.py   (después scripts/organize_library.py)
Herramientas: backend/engine/nodes/ols_nodes.py (ols, ols_multiple, poly_evaluator). Todas dan MAE/MSE/RMSE/R².
"""
from __future__ import annotations

import json

from build_fundamentals_blueprints import BP, COMMON, MONTHLY, ROOT, SOURCE, build_graph, chain

CATEGORY, AREA = 'Machine learning clásico y taxonomía', 'Regresión OLS'
FEATS = 'LogReturn,Volatility,RSI,EMA,SMA'
MONTHLY_OHLCV = ('monthly', 'resample', 'Cierres mensuales (OHLCV, último)', {'columns': 'Open,High,Low,Close,Volume', 'frequency': 'ME', 'aggregation': 'last', 'exclude_incomplete': True})

RETIRED = ('ols-polinomios-mensual',)  # sustituido por ols-evaluador-polinomios
EXAMPLES = [
    {'id': 'ols-simple-mensual', 'title': 'OLS · regresión lineal simple sobre cierres mensuales',
     'description': 'Herramienta OLS: recta y = b0 + b1·x del cierre mensual sobre un regresor, con error estándar, t y p-valor de cada coeficiente y MAE, MSE, RMSE y R² por conjunto.',
     'instructions': ['Una herramienta, «OLS»: un solo regresor (por defecto la coordenada artificial −2…2) y una recta. Para otros grados usa «Evaluador de polinomios»; para varios regresores, «OLS múltiple».',
                      'temporal (por defecto): TR 60 % ajusta; VA y TE se miden sin influir en el ajuste. in_sample: todo sobre la muestra (descriptivo).',
                      'La tabla muestra los coeficientes (coef, error estándar, t, p-valor) y los errores por conjunto; el informe añade R² ajustado y el p-valor de F.',
                      'Cambia «Variable dependiente» o «Regresor» en el Inspector (cualquier columna numérica del frame). La salida añade OLS_Fit y OLS_Residual.', *COMMON],
     'graph': lambda: chain(('ols', 'ols', 'OLS · recta', {'y_column': 'Close', 'x_column': 'Coordinate', 'evaluation': 'temporal', 'train_ratio': 0.6, 'val_ratio': 0.2}))},
    {'id': 'ols-multiple-mensual', 'title': 'OLS múltiple · varios rasgos sobre cierres mensuales',
     'description': 'Herramienta OLS múltiple: retorno logarítmico del mes siguiente explicado por LogReturn, Volatility, RSI, EMA y SMA mensuales; coeficientes, betas estandarizadas, VIF, R² ajustado y MAE, MSE, RMSE y R² por conjunto.',
     'instructions': ['Cadena: cierres mensuales → indicadores → limpieza → «OLS múltiple». La herramienta divide el tiempo (TR/VA/TE), ajusta con TR y compara con una línea base (media de TR).',
                      'Los rasgos de t predicen el objetivo de t+1 (modo next); el modo same lo usa en el mismo periodo y no admite el objetivo entre los rasgos.',
                      'VIF > 10 avisa de multicolinealidad; la beta estandarizada permite comparar la influencia de rasgos de distinta escala.',
                      'Con pocas filas mensuales y rasgos casi sin información, un R² ≤ 0 en VA/TE es lo esperable. La salida añade OLS_Prediction y Split.', *COMMON],
     'graph': lambda: build_graph([('source', 'source', 'EUR/USD · yfinance (EURUSD=X)', SOURCE[3]), MONTHLY_OHLCV,
                                   ('features', 'features', 'Indicadores sobre cierres mensuales', {'lags': 0, 'use_rsi': True, 'use_ema': True, 'use_sma': True, 'use_macd': False, 'use_vwap': False, 'use_bb': False}),
                                   ('clean', 'ml_clean', 'Limpieza', {'missing': 'drop'}),
                                   ('ols', 'ols_multiple', 'OLS múltiple', {'target': 'LogReturn', 'target_mode': 'next', 'features': FEATS, 'evaluation': 'temporal', 'train_ratio': 0.6, 'val_ratio': 0.2})],
                                  [(a, b, 'frame') for a, b in [('source', 'monthly'), ('monthly', 'features'), ('features', 'clean'), ('clean', 'ols')]])},
    {'id': 'ols-evaluador-polinomios', 'title': 'Evaluador de polinomios · grados 1 a 10 sobre cierres mensuales',
     'description': 'Herramienta Evaluador de polinomios: ajusta OLS de grado 1 a 10 sobre los cierres mensuales y compara MAE, MSE, RMSE y R² por grado; VA elige el grado y TE se mide una vez.',
     'instructions': ['Una herramienta, «Evaluador de polinomios»: tabla con parámetros, MAE, MSE, RMSE y R² por grado y conjunto, gráficos del error frente al grado y de las curvas.',
                      'temporal (por defecto): TR 60 % ajusta, VA 20 % elige el grado por RMSE y TE 20 % se mide una vez. En TE los grados altos extrapolan muy mal; el gráfico recorta el error para poder leerlo.',
                      'in_sample: ajuste y medida sobre toda la muestra; el error sólo baja con el grado y no mide pronóstico.',
                      'Cambia el rango de grados o los que se dibujan en el Inspector. Para una sola recta usa «OLS».', *COMMON],
     'graph': lambda: chain(('poly', 'poly_evaluator', 'Evaluador de polinomios · grados 1–10', {'degree_min': 1, 'degree_max': 10, 'evaluation': 'temporal', 'train_ratio': 0.6, 'val_ratio': 0.2, 'plot_degrees': '1,3,5,10'}))},
]


def main() -> None:
    built = {}
    for ex in EXAMPLES:
        built[ex['id']] = {'id': ex['id'], 'title': ex['title'], 'area': AREA, 'category': CATEGORY, 'description': ex['description'],
                           'instructions': ex['instructions'], 'graph': ex['graph']()}
        (BP / f"{ex['id']}.json").write_text(json.dumps({'format': 'quantlabs-blueprint-library', 'schemaVersion': 1, 'entries': [built[ex['id']]]}, ensure_ascii=False, indent=2) + '\n')
    for lib in (BP / 'library.json', ROOT / 'src/renderer/data/library.json'):
        data = json.loads(lib.read_text())
        data['entries'] = [*[e for e in data['entries'] if e['id'] not in built and e['id'] not in RETIRED], *built.values()]
        lib.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    for rid in RETIRED:
        (BP / f'{rid}.json').unlink(missing_ok=True)
    print(f'{len(built)} recetas OLS escritas; retiradas: {", ".join(RETIRED)}')


if __name__ == '__main__':
    main()
