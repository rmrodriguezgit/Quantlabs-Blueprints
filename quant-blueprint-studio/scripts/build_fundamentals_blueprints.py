"""Genera los Blueprints del Capítulo 5 · Machine Learning (un módulo = un Blueprint).

Uso:  python scripts/build_fundamentals_blueprints.py
Escribe public/blueprints/cap5-*.json y sincroniza las entradas en public/blueprints/library.json y
src/renderer/data/library.json. Después ejecuta scripts/organize_library.py para ordenar por categoría.

Módulos 1–2 reutilizan herramientas existentes (source, curve_data, center, curve_fit, plot);
módulos 3–6 usan las herramientas nuevas cap5_* (backend/engine/nodes/fundamentals_nodes.py).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BP = ROOT / 'public/blueprints'
CATEGORY = 'Fundamentos ML · Capítulo 5'
SOURCE = ('source', 'source', 'EUR/USD · yfinance (EURUSD=X)', {'source': 'yfinance', 'ticker': 'EURUSD=X', 'years': 15})
MONTHLY = ('monthly', 'curve_data', 'Cierres mensuales + coordenada −2…2', {'exclude_incomplete_month': False})
CURVE = {'evaluation': 'in_sample', 'widths': '256', 'degree': 5, 'activation': 'ReLU', 'optimizer': 'RMSprop', 'normalize': False, 'epochs': 1500,
         'batch_size': 32, 'lr': 0.001, 'l2': 0, 'reduce_lr': False, 'train_ratio': 0.65, 'val_ratio': 0.15, 'patience': 100, 'seed': 100}


def plot(title: str, **extra: Any) -> dict[str, Any]:
    return {'title': title, 'plot_source': 'auto', 'plot_columns': '', 'study_chart': 0, 'chart_type': 'scatter_line', 'color': 'Mint',
            'x_column': 'coordinate', 'scatter_columns': 'actual', 'y_scale': 'linear', **extra}


def build_graph(nodes: list[tuple[str, str, str, dict[str, Any]]], edges: list[tuple[str, str, str]], columns: int = 4) -> dict[str, Any]:
    """nodes: (id, kind, label, params) en orden de colocación; edges: (origen, destino, pin)."""
    return {'nodes': [{'id': i, 'type': 'blueprint', 'position': {'x': 40 + 320 * (n % columns), 'y': 60 + 240 * (n // columns)},
                       'data': {'kind': k, 'label': label, 'params': params}} for n, (i, k, label, params) in enumerate(nodes)],
            'edges': [{'id': f'{a}-{b}', 'source': a, 'target': b, 'sourceHandle': pin, 'targetHandle': pin, 'animated': True} for a, b, pin in edges]}


def chain(*tools: tuple[str, str, str, dict[str, Any]]) -> dict[str, Any]:
    nodes = [SOURCE, MONTHLY, *tools]
    return build_graph(nodes, [(a[0], b[0], 'frame') for a, b in zip(nodes, nodes[1:])])


COMMON = ['Datos: EUR/USD real (EURUSD=X, 15 años) vía yfinance, como en el capítulo. Sin internet elige «synthetic» en Market Data: es un precio sintético de otra escala, los resultados son sólo ilustrativos.',
          'La coordenada −2…2 es una feature artificial sin poder explicativo: el capítulo la usa para ilustrar ML como proceso, no para predecir el tipo de cambio.',
          'Implementación PyTorch/scikit-learn del código Keras del libro: las curvas y errores serán parecidos, no idénticos.']

EXAMPLES: list[dict[str, Any]] = [
    {'id': 'cap5-1-datos', 'area': '1 · Datos y aprendizaje', 'title': 'Cap. 5 · 1 Datos: serie mensual y conjunto de muestra',
     'description': 'Importa EUR/USD, lo remuestrea a cierres mensuales, crea la feature sintética y centra las etiquetas: el conjunto de muestra de todo el capítulo (Fig. 5-1 y 5-2).',
     'instructions': ['Aprender = mejorar en una tarea T según una medida P con experiencia E; aquí T es estimación, P el MSE y E las observaciones.',
                      'Pulsa Execute Blueprint: el primer gráfico es la serie mensual y el segundo, etiquetas centradas frente a la feature.',
                      'El centrado usa toda la muestra: es descriptivo. Los módulos 4 y 6 recalculan sólo con TR o respetan el tiempo.', *COMMON],
     'graph': lambda: build_graph([SOURCE, MONTHLY,
                                   ('center', 'center', 'Centrar etiquetas (media de la muestra)', {'columns': 'Close', 'prefix': 'Centered_', 'fit_fraction': 1}),
                                   ('serie', 'plot', 'Fig. 5-1 · EUR/USD mensual', {'plot_source': 'columns', 'chart_type': 'line', 'plot_columns': 'Close', 'title': 'EUR/USD monthly', 'color': 'Mint'}),
                                   ('muestra', 'plot', 'Fig. 5-2 · Sample Data Set', {'plot_source': 'columns', 'chart_type': 'scatter', 'x_column': 'Coordinate', 'plot_columns': 'Centered_Close',
                                                                                    'title': 'Sample Data Set · features vs labels', 'color': 'Coral'})],
                                  [('source', 'monthly', 'frame'), ('monthly', 'center', 'frame'), ('monthly', 'serie', 'frame'), ('center', 'muestra', 'frame')])},
    {'id': 'cap5-2-exito', 'area': '2 · Éxito: OLS y redes', 'title': 'Cap. 5 · 2 Éxito: OLS, polinomio grado 5 y red 1→256→1 medidos con MSE',
     'description': 'Éxito = MSE entre etiquetas y predicción. Compara tres modelos sobre los mismos cierres mensuales: la recta de «OLS», un polinomio de grado 5 con «Evaluador de polinomios» y una red densa 1→256→1 de 769 parámetros.',
     'instructions': ['Rama «OLS»: regresión lineal simple (grado 1) del cierre sobre la coordenada −2…2. Es la línea base: coeficientes, p-valores y MAE, MSE, RMSE y R².',
                      'Rama «Evaluador de polinomios»: OLS con monomios hasta grado 5 (rango 5–5; amplía a 1–10 en el Inspector). Su informe reproduce la salida del libro: coeficientes de np.polyfit, MSE (Fig. 5-3) y la tabla «muestras | MSE» al ampliar los datos (grado 3 sobre las primeras 10, 30, 50… filas).',
                      'Rama inferior: red 1→256 ReLU→1 con RMSprop y 1500 épocas; el último gráfico es el MSE por época.',
                      'Evaluation=in_sample: miden aproximación, no capacidad de pronóstico. Para extrapolar en el tiempo cambia a temporal en el Inspector (las dos herramientas OLS lo admiten).', *COMMON],
     'graph': lambda: build_graph(
         [SOURCE, MONTHLY,
          ('ols', 'ols', 'OLS · recta (grado 1)', {'y_column': 'Close', 'x_column': 'Coordinate', 'evaluation': 'in_sample'}),
          ('poly', 'poly_evaluator', 'Polinomio · grado 5', {'degree_min': 5, 'degree_max': 5, 'evaluation': 'in_sample', 'plot_degrees': '5', 'learning': 'si', 'learning_degree': 3, 'learning_start': 10, 'learning_step': 20}),
          ('dnn', 'curve_fit', 'Red · 1→256 ReLU→1', {'name': 'Red · 1→256 ReLU→1', 'variant': 'dense', **CURVE}),
          ('dnn-fit', 'plot', 'Red · datos y curva', plot('Red · datos y curva', color='Orange')),
          ('dnn-loss', 'plot', 'Red · MSE por época', plot('Red · MSE por época', study_chart=2, chart_type='line', x_column='epoch', color='Violet'))],
         [('source', 'monthly', 'frame'), ('monthly', 'ols', 'frame'), ('monthly', 'poly', 'frame'), ('monthly', 'dnn', 'frame'),
          ('dnn', 'dnn-fit', 'tensor'), ('dnn', 'dnn-loss', 'tensor')])},
    {'id': 'cap5-3-capacidad', 'area': '3 · Capacidad', 'title': 'Cap. 5 · 3 Capacidad: grado OLS y tamaño de la red',
     'description': 'La capacidad define qué funciones puede aprender el modelo: grado en OLS; capas y unidades en una red. Tres herramientas independientes: OLS (recta), Evaluador de polinomios (grados 1,3,5,7,9,11) y Redes DNN (1x256, 3x256).',
     'instructions': ['Rama «OLS»: la recta (grado 1) con coeficientes, p-valores y MAE, MSE, RMSE y R². OLS sólo modela ecuaciones de primer grado.',
                      'Rama «Evaluador de polinomios»: un OLS por grado 1, 3, 5, 7, 9 y 11 (lista explícita en «Grados explícitos»); AIC/BIC, F secuencial y curvas de colores por grado.',
                      'Rama «Redes DNN · capacidad»: redes 1x256 (769 parámetros) y 3x256 (132 353) con curva aprendida y MSE por época. Cambia «Redes capasxunidades» para otras capacidades.',
                      'El MSE en muestra siempre baja al subir la capacidad: no prueba que el modelo generalice. Cambia a evaluación temporal en el Inspector para ver TR / VA / TE.', *COMMON],
     'graph': lambda: build_graph(
         [SOURCE, MONTHLY,
          ('ols', 'ols', 'OLS · recta (grado 1)', {'y_column': 'Close', 'x_column': 'Coordinate', 'evaluation': 'in_sample'}),
          ('poly', 'poly_evaluator', 'Polinomio · grados 1,3,5,7,9,11', {'degrees': '1,3,5,7,9,11', 'evaluation': 'in_sample', 'plot_degrees': '1,3,5,7,9,11', 'learning': 'no'}),
          ('dnn', 'dnn_capacity', 'DNN · 1x256 y 3x256', {'configs': '1x256,3x256', 'evaluation': 'in_sample', 'epochs': 1500, 'seed': 100})],
         [('source', 'monthly', 'frame'), ('monthly', 'ols', 'frame'), ('monthly', 'poly', 'frame'), ('monthly', 'dnn', 'frame')])},
    {'id': 'cap5-4-evaluacion', 'area': '4 · Evaluación', 'title': 'Cap. 5 · 4 Evaluación: TR / VA / TE, sobreajuste y early stopping',
     'description': 'Divide en entrenamiento, validación y test (50/25/25 cronológico). Tres herramientas independientes: OLS (recta), Evaluador de polinomios (grados 1,5,9,13,17,21) y Redes DNN (2x256 con early stopping sobre VA).',
     'instructions': ['Partición cronológica 50/25/25: en series financieras barajar mezcla el futuro con el pasado.',
                      'Rama «OLS»: la recta (grado 1) con TR / VA / TE.',
                      'Rama «Evaluador de polinomios»: un modelo por grado 1,5,9,13,17,21; el MSE de TR sólo baja, el de VA sube al sobreajustar y VA elige el grado. TE se mide una vez.',
                      'Rama «Redes DNN · capacidad»: red 2x256 entrenada con TR y detenida por early stopping sobre VA (paciencia 100); TE una vez.',
                      'El objetivo se centra con la media de TR: VA y TE no influyen en el ajuste ni en la elección.', *COMMON],
     'graph': lambda: build_graph(
         [SOURCE, MONTHLY,
          ('ols', 'ols', 'OLS · recta (grado 1)', {'y_column': 'Close', 'x_column': 'Coordinate', 'evaluation': 'temporal', 'train_ratio': 0.5, 'val_ratio': 0.25}),
          ('poly', 'poly_evaluator', 'Polinomio · grados 1,5,9,13,17,21', {'degrees': '1,5,9,13,17,21', 'evaluation': 'temporal', 'train_ratio': 0.5, 'val_ratio': 0.25, 'plot_degrees': '1,5,9,13,17,21', 'learning': 'no'}),
          ('dnn', 'dnn_capacity', 'DNN · 2x256 (early stopping)', {'configs': '2x256', 'evaluation': 'temporal', 'train_ratio': 0.5, 'val_ratio': 0.25, 'epochs': 3000, 'patience': 100, 'seed': 100})],
         [('source', 'monthly', 'frame'), ('monthly', 'ols', 'frame'), ('monthly', 'poly', 'frame'), ('monthly', 'dnn', 'frame')])},
    {'id': 'cap5-5-sesgo-varianza', 'area': '5 · Sesgo y varianza', 'title': 'Cap. 5 · 5 Sesgo y varianza: lineal frente a grado 9',
     'description': 'Con pocos datos, un ajuste lineal tiene alto sesgo (error alto y parecido en TR y VA) y uno de grado 9 alta varianza (error ≈ 0 en TR y muy malo en VA).',
     'instructions': ['Usa los 20 primeros puntos: TR en posiciones pares y VA en impares. Compara MSE, R², sesgo (|l−p| medio) y varianza de las predicciones.',
                      'El R² muy negativo del modelo de alta varianza en VA significa que predice peor que la media.',
                      'Cambia los grados bajo/alto o el número de puntos para ver cómo cambia el equilibrio.', *COMMON],
     'tool': ('biasvar', 'cap5_biasvar', 'Sesgo y varianza', {'points': 20, 'low_degree': 1, 'high_degree': 9})},
    {'id': 'cap5-6-validacion-cruzada', 'area': '6 · Validación cruzada', 'title': 'Cap. 5 · 6 Validación cruzada: K-Fold, barajado y TimeSeriesSplit',
     'description': 'Prueba varias particiones TR/VA para no depender de un único corte: OLS polinómico por grado con 5 pliegues y, opcionalmente, redes. Compara esquemas para ver la fuga de futuro.',
     'instructions': ['Esquema kfold (el del capítulo): los pliegues de los extremos obligan a extrapolar y puntúan peor; el central, mejor.',
                      'kfold_shuffle y timeseries se comparan en la segunda tabla/gráfico con OLS de grado 5: el barajado parece mejor porque interpola entre vecinos.',
                      'Activa «Incluir redes neuronales» para comparar baja (1×36) y alta (3×256) capacidad; tarda más.',
                      'El R² se recorta en los gráficos (parámetro clip) para que se lean; la tabla guarda los valores exactos.', *COMMON],
     'tool': ('crossval', 'cap5_crossval', 'Validación cruzada', {'scheme': 'kfold', 'folds': 5, 'degrees': '0,1,2,3,4,5,6,7,8,9', 'focus_degree': 5, 'dnn': False,
                                                                'dnn_configs': '1x36,3x256', 'epochs': 300, 'clip_r2': -10, 'seed': 100})},
]


def entry(ex: dict[str, Any]) -> dict[str, Any]:
    graph = ex['graph']() if 'graph' in ex else chain(ex['tool'])
    return {'id': ex['id'], 'title': ex['title'], 'area': ex['area'], 'category': CATEGORY, 'description': ex['description'],
            'instructions': ex['instructions'], 'graph': graph}


def main() -> None:
    built = {ex['id']: entry(ex) for ex in EXAMPLES}
    for eid, e in built.items():
        (BP / f'{eid}.json').write_text(json.dumps({'format': 'quantlabs-blueprint-library', 'schemaVersion': 1, 'entries': [e]}, ensure_ascii=False, indent=2) + '\n')
    for lib in (BP / 'library.json', ROOT / 'src/renderer/data/library.json'):
        data = json.loads(lib.read_text())
        kept = [e for e in data['entries'] if e['id'] not in built]
        data['entries'] = [*kept, *built.values()]
        lib.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(f'{len(built)} Blueprints del Capítulo 5 escritos.')


if __name__ == '__main__':
    main()
