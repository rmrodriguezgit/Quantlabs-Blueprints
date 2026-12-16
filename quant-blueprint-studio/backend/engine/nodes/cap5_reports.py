"""Reportes estructurados de las herramientas del capítulo 5 (capacidad, evaluación, sesgo-varianza, validación cruzada).

Mismo formato que las herramientas OLS: bloques, chequeos con estado, figuras Plotly, glosario y «lectura de los resultados».
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .ols_report import Report, g

PALETTE = ['#4cc9f0', '#f72585', '#b5e48c', '#ffd166', '#9d4edd', '#ff9f1c', '#2ec4b6', '#e76f51', '#90be6d', '#c77dff']
NOTE_COORD = 'La coordenada −2…2 es artificial: sirve para ver cómo se comportan los modelos, no para pronosticar.'


def _lines(rep: Report, block: str, title: str, xt: str, yt: str, traces: list[dict[str, Any]], found: str = '', term: str = '', ylog: bool = False) -> None:
    rep.figure(block, 'lines', title, {'xtitle': xt, 'ytitle': yt, 'ylog': ylog, 'traces': traces}, term, found)


def _scatter(name: str, x: Any, y: Any, color: str, size: int = 6) -> dict[str, Any]:
    return {'name': name, 'mode': 'markers', 'x': np.asarray(x, float).tolist(), 'y': np.asarray(y, float).tolist(), 'color': color, 'size': size}


def _line(name: str, x: Any, y: Any, color: str, width: int = 2) -> dict[str, Any]:
    ys = [float(v) if np.isfinite(v) else None for v in np.asarray(y, float)]  # None = hueco (JSON válido, la línea se corta)
    return {'name': name, 'mode': 'lines', 'x': np.asarray(x, float).tolist(), 'y': ys, 'color': color, 'width': width}


def _times(v: float) -> str:
    return 'más de un millón de veces' if v > 1e6 else f'{v:,.0f} veces'.replace(',', ' ') if v >= 100 else f'{v:.1f} veces'


def capacity_report(*, n: int, f: np.ndarray, l: np.ndarray, fits: dict[str, np.ndarray], table: list[dict[str, Any]], epochs: int, mono: bool, best: dict[str, Any]) -> dict[str, Any]:
    rep = Report('Capacidad: ajuste de OLS y redes sobre los cierres mensuales')
    ols = [r for r in table if r['familia'] == 'OLS']
    dnn = [r for r in table if r['familia'] == 'DNN']
    rep.equation = 'MSE = (1/n) · Σ (yᵢ − ŷᵢ)²   ·   capacidad = grado (OLS) · capas × unidades (red)'
    rep.formulas = ['Polinomio grado d: ŷ = b₀ + b₁x + … + b_d·x^d  (d + 1 parámetros)', 'Red 1→u→1 ReLU: ŷ = W₂·ReLU(W₁x + b₁) + b₂  (3u + 1 parámetros)', 'MSE = SRC / n']
    rep.card('data', 'Datos', f'{n} cierres mensuales; entrada = coordenada −2…2, objetivo = Close − media.', NOTE_COORD, 'muestra')
    rep.card('method', 'Evaluación sobre la misma muestra', 'Todos los modelos se ajustan y se miden con las mismas observaciones.',
             'Mide cuánto puede aproximar cada modelo; no mide capacidad de generalizar.', 'sobreajuste')
    rep.card('method', 'Modelos comparados', f'{len(ols)} OLS (grados {", ".join(r["capacidad"].split()[-1] for r in ols)}) y {len(dnn)} redes ({epochs} épocas).',
             'Capacidad = lo que el modelo puede llegar a representar: más grado, más capas o más unidades significan más parámetros.')
    rows = [[r['modelo'], r['familia'], r['parámetros'], r['MSE'], r['MSE'] / best['MSE']] for r in sorted(table, key=lambda r: r['MSE'])]
    rep.table('results', 'MSE de ajuste por modelo (ordenado)', ['Modelo', 'Familia', 'Parámetros', 'MSE', 'MSE ÷ mejor'], rows, 'rmse')
    traces = [_scatter('Datos', f, l, '#8fb8ff', 5)]
    for k, (name, fit) in enumerate(fits.items()):
        traces.append(_line(name, f, fit, PALETTE[k % len(PALETTE)], 4 if name == best['modelo'] else 2))
    _lines(rep, 'results', 'Datos y curva de cada modelo', 'Coordenada (−2…2)', 'Close centrado', traces, 'Cada color es un modelo; la línea gruesa es el de menor MSE.', 'residuos')
    fam = {'OLS': '#4cc9f0', 'DNN': '#f72585'}
    _lines(rep, 'results', 'MSE frente a parámetros (escala log)', 'Parámetros entrenables', 'MSE de ajuste',
           [{**_scatter(k, [r['parámetros'] for r in table if r['familia'] == k], [r['MSE'] for r in table if r['familia'] == k], fam[k], 11)} for k in fam if any(r['familia'] == k for r in table)],
           'Cada punto es un modelo: más parámetros no siempre es menor error si el optimizador no converge.')
    rep.check('diagnostics', 'MSE OLS frente al grado', 'exito' if mono else 'alerta', 'El MSE baja al subir el grado.' if mono else 'El MSE no baja de forma monótona con el grado.',
              'Con mínimos cuadrados, más monomios nunca empeoran el ajuste en muestra.' if mono else 'Suele indicar mal condicionamiento numérico en grados altos; revisa el número de condición.', 'mco')
    if dnn:
        top_ols = min(ols, key=lambda r: r['MSE'])
        better = min(dnn, key=lambda r: r['MSE'])
        win = better['MSE'] < top_ols['MSE']
        rep.check('diagnostics', 'Red frente al mejor OLS', 'info', f'{better["modelo"]}: MSE {g(better["MSE"])} ({better["parámetros"]:,} par.) · {top_ols["modelo"]}: {g(top_ols["MSE"])} ({top_ols["parámetros"]} par.).',
                  ('La red aproxima mejor la forma, pero con muchísimos más parámetros.' if win else 'El polinomio aproxima igual o mejor con una fracción de los parámetros; la red no siempre converge en 1500 épocas.'))
    rep.check('validation', 'Alcance de esta medida', 'info', 'Error medido con los datos del ajuste.', 'Sólo prueba que el modelo puede aproximar la curva. Si generaliza se mide en «Evaluación» y «Validación cruzada».', 'sobreajuste')
    rep.card('conclusion', 'Veredicto', f'Menor MSE de ajuste: {best["modelo"]} ({g(best["MSE"])}, {best["parámetros"]:,} parámetros).',
             'Mejor aproximación no es mejor modelo: aquí no se ha probado fuera de muestra.')
    rep.reading = [f'{best["modelo"]} es el que más se acerca a los datos ({g(best["MSE"])} de MSE).',
                   'El error de ajuste baja cuando crece la capacidad; eso es esperable y no prueba que el modelo sirva para pronosticar.',
                   f'Con {len(table)} modelos el MSE va de {g(max(r["MSE"] for r in table))} (peor) a {g(best["MSE"])} (mejor): un factor ×{g(max(r["MSE"] for r in table) / best["MSE"], 3)}.']
    rep.cautions = ['MSE en muestra: no usar para elegir el modelo final.', NOTE_COORD, 'PyTorch no reproduce bit a bit el Keras del libro.']
    rep.step('Pasa a «Evaluación» para ver TR/VA/TE y el grado que elige VA.')
    rep.step('Usa «Validación cruzada» para no depender de un solo corte.')
    return rep.build()


def evaluation_report(*, mode: str, sizes: tuple[int, int, int], lookahead: bool, mean_tr: float, f: np.ndarray, l: np.ndarray, idx: tuple[np.ndarray, np.ndarray, np.ndarray],
                      sweep: list[dict[str, Any]], d_best: int, te_pred: dict[str, np.ndarray], te_mse: dict[str, float], hist: dict[str, Any] | None, net_label: str,
                      monitor: str, patience: int) -> dict[str, Any]:
    ntr, nva, nte = sizes
    i_tr, i_va, i_te = idx
    rep = Report(f'Evaluación TR / VA / TE: elección del grado OLS{" y red" if hist else ""}')
    rep.equation = f'grado elegido = argmin MSE(VA)  →  Polinomio grado {d_best}'
    rep.formulas = ['TR ajusta los parámetros · VA elige hiperparámetros (grado, parada) · TE se mide una sola vez', 'Brecha = MSE(VA) − MSE(TR)']
    rep.card('data', 'Datos y partición', f'Partición {mode}: TR {ntr} · VA {nva} · TE {nte}. Objetivo centrado con la media de TR ({mean_tr:.5f}).',
             'VA y TE no participan en el centrado: así no se filtra información.', 'validacion')
    rep.metrics('data', [('TR', ntr), ('VA', nva), ('TE', nte)], 'Tamaños')
    rep.card('method', 'Barrido de grados', f'Grados {", ".join(str(r["grado"]) for r in sweep)} ajustados sólo con TR.', 'Se compara su MSE en TR y en VA; el de menor VA gana.', 'sobreajuste')
    if hist:
        rep.card('method', 'Red con parada temprana', f'{net_label} · monitor {monitor} · paciencia {patience}.', 'Entrena hasta que el monitor deja de mejorar y restaura la mejor época.')
    rep.table('results', 'MSE por grado en TR y VA', ['Grado', 'MSE TR', 'MSE VA', 'Brecha VA−TR', 'Veredicto'],
              [[r['grado'], r['MSE TR'], r['MSE VA'], r['brecha VA−TR'], 'Elegido' if r['grado'] == d_best else ('Sobreajuste' if r['brecha VA−TR'] > 3 * max(r['MSE TR'], 1e-12) and r['grado'] > d_best else 'Comparable' if r['grado'] < d_best else '—')] for r in sweep], 'mse')
    _lines(rep, 'results', 'Sobreajuste: MSE en TR y VA por grado', 'Grado del polinomio', 'MSE',
           [{**_line('MSE TR', [r['grado'] for r in sweep], [r['MSE TR'] for r in sweep], '#4cc9f0', 3), 'mode': 'lines'},
            {**_line('MSE VA', [r['grado'] for r in sweep], [r['MSE VA'] for r in sweep], '#ffd166', 3)},
            {**_scatter(f'Elegido: grado {d_best}', [d_best], [next(r['MSE VA'] for r in sweep if r['grado'] == d_best)], '#ff7a90', 13)}],
           'TR siempre baja con el grado; VA toca fondo y vuelve a subir: ahí empieza el sobreajuste.', 'sobreajuste', ylog=True)
    order = np.argsort(f[i_te])
    traces = [_scatter('Datos TE', f[i_te], l[i_te], '#ff7a90', 7)]
    for k, (name, pred) in enumerate(te_pred.items()):
        traces.append(_line(f'{name} sobre TE', f[i_te][order], np.asarray(pred)[order], PALETTE[k * 2 % len(PALETTE)], 3))
    _lines(rep, 'results', 'Predicciones sobre TE', 'Coordenada (−2…2)', 'Close centrado', traces, 'TE se evalúa una sola vez, con el modelo ya elegido.')
    if hist:
        ep = list(range(1, len(hist['loss']) + 1))
        _lines(rep, 'results', f'Red · MSE por época (monitor: {monitor})', 'Época', 'MSE', [_line('loss (TR)', ep, hist['loss'], '#4cc9f0', 2), _line('val_loss (VA)', ep, hist['val_loss'], '#ffd166', 2),
               _scatter(f'Época restaurada ({hist["best_epoch"]})', [hist['best_epoch']], [hist['val_loss'][hist['best_epoch'] - 1]], '#ff7a90', 12)] if hist.get('best_epoch') else
               [_line('loss (TR)', ep, hist['loss'], '#4cc9f0', 2), _line('val_loss (VA)', ep, hist['val_loss'], '#ffd166', 2)], f'Entrenó {len(ep)} épocas.', 'sobreajuste', ylog=True)
    best = next(r for r in sweep if r['grado'] == d_best)
    rep.metrics('results', [('Grado elegido (VA)', d_best), ('MSE VA', best['MSE VA']), *[(f'MSE TE {k}', v) for k, v in te_mse.items()]], 'Resultado final')
    rep.check('diagnostics', 'Mirada al futuro', 'alerta' if lookahead else 'exito', 'TR contiene fechas posteriores a TE.' if lookahead else 'Todo TR es anterior a TE.',
              'La partición aleatoria mezcla pasado y futuro: válida para datos no temporales, optimista en series financieras.' if lookahead else 'Sin fuga temporal: la medida en TE es honesta.', 'validacion')
    gap = best['MSE VA'] / max(best['MSE TR'], 1e-12)
    rep.check('diagnostics', 'Brecha VA frente a TR (grado elegido)', 'exito' if gap < 2 else 'alerta', f'MSE VA {g(best["MSE VA"])} · MSE TR {g(best["MSE TR"])} (×{g(gap, 3)}).',
              'Generaliza de forma comparable.' if gap < 2 else 'El modelo rinde claramente peor fuera de TR.', 'sobreajuste')
    te_ols = te_mse['OLS']
    rep.check('validation', 'TE frente a VA (OLS)', 'exito' if te_ols <= 2 * best['MSE VA'] else 'alerta', f'MSE TE {g(te_ols)} · MSE VA {g(best["MSE VA"])}.',
              'La elección por VA se sostiene en datos nuevos.' if te_ols <= 2 * best['MSE VA'] else 'TE es mucho peor que VA: la serie cambió de régimen o VA era demasiado optimista.', 'validacion')
    if 'DNN' in te_mse:
        rep.check('validation', 'Red frente a OLS en TE', 'info', f'Red {g(te_mse["DNN"])} · Polinomio grado {d_best} {g(te_ols)}.',
                  'La red gana en TE.' if te_mse['DNN'] < te_ols else 'OLS iguala o supera a la red en TE con muchos menos parámetros.')
    rep.card('conclusion', 'Veredicto', f'VA elige Polinomio grado {d_best}; MSE TE {g(te_ols)}.', 'Esa es la cifra que se puede defender fuera de muestra, porque TE no intervino en ninguna decisión.')
    rep.reading = [f'El grado {d_best} es el mejor compromiso: sube el grado y el error en TR baja, pero el de VA se degrada.',
                   f'En TE el modelo elegido tiene MSE {g(te_ols)}, frente a {g(best["MSE VA"])} en VA.', *([f'La red terminó en {len(hist["loss"])} épocas y restauró la {hist["best_epoch"]}.'] if hist else [])]
    rep.cautions = [NOTE_COORD, 'Con monitor «loss» la parada no mira VA; «val_loss» es la opción segura.']
    rep.step('Compara con «Validación cruzada» para confirmar que el grado no depende de este corte.')
    return rep.build()


def biasvar_report(*, pts: int, low: int, high: int, f_tr: np.ndarray, l_tr: np.ndarray, f_va: np.ndarray, l_va: np.ndarray, models: dict[str, np.ndarray], table: list[dict[str, Any]], lim: float) -> dict[str, Any]:
    names = list(models)
    by = {(r['modelo'], r['conjunto']): r for r in table}
    rep = Report(f'Sesgo y varianza: grado {low} frente a grado {high}')
    rep.equation = 'Error esperado = sesgo² + varianza + ruido'
    rep.formulas = ['Sesgo = |y − ŷ| medio', 'Varianza = Var(ŷ)', 'R² < 0 ⇒ peor que predecir la media']
    rep.card('data', 'Datos', f'Primeros {pts} puntos: TR = posiciones pares ({len(f_tr)}), VA = impares ({len(f_va)}).', 'Pocos datos hacen visible el compromiso: el grado alto casi interpola.', 'muestra')
    rep.card('method', 'Dos modelos', f'{names[0]} y {names[1]}, ajustados sólo con TR.', 'Un modelo rígido (alto sesgo) frente a uno flexible (alta varianza).', 'sobreajuste')
    rep.table('results', 'Errores por modelo y conjunto', ['Modelo', 'Conjunto', 'MSE', 'R²', 'Sesgo |y−ŷ|', 'Varianza de ŷ'], [[r['modelo'], r['conjunto'], r['MSE'], r['R2'], r['sesgo |l−p|'], r['varianza de p']] for r in table], 'mse')
    grid = np.linspace(f_tr.min(), f_va.max(), 160)
    traces = [_scatter('Datos TR', f_tr, l_tr, '#5ad1a8', 8), _scatter('Datos VA', f_va, l_va, '#ffd166', 8)]
    for k, nm in enumerate(names):
        traces.append(_line(nm, grid, np.where(np.abs(np.polyval(models[nm], grid)) <= lim, np.polyval(models[nm], grid), np.nan), ['#4cc9f0', '#f72585'][k], 3))
    _lines(rep, 'results', 'Ajustes con pocos datos', 'Coordenada (−2…2)', 'Close centrado', traces, 'La curva rígida no sigue los puntos; la flexible pasa por TR y se desbarata entre ellos (la parte que sale de la ventana no se dibuja).', 'residuos')
    bias, var = names
    gap = by[(var, 'VA')]['MSE'] / max(by[(var, 'TR')]['MSE'], 1e-12)
    rep.metrics('results', [(f'MSE VA {bias}', by[(bias, 'VA')]['MSE']), (f'MSE VA {var}', by[(var, 'VA')]['MSE']), ('VA/TR alta varianza', _times(gap))], 'Resumen')
    sub = by[(bias, 'VA')]['MSE'] / max(by[(bias, 'TR')]['MSE'], 1e-12)
    rep.check('diagnostics', 'Alto sesgo (subajuste)', 'info' if sub < 3 else 'alerta', f'MSE TR {g(by[(bias, "TR")]["MSE"])} · MSE VA {g(by[(bias, "VA")]["MSE"])}: error alto y parecido en ambos.',
              'Se comporta como el modelo rígido esperado: el error es de forma, no de datos.' if sub < 3 else 'El error de VA es mucho mayor que el de TR: no es sólo sesgo.', 'sobreajuste')
    rep.check('diagnostics', 'Alta varianza (sobreajuste)', 'info' if gap > 10 else 'alerta', f'MSE VA ÷ MSE TR = {_times(gap)}.',
              'Error ≈ 0 en TR y mucho mayor en VA: memoriza los puntos.' if gap > 10 else 'La brecha es moderada; con más puntos o menos grado se reduce todavía más.', 'sobreajuste')
    r2 = by[(var, 'VA')]['R2']
    rep.check('validation', 'R² del modelo flexible en VA', 'exito' if r2 > 0 else 'alerta', f'R² = {g(r2)}.', 'Mejor que la media.' if r2 > 0 else 'Peor que predecir la media: el modelo flexible no vale fuera de TR.', 'r2')
    winner = bias if by[(bias, 'VA')]['MSE'] < by[(var, 'VA')]['MSE'] else var
    rep.card('conclusion', 'Veredicto', f'En VA gana {winner}.', 'Más flexibilidad sólo ayuda si hay datos para sostenerla.')
    rep.reading = [f'El grado {low} se equivoca parecido en TR y VA: sesgo.', f'El grado {high} acierta TR casi perfecto y falla VA {_times(gap)} más: varianza.', f'Gana {winner} en datos no vistos.']
    rep.cautions = [f'Sólo {pts} puntos: la conclusión cambia con otra muestra o semilla.', NOTE_COORD]
    rep.step('Aumenta «puntos» y observa cómo la varianza cae al haber más datos.')
    rep.step('Compara con «Validación cruzada» para ver cuánto cambia el error al variar la partición.')
    return rep.build()


def crossval_report(*, scheme: str, k: int, focus: int, clip: float, table: list[dict[str, Any]], compare: list[dict[str, Any]], best: dict[str, Any], leak: float) -> dict[str, Any]:
    rep = Report(f'Validación cruzada: {scheme}, {k} pliegues')
    rep.equation = 'R² CV = mediana de R²(pliegue j) sobre los j = 1…k'
    rep.formulas = ['k pliegues: cada uno es VA una vez y TR las demás', 'R² = 1 − SRC/STC por pliegue', 'Elegido = mayor R² mediano']
    rep.card('data', 'Esquema', f'{scheme} con {k} pliegues sobre los cierres mensuales.', {'kfold': 'Bloques contiguos sin barajar: cada pliegue extrapola a una zona de la serie.', 'kfold_shuffle': 'Barajado: mezcla pasado y futuro, interpola entre vecinos.',
             'timeseries': 'Expansivo: entrena siempre con el pasado y valida en el futuro.'}.get(scheme, ''), 'validacion')
    rep.card('method', 'Modelos', f'{len(table)} modelos: polinomios por grado (OLS)' + (' y redes.' if any(r['familia'] == 'DNN' for r in table) else '.'), 'La mediana resiste al pliegue extremo que arruina la media.')
    rows = [[r['modelo'], 'Polinomio' if r['familia'] == 'OLS' else r['familia'], r['R² medio'], r['R² mediana'], r['R² peor pliegue'], r['pliegues']] for r in table]
    rep.table('results', 'R² por modelo', ['Modelo', 'Familia', 'R² medio', 'R² mediana', 'Peor pliegue', 'R² por pliegue'], rows, 'r2')
    pos = [r for r in table]
    xs = list(range(len(pos)))
    floor = 1e-6
    _lines(rep, 'results', 'Error relativo a la media por modelo (1 − R², escala log)', 'Modelo (orden de la tabla)', '1 − R²  (1 = igual que la media; <1 mejor)',
           [_line('Predecir la media (1 − R² = 1)', [-.3, len(pos) - .7], [1, 1], '#8ea6bd', 1.5),
            _line('Tendencia de la mediana', xs, [max(1 - r['R² mediana'], floor) for r in pos], '#4cc9f0', 2),
            {**_scatter('Mediana de pliegues', xs, [max(1 - r['R² mediana'], floor) for r in pos], '#4cc9f0', 9), 'text': [r['modelo'] for r in pos]},
            {**_scatter('Peor pliegue', xs, [max(1 - r['R² peor pliegue'], floor) for r in pos], '#f72585', 8), 'text': [r['modelo'] for r in pos]}],
           'Por debajo de la línea gris el modelo gana a la media; por encima es peor. Cada marca es un modelo (grado creciente y luego redes).', 'r2', ylog=True)
    rep.table('results', f'Polinomio grado {focus}: R² según el esquema', ['Esquema', 'R² medio', 'R² mediana'], [[r['esquema'], r['R² medio'], r['R² mediana']] for r in compare], 'validacion')
    rep.check('diagnostics', 'Mejor modelo', 'exito' if best['R² mediana'] > 0 else 'alerta', f'{best["modelo"]}: R² mediano {g(best["R² mediana"])} (peor pliegue {g(best["R² peor pliegue"])}).',
              'Explica más que la media en datos no vistos.' if best['R² mediana'] > 0 else 'Ningún modelo supera a la media: la coordenada no tiene poder explicativo.', 'r2')
    spread = best['R² mediana'] - best['R² peor pliegue']
    rep.check('diagnostics', 'Estabilidad entre pliegues', 'exito' if spread < 1 else 'alerta', f'Distancia mediana–peor pliegue: {g(spread, 3)}.',
              'Resultado estable.' if spread < 1 else 'Un pliegue (normalmente un extremo) cambia mucho el resultado.')
    med = {r['esquema']: r['R² mediana'] for r in compare}
    shuf, ts = med.get('kfold_shuffle', float('nan')), med.get('timeseries', float('nan'))
    rep.check('validation', 'Esquema barajado frente a temporal', 'alerta' if leak > .05 else 'exito', f'R² mediano {g(shuf)} con K-Fold barajado frente a {g(ts)} con TimeSeriesSplit (diferencia {g(leak, 3)}).',
              'Esa diferencia viene de mirar al futuro (interpola entre vecinos); no es rendimiento real en series temporales.' if leak > .05 else 'Sin ventaja engañosa del barajado.', 'validacion')
    rep.card('conclusion', 'Veredicto', f'{best["modelo"]} (R² mediano {g(best["R² mediana"])}).', 'Elegido sin depender de un solo corte; para series, confirma con «timeseries».')
    rep.reading = [f'{best["modelo"]} tiene la mejor mediana de R² entre {len(table)} modelos' + (', pero sigue siendo negativa: ningún modelo supera a la media.' if best['R² mediana'] <= 0 else '.'), f'Los grados altos se hunden en los pliegues extremos (peor pliegue hasta {g(min(r["R² peor pliegue"] for r in table))}).',
                   f'Barajar da R² {g(shuf)} frente a {g(ts)} respetando el orden temporal: la diferencia es fuga de futuro, no mérito del modelo.']
    rep.cautions = ['La escala del gráfico es logarítmica en 1 − R²: lee la tabla para los R² exactos.', NOTE_COORD]
    rep.step('Repite con «timeseries» para series financieras.')
    rep.step('Activa «Incluir redes neuronales» para comparar capacidad baja y alta con los mismos pliegues.')
    return rep.build()
