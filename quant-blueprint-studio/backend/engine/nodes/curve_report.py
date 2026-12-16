"""Reporte estructurado de la red de `curve_fit` (p. ej. 1 → 256 ReLU → 1): mismo formato que el de las herramientas OLS."""
from __future__ import annotations

from typing import Any

import numpy as np

from .ols_report import Report, g


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float('nan')


def network_report(*, label: str, architecture: dict[str, Any] | None, activation: str, optimizer: str, lr: float, l2: float, batch: int, epochs: int, seed: int,
                   mode: str, bounds: tuple[int, int, int], x: np.ndarray, raw: np.ndarray, pred: np.ndarray, mean: float, grid: np.ndarray, smooth: np.ndarray,
                   history: list[dict[str, Any]], seconds: float, params: int, normalize: bool) -> dict[str, Any]:
    a, b, n = bounds
    temporal = mode == 'temporal'
    fitted = pred + mean
    parts = [('TR', slice(0, a)), ('VA', slice(a, b)), ('TE', slice(b, n))] if temporal else [('Muestra', slice(0, n))]
    base = float(raw[:a].mean())
    rows, rm = [], {}
    for name, sl in parts:
        err = raw[sl] - fitted[sl]
        rm[name] = _rmse(raw[sl], fitted[sl])
        rows.append([name, int(len(err)), float(np.mean(np.abs(err))), float(np.mean(err ** 2)), rm[name], _rmse(raw[sl], np.full(len(err), base)),
                     float(1 - np.sum(err ** 2) / np.sum((raw[sl] - raw[sl].mean()) ** 2)) if len(err) > 2 else float('nan')])
    last = parts[-1][0]
    rep = Report(f'{label} · red neuronal sobre cierres mensuales')
    rep.equation = f'ŷ = f(x) con f: 1 → {" → ".join(str(l["output_shape"][-1]) for l in (architecture or {}).get("layers", []) if l["operation"] == "Linear") or "…"}  ·  activación {activation}'
    rep.formulas = ['ŷ = W₂ · ReLU(W₁ · x + b₁) + b₂   (red densa de una capa oculta)', 'Pérdida = MSE(y − ŷ) + λ·Σ‖W‖²   (λ = L2)', 'RMSE = √MSE · R² = 1 − SRC/STC']
    layers = [f'{l["operation"]} {l["input_shape"]}→{l["output_shape"]} ({l["parameters"]:,} par.)' for l in (architecture or {}).get('layers', [])]
    rep.card('data', 'Datos', f'{n} cierres mensuales; la entrada es la coordenada artificial −2…2 y el objetivo es Close centrado en la media de TR ({base:.5f}).',
             'La coordenada no tiene poder explicativo económico: la red sólo aproxima la forma de la serie.', 'muestra')
    if temporal:
        rep.metrics('data', [('Observaciones', n), ('TR', a), ('VA', b - a), ('TE', n - b)], 'Tamaños')
    rep.card('method', 'Arquitectura', ' · '.join(layers) or label, f'{params:,} parámetros entrenables, activación {activation}. Con 256 unidades ReLU la red es un interpolador de tramos lineales muy flexible.')
    rep.card('method', 'Entrenamiento', f'{optimizer} · lr {lr:g} · L2 {l2:g} · lote {batch} · hasta {epochs} épocas · semilla {seed}' + (' · entradas estandarizadas con TR' if normalize else ''),
             'Con la misma semilla el resultado es reproducible; cambia la semilla para medir la variabilidad.')
    if temporal:
        rep.card('method', 'Evaluación temporal TR / VA / TE', f'TR {a} entrena · VA {b - a} elige el checkpoint (parada temprana) · TE {n - b} se mide una sola vez.', 'TE no influye en ninguna decisión.', 'validacion')
    else:
        rep.card('method', 'Evaluación sobre la misma muestra', 'Ajuste y medida con todas las observaciones.', 'Mide aproximación, no capacidad de pronóstico.')
    rep.table('results', 'Error por partición (en precio)', ['Partición', 'n', 'MAE', 'MSE', 'RMSE', 'RMSE línea base', 'R²'], rows, 'rmse')
    rep.figure('results', 'lines', 'Datos originales y curva aprendida por la red', {
        'xtitle': 'Coordenada (−2…2)', 'ytitle': 'Close',
        'traces': [*[{'name': f'Datos {nm}', 'mode': 'markers', 'x': x[sl].tolist(), 'y': raw[sl].tolist(), 'color': c, 'size': 6}
                     for (nm, sl), c in zip(parts, ('#5ad1a8', '#ffd166', '#ff7a90') if temporal else ('#8fb8ff',))],
                   {'name': label, 'mode': 'lines', 'x': grid.tolist(), 'y': (smooth + mean).tolist(), 'color': '#f72585', 'width': 3}]},
               'residuos', 'La curva rosa es lo que la red aprendió; los puntos son los cierres reales por partición.')
    if history:
        best = min(history, key=lambda r: r['validation']) if temporal else history[-1]  # en la muestra la red conserva los pesos finales
        ep = [r['epoch'] for r in history]
        tr = [r['train'] for r in history]
        win = min(25, len(tr))
        smooth_tr = np.convolve(tr, np.ones(win) / win, mode='valid').tolist()
        series = [{'name': 'MSE TR (por época)', 'mode': 'lines', 'x': ep, 'y': tr, 'color': '#2b6f8a', 'width': 1},
                  {'name': f'MSE TR (media móvil {win})', 'mode': 'lines', 'x': ep[win - 1:], 'y': smooth_tr, 'color': '#4cc9f0', 'width': 3}]
        if temporal:
            series.append({'name': 'MSE VA', 'mode': 'lines', 'x': ep, 'y': [r['validation'] for r in history], 'color': '#ffd166', 'width': 2})
        series.append({'name': (f'Checkpoint elegido (época {best["epoch"]})' if temporal else f'Época final ({best["epoch"]})'), 'mode': 'markers', 'x': [best['epoch']], 'y': [best.get('validation', best['train'])], 'color': '#ff7a90', 'size': 12})
        rep.figure('results', 'lines', 'Curva de aprendizaje: MSE por época', {'xtitle': 'Época', 'ytitle': 'MSE (centrado)', 'ylog': True, 'traces': series}, 'sobreajuste',
                   f'{len(history)} épocas ejecutadas de {epochs}; ' + (f'checkpoint elegido por VA en la época {best["epoch"]}.' if temporal else 'el MSE oscila entre lotes (RMSprop): la media móvil muestra la tendencia.'))
        rep.metrics('results', [('Épocas ejecutadas', len(history)), ('Checkpoint' if temporal else 'Época final', best['epoch']), ('MSE final TR', tr[-1]), ('Tiempo (s)', round(seconds, 1))], 'Entrenamiento')
        early = len(history) < epochs
        rep.check('diagnostics', 'Convergencia', 'exito' if early or np.mean(tr[-max(5, len(tr) // 10):]) <= np.mean(tr[len(tr) // 2 - max(5, len(tr) // 10) // 2: len(tr) // 2 + max(5, len(tr) // 10) // 2 + 1]) else 'alerta',
                  f'Parada temprana en la época {len(history)}.' if early else f'Se agotaron las {epochs} épocas; el MSE TR pasó de {g(tr[0])} a {g(tr[-1])}.',
                  'La pérdida dejó de mejorar: el entrenamiento terminó.' if early else 'Si la curva aún baja, sube las épocas o el lr.', 'sobreajuste')
    resid = raw[:b if temporal else n] - fitted[:b if temporal else n]
    sd = float(resid.std()) or 1.0
    outliers = int(np.sum(np.abs(resid - resid.mean()) > 3 * sd))
    rep.check('diagnostics', 'Residuos', 'exito' if outliers == 0 else 'alerta', f'{outliers} residuos a más de 3σ (σ = {g(sd)}).',
              'Sin atípicos fuertes.' if outliers == 0 else 'Hay meses que la red no reproduce; revisa si son eventos de mercado.', 'atipicos')
    if temporal:
        gap = rm['VA'] / rm['TR'] if rm['TR'] else float('nan')
        rep.check('validation', 'Brecha TR → VA', 'exito' if gap < 1.5 else 'alerta', f'RMSE VA {g(rm["VA"])} frente a TR {g(rm["TR"])} (×{g(gap, 3)}).',
                  'Generaliza de forma comparable.' if gap < 1.5 else 'La red memoriza TR: usa L2, menos unidades o parada temprana más corta.', 'sobreajuste')
        rep.check('validation', 'Extrapolación (TE) frente a la línea base', 'exito' if rm['TE'] < _rmse(raw[b:], np.full(n - b, base)) else 'alerta',
                  f'RMSE TE {g(rm["TE"])} · línea base (media de TR) {g(_rmse(raw[b:], np.full(n - b, base)))}.',
                  'La red mejora a la media en datos futuros.' if rm['TE'] < _rmse(raw[b:], np.full(n - b, base)) else 'Fuera de TR una red ReLU extrapola en línea recta: no mejora a la media. Es esperado con una coordenada artificial.', 'validacion')
    else:
        rep.check('validation', 'Alcance de la medida', 'info', 'Error medido con los mismos datos del ajuste.', 'Una red de 256 unidades puede ajustar casi cualquier curva: usa «temporal» para ver el error real.', 'sobreajuste')
    rep.card('conclusion', 'Veredicto', f'RMSE {last} = {g(rm[last])} (R² {g(rows[-1][-1])}).',
             'La red aproxima la forma de la serie' + (' dentro de la muestra.' if not temporal else ', pero juzga TE antes de creerle.'))
    skill = 1 - rm[last] / rows[-1][5] if rows[-1][5] else float('nan')
    rep.reading = [f'La red ({params:,} parámetros) aprende una curva flexible: {"mejora" if skill > 0 else "no mejora"} a la línea base en {last} ({g(rm[last])} frente a {g(rows[-1][5])}, {abs(skill):.0%} {'menos' if skill > 0 else 'más'} de RMSE).',
                   ('Es una medida honesta: TE no intervino en el entrenamiento ni en la parada.' if temporal else 'Es una medida de muestra: con 256 unidades la red puede aproximar casi cualquier curva, por eso el error es bajo.'),
                   'Un MSE de entrenamiento que oscila entre épocas es normal con RMSprop; fíjate en la tendencia (media móvil), no en cada punto.']
    rep.cautions = ['La coordenada −2…2 es artificial: sirve para ver cómo se comportan los modelos, no para pronosticar.', 'PyTorch no reproduce bit a bit el Keras del libro; los errores serán parecidos, no idénticos.']
    rep.step('Compara con OLS y el evaluador de polinomios sobre los mismos datos.')
    rep.step('Prueba la evaluación temporal, L2 > 0 o menos unidades para ver el efecto en TE.')
    return rep.build()
