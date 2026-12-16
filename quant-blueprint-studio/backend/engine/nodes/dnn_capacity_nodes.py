"""Redes DNN · capacidad: una o varias redes densas ReLU (capasxunidades) ajustadas a la curva de cierres mensuales.

Herramienta independiente («1x256, 3x256» por defecto, como el capítulo 5): MAE, MSE, RMSE y R² por red y partición,
curva aprendida de cada una, pérdida por época y reporte estructurado. in_sample = descriptivo; temporal = TR entrena,
VA decide la parada temprana y TE se mide una sola vez.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from . import ols_report as R
from .cap5_reports import NOTE_COORD, PALETTE, _line, _lines, _scatter
from .fundamentals_nodes import Progress, _configs, _epochs, _splits, dnn_model, fit_dnn, n_params, predict
from .ml_pipeline_nodes import _report
from .study_nodes import chart, metrics as error_metrics


def dnn_capacity(frame: pd.DataFrame, p: dict[str, Any], progress: Progress = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    if 'Close' not in frame.columns:
        raise ValueError('Conecta cierres mensuales (Monthly Curve Data) o un frame con Close.')
    n, raw = len(frame), frame['Close'].to_numpy(float)
    x = frame['Coordinate'].to_numpy(float) if 'Coordinate' in frame.columns else np.linspace(-2, 2, n)
    if n < 24 or not (np.isfinite(x).all() and np.isfinite(raw).all()):
        raise ValueError('Se necesitan al menos 24 observaciones finitas.')
    configs = _configs(p.get('configs', '1x256,3x256'), 'Redes')
    mode = str(p.get('evaluation', 'in_sample'))
    if mode not in ('in_sample', 'temporal'):
        raise ValueError('Evaluación: in_sample o temporal.')
    epochs, seed = _epochs(p, 1500), int(p.get('seed', 100))
    lr, patience = float(p.get('lr', .001)), int(p.get('patience', 100))
    if not (1e-6 <= lr <= .1 and 1 <= patience <= 1000):
        raise ValueError('Tasa de aprendizaje 0.000001–0.1 y paciencia 1–1000.')
    tr_r, va_r = float(p.get('train_ratio', .6)), float(p.get('val_ratio', .2))
    if mode == 'temporal' and not (.3 <= tr_r <= .8 and .05 <= va_r <= .3 and tr_r + va_r <= .95):
        raise ValueError('Temporal: TR 30–80 %, VA 5–30 %, TE ≥ 5 %.')
    a, b = (int(n * tr_r), int(n * (tr_r + va_r))) if mode == 'temporal' else (n, n)
    if mode == 'temporal' and min(a, b - a, n - b) < 5:
        raise ValueError('Cada partición necesita al menos 5 observaciones.')
    mean = float(raw[:a].mean())
    y = raw - mean
    sets = {'muestra': slice(0, n)} if mode == 'in_sample' else {'TR': slice(0, a), 'VA': slice(a, b), 'TE': slice(b, n)}
    ref = 'muestra' if mode == 'in_sample' else 'TE'
    grid = np.linspace(float(x.min()), float(x.max()), 240)
    table, fits, curves, hists = [], {}, {}, {}
    for hl, hu in configs:
        name = f'DNN {hl}×{hu}'
        if progress:
            progress({'detail': name})
        torch.manual_seed(seed)
        net = dnn_model(hl, hu)
        if mode == 'temporal':
            h = fit_dnn(net, x[:a], y[:a], epochs, (x[a:b], y[a:b]), patience, 'val_loss', lr)
        else:
            h = fit_dnn(net, x, y, epochs, lr=lr)
        fit = predict(net, x)
        fits[name], curves[name], hists[name] = fit, predict(net, grid), h
        row: dict[str, Any] = {'modelo': name, 'capas': hl, 'unidades': hu, 'parámetros': n_params(net), 'épocas': len(h['loss']), 'mejor época': h.get('best_epoch') or len(h['loss'])}
        for nm, sl in sets.items():
            m = error_metrics(y[sl], fit[sl])
            row.update({f'{nm} MAE': m['MAE'], f'{nm} MSE': m['MSE'], f'{nm} RMSE': m['RMSE'], f'{nm} R²': m['R²']})
        table.append(row)
    pick = ref if mode == 'in_sample' else 'VA'
    best = min(table, key=lambda r: r[f'{pick} RMSE'])
    base = float(np.sqrt(np.mean((raw[sets[ref]] - mean) ** 2)))
    report = _dnn_report(table, hists, fits, curves, grid, x, raw, mean, mode, (a, b, n), sets, best, pick, ref, base, epochs, seed, lr, patience)
    out = frame.copy()
    out.attrs = dict(frame.attrs)
    for nm, fit in fits.items():
        out[f'{nm.replace(" ", "_")}_fit'.replace('×', 'x')] = fit + mean
    charts = [chart('Datos y curva de cada red (centrado)', [{'coordinate': float(xi), 'actual': float(yi), **{k.replace(' ', '_'): float(v[i]) for k, v in fits.items()}} for i, (xi, yi) in enumerate(zip(x, y))],
                    ['actual', *[k.replace(' ', '_') for k in fits]], 'coordinate')]
    for c in charts:
        c['in_report'] = True
    metrics = {'red elegida (parámetros)': float(best['parámetros']), **{k: best[f'{ref} {k}'] for k in ('MAE', 'MSE', 'RMSE', 'R²')}}
    return out, _report('dnn_capacity', report=report, selected=best['modelo'], scope='ajuste en muestra completa (in-sample)' if mode == 'in_sample' else 'temporal · TR entrena · VA para la parada · TE una vez',
                        features=['Coordinate'] if 'Coordinate' in frame.columns else ['índice −2…2'],
                        splits={'train': a, 'validation': b - a, 'test': n - b} if mode == 'temporal' else _splits(n), metrics=metrics, table=table, charts=charts,
                        notes=[f'Objetivo = Close − media{" de TR" if mode == "temporal" else ""} ({mean:.6f}). Redes ReLU densas con RMSprop, lote 32, lr {lr:g}, {epochs} épocas, semilla {seed}.', NOTE_COORD,
                               'PyTorch, no Keras: el error será parecido, no idéntico, al del libro.'])


def _dnn_report(table, hists, fits, curves, grid, x, raw, mean, mode, size, sets, best, pick, ref, base, epochs, seed, lr, patience) -> dict[str, Any]:
    a, b, n = size
    temporal = mode == 'temporal'
    names = [r['modelo'] for r in table]
    rep = R.Report(f'Redes DNN · capacidad: {" y ".join(names)}')
    rep.equation = 'ŷ = Wₗ · ReLU( … ReLU(W₁·x + b₁) … ) + bₗ   ·   capacidad = capas × unidades'
    rep.formulas = ['Capa oculta: h = ReLU(W·x + b) con u unidades; la salida es lineal', 'Parámetros de una red 1→u→…→u→1: u·2 + (capas − 1)·(u² + u) + u + 1', 'Pérdida = MSE; RMSE = √MSE; R² = 1 − SRC/STC']
    rep.card('data', 'Datos', f'{n} cierres mensuales; entrada = coordenada −2…2 y objetivo = Close − media{" de TR" if temporal else ""} ({mean:.5f}).', NOTE_COORD, 'muestra')
    if temporal:
        rep.metrics('data', [('Observaciones', n), ('TR', a), ('VA', b - a), ('TE', n - b)], 'Tamaños')
    for r in table:
        rep.card('method', r['modelo'], f'{r["capas"]} capa(s) oculta(s) × {r["unidades"]} unidades ReLU · {r["parámetros"]:,} parámetros entrenables.',
                 'A más unidades y capas, más funciones distintas puede representar la red (mayor capacidad).')
    rep.card('method', 'Entrenamiento', f'RMSprop · lr {lr:g} · lote 32 · hasta {epochs} épocas · semilla {seed}' + (f' · parada temprana sobre VA (paciencia {patience})' if temporal else ''),
             'Con la misma semilla el resultado es reproducible; cambia la semilla para medir la variabilidad.')
    R.evaluation_card(rep, mode, a, b, n)
    cols = ['Red', 'Parámetros', 'Épocas', 'Mejor época'] + [f'{nm} {k}' for nm in sets for k in ('MAE', 'MSE', 'RMSE', 'R²')]
    rep.table('results', 'Error por red y partición (centrado)', cols, [[r['modelo'], r['parámetros'], r['épocas'], r['mejor época'], *[r[c] for c in cols[4:]]] for r in table], 'rmse')
    colors = {nm: PALETTE[(2 * k + 1) % len(PALETTE)] for k, nm in enumerate(names)}
    traces = [_scatter('Datos', x, raw, '#8fb8ff', 5)] if not temporal else [_scatter(f'Datos {nm}', x[sl], raw[sl], c, 6) for (nm, sl), c in zip(sets.items(), ('#5ad1a8', '#ffd166', '#ff7a90'))]
    traces += [_line(nm, grid, curves[nm] + mean, colors[nm], 4 if nm == best['modelo'] else 2.5) for nm in names]
    _lines(rep, 'results', 'Datos originales y curva aprendida por cada red', 'Coordenada (−2…2)', 'Close', traces, ('Cada color es una red; la línea gruesa es la de menor error.' if len(names) > 1 else 'Puntos = datos por partición; la curva rosa es lo que aprendió la red (fuera de TR una red ReLU extrapola casi en línea recta).'), 'residuos')
    if len(table) > 1:
        _lines(rep, 'results', 'Capacidad frente a error', 'Parámetros entrenables', f'RMSE {pick}',
               [_scatter(r['modelo'], [r['parámetros']], [r[f'{pick} RMSE']], colors[r['modelo']], 14) for r in table], 'Más parámetros no garantizan menos error si el entrenamiento no converge.')
    loss = []
    for nm in names:
        h = hists[nm]
        ep = list(range(1, len(h['loss']) + 1))
        win = min(25, len(ep))
        smooth = pd.Series(h['loss']).rolling(win, min_periods=1).mean().to_numpy()  # ventana creciente al inicio: sin salto artificial
        loss.append(_line(f'{nm} · MSE TR (media móvil {win})', ep, smooth, colors[nm], 3))
        if temporal:
            loss.append(_line(f'{nm} · MSE VA', ep, h['val_loss'], colors[nm], 1.5))
            if h.get('best_epoch'):
                loss.append(_scatter(f'{nm} · mejor época {h["best_epoch"]} (pesos restaurados)', [h['best_epoch']], [h['val_loss'][h['best_epoch'] - 1]], '#ffffff', 11))
    _lines(rep, 'results', 'MSE por época', 'Época', 'MSE (centrado)', loss, 'La media móvil muestra la tendencia; RMSprop oscila entre épocas.', 'sobreajuste', ylog=True)
    for r in table:
        h = hists[r['modelo']]
        tr = h['loss']
        tail, mid = np.mean(tr[-max(5, len(tr) // 10):]), np.mean(tr[len(tr) // 2: len(tr) // 2 + max(5, len(tr) // 10)])
        stopped = h.get('stopped')
        rep.check('diagnostics', f'Convergencia · {r["modelo"]}', 'exito' if stopped or tail <= mid else 'alerta',
                  f'{r["épocas"]} épocas' + (f'; se detuvo y restauró los pesos de la época {r["mejor época"]} (mejor MSE VA).' if stopped else f'; MSE TR {R.g(tr[0])} → {R.g(tr[-1])}.'), 'La parada temprana evitó seguir sobreajustando TR.' if stopped else 'El entrenamiento terminó o la pérdida sigue bajando poco.' if tail <= mid else 'La pérdida no mejora en la segunda mitad: sube las épocas o baja el lr.', 'sobreajuste')
    if temporal:
        for r in table:
            gap = r['VA RMSE'] / r['TR RMSE'] if r['TR RMSE'] else float('nan')
            rep.check('validation', f'Brecha TR → VA · {r["modelo"]}', 'exito' if gap < 1.5 else 'alerta', f'RMSE VA {R.g(r["VA RMSE"])} frente a TR {R.g(r["TR RMSE"])} (×{R.g(gap, 3)}).',
                      'Generaliza de forma comparable.' if gap < 1.5 else 'La red memoriza TR.', 'sobreajuste')
        te_base = float(np.sqrt(np.mean((raw[b:] - mean) ** 2)))
        beats = best['TE RMSE'] < te_base
        rep.check('validation', 'TE frente a la línea base (media de TR)', 'exito' if beats else 'alerta', f'RMSE TE {R.g(best["TE RMSE"])} · línea base {R.g(te_base)}.',
                  'La red mejora a la media en datos futuros.' if beats else 'Fuera de TR una red ReLU extrapola en línea recta: no mejora a la media. Es esperable con una coordenada artificial.', 'validacion')
    else:
        rep.check('validation', 'Alcance de la medida', 'info', 'Error medido con los mismos datos del ajuste.', 'Más capacidad siempre baja el MSE en muestra; si generaliza se mide con evaluación temporal o validación cruzada.', 'sobreajuste')
    skill = 1 - best[f'{ref} RMSE'] / base if base else float('nan')
    rep.card('conclusion', 'Veredicto', f'{best["modelo"]}: RMSE {ref} {R.g(best[f"{ref} RMSE"])} (R² {R.g(best[f"{ref} R²"])} frente a la media de {ref}, que puede ser muy negativo cuando esa partición varía poco; {abs(skill):.0%} {"menos" if skill > 0 else "más"} de error que la media).')
    rep.reading = [f'{best["modelo"]} ({best["parámetros"]:,} parámetros) es la red con menor error{" en VA" if temporal else " de ajuste"}.',
                   (f'Entre {names[0]} ({table[0]["parámetros"]:,} par.) y {names[-1]} ({table[-1]["parámetros"]:,} par.) el RMSE {ref} va de {R.g(table[0][f"{ref} RMSE"])} a {R.g(table[-1][f"{ref} RMSE"])}: la capacidad extra {"mejora" if table[-1][f"{ref} RMSE"] < table[0][f"{ref} RMSE"] else "no mejora"} el resultado.' if len(table) > 1 else 'Con una sola configuración no hay comparación de capacidad.'),
                   ('Es una medida honesta: TE no intervino en el entrenamiento ni en la parada.' if temporal else 'Es una medida de muestra: una red grande puede aproximar casi cualquier curva.')]
    rep.cautions = [NOTE_COORD, 'PyTorch no reproduce bit a bit el Keras del libro; los errores serán parecidos, no idénticos.']
    rep.step('Compara con las herramientas «OLS» y «Evaluador de polinomios» sobre los mismos datos.')
    rep.step('Cambia la semilla o las capas/unidades para medir cuánto varía el resultado.' if temporal else 'Prueba la evaluación temporal para ver si la capacidad extra generaliza.')
    return rep.build()


STEPS = {'dnn_capacity': dnn_capacity}
