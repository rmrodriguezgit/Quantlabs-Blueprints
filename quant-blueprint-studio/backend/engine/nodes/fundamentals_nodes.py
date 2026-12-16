"""Fundamentos de Machine Learning (Capítulo 5): cuatro herramientas independientes.

Entrada común: «Monthly Curve Data» (columnas ``Close`` y ``Coordinate``). Cada herramienta devuelve el
mismo frame (más ``Split`` en la evaluación) y publica su informe con tabla, métricas y gráficos.

  cap5_capacity    · Capacidad        OLS por grado y DNN por capas × unidades → parámetros y MSE
  cap5_evaluation  · Evaluación       TR/VA/TE, sobreajuste OLS, early stopping y test una sola vez
  cap5_biasvar     · Sesgo-varianza   alto sesgo (grado bajo) frente a alta varianza (grado alto)
  cap5_crossval    · Valid. cruzada   K-Fold, K-Fold barajado y TimeSeriesSplit; OLS y DNN

Éxito (Polinomio grado 5, curva de aprendizaje, DNN 1→256→1) ya lo cubre ``curve_fit``; los datos, ``curve_data``.
El objetivo se centra con la media de toda la muestra, como en el capítulo: es descriptivo, y las
particiones de la evaluación reportan por separado TR, VA y TE.
"""
from __future__ import annotations

import warnings
from copy import deepcopy
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit
from torch import nn

from .cap5_reports import biasvar_report, capacity_report, crossval_report, evaluation_report
from .ml_pipeline_nodes import _report
from .study_nodes import chart

Progress = Callable[[dict[str, Any]], None] | None
FEATURES = ['Coordinate']


# ---------------------------------------------------------------- helpers
def _xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if not {'Close', 'Coordinate'}.issubset(frame.columns):
        raise ValueError('Conecta «Monthly Curve Data»: se necesitan las columnas Close y Coordinate.')
    f = frame['Coordinate'].to_numpy(float)
    raw = frame['Close'].to_numpy(float)
    if len(f) < 24 or not (np.isfinite(f).all() and np.isfinite(raw).all()):
        raise ValueError('Se necesitan al menos 24 observaciones mensuales finitas.')
    return f, raw - raw.mean()


def _ints(text: Any, name: str, lo: int, hi: int, limit: int) -> list[int]:
    try:
        values = [int(s) for s in str(text).replace(';', ',').split(',') if s.strip()]
    except ValueError:
        raise ValueError(f'{name}: enteros separados por coma.') from None
    if not values or len(values) > limit or any(not lo <= v <= hi for v in values):
        raise ValueError(f'{name}: entre 1 y {limit} valores en {lo}…{hi}.')
    return list(dict.fromkeys(values))


def _configs(text: Any, name: str = 'Redes') -> list[tuple[int, int]]:
    """«1x256, 3x256» → [(1, 256), (3, 256)]: capas ocultas × unidades por capa."""
    out = []
    for item in [s.strip().lower() for s in str(text).split(',') if s.strip()]:
        try:
            hl, hu = (int(v) for v in item.split('x'))
        except ValueError:
            raise ValueError(f'{name}: usa el formato capasxunidades, p. ej. 1x256,3x256.') from None
        if not (1 <= hl <= 5 and 1 <= hu <= 512):
            raise ValueError(f'{name}: 1–5 capas y 1–512 unidades.')
        out.append((hl, hu))
    if not out or len(out) > 3:
        raise ValueError(f'{name}: entre 1 y 3 configuraciones.')
    return out


def _epochs(p: dict[str, Any], default: int) -> int:
    e = int(p.get('epochs', default))
    if not 1 <= e <= 5000:
        raise ValueError('Épocas entre 1 y 5000.')
    return e


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def polyfit(f: np.ndarray, l: np.ndarray, deg: int) -> np.ndarray:
    if deg >= len(f):
        raise ValueError(f'Grado {deg} con sólo {len(f)} puntos de ajuste: reduce el grado o aumenta los datos.')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # RankWarning: mal condicionado es justo lo que se quiere mostrar
        return np.polyfit(f, l, deg)


def dnn_model(hl: int, hu: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    n_in = 1
    for _ in range(hl):
        layers += [nn.Linear(n_in, hu), nn.ReLU()]
        n_in = hu
    return nn.Sequential(*layers, nn.Linear(n_in, 1))


def n_params(model: nn.Module) -> int:
    return sum(v.numel() for v in model.parameters() if v.requires_grad)


def _t(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32).reshape(-1, 1)


def fit_dnn(model: nn.Module, f: np.ndarray, l: np.ndarray, epochs: int, val: tuple[np.ndarray, np.ndarray] | None = None,
            patience: int | None = None, monitor: str = 'loss', lr: float = 1e-3, batch: int = 32) -> dict[str, Any]:
    """MSE + RMSprop con minibatches (como Keras). ``patience`` activa EarlyStopping sobre ``monitor``
    ('loss' o 'val_loss') y restaura los mejores pesos."""
    if patience is not None and monitor == 'val_loss' and val is None:
        raise ValueError('Early stopping sobre val_loss necesita datos de validación.')
    x, y = _t(f), _t(l)
    xv, yv = (_t(val[0]), _t(val[1])) if val is not None else (None, None)
    opt = torch.optim.RMSprop(model.parameters(), lr=lr)
    hist: dict[str, Any] = {'loss': [], 'val_loss': [], 'best_epoch': None, 'stopped': False}
    best, state, stale = np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x)).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        hist['loss'].append(total / len(x))
        if xv is not None:
            model.eval()
            with torch.no_grad():
                hist['val_loss'].append(float(nn.functional.mse_loss(model(xv), yv)))
        if not np.isfinite(hist['loss'][-1]):
            raise ValueError('Pérdida no finita: reduce la tasa de aprendizaje.')
        if patience is not None:
            current = hist['val_loss' if monitor == 'val_loss' else 'loss'][-1]
            if current < best:
                best, state, stale, hist['best_epoch'] = current, deepcopy(model.state_dict()), 0, epoch + 1
            else:
                stale += 1
                if stale >= patience:
                    hist['stopped'] = True
                    break
    if state is not None:
        model.load_state_dict(state)
    return hist


def predict(model: nn.Module, f: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(_t(f)).numpy().reshape(-1).astype(float)


def _seed(p: dict[str, Any]) -> int:
    seed = int(p.get('seed', 100))
    torch.manual_seed(seed)
    return seed


def _splits(n: int) -> dict[str, int]:
    return {'train': n, 'validation': 0, 'test': 0}


def _out(frame: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    out = extra if extra is not None else frame.copy()
    out.attrs = dict(frame.attrs)
    return out


def _rows(f: np.ndarray, l: np.ndarray, **series: np.ndarray) -> list[dict[str, float]]:
    return [{'coordinate': float(f[i]), 'actual': float(l[i]), **{k: float(v[i]) for k, v in series.items()}} for i in range(len(f))]


def _clip(rows: list[dict[str, Any]], lo: float, hi: float) -> list[dict[str, Any]]:
    return [{k: (float(np.clip(v, lo, hi)) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]


# ---------------------------------------------------------------- M3 · capacidad
def capacity(frame: pd.DataFrame, p: dict[str, Any], progress: Progress = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    f, l = _xy(frame)
    degrees = _ints(p.get('ols_degrees', '1,3,5,7,9,11'), 'Grados del polinomio', 0, 21, 8)
    configs = _configs(p.get('dnn_configs', '1x256,3x256')) if p.get('dnn', True) else []
    epochs, seed = _epochs(p, 1500), _seed(p)
    table, fits = [], {}
    for d in degrees:
        fit = np.polyval(polyfit(f, l, d), f)
        fits[f'Polinomio grado {d}'] = fit
        table.append({'modelo': f'Polinomio grado {d}', 'familia': 'OLS', 'capacidad': f'grado {d}', 'parámetros': d + 1, 'MSE': mse(l, fit)})
    for hl, hu in configs:
        if progress:
            progress({'detail': f'DNN {hl}×{hu}'})
        torch.manual_seed(seed)
        net = dnn_model(hl, hu)
        fit_dnn(net, f, l, epochs)
        fit = predict(net, f)
        fits[f'DNN {hl}×{hu}'] = fit
        table.append({'modelo': f'DNN {hl}×{hu}', 'familia': 'DNN', 'capacidad': f'{hl} capas × {hu}', 'parámetros': n_params(net), 'MSE': mse(l, fit)})
    ols = [r for r in table if r['familia'] == 'OLS']
    mono = all(a['MSE'] >= b['MSE'] - 1e-12 for a, b in zip(ols, ols[1:]))
    best = min(table, key=lambda r: r['MSE'])
    notes = ['Capacidad = qué relaciones puede aprender el modelo: grado máximo en OLS; capas y unidades en la red (definen sus parámetros).',
             f'Sobre la muestra completa el MSE OLS {"baja de forma monótona" if mono else "no baja de forma monótona"} con el grado: ajuste, no capacidad de generalizar.',
             'Más capacidad siempre mejora el ajuste dentro de la muestra; si generaliza se mide en «Evaluación» y «Validación cruzada».',
             f'Objetivo = Close − media de la muestra; coordenada artificial −2…2 sin poder explicativo. Épocas DNN: {epochs}; PyTorch, no Keras: los MSE no serán idénticos.']
    charts = [chart('Datos y ajustes por capacidad', _rows(f, l, **{k.replace(' ', '_'): v for k, v in fits.items()}), ['actual', *[k.replace(' ', '_') for k in fits]], 'coordinate'),
              chart('MSE por modelo (ajuste en muestra)', [{'modelo': r['modelo'], 'MSE': r['MSE']} for r in table], ['MSE'], 'modelo', 'bar'),
              chart('Parámetros entrenables por modelo', [{'modelo': r['modelo'], 'parámetros': r['parámetros']} for r in table], ['parámetros'], 'modelo', 'bar')]
    for c in charts: c['in_report'] = True
    report = capacity_report(n=len(f), f=f, l=l, fits=fits, table=table, epochs=epochs, mono=mono, best=best)
    return _out(frame), _report('cap5_capacity', report=report, selected=best['modelo'], scope='ajuste en muestra completa (in-sample)', features=FEATURES,
                                splits=_splits(len(f)), metrics={'mejor MSE': best['MSE'], 'MSE Polinomio grado mínimo': ols[0]['MSE'] if ols else 0.0},
                                table=table, charts=charts, notes=notes)


# ---------------------------------------------------------------- M4 · evaluación
def evaluation(frame: pd.DataFrame, p: dict[str, Any], progress: Progress = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    f, l = _xy(frame)
    n, mode = len(f), str(p.get('split', 'chronological'))
    if mode not in ('chronological', 'random'):
        raise ValueError('Partición: chronological o random.')
    te_r, va_r = float(p.get('test_ratio', .25)), float(p.get('val_ratio', .25))
    if not (.05 <= te_r <= .4 and .05 <= va_r <= .4 and te_r + va_r <= .7):
        raise ValueError('TE y VA entre 5 % y 40 %, juntos hasta 70 %.')
    n_te, n_va = int(te_r * n), int(va_r * n)
    if mode == 'random':
        ind = np.random.default_rng(int(p.get('seed', 100))).permutation(n)
        i_te, i_va, i_tr = np.sort(ind[:n_te]), np.sort(ind[n_te:n_te + n_va]), np.sort(ind[n_te + n_va:])
    else:
        idx = np.arange(n)
        i_tr, i_va, i_te = idx[:n - n_te - n_va], idx[n - n_te - n_va:n - n_te], idx[n - n_te:]
    if min(len(i_tr), len(i_va), len(i_te)) < 5:
        raise ValueError('Cada partición necesita al menos 5 observaciones.')
    lookahead = bool(i_tr.max() > i_te.min())
    close = frame['Close'].to_numpy(float)
    l = close - close[i_tr].mean()  # media sólo de TR: ni VA ni TE influyen en el centrado
    degrees = _ints(p.get('degrees', '1,5,9,13,17,21'), 'Grados del polinomio', 0, 21, 8)
    degrees = [d for d in degrees if d < len(i_tr)]
    if not degrees:
        raise ValueError('Ningún grado es menor que el tamaño de TR.')
    sweep, regs = [], {}
    for d in degrees:
        regs[d] = polyfit(f[i_tr], l[i_tr], d)
        m_tr, m_va = mse(l[i_tr], np.polyval(regs[d], f[i_tr])), mse(l[i_va], np.polyval(regs[d], f[i_va]))
        sweep.append({'grado': d, 'MSE TR': m_tr, 'MSE VA': m_va, 'brecha VA−TR': m_va - m_tr})
    d_best = min(sweep, key=lambda r: r['MSE VA'])['grado']
    split = np.empty(n, dtype=object)
    split[i_tr], split[i_va], split[i_te] = 'TR', 'VA', 'TE'
    metrics = {'grado elegido (VA)': float(d_best), 'MSE TE OLS': mse(l[i_te], np.polyval(regs[d_best], f[i_te]))}
    table = [{'bloque': 'OLS · barrido de grados', **r} for r in sweep]
    charts = [chart('Sobreajuste OLS · MSE en TR y VA por grado', [{'grado': r['grado'], 'MSE TR': r['MSE TR'], 'MSE VA': r['MSE VA']} for r in sweep], ['MSE TR', 'MSE VA'], 'grado')]
    te_pred = {'OLS': np.polyval(regs[d_best], f[i_te])}
    notes = [f'Objetivo centrado con la media de TR ({close[i_tr].mean():.6f}); en esta herramienta el centrado no usa VA ni TE.',
             f'Partición {mode}: TR {len(i_tr)} · VA {len(i_va)} · TE {len(i_te)}. VA elige hiperparámetros; TE se mide una sola vez al final.',
             'ALERTA: la partición aleatoria mezcla pasado y futuro (TR contiene fechas posteriores a TE). Es válida para datos no temporales; en series financieras usa «chronological».' if lookahead
             else 'Partición cronológica: todo TR es anterior a TE; no hay mirada al futuro.',
             f'VA elige Polinomio grado {d_best}. Un grado mayor baja el MSE en TR pero el de VA acaba subiendo: sobreajuste.']
    hist, net_label, monitor, patience = None, '', 'val_loss', 0
    if p.get('dnn', True):
        hl, hu, epochs = int(p.get('hidden_layers', 2)), int(p.get('hidden_units', 256)), _epochs(p, 3000)
        patience, monitor = int(p.get('patience', 100)), str(p.get('monitor', 'val_loss'))
        if not (1 <= hl <= 5 and 1 <= hu <= 512 and 1 <= patience <= 1000 and monitor in ('loss', 'val_loss')):
            raise ValueError('DNN: 1–5 capas, 1–512 unidades, paciencia 1–1000 y monitor loss o val_loss.')
        if progress:
            progress({'detail': f'DNN {hl}×{hu} con early stopping'})
        _seed(p)
        net = dnn_model(hl, hu)
        h = fit_dnn(net, f[i_tr], l[i_tr], epochs, (f[i_va], l[i_va]), patience, monitor)
        te_pred['DNN'] = predict(net, f[i_te])
        hist, net_label = h, f'DNN {hl}×{hu}'
        metrics.update({'MSE TE DNN': mse(l[i_te], te_pred['DNN']), 'épocas entrenadas': float(len(h['loss'])), 'mejor época': float(h['best_epoch'] or 0)})
        table.append({'bloque': 'DNN · early stopping', 'grado': f'{hl}×{hu}', 'MSE TR': mse(l[i_tr], predict(net, f[i_tr])), 'MSE VA': mse(l[i_va], predict(net, f[i_va])),
                      'brecha VA−TR': h['best_epoch'] or 0})
        step = max(1, len(h['loss']) // 300)
        charts.append(chart(f'DNN · MSE por época (monitor: {monitor})', [{'epoch': i + 1, 'loss': h['loss'][i], 'val_loss': h['val_loss'][i]} for i in range(0, len(h['loss']), step)], ['loss', 'val_loss'], 'epoch'))
        notes.append(f'Early stopping sobre {monitor}, paciencia {patience}: entrenó {len(h["loss"])} épocas, restaura la época {h["best_epoch"]}. '
                     'Con monitor=loss (como el capítulo) la parada no mira VA; val_loss es la opción segura.')
    te_rows = [{'coordinate': float(f[j]), 'actual': float(l[j]), **{k: float(v[i]) for k, v in te_pred.items()}} for i, j in enumerate(i_te)]
    charts.append(chart('TE · datos de test y predicciones', te_rows, ['actual', *te_pred], 'coordinate'))
    out = frame.copy()
    out['Split'] = split
    out.attrs = dict(frame.attrs)
    for c in charts: c['in_report'] = True
    te_mse = {k: mse(l[i_te], v) for k, v in te_pred.items()}
    report = evaluation_report(mode=mode, sizes=(len(i_tr), len(i_va), len(i_te)), lookahead=lookahead, mean_tr=float(close[i_tr].mean()), f=f, l=l, idx=(i_tr, i_va, i_te), sweep=sweep, d_best=d_best,
                               te_pred=te_pred, te_mse=te_mse, hist=hist, net_label=net_label, monitor=monitor, patience=patience)
    return out, _report('cap5_evaluation', report=report, selected=f'Polinomio grado {d_best}', scope=f'{mode} · TR ajusta · VA elige · TE una vez', features=FEATURES,
                        splits={'train': len(i_tr), 'validation': len(i_va), 'test': len(i_te)}, metrics={**metrics, 'mirada al futuro': float(lookahead)},
                        table=table, charts=charts, notes=notes)


# ---------------------------------------------------------------- M5 · sesgo y varianza
def biasvar(frame: pd.DataFrame, p: dict[str, Any], progress: Progress = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    f, l = _xy(frame)
    pts, low, high = int(p.get('points', 20)), int(p.get('low_degree', 1)), int(p.get('high_degree', 9))
    if not (12 <= pts <= 60 and 0 <= low < high <= 21):
        raise ValueError('Puntos 12–60 y grado bajo < grado alto (0–21).')
    f_tr, l_tr, f_va, l_va = f[:pts:2], l[:pts:2], f[1:pts:2], l[1:pts:2]
    models = {f'alto sesgo (grado {low})': polyfit(f_tr, l_tr, low), f'alta varianza (grado {high})': polyfit(f_tr, l_tr, high)}
    table = []
    for name, reg in models.items():
        for split, (ff, ll) in {'TR': (f_tr, l_tr), 'VA': (f_va, l_va)}.items():
            pred = np.polyval(reg, ff)
            table.append({'modelo': name, 'conjunto': split, 'MSE': mse(ll, pred), 'R2': float(r2_score(ll, pred)),
                          'sesgo |l−p|': float(np.abs(ll - pred).mean()), 'varianza de p': float(pred.var())})
    grid = np.linspace(f_tr.min(), f_va.max(), 75)
    names = list(models)
    curve = [{'coordinate': float(x), 'bias': float(np.polyval(models[names[0]], x)), 'variance': float(np.polyval(models[names[1]], x))} for x in grid]
    pts_rows = [{'coordinate': float(x), 'training': float(y)} for x, y in zip(f_tr, l_tr)] + [{'coordinate': float(x), 'validation': float(y)} for x, y in zip(f_va, l_va)]
    lim = 4 * float(np.abs(l[:pts]).max()) + .1
    by = {(r['modelo'], r['conjunto']): r for r in table}
    gap = by[(names[1], 'VA')]['MSE'] / max(by[(names[1], 'TR')]['MSE'], 1e-12)
    charts = [chart('Ajustes con pocos datos (eje recortado)', sorted(_clip(curve + pts_rows, -lim, lim), key=lambda r: r['coordinate']), ['training', 'validation', 'bias', 'variance'], 'coordinate', 'line'),
              chart('MSE en TR y VA', [{'modelo': n, 'TR': by[(n, 'TR')]['MSE'], 'VA': by[(n, 'VA')]['MSE']} for n in names], ['TR', 'VA'], 'modelo', 'bar')]
    notes = [f'Sólo {pts} primeros puntos: TR = posiciones pares ({len(f_tr)}), VA = impares ({len(f_va)}). Con tan pocos datos el grado {high} casi interpola.',
             'Alto sesgo: error alto y parecido en TR y VA (sub-ajuste). Alta varianza: error ≈ 0 en TR y mucho peor en VA; la curva cambia mucho para ajustar cada punto.',
             'Sesgo = |l − p| medio; varianza = varianza de las predicciones; R² muy negativo = peor que predecir la media.']
    for c in charts: c['in_report'] = True
    report = biasvar_report(pts=pts, low=low, high=high, f_tr=f_tr, l_tr=l_tr, f_va=f_va, l_va=l_va, models=models, table=table, lim=lim)
    return _out(frame), _report('cap5_biasvar', report=report, selected=names[0] if by[(names[0], 'VA')]['MSE'] < by[(names[1], 'VA')]['MSE'] else names[1],
                                scope='dos modelos · TR/VA entrelazados', features=FEATURES, splits={'train': len(f_tr), 'validation': len(f_va), 'test': 0},
                                metrics={'MSE VA alto sesgo': by[(names[0], 'VA')]['MSE'], 'MSE VA alta varianza': by[(names[1], 'VA')]['MSE'], 'VA/TR alta varianza': gap},
                                table=table, charts=charts, notes=notes)


# ---------------------------------------------------------------- M6 · validación cruzada
SCHEMES = ('kfold', 'kfold_shuffle', 'timeseries')


def _folds(scheme: str, k: int, n: int, seed: int):
    if scheme == 'kfold':
        return list(KFold(k).split(np.arange(n)))
    if scheme == 'kfold_shuffle':
        return list(KFold(k, shuffle=True, random_state=seed).split(np.arange(n)))
    return list(TimeSeriesSplit(k).split(np.arange(n)))


def crossval(frame: pd.DataFrame, p: dict[str, Any], progress: Progress = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    f, l = _xy(frame)
    scheme, k, seed = str(p.get('scheme', 'kfold')), int(p.get('folds', 5)), int(p.get('seed', 100))
    if scheme not in SCHEMES or not 3 <= k <= 10:
        raise ValueError('Esquema kfold, kfold_shuffle o timeseries y 3–10 pliegues.')
    degrees = _ints(p.get('degrees', '0,1,2,3,4,5,6,7,8,9'), 'Grados del polinomio', 0, 15, 12)
    focus = int(p.get('focus_degree', 5))
    clip = float(p.get('clip_r2', -10))
    if not -1000 <= clip <= -1:
        raise ValueError('Recorte de R² entre −1000 y −1 (sólo para el gráfico).')

    def score(fold_list, fit_predict) -> list[float]:
        out = []
        for tr, va in fold_list:
            pred = fit_predict(tr, va)
            out.append(float(r2_score(l[va], pred)))
        return out

    ols = lambda d: (lambda tr, va: np.polyval(polyfit(f[tr], l[tr], d), f[va]))  # noqa: E731
    folds = _folds(scheme, k, len(f), seed)
    table = []

    def add(name: str, family: str, scores: list[float]) -> None:
        table.append({'modelo': name, 'familia': family, 'esquema': scheme, 'R² medio': float(np.mean(scores)), 'R² mediana': float(np.median(scores)),
                      'R² peor pliegue': float(np.min(scores)), 'pliegues': ' · '.join(f'{s:.2f}' for s in scores)})

    for d in degrees:
        add(f'Polinomio grado {d}', 'OLS', score(folds, ols(d)))
    if p.get('dnn', False):
        epochs = _epochs(p, 300)
        for hl, hu in _configs(p.get('dnn_configs', '1x36,3x256')):
            if progress:
                progress({'detail': f'DNN {hl}×{hu} · {k} pliegues'})

            def run(tr, va, hl=hl, hu=hu):
                torch.manual_seed(seed)
                net = dnn_model(hl, hu)
                fit_dnn(net, f[tr], l[tr], epochs)
                return predict(net, f[va])
            add(f'DNN {hl}×{hu}', 'DNN', score(folds, run))
    compare = [{'esquema': s, 'R² medio': float(np.mean(sc)), 'R² mediana': float(np.median(sc))} for s in SCHEMES
               for sc in [score(_folds(s, k, len(f), seed), ols(focus))]]
    best = max(table, key=lambda r: r['R² mediana'])
    charts = [chart(f'R² mediano por modelo ({scheme}, {k} pliegues; recortado en {clip:g})', _clip([{'modelo': r['modelo'], 'R² mediana': r['R² mediana']} for r in table], clip, 1.0), ['R² mediana'], 'modelo', 'bar'),
              chart(f'Polinomio grado {focus} · R² mediano según el esquema (recortado)', _clip([{'esquema': r['esquema'], 'R² mediana': r['R² mediana']} for r in compare], clip, 1.0), ['R² mediana'], 'esquema', 'bar')]
    leak = next(r for r in compare if r['esquema'] == 'kfold_shuffle')['R² mediana'] - next(r for r in compare if r['esquema'] == 'timeseries')['R² mediana']
    notes = ['Validación cruzada: varias particiones TR/VA se prueban para no depender de un único corte. En el capítulo es 5-fold sin barajar sobre OLS polinómico.',
             'Los pliegues de los extremos (extrapolar a izquierda o derecha) son los peores para polinomios de grado alto; el pliegue central suele ser el mejor.',
             f'Comparación de esquemas con Polinomio grado {focus}: K-Fold barajado supera a TimeSeriesSplit en {leak:.2f} de R² mediano; esa diferencia viene de mirar al futuro (interpola entre vecinos) y no es rendimiento real en series temporales.',
             'El gráfico recorta el R² por debajo del umbral para poder leerse; la tabla guarda los valores exactos.']
    for c in charts: c['in_report'] = True
    report = crossval_report(scheme=scheme, k=k, focus=focus, clip=clip, table=table, compare=compare, best=best, leak=leak)
    return _out(frame), _report('cap5_crossval', report=report, selected=best['modelo'], scope=f'{scheme} · {k} pliegues', features=FEATURES, splits=_splits(len(f)),
                                metrics={'mejor R² mediana': best['R² mediana'], f'R² mediana KFold barajado (g{focus})': next(r for r in compare if r['esquema'] == 'kfold_shuffle')['R² mediana'],
                                         f'R² mediana TimeSeriesSplit (g{focus})': next(r for r in compare if r['esquema'] == 'timeseries')['R² mediana']},
                                table=[*table, *[{'modelo': f'Polinomio grado {focus}', 'familia': 'comparación', **r, 'pliegues': ''} for r in compare]], charts=charts, notes=notes)


STEPS = {'cap5_capacity': capacity, 'cap5_evaluation': evaluation, 'cap5_biasvar': biasvar, 'cap5_crossval': crossval}
