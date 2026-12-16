"""Herramientas OLS: tres herramientas independientes sobre cierres mensuales (o cualquier frame).

  ols              · OLS            regresión lineal simple y = b0 + b1·x, con error estándar, t y p-valor de cada coeficiente
  ols_multiple     · OLS múltiple   y(t+1) ~ varios rasgos, coeficientes, betas estandarizadas, VIF y R² ajustado
  poly_evaluator   · Evaluador de polinomios  compara los grados 1…N con MAE, MSE, RMSE y R²

Todas reportan MAE, MSE, RMSE y R². Con evaluación temporal, TR ajusta, VA elige (si hay algo que elegir) y TE se mide una vez.
Inferencia (errores estándar clásicos o HC3, t, p-valor, IC 95 %, AIC/BIC) y diagnósticos (Durbin-Watson, Breusch-Pagan, RESET)
con statsmodels sobre TR, o sobre la muestra si es in_sample. Criterios y presentación alineados con «Regresión OLS» y «OLS múltiple» de QL-EconometricsIA.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .fundamentals_nodes import Progress, _ints, _splits, polyfit
from .ml_pipeline_nodes import _report
from . import ols_report as R
from .study_nodes import chart, metrics as error_metrics

ERRORS = ('MAE', 'MSE', 'RMSE', 'R²')


def _partition(n: int, p: dict[str, Any], default: str = 'temporal') -> tuple[str, int, int, dict[str, slice]]:
    mode = str(p.get('evaluation', default))
    if mode not in ('in_sample', 'temporal'):
        raise ValueError('Evaluación: in_sample o temporal.')
    if mode == 'in_sample':
        return mode, n, n, {'muestra': slice(0, n)}
    tr, va = float(p.get('train_ratio', .6)), float(p.get('val_ratio', .2))
    if not (.3 <= tr <= .8 and .05 <= va <= .3 and tr + va <= .95):
        raise ValueError('Temporal: TR 30–80 %, VA 5–30 %, TE ≥ 5 %.')
    a, b = int(n * tr), int(n * (tr + va))
    if min(a, b - a, n - b) < 5:
        raise ValueError('Cada partición necesita al menos 5 observaciones.')
    return mode, a, b, {'TR': slice(0, a), 'VA': slice(a, b), 'TE': slice(b, n)}


def _error_rows(y: np.ndarray, fit: np.ndarray, sets: dict[str, slice], block: str = 'error') -> list[dict[str, Any]]:
    rows = []
    for name, sl in sets.items():
        m = error_metrics(y[sl], fit[sl])
        rows.append({'bloque': block, 'nombre': name, 'filas': int(len(y[sl])), **{k: m[k] for k in ERRORS}})
    return rows


def _covariance(p: dict[str, Any]) -> str:
    cov = str(p.get('covariance', 'nonrobust'))
    if cov not in ('nonrobust', 'HC3'):
        raise ValueError('Covarianza: nonrobust (clásica) o HC3 (errores estándar robustos; los coeficientes no cambian).')
    return cov


def _fit(y: np.ndarray, design: np.ndarray, cov: str) -> Any:
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError('RANK_DEFICIENT: la matriz de diseño no tiene rango completo (un regresor no varía o es combinación lineal de otros).')
    return sm.OLS(y, design).fit(cov_type=cov)


def _coef_rows(res: Any, names: list[str]) -> list[dict[str, Any]]:
    ci = np.asarray(res.conf_int())
    return [{'bloque': 'coeficiente', 'nombre': nm, 'coef': float(res.params[i]), 'error estándar': float(res.bse[i]),
             't': float(res.tvalues[i]), 'p-valor': float(res.pvalues[i]), 'IC95 inferior': float(ci[i, 0]), 'IC95 superior': float(ci[i, 1])} for i, nm in enumerate(names)]


def _goodness(res: Any, y: np.ndarray, fit: np.ndarray) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """STC = SEC + SRC (con intercepto) y R² = SEC/STC = 1 − SRC/STC, sobre las filas de ajuste."""
    stc = float(np.sum((y - y.mean()) ** 2))
    sec = float(np.sum((fit - y.mean()) ** 2))
    src = float(np.sum((y - fit) ** 2))
    parts = {'STC': stc, 'SEC': sec, 'SRC': src}
    rows = [{'bloque': 'bondad de ajuste', 'nombre': k, 'valor': v} for k, v in parts.items()]
    rows.append({'bloque': 'bondad de ajuste', 'nombre': 'R² = SEC / STC', 'valor': sec / stc if stc else float('nan')})
    return parts, rows


def _diagnostics(res: Any, design: np.ndarray) -> dict[str, float]:
    """Durbin-Watson (orden temporal), Breusch-Pagan (heterocedasticidad) y RESET de Ramsey (forma funcional), sobre las filas de ajuste."""
    from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
    from statsmodels.stats.stattools import durbin_watson
    out = {'Durbin-Watson': float(durbin_watson(res.resid))}
    try:
        out['p Breusch-Pagan'] = float(het_breuschpagan(res.resid, design)[1])
    except (ValueError, np.linalg.LinAlgError):
        pass
    try:
        out['p RESET'] = float(linear_reset(sm.OLS(res.model.endog, design).fit(), power=2, use_f=True).pvalue)
    except (ValueError, np.linalg.LinAlgError):
        pass
    return out


def _numeric(frame: pd.DataFrame, col: str, what: str) -> np.ndarray:
    if col not in frame.columns:
        raise ValueError(f'{what}: la columna «{col}» no existe en el frame conectado.')
    v = frame[col].to_numpy(float)
    if not np.isfinite(v).all():
        raise ValueError(f'{what}: «{col}» tiene faltantes o infinitos; conecta «Limpieza de datos» antes.')
    return v


# ---------------------------------------------------------------- salida del libro (Hilpisch, cap. 5)
def _book(x: np.ndarray, y: np.ndarray, reg: np.ndarray, deg: int, p: dict[str, Any], names: tuple[str, str] = ('f', 'l')) -> dict[str, Any]:
    """Reproduce lo que imprime el libro: `reg = np.polyfit(f, l, deg)`, `MSE(l, p)` y el bucle
    `for i in range(10, len(f) + 1, 20): polyfit(f[:i], l[:i], deg)` → `i | MSE=…` (ajusta con las primeras i filas, predice con todas)."""
    f, l = names
    pred = np.polyval(reg, x)
    mse = float(np.mean((y - pred) ** 2))
    lines = [f'In [12]: reg = np.polyfit({f}, {l}, deg={deg})', f'Out[12]: array([{", ".join(repr(float(c)) for c in reg)}])', '',
             f'In [13]: p = np.polyval(reg, {f})', f'In [14]: MSE({l}, p)', f'Out[14]: {mse!r}']
    rows: list[dict[str, float]] = []
    if str(p.get('learning', 'si')) == 'si':
        start, step = int(p.get('learning_start', 10)), int(p.get('learning_step', 20))
        if start < 2 or step < 1:
            raise ValueError('Curva de aprendizaje: inicio ≥ 2 y paso ≥ 1.')
        ldeg = int(p.get('learning_degree', 3))
        lines += ['', f'In [16]: for i in range({start}, len({f}) + 1, {step}):  # polyfit({f}[:i], {l}[:i], deg={ldeg}); predicción con toda la muestra']
        for i in range(start, len(x) + 1, step):
            if i <= ldeg:
                continue
            m = float(np.mean((y - np.polyval(polyfit(x[:i], y[:i], ldeg), x)) ** 2))
            rows.append({'samples': float(i), 'MSE': m})
            lines.append(f'{i:3d} | MSE={m!r}')
    order = np.argsort(x)
    charts = [chart(f'Sample data y regresión (grado {deg})', [{'x': float(x[i]), 'sample data': float(y[i]), 'regression': float(pred[i])} for i in order], ['sample data', 'regression'], 'x', 'scatter_line')]
    if rows:
        charts.append(chart(f'MSE al ampliar los datos (grado {ldeg})', rows, ['MSE'], 'samples'))
    for c in charts:
        c['in_report'] = True  # ya está como figura del reporte
    return {'text': '\n'.join(lines), 'rows': rows, 'charts': charts, 'mse': mse, 'degree': ldeg if rows else 0}


def _book_items(rep: R.Report, book: dict[str, Any]) -> None:
    if book['rows']:
        rows = book['rows']
        rep.figure('results', 'lines', f'Curva de aprendizaje: MSE al ampliar los datos (grado {book["degree"]})', {'xtitle': 'Muestras usadas para ajustar', 'ytitle': 'MSE (predicción con toda la muestra)', 'ylog': True,
                   'traces': [{'name': 'MSE', 'mode': 'lines', 'x': [r['samples'] for r in rows], 'y': [max(r['MSE'], 1e-12) for r in rows], 'color': '#4cc9f0', 'width': 3},
                              {'name': 'Puntos de la tabla', 'mode': 'markers', 'x': [r['samples'] for r in rows], 'y': [max(r['MSE'], 1e-12) for r in rows], 'color': '#ffd166', 'size': 9}]},
                   'muestra', f'Con pocas observaciones el MSE es enorme; baja al ampliar los datos hasta {rows[-1]["samples"]:.0f} filas ({rows[-1]["MSE"]:.3g}).')


# ---------------------------------------------------------------- OLS simple
def _slope_decision(res: Any, x: str, y: str, n: int) -> str:
    """Contraste H₀: β₁ = 0 al 5 % con la decisión en el contexto del problema (como «Regresión OLS» de QL-EconometricsIA)."""
    ci = np.asarray(res.conf_int())[1]
    t, pv = float(res.tvalues[1]), float(res.pvalues[1])
    shown = '< 0.001' if pv < .001 else f'= {pv:.3g}'
    if pv < .05:
        return (f'Con {n} observaciones se rechaza al 5 % que la pendiente de {x} sea cero (t = {t:.3f}, p {shown}); cada unidad de {x} se asocia con {abs(res.params[1]):.4g} '
                f'{"más" if res.params[1] > 0 else "menos"} de {y}, IC 95 % [{ci[0]:.4g}, {ci[1]:.4g}]. Es asociación lineal, no efecto causal.')
    return f'Con {n} observaciones no se rechaza al 5 % que la pendiente de {x} sea cero (t = {t:.3f}, p {shown}); el IC 95 % [{ci[0]:.4g}, {ci[1]:.4g}] incluye el cero.'


def _fit_figure(res: Any, xa: np.ndarray, ya: np.ndarray, xname: str, yname: str) -> dict[str, Any]:
    """Datos de la figura de ajuste (como QL-EconometricsIA): puntos (x, y, ŷ, e, r estudentizado) y banda del IC 95 % de la media."""
    studentized = np.asarray(res.get_influence().resid_studentized_internal, dtype=float)
    fitted = np.asarray(res.fittedvalues, dtype=float)
    pts = np.column_stack([xa, ya, fitted, ya - fitted, studentized])
    grid = np.linspace(float(xa.min()), float(xa.max()), 48)
    frame = res.get_prediction(sm.add_constant(grid, has_constant='add')).summary_frame(alpha=.05)
    band = np.column_stack([grid, frame['mean'], frame['mean_ci_lower'], frame['mean_ci_upper']])
    if len(pts) > 600:  # figura ligera: muestra fija + los residuos más extremos
        keep = np.union1d(np.sort(np.random.default_rng(0).choice(len(pts), 600, replace=False)), np.argsort(-np.abs(studentized))[:20])
        shown = pts[keep]
    else:
        shown = pts
    return {'x': xname, 'y': yname, 'points': shown.tolist(), 'band': band.tolist(), 'sigma': float(np.sqrt(res.scale)), 'sampled': len(pts) > 600, 'n': len(pts),
            'shown': len(shown), 'outliers': int((np.abs(studentized) > 2).sum()),
            'note': 'Residuo = y − ŷ (segmento vertical hasta la recta). Estandarizado internamente: e / (σ̂·√(1−h)); |r| > 2 se marca como atípico. La banda es el IC 95 % de la media condicional con la covarianza elegida.'}


def _ols_report(res: Any, table: list[dict[str, Any]], m: dict[str, float], mode: str, size: tuple[int, int, int], cov: str, y: str, x: str,
                outliers: int, dropped: int, base_rmse: float, xa: np.ndarray, ya: np.ndarray, book: dict[str, Any]) -> dict[str, Any]:
    from scipy import stats
    a, b, n = size
    slope, se, t, pval = float(res.params[1]), float(res.bse[1]), float(res.tvalues[1]), float(res.pvalues[1])
    ci = np.asarray(res.conf_int())[1]
    robust = cov == 'HC3'
    crit = float(stats.norm.ppf(.975) if robust else stats.t.ppf(.975, res.df_resid))
    reject = pval < .05
    dist = 'normal estándar (aproximación asintótica de los errores robustos)' if robust else f't de Student con {res.df_resid:g} grados de libertad (n − 2)'
    shown_p = '< 0.001' if pval < .001 else f'= {pval:.3g}'
    decision = _slope_decision(res, x, y, a)
    rep = R.Report(f'Regresión MCO de {y} sobre {x}')
    sign = '+' if res.params[0] >= 0 else '−'
    rep.equation = f'ŷ ({y}) = {res.params[1] * 0 + res.params[0]:.5g} {"+" if slope >= 0 else "−"} {abs(slope):.5g} · {x}'
    rep.formulas = ['yᵢ = β₀ + β₁ xᵢ + εᵢ', 'β̂ = (X′X)⁻¹ X′y', 'R² = 1 − Σ êᵢ² / Σ (yᵢ − ȳ)²',
                    ('t robusto (HC3): t = (β̂ⱼ − 0) / ee_HC3(β̂ⱼ); valores críticos de la normal estándar (válidos con n grande)' if robust else 't = (β̂ⱼ − 0) / ee(β̂ⱼ), con n − 2 grados de libertad'),
                    f'IC₉₅ = β̂ⱼ ± {crit:.2f} · ee{"_HC3" if robust else ""}(β̂ⱼ); se rechaza H₀: βⱼ = 0 al 5 % (bilateral) si |t| > {crit:.2f}']
    if robust:
        rep.formulas.append('HC3: V̂ = (X′X)⁻¹ [Σ xᵢxᵢ′ êᵢ² / (1 − hᵢᵢ)²] (X′X)⁻¹')
    rep.metrics('data', [('Respuesta (y)', y), ('Regresor (x)', x), ('Observaciones', a), ('Filas excluidas', dropped)])
    rep.card('method', 'Recta de mínimos cuadrados', f'Recta que minimiza la suma de residuos al cuadrado con los {a} pares completos.', term='mco')
    R.covariance_card(rep, cov)
    R.evaluation_card(rep, mode, a, b, n)
    cols, rows = R.coefficient_table(table, robust)
    rep.table('results', 'Estimación e inferencia', ['Término', 'Coeficiente', 'Error estándar', 'Estadístico t robusto' if robust else 'Estadístico t', 'p-valor', 'IC95 inferior', 'IC95 superior'], rows, 'coeficiente')
    formula = (f't robusto (HC3) = β̂ / ee_HC3(β̂) = {slope:.5g} / {se:.5g} = {t:.4f}; valores críticos de la normal estándar' if robust else f't = β̂ / ee(β̂) = {slope:.5g} / {se:.5g} = {t:.4f}, con {res.df_resid:g} gl')
    rep.check('results', 'Contraste de la pendiente (H₀: β₁ = 0)', 'rechaza' if reject else 'no_rechaza', f'{formula}; valor crítico {crit:.2f}; p {shown_p}.', f'IC 95 % de β₁: [{ci[0]:.4g}, {ci[1]:.4g}] ({"excluye" if reject else "incluye"} el cero). Detalle de la prueba abajo.', 'contraste_t')
    rep.steps_box('results', [
        ('Modelo', f'{y} = β₀ + β₁·{x} + u. La pregunta es si {x} se asocia linealmente con {y}, es decir, si β₁ es distinto de cero.'),
        ('Hipótesis', f'H₀: β₁ = 0 ({x} no se asocia linealmente con {y}) frente a Hₐ: β₁ ≠ 0 (prueba bilateral: interesa una asociación en cualquier dirección).'),
        ('Nivel de significancia', 'α = 0.05: probabilidad máxima aceptada de rechazar H₀ cuando es verdadera (error tipo I).'),
        ('Estadístico de prueba', f't = (β̂₁ − 0) / ee(β̂₁), con errores estándar {"robustos HC3" if robust else "clásicos"}. Bajo H₀ sigue una distribución {dist}.'),
        ('Regla de decisión', f'Se rechaza H₀ si |t| > {crit:.4f} (valor crítico que deja 2.5 % en cada cola), o de forma equivalente si p-valor < 0.05.'),
        ('Cálculo', f't = {slope:.5g} / {se:.5g} = {t:.4f}; |t| = {abs(t):.4f} {">" if abs(t) > crit else "≤"} {crit:.4f}.'),
        ('p-valor', f'p {shown_p}: probabilidad, si H₀ fuera cierta, de obtener un |t| al menos tan grande como el observado. IC 95 % de β₁: [{ci[0]:.4g}, {ci[1]:.4g}] ({"excluye" if reject else "incluye"} el cero).'),
        ('Decisión', 'Se rechaza H₀ al 5 %.' if reject else 'No se rechaza H₀ al 5 % (no rechazar no prueba que β₁ = 0).')], decision, reject, 'hipotesis')
    rep.figure('results', 'ols_fit', 'Recta ajustada, banda de confianza y residuos', _fit_figure(res, xa, ya, x, y), 'residuos')
    rep.metrics('results', [('R² ajustado', float(res.rsquared_adj)), ('AIC', float(res.aic)), ('BIC', float(res.bic))], term='r2')
    cols, rows = R.error_table(table)
    rep.table('results', 'Errores por conjunto', cols, rows, 'mae')
    _book_items(rep, book)
    good = [r for r in table if r['bloque'] == 'bondad de ajuste']
    if good:
        rep.table('results', 'Bondad de ajuste', ['Concepto', 'Valor'], [[r['nombre'], r['valor']] for r in good], 'bondad_ajuste')
    R.diagnostic_checks(rep, m, outliers, a)
    if mode == 'temporal':
        R.generalization_checks(rep, table, base_rmse)
    rep.card('conclusion', 'Veredicto', f'{"Hay" if reject else "No hay"} evidencia al 5 % de asociación lineal entre {x} y {y}; R² = {res.rsquared:.1%} en la muestra.')
    rep.reading = [f'Ecuación: {y} ≈ {float(res.params[0]):.5g} {'+' if slope >= 0 else '−'} {abs(slope):.5g}·{x}. Por cada unidad más de {x}, {y} cambia {slope:+.5g} (IC 95 %: [{ci[0]:.4g}, {ci[1]:.4g}]).',
                   f'La pendiente {"es" if reject else "no es"} distinta de cero al 5 % (t = {t:.2f}, p {shown_p}): {"hay" if reject else "no hay"} evidencia de asociación lineal.',
                   f'R² = {res.rsquared:.3f}: la recta explica el {res.rsquared:.1%} de la variación de {y}; el {1 - res.rsquared:.1%} restante queda en los residuos.',
                   f'{a} pares completos usados para ajustar; {dropped} excluidos.' + (' Evaluación temporal: el error que importa es el de VA y TE, no el de la muestra de ajuste.' if mode == 'temporal' else ' El error es de muestra: describe el ajuste, no el pronóstico.')]
    rep.cautions = [f'La pendiente mide asociación entre {x} y {y}; interpretarla como efecto causal requiere exogeneidad.']
    if robust:
        rep.cautions.append('Errores estándar HC3: robustos a heterocedasticidad.')
    rep.step(f'Si {y} responde a {x} y a otras variables, ajusta «OLS múltiple».')
    rep.step('Compara con «Evaluador de polinomios» para ver si un grado mayor mejora el error de VA.')
    rep.step('Revisa el gráfico de residuos: un patrón curvo sugiere otra forma funcional y un abanico, heterocedasticidad.')
    return {**rep.build(), 'r_squared': float(res.rsquared)}


def ols(frame: pd.DataFrame, p: dict[str, Any], progress: Progress = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Regresión lineal simple y = b0 + b1·x con un solo regresor (por defecto la coordenada −2…2).
    Los polinomios de grado > 1 se comparan en «Evaluador de polinomios»."""
    n = len(frame)
    ycol, xcol, cov = str(p.get('y_column', 'Close')), str(p.get('x_column', 'Coordinate')), _covariance(p)
    goodness = str(p.get('goodness', 'no')) == 'si'
    y = _numeric(frame, ycol, 'OLS')
    if xcol in frame.columns:
        x, x_note = _numeric(frame, xcol, 'OLS'), xcol
    elif xcol == 'Coordinate':
        x, x_note = np.linspace(-2, 2, n), 'coordenada artificial −2…2 (no hay columna Coordinate)'
    else:
        raise ValueError(f'OLS: la columna «{xcol}» no existe.')
    mode, a, b, sets = _partition(n, p)
    if xcol == ycol:
        raise ValueError('Elige variables distintas para y y x.')
    if a < 8:
        raise ValueError(f'Sólo {a} puntos de ajuste: aumenta la historia.')
    design = np.column_stack([np.ones(n), x])
    res = _fit(y[:a], design[:a], cov)
    fit = design @ np.asarray(res.params)
    names = ['const', 'x']
    parts, good_rows = _goodness(res, y[:a], fit[:a])
    table = [*_coef_rows(res, names), *_error_rows(y, fit, sets), *(good_rows if goodness else [])]
    last = 'muestra' if mode == 'in_sample' else 'TE'
    shown = next(r for r in table if r['bloque'] == 'error' and r['nombre'] == last)
    outliers = int((np.abs(res.get_influence().resid_studentized_internal) > 2).sum())
    metrics = ({k: shown[k] for k in ERRORS} | {'R² ajustado (ajuste)': float(res.rsquared_adj), 'AIC': float(res.aic), 'BIC': float(res.bic), 'p-valor F': float(res.f_pvalue),
                'pendiente b1': float(res.params[1]), 'intercepto b0': float(res.params[0]), 'atípicos |r| > 2 (ajuste)': float(outliers)} | _diagnostics(res, design[:a]))
    resid = y - fit
    out = frame.copy()
    out['OLS_Fit'], out['OLS_Residual'] = fit, resid
    out.attrs = dict(frame.attrs)
    notes = [f'OLS = mínimos cuadrados ordinarios: y = b0 + b1·x con x = {x_note}; objetivo {ycol}. Errores estándar, t y p-valor con statsmodels sobre {"toda la muestra" if mode == "in_sample" else f"TR ({a} filas)"}.',
             'MAE = media de |error|; MSE = media del error²; RMSE = √MSE; R² = 1 − SSE/SST (negativo = peor que predecir la media del conjunto).',
             ('in_sample: descriptivo; no mide pronóstico.' if mode == 'in_sample' else f'temporal: TR {a} · VA {b - a} · TE {n - b}; TE se mide una vez, sin influir en el ajuste.'),
             f'Covarianza {cov}: {"errores estándar clásicos (t de Student)" if cov == "nonrobust" else "HC3 robusta a heterocedasticidad; cambia errores estándar, t, p-valor e IC, no los coeficientes (p y t con la normal)"}.',
             _slope_decision(res, xcol if xcol in frame.columns else 'x', ycol, a),
             'La coordenada artificial no explica el precio: el p-valor de x indica asociación en la muestra, no causalidad ni capacidad predictiva.']
    base = error_metrics(y[sets[last]], np.full(len(y[sets[last]]), float(y[:a].mean())))['RMSE']
    book = _book(x, y, np.array([res.params[1], res.params[0]]), 1, {**p, 'learning_degree': 1}, ('x', 'y'))
    charts = book['charts'][1:]  # la recta y los residuos van en la figura del reporte
    report = _ols_report(res, table, metrics, mode, (a, b, n), cov, ycol, x_note.split(' (')[0], outliers, len(frame) - n, base, x[:a], y[:a], book)
    return out, _report('ols', report=report, selected=f'y = {res.params[0]:.4g} {"+" if res.params[1] >= 0 else "−"} {abs(res.params[1]):.4g}·x', scope='in-sample · toda la muestra' if mode == 'in_sample' else 'temporal · TR ajusta · TE una vez',
                        features=[x_note.split(' (')[0]], splits={'train': a, 'validation': b - a, 'test': n - b} if mode == 'temporal' else _splits(n),
                        metrics=metrics, table=table, charts=charts, notes=notes)


# ---------------------------------------------------------------- OLS múltiple
def _coefficient_test(res: Any, names: list[str], p: dict[str, Any], metrics: dict[str, float]) -> str:
    """Contraste opcional de un coeficiente: H₀: β = h0 frente a bilateral / mayor / menor (como «OLS múltiple» de QL-EconometricsIA)."""
    from scipy import stats
    var = str(p.get('test_var', '') or '').strip()
    if not var:
        return ''
    alt, h0, alpha = str(p.get('alternative', 'two-sided')), float(p.get('h0_value', 0)), float(p.get('alpha', .05))
    if var not in names[1:] or alt not in ('two-sided', 'greater', 'less') or not 0 < alpha < 1:
        raise ValueError('Contraste: elige un rasgo del modelo, alternativa two-sided/greater/less y 0 < α < 1.')
    i = names.index(var)
    t = (float(res.params[i]) - h0) / float(res.bse[i])
    dist = stats.t(res.df_resid) if res.use_t else stats.norm
    pv = {'two-sided': 2 * dist.sf(abs(t)), 'greater': dist.sf(t), 'less': dist.cdf(t)}[alt]
    sign = {'two-sided': '≠', 'greater': '>', 'less': '<'}[alt]
    metrics.update({f't ({var})': float(t), f'p-valor contraste ({var})': float(pv)})
    verdict = 'se rechaza' if pv < alpha else 'no se rechaza'
    return f'Contraste H₀: β({var}) = {h0:g} frente a Hₐ: β({var}) {sign} {h0:g}: t = {t:.3f}, p = {pv:.3g}; {verdict} H₀ al {alpha:.0%}.'


BASE = {'Open', 'High', 'Low', 'Close', 'Volume', 'Split', 'OLS_Fit', 'OLS_Residual', 'OLS_Prediction'}


def _multiple_report(res: Any, table: list[dict[str, Any]], coef: list[dict[str, Any]], m: dict[str, float], mode: str, size: tuple[int, int, int], cov: str, target: str,
                     tmode: str, feats: list[str], flagged: list[str], base_rmse: float, test_note: str, dropped: int) -> dict[str, Any]:
    a, b, n = size
    rep = R.Report(f'OLS múltiple de {target}{" (t+1)" if tmode == "next" else ""}')
    rep.metrics('data', [('Respuesta (y)', target + (' (t+1)' if tmode == 'next' else '')), ('Regresores', ', '.join(feats)), ('Filas completas', n), ('Filas de ajuste', a), ('Filas descartadas', dropped)])
    rep.formulas = ['yᵢ = β₀ + β₁ xᵢ₁ + … + βₖ xᵢₖ + εᵢ', 'β̂ = (X′X)⁻¹ X′y', 'R² = 1 − Σ êᵢ² / Σ (yᵢ − ȳ)²; R²ajust = 1 − (1 − R²)(n − 1)/(n − k − 1)', 'VIFⱼ = 1 / (1 − R²ⱼ), con R²ⱼ de regresar xⱼ sobre los demás regresores',
                    'Beta estandarizada = β̂ⱼ · σ(xⱼ) / σ(y)' + ('; HC3: V̂ = (X′X)⁻¹ [Σ xᵢxᵢ′ êᵢ² / (1 − hᵢᵢ)²] (X′X)⁻¹' if cov == 'HC3' else '')]
    rep.equation = f'ŷ ({target}) = ' + ' '.join([f'{res.params[0]:.5g}', *[f'{"+" if c >= 0 else "−"} {abs(c):.5g}·{f}' for c, f in zip(res.params[1:], feats)]])
    rep.card('method', f'{target} = β₀ + ' + ' + '.join(f'β{i + 1}·{f}' for i, f in enumerate(feats)) + ' + u',
             'Cada coeficiente mide la asociación de su regresor con la respuesta manteniendo constantes los demás.' +
             (' Los rasgos de t predicen el objetivo de t+1: no se usa información del futuro.' if tmode == 'next' else ''), 'mco')
    R.covariance_card(rep, cov)
    R.evaluation_card(rep, mode, a, b, n)
    cols, rows = R.coefficient_table(table, cov == 'HC3', ('beta estandarizada', 'VIF'))
    cols = [*cols[:-2], 'Beta estandarizada', 'VIF']
    rep.table('results', 'Estimación e inferencia', cols, [r if r[0] != 'const' else [*r[:-2], None, None] for r in rows], 'coeficiente')
    signif = [c['nombre'] for c in coef[1:] if c['p-valor'] < .05]
    for c in coef[1:]:
        rep.card('results', f'Coeficiente de {c["nombre"]}', f'β = {R.g(c["coef"])} (IC 95 % de {R.g(c["IC95 inferior"])} a {R.g(c["IC95 superior"])}), p {R.pv(c["p-valor"])}.',
                 f'Manteniendo constantes los demás regresores, cada unidad adicional de {c["nombre"]} se asocia con {R.g(abs(c["coef"]))} unidades {"más" if c["coef"] > 0 else "menos"} de {target}' +
                 ('; significativo al 5 %.' if c['p-valor'] < .05 else '; no se distingue de cero al 5 %.'), 'pendiente')
    rep.metrics('results', [('R²', float(res.rsquared)), ('R² ajustado', float(res.rsquared_adj)), ('AIC', float(res.aic)), ('BIC', float(res.bic)), ('p-valor F', float(res.f_pvalue))], 'Ajuste', 'r2')
    if test_note:
        reject = 'se rechaza' in test_note and 'no se rechaza' not in test_note
        rep.check('results', 'Contraste de un coeficiente', 'rechaza' if reject else 'no_rechaza', test_note.split(': ', 1)[1] if ': ' in test_note else test_note, test_note, 'contraste_t')
    cols, rows = R.error_table(table)
    rep.table('results', 'Errores por conjunto', cols, rows)
    good = [r for r in table if r['bloque'] == 'bondad de ajuste']
    if good:
        rep.table('results', 'Bondad de ajuste', ['Concepto', 'Valor'], [[r['nombre'], r['valor']] for r in good])
    rep.check('diagnostics', 'Multicolinealidad (VIF)', 'alerta' if flagged else 'exito', f'VIF máximo {R.g(m["VIF máximo"])}.',
              f'VIF > 10 en {", ".join(flagged)}: los coeficientes de esos rasgos son inestables; quita o combina alguno.' if flagged else 'Ningún VIF supera 10: los coeficientes son estables.', 'vif', '< 10')
    R.diagnostic_checks(rep, m)
    if mode == 'temporal':
        R.generalization_checks(rep, table, base_rmse)
    rep.card('conclusion', 'Veredicto', f'{len(signif)} de {len(feats)} regresores son significativos al 5 %' + (f' ({", ".join(signif)})' if signif else '') +
             f'; R² = {res.rsquared:.3f} y R² ajustado = {res.rsquared_adj:.3f} en las filas de ajuste.')
    rep.reading = [f'R² = {res.rsquared:.3f} y R² ajustado = {res.rsquared_adj:.3f} en las {a} filas de ajuste; si el ajustado es mucho menor, sobran regresores.',
                   f'{len(signif)} de {len(feats)} regresores son significativos al 5 %' + (f': {", ".join(signif)}.' if signif else '; ninguno aporta por sí solo.'),
                   'Cada coeficiente es el cambio esperado de y al subir ese regresor una unidad con los demás constantes; compara magnitudes con los coeficientes estandarizados (beta), no con los brutos.',
                   f'VIF máximo {R.g(m["VIF máximo"])}: ' + ('hay multicolinealidad, los coeficientes individuales son inestables.' if flagged else 'sin multicolinealidad relevante.')]
    rep.cautions = ['Cada coeficiente describe asociación con los demás regresores constantes; interpretarlo como efecto causal requiere exogeneidad.']
    rep.step('Un R² alto en TR no basta: lee la validación (VA, TE y línea base) antes de usar el modelo.')
    rep.step('Si Breusch-Pagan o Durbin-Watson alertan, cambia la covarianza a HC3 o añade rezagos.')
    return rep.build()


def ols_multiple(frame: pd.DataFrame, p: dict[str, Any], progress: Progress = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """y(t+1) (o y(t)) ~ constante + varios rasgos, ajustado con TR; coeficientes, VIF y errores por conjunto."""
    target, tmode = str(p.get('target', 'LogReturn')), str(p.get('target_mode', 'next'))
    if tmode not in ('next', 'same'):
        raise ValueError('Modo del objetivo: next (periodo siguiente) o same.')
    if target not in frame.columns:
        raise ValueError(f'OLS múltiple: el objetivo «{target}» no existe; conecta Technical Features o indica otra columna.')
    wanted = [c.strip() for c in str(p.get('features', '')).split(',') if c.strip()]
    feats = wanted or [c for c in frame.select_dtypes('number').columns if c not in BASE and c != target]
    lost = [c for c in feats if c not in frame.columns]
    if lost:
        raise ValueError(f'OLS múltiple: columnas inexistentes: {", ".join(lost)}.')
    if not feats or len(feats) > 20:
        raise ValueError('OLS múltiple: entre 1 y 20 rasgos.')
    if tmode == 'same' and target in feats:
        raise ValueError('El objetivo no puede ser también un rasgo cuando el modo es «same».')
    y_all = frame[target].shift(-1) if tmode == 'next' else frame[target]
    data = pd.concat([frame[feats], y_all.rename('__y')], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(data)
    if n < max(30, 4 * len(feats)):
        raise ValueError(f'Sólo {n} filas completas para {len(feats)} rasgos: reduce rasgos o aumenta la historia (se necesitan ≥ {max(30, 4 * len(feats))}).')
    mode, a, b, sets = _partition(n, p)
    cov, goodness = _covariance(p), str(p.get('goodness', 'no')) == 'si'
    x, y = data[feats].to_numpy(float), data['__y'].to_numpy(float)
    design = sm.add_constant(x, has_constant='add')
    if np.linalg.matrix_rank(design[:a]) < design.shape[1]:
        raise ValueError('Colinealidad perfecta en TR: hay rasgos redundantes (combinación lineal exacta de otros). Quita alguno.')
    res = _fit(y[:a], design[:a], cov)
    fit = design @ np.asarray(res.params)
    names = ['const', *feats]
    sd_x, sd_y = x[:a].std(0, ddof=1), float(y[:a].std(ddof=1))
    vif = [float(variance_inflation_factor(design[:a], i + 1)) for i in range(len(feats))]
    coef = _coef_rows(res, names)
    for i, r in enumerate(coef[1:]):
        r['beta estandarizada'], r['VIF'] = float(res.params[i + 1] * sd_x[i] / sd_y) if sd_y > 0 and sd_x[i] > 0 else 0.0, vif[i]
    parts, good_rows = _goodness(res, y[:a], fit[:a])
    table = [*coef, *_error_rows(y, fit, sets), *(good_rows if goodness else [])]
    last = 'muestra' if mode == 'in_sample' else 'TE'
    shown = next(r for r in table if r['bloque'] == 'error' and r['nombre'] == last)
    base = error_metrics(y[sets[last]], np.full(len(y[sets[last]]), float(y[:a].mean())))
    metrics = ({k: shown[k] for k in ERRORS} | {'RMSE línea base (media TR)': base['RMSE'], 'R² ajustado (ajuste)': float(res.rsquared_adj), 'AIC': float(res.aic), 'BIC': float(res.bic),
                'p-valor F': float(res.f_pvalue), 'VIF máximo': max(vif)} | _diagnostics(res, design[:a]))
    test_note = _coefficient_test(res, names, p, metrics)
    dates = data.index
    label = lambda d: str(d.date()) if hasattr(d, 'date') else str(d)  # noqa: E731
    charts = [chart(f'{target}{" (t+1)" if tmode == "next" else ""} · real y OLS múltiple', [{'date': label(d), 'actual': float(y[i]), 'fitted': float(fit[i])} for i, d in enumerate(dates)], ['actual', 'fitted'], 'date'),
              chart('Beta estandarizada por rasgo (TR)', [{'rasgo': r['nombre'], 'beta': r['beta estandarizada']} for r in coef[1:]], ['beta'], 'rasgo', 'bar'),
              chart('VIF por rasgo (> 5–10 sugiere multicolinealidad)', [{'rasgo': f, 'VIF': v} for f, v in zip(feats, vif)], ['VIF'], 'rasgo', 'bar')]
    out = frame.copy()
    out['OLS_Prediction'] = np.nan
    out.loc[dates, 'OLS_Prediction'] = fit
    split = np.empty(n, dtype=object)
    for name, sl in sets.items():
        split[sl] = name
    out['Split'] = ''
    out.loc[dates, 'Split'] = split
    out.attrs = dict(frame.attrs)
    flagged = [f for f, v in zip(feats, vif) if v > 10]
    notes = [f'Objetivo: {target}{" del periodo siguiente (los rasgos de t predicen t+1)" if tmode == "next" else " del mismo periodo"}. {len(feats)} rasgos: {", ".join(feats)}. {n} filas completas.',
             f'OLS ajustado con {"toda la muestra" if mode == "in_sample" else f"TR ({a} filas)"}; coeficientes con error estándar, t y p-valor (statsmodels). Beta estandarizada = coef·σx/σy, comparable entre rasgos.',
             'MAE = media de |error|; MSE = media del error²; RMSE = √MSE; R² por conjunto. La línea base predice la media de TR: si RMSE no la mejora, el modelo no aporta.',
             ('in_sample: descriptivo; no mide pronóstico.' if mode == 'in_sample' else f'temporal: TR {a} · VA {b - a} · TE {n - b}. OLS no tiene hiperparámetros: VA sirve de control (si R² en VA ≪ TR, sobreajuste) y TE se mide una vez.'),
             f'Multicolinealidad: VIF > 10 en {", ".join(flagged)}; los coeficientes de esos rasgos son inestables.' if flagged else 'Multicolinealidad: ningún VIF supera 10.',
             f'Covarianza {cov}: {"clásica" if cov == "nonrobust" else "HC3 robusta a heterocedasticidad (cambia errores estándar, t, p-valor e IC, no los coeficientes)"}. Diagnósticos sobre las filas de ajuste: Durbin-Watson ≈ 2 sin autocorrelación; p Breusch-Pagan y p RESET < 0.05 sugieren heterocedasticidad o mala forma funcional.']
    if test_note:
        notes.append(test_note)
    report = _multiple_report(res, table, coef, metrics, mode, (a, b, n), cov, target, tmode, feats, flagged, base['RMSE'], test_note, len(frame) - n)
    return out, _report('ols_multiple', report=report, selected=f'OLS · {len(feats)} rasgos', scope='in-sample · toda la muestra' if mode == 'in_sample' else 'temporal · TR ajusta · TE una vez',
                        features=feats, splits={'train': a, 'validation': b - a, 'test': n - b} if mode == 'temporal' else _splits(n),
                        metrics=metrics, table=table, charts=charts, notes=notes)


# ---------------------------------------------------------------- evaluador de polinomios 1…N
def _curves_figure(x: np.ndarray, raw: np.ndarray, regs: dict[int, np.ndarray], mean: float, d_best: int, split: np.ndarray) -> dict[str, Any]:
    """Datos originales y la curva de cada grado (en unidades del precio) para la figura interactiva."""
    grid = np.linspace(float(x.min()), float(x.max()), 240)
    span = float(raw.max() - raw.min())
    lo, hi = float(raw.min()) - .6 * span, float(raw.max()) + .6 * span  # fuera de esta ventana la curva se corta (no se dibuja la cola vertical)
    return {'x': x.tolist(), 'y': raw.tolist(), 'split': split.tolist(), 'grid': grid.tolist(), 'best': int(d_best),
            'curves': [{'degree': int(d), 'y': [float(v) if lo <= v <= hi else None for v in np.polyval(r, grid) + mean]} for d, r in regs.items()]}


def _poly_stats(x: np.ndarray, y: np.ndarray, degs: list[int]) -> dict[int, dict[str, float]]:
    """AIC/BIC gaussianos y contraste F secuencial (cada grado frente al anterior de la lista) sobre las filas de ajuste."""
    from scipy import stats
    n, sse, out = len(y), {}, {}
    for d in sorted({max(degs[0] - 1, 0), *degs}):
        r = y - (np.polyval(polyfit(x, y, d), x) if d else y.mean())
        sse[d] = max(float(r @ r), 1e-300)
    prev = max(degs[0] - 1, 0)
    for d in degs:
        k = d + 1
        row = {'AIC': n * np.log(sse[d] / n) + 2 * k, 'BIC': n * np.log(sse[d] / n) + k * np.log(n)}
        extra = d - prev  # parámetros añadidos frente al modelo anterior
        if d > prev and n - k > 0:
            f = ((sse[prev] - sse[d]) / extra) / (sse[d] / (n - k))
            row['p F secuencial'] = float(stats.f.sf(f, extra, n - k))
        out[d] = row
        prev = d
    return out


def _poly_report(table: list[dict[str, Any]], mode: str, size: tuple[int, int, int], d_best: int, degs: list[int], mean: float, x: np.ndarray, y: np.ndarray, book: dict[str, Any], figure: dict[str, Any]) -> dict[str, Any]:
    a, b, n = size
    lo, hi = degs[0], degs[-1]
    label = f'{lo}–{hi}' if degs == list(range(lo, hi + 1)) else ', '.join(map(str, degs))
    sets = ['muestra'] if mode == 'in_sample' else ['TR', 'VA', 'TE']
    pick, ref = ('muestra', 'muestra') if mode == 'in_sample' else ('VA', 'TE')
    best = next(r for r in table if r['grado'] == d_best)
    stats_ = _poly_stats(x[:a], y[:a], degs)
    floor = best[f'{pick} RMSE']
    parsimonious = next(r['grado'] for r in table if r[f'{pick} RMSE'] <= floor * 1.05)  # menor grado a ≤ 5 % del mejor
    by_aic = min(stats_, key=lambda d: stats_[d]['AIC'])
    by_bic = min(stats_, key=lambda d: stats_[d]['BIC'])
    significant = [d for d in stats_ if stats_[d].get('p F secuencial', 1) < .05]
    steps = 0
    for d in degs[1:]:  # mayor grado alcanzado con mejoras significativas consecutivas
        if stats_.get(d, {}).get('p F secuencial', 1) < .05:
            steps = d
        else:
            break

    def verdict(r: dict[str, Any]) -> str:
        d = r['grado']
        if d == d_best:
            return 'Elegido'
        if mode == 'in_sample':
            return 'Equivalente' if r['muestra RMSE'] <= floor * 1.05 else 'Menor ajuste'
        if r['VA RMSE'] > floor * 1.5 or r['TE RMSE'] > best['TE RMSE'] * 3:
            return 'Sobreajuste' if d > d_best else 'Subajuste'
        return 'Comparable' if r['VA RMSE'] <= floor * 1.1 else ('Subajuste' if d < d_best else 'Sobreajuste')

    rep = R.Report(f'Evaluador de polinomios · grados {label}')
    rep.formulas = ['ŷ = β₀ + β₁ x + β₂ x² + … + β_g x^g  (un modelo OLS por grado g)', 'β̂ = (X′X)⁻¹ X′y, con X = [1, x, …, x^g]', 'MAE = media |yᵢ − ŷᵢ|; MSE = media (yᵢ − ŷᵢ)²; RMSE = √MSE',
                    'AIC = n·ln(SRC/n) + 2k; BIC = n·ln(SRC/n) + k·ln(n)', 'F secuencial = [(SRC_{g−1} − SRC_g) / 1] / [SRC_g / (n − k)]: ¿añadir el grado g reduce el error más que el azar?']
    rep.equation = f'ŷ = ' + ' '.join([f'{c:+.4g}·x^{d_best - i}' if d_best - i else f'{c:+.4g}' for i, c in enumerate(np.polyfit(x[:a], y[:a], d_best))]) + f'   (grado {d_best}, objetivo Close − media)'
    rep.metrics('data', [('Observaciones', n), ('Grados comparados', len(degs)), ('Objetivo', f'Close − media ({mean:.6g})'), ('Regresor', 'coordenada −2…2')] +
                ([] if mode == 'in_sample' else [('TR / VA / TE', f'{a} / {b - a} / {n - b}')]))
    rep.card('method', 'Modelo polinómico', f'OLS sobre monomios de la coordenada, un modelo por grado ({label}), sin regularizar.',
             'Cada grado añade un parámetro: el error de ajuste sólo baja, así que el grado se elige con datos que no se usaron para ajustar.')
    R.evaluation_card(rep, mode, a, b, n)
    rep.card('method', 'Cómo se elige el grado', f'Menor RMSE en {pick}; además se muestran AIC/BIC y el contraste F secuencial sobre las filas de ajuste.',
             'AIC/BIC penalizan los parámetros extra; el F secuencial pregunta si añadir un grado reduce el error más de lo esperable por azar.')

    cols = ['Grado', 'Parám.', *( ['RMSE muestra', 'R² muestra'] if mode == 'in_sample' else ['RMSE TR', 'RMSE VA', 'RMSE TE', 'R² VA', 'VA / TR']), 'AIC', 'BIC', 'p F secuencial', 'Diagnóstico']
    rows = []
    for r in table:
        d, st = r['grado'], stats_[r['grado']]
        rest = [r['muestra RMSE'], r['muestra R²']] if mode == 'in_sample' else [r['TR RMSE'], r['VA RMSE'], r['TE RMSE'], r['VA R²'], r['VA RMSE'] / r['TR RMSE'] if r['TR RMSE'] > 0 else None]
        rows.append([d, r['parámetros'], *rest, float(st['AIC']), float(st['BIC']), st.get('p F secuencial'), verdict(r)])
    rep.table('results', 'Resumen por grado', cols, rows, 'criterios_informacion')
    rep.card('results', f'Grado elegido: {d_best}', f'Menor RMSE en {pick} ({R.g(floor)}) con {d_best + 1} parámetros; RMSE de referencia ({ref}) {R.g(best[f"{ref} RMSE"])}.',
             'En in_sample es sólo el que mejor aproxima estos datos (el más alto casi siempre gana).' if mode == 'in_sample' else
             'Elegido con VA, sin mirar TE: es la elección que se puede defender fuera de muestra.')
    agree = by_aic == d_best and by_bic == d_best
    rep.card('results', 'Criterios alternativos', f'Parsimonia (menor grado a ≤ 5 % del mejor {pick}): grado {parsimonious} · AIC: {by_aic} · BIC: {by_bic} · F secuencial: mejora significativa hasta el grado {steps or lo}.',
             ('Si los criterios coinciden en un grado bajo y el elegido es mucho mayor, la ganancia es marginal: prefiere el modelo más simple.' if parsimonious < d_best else
              'Los criterios son coherentes con el grado elegido.') if agree else
             'AIC y BIC se calculan sólo con TR y premian el ajuste dentro de TR; VA/TE castigan esos grados al extrapolar. Por eso discrepan del grado elegido: manda la validación.')
    if len(table) > 1:
        deg = [r['grado'] for r in table]
        sets_ = ['muestra'] if mode == 'in_sample' else ['TR', 'VA', 'TE']
        rep.figure('results', 'lines', 'RMSE por grado y conjunto (escala log)', {'xtitle': 'Grado del polinomio', 'ytitle': 'RMSE', 'ylog': True, 'traces': [
            *[{'name': nm, 'mode': 'lines', 'x': deg, 'y': [r[f'{nm} RMSE'] for r in table], 'color': c, 'width': 3} for nm, c in zip(sets_, ('#4cc9f0', '#ffd166', '#ff7a90'))],
            {'name': f'Grado elegido ({d_best})', 'mode': 'markers', 'x': [d_best], 'y': [best[f'{pick} RMSE']], 'color': '#b5e48c', 'size': 13}]},
            'sobreajuste', 'TR baja siempre con el grado; si VA y TE suben, el polinomio memoriza TR.' if mode != 'in_sample' else 'En la misma muestra el error sólo baja con el grado.')
    rep.figure('results', 'poly_curves', 'Datos originales y curva de cada grado', figure, 'residuos',
               'Cada color es un grado. Con datos de TR, VA y TE distintos se ve dónde los grados altos se separan de la serie: ajustan TR y se disparan al extrapolar.')
    _book_items(rep, book)
    # coeficientes del grado elegido (statsmodels sobre las filas de ajuste)
    design = np.vander(x[:a], d_best + 1, increasing=True)
    names = ['const', *[f'x^{k}' for k in range(1, d_best + 1)]]
    res = sm.OLS(y[:a], design).fit()
    cond = float(np.linalg.cond(design))
    ci = np.asarray(res.conf_int())
    rep.table('results', f'Coeficientes del grado {d_best} (filas de ajuste)', ['Término', 'Coeficiente', 'Error estándar', 't', 'p-valor', 'IC95 inferior', 'IC95 superior'],
              [[nm, float(res.params[i]), float(res.bse[i]), float(res.tvalues[i]), float(res.pvalues[i]), float(ci[i, 0]), float(ci[i, 1])] for i, nm in enumerate(names)])
    rep.metrics('results', [('R² (ajuste)', float(res.rsquared)), ('R² ajustado', float(res.rsquared_adj)), ('p-valor F', float(res.f_pvalue)), ('Nº de condición', cond)], f'Grado {d_best}')
    # diagnósticos
    R.diagnostic_checks(rep, _diagnostics(res, design))
    rep.check('diagnostics', 'Colinealidad entre potencias', 'alerta' if cond > 1e3 else 'exito', f'Nº de condición de la matriz de diseño: {R.g(cond)}.',
              'Las potencias de x están muy correlacionadas: los coeficientes individuales son inestables aunque la curva ajustada sea válida.' if cond > 1e3 else 'Matriz bien condicionada.')
    if mode == 'temporal':
        over = [r['grado'] for r in table if verdict(r) == 'Sobreajuste']
        under = [r['grado'] for r in table if verdict(r) == 'Subajuste']
        blow = [r['grado'] for r in table if r['TE RMSE'] > best['TE RMSE'] * 10]
        rep.check('diagnostics', 'Subajuste', 'alerta' if under else 'exito', f'Grados con poca capacidad: {", ".join(map(str, under)) or "ninguno"}.',
                  'Su error es alto en TR y en VA: el polinomio es demasiado rígido para la forma de los datos.' if under else 'Ningún grado queda claramente corto.')
        rep.check('diagnostics', 'Sobreajuste', 'alerta' if over else 'exito', f'Grados con error en VA > 1.5× el mínimo: {", ".join(map(str, over)) or "ninguno"}.',
                  'El error de TR sigue bajando pero VA/TE empeoran: esos grados memorizan el ruido.' if over else 'Ningún grado supera el umbral de sobreajuste.')
        rep.check('diagnostics', 'Extrapolación en TE', 'alerta' if blow else 'exito', f'Grados con RMSE en TE > 10× el del elegido: {", ".join(map(str, blow)) or "ninguno"}.',
                  'Los polinomios de grado alto divergen fuera del rango de TR: la cola de la curva se dispara y el error crece con la distancia.' if blow else 'Ningún grado diverge en TE.')
        positive = [r['grado'] for r in table if r['TE R²'] > 0]
        rep.check('validation', 'Prueba final (TE) del grado elegido', 'exito' if best['TE R²'] > 0 else 'alerta',
                  f'RMSE {R.g(best["TE RMSE"])} · MAE {R.g(best["TE MAE"])} · MSE {R.g(best["TE MSE"])} · R² {R.g(best["TE R²"])}.',
                  'El grado elegido mejora a la media en el tramo final.' if best['TE R²'] > 0 else 'R² ≤ 0: ni el mejor grado supera a predecir la media en el futuro; la coordenada artificial no tiene poder predictivo.')
        rep.check('validation', 'Grados que superan a la media en TE', 'info' if positive else 'alerta', f'{len(positive)} de {len(table)} grados con R² de TE > 0 ({", ".join(map(str, positive)) or "ninguno"}).',
                  'Estabilidad: si sólo unos pocos grados aciertan, el resultado depende de la elección del grado.' if len(positive) < len(table) else 'Todos superan a la media: la relación es estable ante el grado.')
        gap = best['VA RMSE'] / best['TR RMSE'] if best['TR RMSE'] > 0 else 1.0
        rep.check('validation', 'Brecha TR → VA del grado elegido', 'exito' if gap <= 1.5 and best['VA R²'] > 0 else 'alerta', f'RMSE VA / TR = {gap:.2f}; R² VA {R.g(best["VA R²"])}.',
                  'El grado elegido ya pierde mucho fuera de TR: considera uno menor.' if gap > 1.5 else
                  'El error no se dispara, pero R² de VA ≤ 0: ni el grado elegido supera a la media de VA (el nivel de la serie cambió respecto a TR).' if best['VA R²'] <= 0 else
                  'Error parecido fuera de la muestra de ajuste.')
    else:
        rep.check('validation', 'Lectura in_sample', 'info', 'MAE, MSE y RMSE sobre la misma muestra que ajusta.',
                  'Descriptivo: el error nunca sube con el grado y no mide pronóstico. Cambia a temporal para validar.')
    rep.reading = [f'Parsimonia (el menor grado casi igual de bueno): grado {parsimonious}. Criterios de información en TR: AIC → {by_aic}, BIC → {by_bic}' + ('; coinciden con el elegido.' if agree else f'; no coinciden con el grado {d_best} elegido por {pick}: TR premia la complejidad y la validación la rechaza.'),
                   ('Con evaluación temporal, subir el grado baja el error en TR pero VA y TE lo castigan: la cola del polinomio se dispara al extrapolar.' if mode == 'temporal' else 'En la misma muestra el error sólo baja con el grado: no mide pronóstico, sólo aproximación.'),
                   'Lee primero la figura de curvas: la línea gruesa es el grado elegido; los colores distintos permiten ver dónde los demás se separan de la serie.']
    rep.cautions = ['La coordenada −2…2 es artificial: sirve para ver cómo se comportan los modelos, no para pronosticar.', 'Los grados altos se ajustan al ruido y extrapolan muy mal fuera del rango de TR.',
                    'AIC, BIC y el F secuencial usan sólo las filas de ajuste (TR); no sustituyen a VA/TE.']
    rep.card('conclusion', 'Veredicto', f'El grado {d_best} es el elegido por {pick} (RMSE {R.g(best[f"{ref} RMSE"])} en {ref}); '
             f'{"parsimonia, AIC y BIC no contradicen la elección" if agree and parsimonious == d_best else f"parsimonia sugiere {parsimonious}, AIC {by_aic} y BIC {by_bic} (calculados sólo en TR)"}.')
    rep.step('Ajusta el rango de grados en el Inspector y vuelve a ejecutar para ver dónde empieza el sobreajuste.')
    rep.step('Para inferencia completa sobre una recta usa «OLS»; para varios regresores, «OLS múltiple».')
    return rep.build()


def poly_evaluator(frame: pd.DataFrame, p: dict[str, Any], progress: Progress = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ajusta OLS de grado ``degree_min``…``degree_max`` y compara MAE, MSE, RMSE y R².
    in_sample: una muestra (descriptivo). temporal: TR ajusta, VA elige el grado por RMSE, TE se mide una vez."""
    if 'Close' not in frame.columns:
        raise ValueError('Conecta cierres mensuales (Monthly Curve Data) o un frame con Close.')
    n, raw = len(frame), frame['Close'].to_numpy(float)
    x = frame['Coordinate'].to_numpy(float) if 'Coordinate' in frame.columns else np.linspace(-2, 2, n)
    if n < 24 or not (np.isfinite(x).all() and np.isfinite(raw).all()):
        raise ValueError('Se necesitan al menos 24 observaciones finitas.')
    if str(p.get('degrees', '')).strip():
        degs = sorted(set(_ints(p['degrees'], 'Grados', 1, 21, 15)))  # lista explícita, p. ej. 1,3,5,7,9,11
        lo, hi = degs[0], degs[-1]
    else:
        lo, hi = int(p.get('degree_min', 1)), int(p.get('degree_max', 10))
        if not (1 <= lo <= hi <= 15):
            raise ValueError('Grados: 1 ≤ mínimo ≤ máximo ≤ 15.')
        degs = list(range(lo, hi + 1))
    mode = str(p.get('evaluation', 'temporal'))
    if mode not in ('in_sample', 'temporal'):
        raise ValueError('Evaluación: in_sample o temporal.')
    shown = _ints(p.get('plot_degrees', '1,3,5,10'), 'Grados a dibujar', 1, 21, 6)
    tr_r, va_r = float(p.get('train_ratio', .6)), float(p.get('val_ratio', .2))
    if mode == 'temporal' and not (.3 <= tr_r <= .8 and .05 <= va_r <= .3 and tr_r + va_r <= .95):
        raise ValueError('Temporal: TR 30–80 %, VA 5–30 %, TE ≥ 5 %.')
    a, b = (int(n * tr_r), int(n * (tr_r + va_r))) if mode == 'temporal' else (n, n)
    if mode == 'temporal' and min(a, b - a, n - b) < 5:
        raise ValueError('Cada partición necesita al menos 5 observaciones.')
    if hi >= a:
        raise ValueError(f'Grado máximo {hi} con sólo {a} puntos de ajuste: reduce el grado o aumenta la historia.')
    mean = float(raw[:a].mean())
    y = raw - mean
    sets = {'muestra': slice(0, n)} if mode == 'in_sample' else {'TR': slice(0, a), 'VA': slice(a, b), 'TE': slice(b, n)}
    table, regs = [], {}
    for d in degs:
        regs[d] = polyfit(x[:a], y[:a], d)
        fit = np.polyval(regs[d], x)
        row: dict[str, Any] = {'grado': d, 'parámetros': d + 1}
        for name, sl in sets.items():
            m = error_metrics(y[sl], fit[sl])
            row.update({f'{name} MAE': m['MAE'], f'{name} MSE': m['MSE'], f'{name} RMSE': m['RMSE'], f'{name} R²': m['R²']})
        table.append(row)
    pick = 'muestra' if mode == 'in_sample' else 'VA'
    best = min(table, key=lambda r: r[f'{pick} RMSE'])
    d_best = best['grado']
    report_set = 'muestra' if mode == 'in_sample' else 'TE'
    metrics = {'grado elegido': float(d_best), **{k: best[f'{report_set} {k}'] for k in ('MAE', 'MSE', 'RMSE', 'R²')}}
    floor = min(r[f'{pick} RMSE'] for r in table)
    charts = []
    for k in ('MAE', 'MSE', 'RMSE'):
        cap = floor ** (2 if k == 'MSE' else 1) * 10
        rows = [{'grado': r['grado'], **{nm: float(min(r[f'{nm} {k}'], cap)) if mode == 'temporal' else r[f'{nm} {k}'] for nm in sets}} for r in table]
        charts.append(chart(f'{k} por grado' + (' (recortado a 10× el mínimo de VA)' if mode == 'temporal' else ''), rows, list(sets), 'grado'))
    grid = np.linspace(float(x.min()), float(x.max()), 200)
    curves = {f'grado {d}': d for d in dict.fromkeys([*shown, d_best]) if d in regs}
    lim = 4 * float(np.abs(y).max())
    fit_rows = [{'coordinate': float(g), **{k: float(np.clip(np.polyval(regs[d], g), -lim, lim)) for k, d in curves.items()}} for g in grid]
    data_rows = [{'coordinate': float(xi), 'actual': float(yi)} for xi, yi in zip(x, y)]
    charts.append(chart('Cierres mensuales centrados y curvas OLS (eje recortado)', sorted(data_rows + fit_rows, key=lambda r: r['coordinate']), ['actual', *curves], 'coordinate'))
    notes = [f'OLS = mínimos cuadrados ordinarios sobre monomios x¹…x^g de la coordenada artificial (−2…2), sin regularizar. Grados {lo}–{hi}{'' if degs == list(range(lo, hi + 1)) else ' (' + ', '.join(map(str, degs)) + ')'}.',
             'MAE = media de |error|; MSE = media del error²; RMSE = √MSE (misma unidad que el precio, penaliza más los errores grandes).',
             (f'in_sample: ajuste y medida sobre toda la muestra; el error sólo baja con el grado y no mide capacidad de pronóstico. Objetivo = Close − media ({mean:.6f}).'
              if mode == 'in_sample' else
              f'temporal: TR {a} · VA {b - a} · TE {n - b}. Objetivo = Close − media de TR ({mean:.6f}). VA elige el grado ({d_best}) por RMSE; TE se mide una vez, y los grados altos extrapolan muy mal.'),
             'La coordenada es artificial y no explica el precio: es la misma muestra del capítulo 5, útil para ver cómo crece el sobreajuste con el grado.']
    out = frame.copy()
    out.attrs = dict(frame.attrs)
    book = _book(x, y, regs[d_best], d_best, p, ('f', 'l'))
    charts = [*charts[:3], *book['charts']]  # la figura interactiva del reporte sustituye al gráfico de curvas recortado
    for c in charts[:4]:
        c['in_report'] = True  # MAE/MSE/RMSE por grado y datos+regresión ya están en el reporte; el de aprendizaje se mantiene
    split = np.array(['muestra'] * n if mode == 'in_sample' else ['TR'] * a + ['VA'] * (b - a) + ['TE'] * (n - b))
    report = _poly_report(table, mode, (a, b, n), d_best, degs, mean, x, y, book, _curves_figure(x, raw, regs, mean, d_best, split))
    return out, _report('poly_evaluator', report=report, selected=f'Polinomio grado {d_best}', scope=('in-sample · toda la muestra' if mode == 'in_sample' else 'temporal · TR ajusta · VA elige · TE una vez'),
                        features=['Coordinate'] if 'Coordinate' in frame.columns else ['índice −2…2'],
                        splits={'train': a, 'validation': b - a, 'test': n - b} if mode == 'temporal' else _splits(n),
                        metrics=metrics, table=table, charts=charts, notes=notes)


from .dnn_capacity_nodes import dnn_capacity  # noqa: E402  (importa de fundamentals/cap5_reports; sin ciclo con este módulo)

STEPS = {'ols': ols, 'ols_multiple': ols_multiple, 'poly_evaluator': poly_evaluator, 'dnn_capacity': dnn_capacity}
