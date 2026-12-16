"""Reporte estructurado de las herramientas OLS (ols, ols_multiple, poly_evaluator).

Sigue la anatomía de los reportes v2 de QL-EconometricsIA: Pregunta y datos → Método → Resultados → Diagnóstico →
Validación → Conclusión y siguiente paso. Cada elemento lleva «qué encontramos» (found) y «qué significa» (means);
los chequeos añaden un estado: exito, alerta, info, rechaza o no_rechaza. No recalcula nada: lee lo ya calculado.

Formato (study['report']):
    {'title': str, 'blocks': [{'key', 'title', 'items': [item, …]}], 'next_steps': [str, …]}
    item = {'type': 'card'|'check'|'check_ref'|'metrics'|'table'|'pre'|'figure'|'steps', …}; 'term' enlaza con el glosario (†)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

GLOSSARY: dict[str, dict[str, str]] = json.loads(Path(__file__).with_name('ols_glossary.json').read_text(encoding='utf-8'))

BLOCKS = {'data': 'Pregunta y datos', 'method': 'Método', 'results': 'Resultados principales', 'diagnostics': 'Diagnóstico', 'synthesis': 'Síntesis',
          'validation': 'Validación y robustez', 'conclusion': 'Conclusión y siguiente paso'}
STATUSES = {'exito', 'alerta', 'info', 'rechaza', 'no_rechaza'}


def g(value: Any, digits: int = 4) -> str:
    try:
        return f'{float(value):.{digits}g}'
    except (TypeError, ValueError):
        return '—'


def pv(p: Any) -> str:
    try:
        return '< 0.001' if float(p) < .001 else f'= {float(p):.3f}'
    except (TypeError, ValueError):
        return '—'


class Report:
    def __init__(self, title: str) -> None:
        self.title = title
        self.blocks: dict[str, list[dict[str, Any]]] = {k: [] for k in BLOCKS}
        self.steps: list[str] = []
        self.formulas: list[str] = []
        self.equation = ''
        self.reading: list[str] = []
        self.cautions: list[str] = []

    def _add(self, block: str, item: dict[str, Any]) -> 'Report':
        self.blocks[block].append({k: v for k, v in item.items() if v not in (None, '', [])})
        return self

    def card(self, block: str, title: str, found: str = '', means: str = '', term: str = '') -> 'Report':
        return self._add(block, {'type': 'card', 'title': title, 'found': found, 'means': means, 'term': term})

    def check(self, block: str, title: str, status: str, found: str, means: str, term: str = '', ideal: str = '') -> 'Report':
        if status not in STATUSES:
            raise ValueError(f'Estado inválido: {status}')
        return self._add(block, {'type': 'check', 'title': title, 'status': status, 'found': found, 'means': means, 'term': term, 'ideal': ideal})

    def metrics(self, block: str, items: list[tuple[str, Any]], title: str = '', term: str = '') -> 'Report':
        return self._add(block, {'type': 'metrics', 'title': title, 'items': [{'label': k, 'value': v} for k, v in items], 'term': term})

    def table(self, block: str, title: str, columns: list[str], rows: list[list[Any]], term: str = '') -> 'Report':
        return self._add(block, {'type': 'table', 'title': title, 'columns': columns, 'rows': rows, 'term': term})

    def pre(self, block: str, title: str, text: str) -> 'Report':
        return self._add(block, {'type': 'pre', 'title': title, 'text': text})

    def figure(self, block: str, kind: str, title: str, data: dict[str, Any], term: str = '', found: str = '') -> 'Report':
        return self._add(block, {'type': 'figure', 'kind': kind, 'title': title, 'data': data, 'term': term, 'found': found})

    def steps_box(self, block: str, steps: list[tuple[str, str]], decision: str, reject: bool, term: str = '') -> 'Report':
        return self._add(block, {'type': 'steps', 'steps': [{'title': t, 'text': x} for t, x in steps], 'decision': decision, 'reject': reject, 'term': term})

    def step(self, text: str) -> 'Report':
        self.steps.append(text)
        return self

    def build(self) -> dict[str, Any]:
        """Síntesis automática: cada chequeo de diagnóstico/validación deja su «qué significa» una sola vez, en la síntesis."""
        checks = [c for k in ('diagnostics', 'validation') for c in self.blocks[k] if c['type'] == 'check']
        warn = [c['title'] for c in checks if c['status'] == 'alerta']
        verdict = next((c.get('found', '') for c in self.blocks['conclusion'] if c['type'] == 'card' and c.get('title') == 'Veredicto'), '')
        reading = ([f'Veredicto: {verdict}'] if verdict and verdict not in self.reading else []) + list(self.reading)
        if checks:
            reading.append(f'Chequeos: {len(checks) - len(warn)} de {len(checks)} en orden' + (f'; por revisar: {", ".join(warn)}.' if warn else ': ningún aviso.'))
        self.reading = reading
        synth = [{'type': 'check_ref', 'title': c['title'], 'status': c['status'], 'means': c.get('means', '')}
                 for k in ('diagnostics', 'validation') for c in self.blocks[k] if c['type'] == 'check']
        blocks = {k: ([{**c, 'means': ''} if c['type'] == 'check' else c for c in v] if k in ('diagnostics', 'validation') else v) for k, v in self.blocks.items()}
        blocks['synthesis'] = [*blocks['synthesis'], *synth]
        terms = list(dict.fromkeys(i['term'] for v in blocks.values() for i in v if i.get('term') in GLOSSARY))
        return {'title': self.title, 'blocks': [{'key': k, 'title': BLOCKS[k], 'items': [{kk: vv for kk, vv in i.items() if vv != ''} for i in v]} for k, v in blocks.items() if v],
                'next_steps': self.steps, 'formulas': self.formulas, 'equation': self.equation, 'reading': self.reading, 'cautions': self.cautions,
                'glossary': [{'id': t, 'term': GLOSSARY[t]['term'], 'what': GLOSSARY[t]['what'], 'how': GLOSSARY[t]['how']} for t in terms]}


# ------------------------------------------------------------------ piezas reutilizables
def coefficient_table(rows: list[dict[str, Any]], robust: bool, extra: tuple[str, ...] = ()) -> tuple[list[str], list[list[Any]]]:
    cols = ['Término', 'Coeficiente', 'Error estándar', 't robusto' if robust else 't', 'p-valor', 'IC95 inferior', 'IC95 superior', *extra]
    keys = ['nombre', 'coef', 'error estándar', 't', 'p-valor', 'IC95 inferior', 'IC95 superior', *extra]
    return cols, [[r.get(k) for k in keys] for r in rows if r['bloque'] == 'coeficiente']


def error_table(rows: list[dict[str, Any]]) -> tuple[list[str], list[list[Any]]]:
    return ['Conjunto', 'MAE', 'MSE', 'RMSE', 'R²'], [[r['nombre'], r['MAE'], r['MSE'], r['RMSE'], r['R²']] for r in rows if r['bloque'] == 'error']


def covariance_card(rep: Report, cov: str) -> None:
    if cov == 'HC3':
        rep.card('method', 'Errores estándar robustos HC3', 'Calculados con HC3, válidos aunque la varianza del error cambie entre observaciones.',
                 'La inferencia no depende de la homocedasticidad; los coeficientes son los mismos que con la covarianza clásica.', 'errores_robustos')
    else:
        rep.card('method', 'Errores estándar clásicos', 'Calculados suponiendo varianza constante del error (RLM.5).',
                 'Sólo son válidos si se cumple la homocedasticidad: mira Breusch-Pagan abajo o prueba HC3.', 'errores_robustos')


def evaluation_card(rep: Report, mode: str, a: int, b: int, n: int) -> None:
    if mode == 'in_sample':
        rep.card('method', 'Evaluación sobre la misma muestra', f'Ajuste y medida con las {n} observaciones.',
                 'Describe cuánto se aproxima el modelo a estos datos; no mide capacidad de pronóstico.')
    else:
        rep.card('method', 'Evaluación temporal TR / VA / TE', f'TR {a} ajusta · VA {b - a} controla · TE {n - b} se mide una sola vez, siempre posteriores en el tiempo.',
                 'Es la lectura honesta del error fuera de muestra: TE no influye en coeficientes ni en elección alguna.', 'validacion')


def diagnostic_checks(rep: Report, m: dict[str, float], outliers: int | None = None, n_fit: int | None = None) -> None:
    """Durbin-Watson, Breusch-Pagan, RESET y atípicos, con la lectura de cada uno."""
    if 'Durbin-Watson' in m:
        dw = m['Durbin-Watson']
        ok = 1.5 <= dw <= 2.5
        rep.check('diagnostics', 'Autocorrelación de los residuos (Durbin-Watson)', 'exito' if ok else 'alerta', f'DW = {g(dw)}.',
                  'Cerca de 2: sin autocorrelación de primer orden.' if ok else
                  ('DW < 1.5: autocorrelación positiva; los errores estándar clásicos quedan subestimados y el t sobreestimado.' if dw < 1.5 else 'DW > 2.5: autocorrelación negativa en los residuos.'),
                  'durbin_watson', 'cerca de 2')
    if 'p Breusch-Pagan' in m:
        p = m['p Breusch-Pagan']
        rep.check('diagnostics', 'Heterocedasticidad (Breusch-Pagan)', 'exito' if p >= .05 else 'alerta', f'p {pv(p)}.',
                  'No hay evidencia de varianza no constante.' if p >= .05 else 'La varianza del error cambia: usa covarianza HC3 para la inferencia.', 'heterocedasticidad_h', 'p ≥ 0.05')
    if 'p RESET' in m:
        p = m['p RESET']
        rep.check('diagnostics', 'Forma funcional (RESET de Ramsey)', 'exito' if p >= .05 else 'alerta', f'p {pv(p)}.',
                  'Sin evidencia de forma funcional mal especificada.' if p >= .05 else 'La relación lineal parece insuficiente: prueba términos no lineales (Evaluador de polinomios).', 'reset', 'p ≥ 0.05')
    if outliers is not None and n_fit:
        share = outliers / n_fit
        rep.check('diagnostics', 'Residuos atípicos (|r| > 2)', 'exito' if share <= .06 else 'alerta', f'{outliers} de {n_fit} observaciones ({share:.1%}).',
                  'Proporción compatible con el azar (cerca de 5 %).' if share <= .06 else 'Más atípicos de lo esperable: revisa datos, colas pesadas o la forma funcional.', 'atipicos', '≈ 5 %')


def generalization_checks(rep: Report, errors: list[dict[str, Any]], baseline_rmse: float | None = None) -> None:
    """TR frente a VA y TE (y frente a la línea base) en evaluación temporal."""
    by = {r['nombre']: r for r in errors if r['bloque'] == 'error'}
    if 'TR' not in by or 'TE' not in by:
        return
    tr, va, te = by['TR'], by.get('VA'), by['TE']
    if va is not None and tr['RMSE'] > 0:
        ratio = va['RMSE'] / tr['RMSE']
        rep.check('validation', 'Brecha entre entrenamiento y validación', 'exito' if ratio <= 1.5 else 'alerta',
                  f'RMSE TR {g(tr["RMSE"])} · VA {g(va["RMSE"])} (×{ratio:.2f}); R² VA {g(va["R²"])}.',
                  'El error fuera de la muestra de ajuste es parecido: no hay señales de sobreajuste.' if ratio <= 1.5 else 'El error sube mucho fuera de TR: el modelo se ajustó al ruido.', 'sobreajuste')
    rep.check('validation', 'Prueba final (TE)', 'exito' if te['R²'] > 0 else 'alerta', f'RMSE {g(te["RMSE"])} · MAE {g(te["MAE"])} · R² {g(te["R²"])}.',
              'Mejora la predicción de la media del propio conjunto.' if te['R²'] > 0 else 'R² ≤ 0: no supera a predecir con la media de TE.')
    if baseline_rmse is not None:
        better = te['RMSE'] < baseline_rmse
        rep.check('validation', 'Frente a la línea base (media de TR)', 'exito' if better else 'alerta', f'RMSE modelo {g(te["RMSE"])} frente a línea base {g(baseline_rmse)}.',
                  'El modelo reduce el error respecto a no usar rasgos.' if better else 'No mejora a la línea base: los rasgos no aportan fuera de muestra.')
