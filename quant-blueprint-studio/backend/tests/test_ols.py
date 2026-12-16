"""Herramientas OLS: OLS (recta), OLS múltiple y Evaluador de polinomios."""
import json
import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch

from backend.engine.dag_runner import DAGRunner
from backend.engine.nodes import ols_nodes as O

DATA = [{'id': 'SRC', 'data': {'kind': 'source', 'params': {'source': 'synthetic', 'years': 12}}},
        {'id': 'CURVE', 'data': {'kind': 'curve_data', 'params': {'exclude_incomplete_month': False}}}]


def run_curve(kind: str, params: dict | None = None) -> dict:
    nodes = [*DATA, {'id': 'T', 'data': {'kind': kind, 'params': params or {}}}]
    edges = [{'id': 'a', 'source': 'SRC', 'target': 'CURVE', 'sourceHandle': 'frame', 'targetHandle': 'frame'},
             {'id': 'b', 'source': 'CURVE', 'target': 'T', 'sourceHandle': 'frame', 'targetHandle': 'frame'}]
    result = DAGRunner({'nodes': nodes, 'edges': edges}).execute()
    json.dumps(result, allow_nan=False)
    return result['studies'][-1]


def monthly_features(params: dict | None = None) -> dict:
    chain = [('SRC', 'source', {'source': 'synthetic', 'years': 15}),
             ('R', 'resample', {'columns': 'Open,High,Low,Close,Volume', 'frequency': 'ME', 'aggregation': 'last', 'exclude_incomplete': False}),
             ('F', 'features', {'lags': 0, 'use_rsi': True, 'use_ema': True, 'use_sma': True, 'use_macd': False, 'use_vwap': False, 'use_bb': False}),
             ('C', 'ml_clean', {'missing': 'drop'}), ('T', 'ols_multiple', params or {})]
    nodes = [{'id': i, 'data': {'kind': k, 'params': q}} for i, k, q in chain]
    edges = [{'id': f'e{n}', 'source': a[0], 'target': b[0], 'sourceHandle': 'frame', 'targetHandle': 'frame'} for n, (a, b) in enumerate(zip(chain, chain[1:]))]
    result = DAGRunner({'nodes': nodes, 'edges': edges}).execute()
    json.dumps(result, allow_nan=False)
    return result['studies'][-1]


def curve(n: int = 120, seed: int = 0) -> pd.DataFrame:
    x = np.linspace(-2, 2, n)
    y = 1.1 + 0.05 * x + np.random.default_rng(seed).normal(0, .01, n)
    return pd.DataFrame({'Coordinate': x, 'Close': y}, index=pd.date_range('2012-01-31', periods=n, freq='ME'))


class OLSTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_simple_ols_is_a_line_and_matches_statsmodels(self) -> None:
        frame = curve()
        _, s = O.ols(frame, {'evaluation': 'in_sample'})
        coefs = [r for r in s['table'] if r['bloque'] == 'coeficiente']
        self.assertEqual([r['nombre'] for r in coefs], ['const', 'x'])  # sólo recta: no hay grado
        ref = sm.OLS(frame.Close.to_numpy(), sm.add_constant(frame.Coordinate.to_numpy())).fit()
        np.testing.assert_allclose([r['coef'] for r in coefs], ref.params, rtol=1e-9)
        np.testing.assert_allclose([r['p-valor'] for r in coefs], ref.pvalues, rtol=1e-6, atol=1e-12)
        self.assertAlmostEqual(s['metrics']['R²'], ref.rsquared, places=9)

    def test_simple_ols_reports_all_errors_and_ignores_test_rows(self) -> None:
        frame = curve()
        changed = frame.copy()
        changed.iloc[-24:, changed.columns.get_loc('Close')] += 3  # sólo TE
        a, b = O.ols(frame, {})[1], O.ols(changed, {})[1]
        fit = lambda s: [r['coef'] for r in s['table'] if r['bloque'] == 'coeficiente']  # noqa: E731
        self.assertEqual(fit(a), fit(b))
        self.assertNotEqual(a['metrics']['MSE'], b['metrics']['MSE'])
        row = next(r for r in a['table'] if r['bloque'] == 'error' and r['nombre'] == 'TE')
        self.assertAlmostEqual(row['RMSE'], row['MSE'] ** .5, places=9)
        self.assertGreaterEqual(row['RMSE'] + 1e-12, row['MAE'])

    def test_simple_ols_runs_in_graph_and_adds_columns(self) -> None:
        s = run_curve('ols')
        self.assertEqual(s['topic'], 'ols')
        self.assertTrue({'MAE', 'MSE', 'RMSE', 'R²'} <= set(s['metrics']))
        out, _ = O.ols(curve(), {})
        self.assertTrue({'OLS_Fit', 'OLS_Residual'} <= set(out.columns))
        with self.assertRaises(ValueError):
            O.ols(curve(), {'x_column': 'Nope'})

    def test_multiple_ols_matches_statsmodels_and_predicts_next_period(self) -> None:
        rng = np.random.default_rng(1)
        n = 150
        df = pd.DataFrame({'a': rng.normal(size=n), 'b': rng.normal(size=n), 'LogReturn': rng.normal(size=n)}, index=pd.date_range('2010-01-31', periods=n, freq='ME'))
        df['LogReturn'] = 0.5 * df['a'].shift(1).fillna(0) - 0.3 * df['b'].shift(1).fillna(0) + rng.normal(0, .05, n)
        out, s = O.ols_multiple(df, {'features': 'a,b', 'evaluation': 'in_sample'})
        data = pd.concat([df[['a', 'b']], df['LogReturn'].shift(-1).rename('y')], axis=1).dropna()
        ref = sm.OLS(data['y'], sm.add_constant(data[['a', 'b']])).fit()
        coefs = [r for r in s['table'] if r['bloque'] == 'coeficiente']
        np.testing.assert_allclose([r['coef'] for r in coefs], ref.params.to_numpy(), rtol=1e-9)
        self.assertAlmostEqual(s['metrics']['R² ajustado (ajuste)'], ref.rsquared_adj, places=9)
        self.assertTrue(all('VIF' in r and 'beta estandarizada' in r for r in coefs[1:]))
        self.assertTrue(np.isnan(out['OLS_Prediction'].iloc[-1]))  # sin objetivo para el último periodo

    def test_multiple_ols_pipeline_and_leakage_guards(self) -> None:
        s = monthly_features({'target': 'LogReturn', 'target_mode': 'next', 'features': 'LogReturn,Volatility,RSI,EMA,SMA'})
        self.assertEqual(s['topic'], 'ols_multiple')
        self.assertTrue({'MAE', 'MSE', 'RMSE', 'R²', 'RMSE línea base (media TR)', 'VIF máximo'} <= set(s['metrics']))
        self.assertTrue(all(s['splits'][k] >= 5 for k in ('train', 'validation', 'test')))
        with self.assertRaisesRegex(ValueError, 'objetivo'):
            O.ols_multiple(curve().assign(x=1.0), {'target': 'Close', 'target_mode': 'same', 'features': 'Close,x'})
        df = curve().assign(dup=lambda d: 2 * d.Coordinate)
        with self.assertRaisesRegex(ValueError, 'Colinealidad'):
            O.ols_multiple(df, {'target': 'Close', 'features': 'Coordinate,dup'})

    def test_multiple_ols_selection_ignores_test_rows(self) -> None:
        rng = np.random.default_rng(2)
        n = 140
        df = pd.DataFrame(rng.normal(size=(n, 3)), columns=['a', 'b', 'y'], index=pd.date_range('2010-01-31', periods=n, freq='ME'))
        changed = df.copy()
        changed.iloc[-30:, 2] += 9
        p = {'target': 'y', 'target_mode': 'same', 'features': 'a,b'}
        c1 = [r['coef'] for r in O.ols_multiple(df, p)[1]['table'] if r['bloque'] == 'coeficiente']
        c2 = [r['coef'] for r in O.ols_multiple(changed, p)[1]['table'] if r['bloque'] == 'coeficiente']
        self.assertEqual(c1, c2)

    def test_poly_evaluator_reports_degrees_1_to_10_with_all_errors(self) -> None:
        s = run_curve('poly_evaluator')
        self.assertEqual(s['topic'], 'poly_evaluator')
        self.assertEqual([r['grado'] for r in s['table']], list(range(1, 11)))
        for r in s['table']:
            for k in ('TR', 'VA', 'TE'):
                self.assertAlmostEqual(r[f'{k} RMSE'], r[f'{k} MSE'] ** .5, places=6)
                self.assertGreaterEqual(r[f'{k} RMSE'] + 1e-9, r[f'{k} MAE'])
        self.assertEqual(s['selected'], f"Polinomio grado {int(s['metrics']['grado elegido'])}")

    def test_poly_evaluator_in_sample_and_selection_ignore_test(self) -> None:
        s = run_curve('poly_evaluator', {'evaluation': 'in_sample'})
        mse = [r['muestra MSE'] for r in s['table']]
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(mse, mse[1:])))
        x = np.linspace(-2, 2, 120)
        frame = pd.DataFrame({'Coordinate': x, 'Close': 1 + np.sin(x)}, index=pd.date_range('2012-01-31', periods=120, freq='ME'))
        changed = frame.copy()
        changed.iloc[-24:, changed.columns.get_loc('Close')] += 7
        a, b = O.poly_evaluator(frame, {})[1], O.poly_evaluator(changed, {})[1]
        self.assertEqual(a['selected'], b['selected'])
        self.assertNotEqual(a['metrics']['MSE'], b['metrics']['MSE'])
        with self.assertRaises(ValueError):
            O.poly_evaluator(frame, {'degree_min': 5, 'degree_max': 2})

    def test_covariance_hc3_changes_inference_not_coefficients(self) -> None:
        frame = curve()
        frame['Close'] = frame['Close'] + np.random.default_rng(3).normal(0, .02, len(frame)) * (1 + np.abs(frame.Coordinate))
        rows = lambda c: [r for r in O.ols(frame, {'evaluation': 'in_sample', 'covariance': c})[1]['table'] if r['bloque'] == 'coeficiente']  # noqa: E731
        a, b = rows('nonrobust'), rows('HC3')
        np.testing.assert_allclose([r['coef'] for r in a], [r['coef'] for r in b], rtol=1e-12)
        ref = sm.OLS(frame.Close.to_numpy(), sm.add_constant(frame.Coordinate.to_numpy())).fit(cov_type='HC3')
        np.testing.assert_allclose([r['error estándar'] for r in b], ref.bse, rtol=1e-9)
        self.assertNotEqual(a[1]['error estándar'], b[1]['error estándar'])
        with self.assertRaisesRegex(ValueError, 'HC3'):
            O.ols(frame, {'covariance': 'HC0'})

    def test_goodness_table_and_intervals(self) -> None:
        _, s = O.ols(curve(), {'evaluation': 'in_sample', 'goodness': 'si'})
        g = {r['nombre']: r['valor'] for r in s['table'] if r['bloque'] == 'bondad de ajuste'}
        self.assertAlmostEqual(g['STC'], g['SEC'] + g['SRC'], places=9)  # STC = SEC + SRC
        self.assertAlmostEqual(g['R² = SEC / STC'], s['metrics']['R²'], places=9)
        c = next(r for r in s['table'] if r['bloque'] == 'coeficiente' and r['nombre'] == 'x')
        self.assertTrue(c['IC95 inferior'] < c['coef'] < c['IC95 superior'])
        self.assertTrue({'AIC', 'BIC', 'Durbin-Watson'} <= set(s['metrics']))
        self.assertFalse(any(r['bloque'] == 'bondad de ajuste' for r in O.ols(curve(), {})[1]['table']))

    def test_multiple_ols_coefficient_test_matches_statsmodels(self) -> None:
        rng = np.random.default_rng(4)
        n = 160
        df = pd.DataFrame(rng.normal(size=(n, 3)), columns=['a', 'b', 'y'], index=pd.date_range('2008-01-31', periods=n, freq='ME'))
        df['y'] += 0.4 * df['a']
        p = {'target': 'y', 'target_mode': 'same', 'features': 'a,b', 'evaluation': 'in_sample', 'test_var': 'a', 'alternative': 'greater', 'h0_value': 0.1}
        _, s = O.ols_multiple(df, p)
        ref = sm.OLS(df['y'], sm.add_constant(df[['a', 'b']])).fit().t_test('a = 0.1')
        self.assertAlmostEqual(s['metrics']['t (a)'], float(np.squeeze(ref.tvalue)), places=9)
        self.assertAlmostEqual(s['metrics']['p-valor contraste (a)'], float(np.squeeze(ref.pvalue)) / 2, places=9)  # una cola (t > 0)
        self.assertTrue(any('Contraste H₀' in note for note in s['notes']))
        with self.assertRaisesRegex(ValueError, 'Contraste'):
            O.ols_multiple(df, p | {'test_var': 'nope'})

    def test_structured_reports_follow_the_v2_anatomy(self) -> None:
        for kind, params in (('ols', {}), ('poly_evaluator', {})):
            rep = run_curve(kind, params)['report']
            keys = [b['key'] for b in rep['blocks']]
            self.assertEqual(keys, [k for k in ('data', 'method', 'results', 'diagnostics', 'validation', 'conclusion') if k in keys])
            self.assertTrue({'data', 'method', 'results', 'conclusion'} <= set(keys), kind)
            items = [i for b in rep['blocks'] for i in b['items']]
            self.assertTrue(all(i['status'] in {'exito', 'alerta', 'info', 'rechaza', 'no_rechaza'} for i in items if i['type'] == 'check'))
            self.assertTrue(rep['next_steps'])
        multi = monthly_features({'target': 'LogReturn', 'features': 'LogReturn,Volatility,RSI,EMA,SMA'})['report']
        titles = [i.get('title', '') for b in multi['blocks'] for i in b['items']]
        self.assertIn('Multicolinealidad (VIF)', titles)
        self.assertIn('Frente a la línea base (media de TR)', titles)

    def test_polynomial_report_diagnoses_each_degree(self) -> None:
        x = np.linspace(-2, 2, 140)
        frame = pd.DataFrame({'Coordinate': x, 'Close': 1 + .05 * x + .02 * np.sin(3 * x) + np.random.default_rng(0).normal(0, .01, 140)}, index=pd.date_range('2012-01-31', periods=140, freq='ME'))
        rep = O.poly_evaluator(frame, {})[1]['report']
        table = next(i for b in rep['blocks'] for i in b['items'] if i['type'] == 'table' and i['title'] == 'Resumen por grado')
        self.assertEqual([r[0] for r in table['rows']], list(range(1, 11)))
        self.assertEqual(sum(r[-1] == 'Elegido' for r in table['rows']), 1)
        self.assertIn('p F secuencial', table['columns'])
        self.assertTrue(any(r[-1] == 'Sobreajuste' for r in table['rows']))  # grados altos extrapolan mal
        self.assertTrue(any(i.get('title', '').startswith('Coeficientes del grado') for b in rep['blocks'] for i in b['items']))
        self.assertTrue(any(i['title'] == 'Extrapolación en TE' for b in rep['blocks'] for i in b['items'] if i['type'] == 'check'))

    def test_book_output_matches_numpy_polyfit_and_learning_loop(self) -> None:
        x = np.linspace(-2, 2, 120)
        frame = pd.DataFrame({'Coordinate': x, 'Close': 1 + .05 * x - .1 * x ** 3 + np.random.default_rng(0).normal(0, .01, 120)}, index=pd.date_range('2012-01-31', periods=120, freq='ME'))
        _, s = O.poly_evaluator(frame, {'degree_min': 5, 'degree_max': 5, 'evaluation': 'in_sample'})
        l = frame.Close.to_numpy() - frame.Close.mean()
        reg = np.polyfit(x, l, 5)
        self.assertFalse(any(i['type'] == 'pre' for b in s['report']['blocks'] for i in b['items']))  # sin el volcado de código del libro
        self.assertAlmostEqual(next(c for c in s['charts'] if c['title'].startswith('Sample data'))['rows'][0]['regression'], float(np.polyval(reg, x[np.argmin(x)])), places=9)
        want = [(i, float(np.mean((l - np.polyval(np.polyfit(x[:i], l[:i], 3), x)) ** 2))) for i in range(10, 121, 20)]
        curve = next(c for c in s['charts'] if c['title'].startswith('MSE al ampliar'))
        self.assertEqual([r['samples'] for r in curve['rows']], [float(i) for i, _ in want])  # 10, 30, …, 110 como el libro
        np.testing.assert_allclose([r['MSE'] for r in curve['rows']], [m for _, m in want], rtol=1e-9)
        _, line = O.ols(frame, {})
        self.assertTrue(any(c['title'].startswith('MSE al ampliar') for c in line['charts']))
        _, off = O.ols(frame, {'learning': 'no'})
        self.assertFalse(any(c['title'].startswith('MSE al ampliar') for c in off['charts']))

    def test_polynomial_report_has_curves_figure_with_every_degree(self) -> None:
        s = run_curve('poly_evaluator', {'degree_min': 1, 'degree_max': 10})
        fig = next(i for b in s['report']['blocks'] for i in b['items'] if i['type'] == 'figure' and i['kind'] == 'poly_curves')['data']
        self.assertEqual([c['degree'] for c in fig['curves']], list(range(1, 11)))
        self.assertEqual(len(fig['x']), len(fig['y']))
        self.assertTrue(all(len(c['y']) == len(fig['grid']) for c in fig['curves']))
        self.assertEqual(set(fig['split']), {'TR', 'VA', 'TE'})
        self.assertEqual(fig['best'], int(s['metrics']['grado elegido']))

    def test_network_report_has_fit_and_learning_figures(self) -> None:
        s = run_curve('curve_fit', {'variant': 'dense', 'widths': '16', 'epochs': 30, 'evaluation': 'temporal'})
        rep = s['report']
        figs = [i for b in rep['blocks'] for i in b['items'] if i['type'] == 'figure' and i['kind'] == 'lines']
        self.assertEqual(len(figs), 2)
        self.assertIn('Partición', next(i for b in rep['blocks'] for i in b['items'] if i['type'] == 'table')['columns'])
        self.assertEqual([b['key'] for b in rep['blocks']][0], 'data')

    def test_cap5_tools_publish_structured_reports(self) -> None:
        for kind, params in (('cap5_capacity', {'dnn': False}), ('cap5_evaluation', {'dnn': False}), ('cap5_biasvar', {}), ('cap5_crossval', {})):
            rep = run_curve(kind, params)['report']
            keys = [b['key'] for b in rep['blocks']]
            self.assertEqual(keys[0], 'data', kind)
            self.assertIn('conclusion', keys, kind)
            self.assertTrue(rep['reading'] and rep['cautions'], kind)
            self.assertTrue(any(i['type'] == 'figure' for b in rep['blocks'] for i in b['items']), kind)

    def test_poly_evaluator_accepts_an_explicit_degree_list(self) -> None:
        s = run_curve('poly_evaluator', {'degrees': '1,3,5,7,9,11', 'evaluation': 'in_sample'})
        self.assertEqual([r['grado'] for r in s['table']], [1, 3, 5, 7, 9, 11])
        self.assertIn('1, 3, 5, 7, 9, 11', s['report']['title'])
        with self.assertRaises(ValueError):
            O.poly_evaluator(pd.DataFrame({'Close': np.linspace(1, 2, 40), 'Coordinate': np.linspace(-2, 2, 40)}), {'degrees': '0,3'})

    def test_dnn_capacity_is_an_independent_tool_with_its_own_report(self) -> None:
        for mode in ('in_sample', 'temporal'):
            s = run_curve('dnn_capacity', {'configs': '1x16,2x16', 'epochs': 30, 'evaluation': mode})
            self.assertEqual([r['modelo'] for r in s['table']], ['DNN 1×16', 'DNN 2×16'])
            rep = s['report']
            figs = [i for b in rep['blocks'] for i in b['items'] if i['type'] == 'figure']
            self.assertGreaterEqual(len(figs), 3, mode)
            self.assertTrue(rep['reading'] and rep['cautions'], mode)
        with self.assertRaises(ValueError):
            run_curve('dnn_capacity', {'configs': '9x256'})


if __name__ == '__main__':
    unittest.main()
