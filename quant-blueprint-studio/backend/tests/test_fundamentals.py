"""Fundamentos de ML (Capítulo 5): las cuatro herramientas y sus garantías."""
import json
import unittest

import numpy as np
import torch

from backend.engine.dag_runner import DAGRunner
from backend.engine.nodes import fundamentals_nodes as F

KINDS = list(F.STEPS)
QUICK = {'cap5_capacity': {'epochs': 10, 'dnn_configs': '1x8,2x8'},
         'cap5_evaluation': {'epochs': 30, 'patience': 5, 'hidden_units': 16},
         'cap5_biasvar': {}, 'cap5_crossval': {'dnn': True, 'dnn_configs': '1x8', 'epochs': 5}}


def graph(kind: str, params: dict | None = None) -> dict:
    nodes = [{'id': 'SRC', 'data': {'kind': 'source', 'params': {'source': 'synthetic', 'years': 12}}},
             {'id': 'CURVE', 'data': {'kind': 'curve_data', 'params': {'exclude_incomplete_month': False}}},
             {'id': 'T', 'data': {'kind': kind, 'params': {**QUICK[kind], **(params or {})}}}]
    return {'nodes': nodes, 'edges': [{'id': 'a', 'source': 'SRC', 'target': 'CURVE', 'sourceHandle': 'frame', 'targetHandle': 'frame'},
                                      {'id': 'b', 'source': 'CURVE', 'target': 'T', 'sourceHandle': 'frame', 'targetHandle': 'frame'}]}


def run(kind: str, params: dict | None = None) -> dict:
    result = DAGRunner(graph(kind, params)).execute()
    json.dumps(result, allow_nan=False)
    return result['studies'][-1]


class FundamentalsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_every_tool_reports(self) -> None:
        for kind in KINDS:
            with self.subTest(kind=kind):
                s = run(kind)
                self.assertEqual(s['topic'], kind)
                self.assertTrue(s['selected'] and s['table'] and s['metrics'])
                self.assertGreaterEqual(len(s['charts']), 2)

    def test_capacity_ols_mse_is_monotone_and_counts_parameters(self) -> None:
        s = run('cap5_capacity')
        ols = [r['MSE'] for r in s['table'] if r['familia'] == 'OLS']
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(ols, ols[1:])))
        self.assertEqual(F.n_params(F.dnn_model(1, 256)), 769)
        self.assertEqual(F.n_params(F.dnn_model(3, 256)), 132353)

    def test_evaluation_split_is_chronological_and_validation_picks_the_degree(self) -> None:
        s = run('cap5_evaluation', {'split': 'chronological'})
        self.assertEqual(s['metrics']['mirada al futuro'], 0.0)
        self.assertTrue(all(s['splits'][k] >= 5 for k in ('train', 'validation', 'test')))
        sweep = [r for r in s['table'] if r['bloque'].startswith('OLS')]
        best = min(sweep, key=lambda r: r['MSE VA'])
        self.assertEqual(s['selected'], f"Polinomio grado {best['grado']}")
        # TR sólo baja con el grado; la brecha VA−TR crece
        self.assertGreater(sweep[-1]['brecha VA−TR'], sweep[0]['brecha VA−TR'])

    def test_random_split_flags_lookahead(self) -> None:
        s = run('cap5_evaluation', {'split': 'random'})
        self.assertEqual(s['metrics']['mirada al futuro'], 1.0)
        self.assertTrue(any('ALERTA' in n for n in s['notes']))

    def test_test_set_never_touches_selection_or_fitting(self) -> None:
        f, l = (np.linspace(-2, 2, 120), np.sin(np.linspace(-2, 2, 120)))
        import pandas as pd
        frame = pd.DataFrame({'Coordinate': f, 'Close': l + 1}, index=pd.date_range('2012-01-31', periods=120, freq='ME'))
        changed = frame.copy()
        changed.iloc[-30:, changed.columns.get_loc('Close')] += 5  # sólo TE
        p = {'dnn': False, 'split': 'chronological'}
        a, b = F.evaluation(frame, p)[1], F.evaluation(changed, p)[1]
        self.assertEqual(a['selected'], b['selected'])
        self.assertNotEqual(a['metrics']['MSE TE OLS'], b['metrics']['MSE TE OLS'])

    def test_bias_variance_shapes(self) -> None:
        s = run('cap5_biasvar')
        by = {(r['modelo'][:10], r['conjunto']): r for r in s['table']}
        low_tr, high_tr = by[('alto sesgo', 'TR')], by[('alta varia', 'TR')]
        high_va = by[('alta varia', 'VA')]
        self.assertLess(high_tr['MSE'], .01 * low_tr['MSE'])  # casi interpola TR
        self.assertGreater(high_va['MSE'], 100 * low_tr['MSE'])
        self.assertLess(high_va['R2'], 0)

    def test_crossval_schemes_and_leakage(self) -> None:
        for scheme in F.SCHEMES:
            s = run('cap5_crossval', {'scheme': scheme, 'dnn': False})
            self.assertEqual(s['scope'], f'{scheme} · 5 pliegues')
        s = run('cap5_crossval', {'dnn': False})
        m = s['metrics']
        self.assertGreater(m['R² mediana KFold barajado (g5)'], m['R² mediana TimeSeriesSplit (g5)'])
        ts = F._folds('timeseries', 5, 60, 0)
        self.assertTrue(all(tr.max() < va.min() for tr, va in ts))

    def test_validation_errors_are_clear(self) -> None:
        with self.assertRaises(ValueError):
            F.capacity(__import__('pandas').DataFrame({'Close': [1.0] * 30}), {})
        with self.assertRaisesRegex(ValueError, 'capasxunidades'):
            F._configs('abc')
        with self.assertRaises(ValueError):
            run('cap5_evaluation', {'split': 'shuffle'})
        with self.assertRaises(ValueError):
            F.fit_dnn(F.dnn_model(1, 4), np.zeros(5), np.zeros(5), 2, None, 1, 'val_loss')


if __name__ == '__main__':
    unittest.main()
