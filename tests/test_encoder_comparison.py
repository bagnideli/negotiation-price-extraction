"""Тесты сравнения сохранённых моделей без GPU и реальных весов."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from negotiation_price_extraction.workflows.compare_encoder_models import (
    combine_scores, encoder_directories, error_counts,
)


class EncoderComparisonTests(unittest.TestCase):
    """Проверяет усреднение, отбор checkpoint и диагностику ошибок."""

    def test_weighted_average(self):
        """Оценки усредняются по одинаковым кандидатам, неверные веса отклоняются."""
        scores = {'a': np.array([.8, .2]), 'b': np.array([.4, .6])}
        np.testing.assert_allclose(combine_scores(scores, {'a': .75, 'b': .25}), [.7, .3])
        with self.assertRaises(ValueError):
            combine_scores(scores, {'a': .5})

    def test_error_counts(self):
        """Неверная цена отличается от пропуска и лишнего обнаружения."""
        frame = pd.DataFrame({'vertical': ['Goods'] * 5,
                              'target': ['10', '20', '30', 'NONE', 'NONE']})
        rows = pd.DataFrame({'dialogue': [0, 1, 2, 3],
                             'candidate': ['10', '20', '40', '50']})
        counts = error_counts(frame, rows, ['10', 'NONE', '40', '50', 'NONE'])['Goods']
        self.assertEqual(counts, dict(correct_price=1, correct_none=1, false_price=1,
                                     missed_price=1, wrong_price=1, missing_candidate=1, positive=3))

    def test_exclude_inactive_balancing(self):
        """Флаг в summary не заменяет подтверждение балансировки в метриках."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            overnight = root / 'overnight'
            invalid = overnight / 'balanced'
            valid = overnight / 'regular'
            for path in (root, invalid, valid):
                (path / 'encoder').mkdir(parents=True)
                (path / 'encoder_metrics.json').write_text(
                    json.dumps({'settings': {'balance_verticals': False}}), encoding='utf-8')
            (overnight / 'summary.json').write_text(json.dumps({'runs': [
                {'name': 'balanced', 'artifact_dir': 'balanced', 'method': 'encoder',
                 'status': 'completed', 'balance_verticals': True},
                {'name': 'regular', 'artifact_dir': 'regular', 'method': 'encoder',
                 'status': 'completed', 'balance_verticals': False},
            ]}), encoding='utf-8')
            self.assertEqual(encoder_directories(root, overnight, []),
                             {'encoder_initial': root, 'regular': valid})


if __name__ == '__main__':
    unittest.main()
