"""Проверки расширенного извлечения и сохранения прежнего режима."""
import unittest

import pandas as pd

from negotiation_price_extraction.core.price_candidates import (
    extract_candidates, extract_expanded_candidates,
)
from negotiation_price_extraction.models.candidate_classifier import make_candidate_rows


class ExpandedCandidateTests(unittest.TestCase):
    """Проверяет новые формы, точность координат и отсутствие утечки target."""

    def test_extended_forms(self):
        """Расширенный режим добавляет формы, ранее не покрытые regex."""
        cases = ['1 млн 250', 'Миллион 750', '7. 000', '600 рэ',
                 '1 200₽/час', '30 тыс+ ку', '75 тр за квадрат',
                 'шесть сотен', 'тысяч 25', '4, 500']
        for price in cases:
            with self.subTest(price=price):
                messages = [{'side': False, 'text': f'Предлагаю {price}?'},
                            {'side': True, 'text': 'Нет, за 900000'}]
                original = extract_candidates(messages)
                expanded = extract_expanded_candidates(messages)
                self.assertTrue(set(original) <= set(expanded))
                self.assertIn(price, {c.text for c in expanded})
                for candidate in expanded:
                    self.assertEqual(candidate.message_index, 0)
                    self.assertEqual(candidate.text, messages[0]['text'][candidate.start:candidate.end])
                    self.assertEqual(candidate.text, candidate.text.strip())
                    self.assertFalse(candidate.text.endswith('?'))

    def test_mode_and_target_independence(self):
        """Расширение влияет на кандидатов, но не подглядывает в target."""
        frame = pd.DataFrame({'vertical': ['Transport'], 'target': ['1 млн 250'],
                              'payload': [[{'side': False, 'text': 'За 1 млн 250 куплю?'}]]})
        old_rows, _ = make_candidate_rows(frame)
        rows, labels = make_candidate_rows(frame, candidate_mode='expanded')
        self.assertNotIn('1 млн 250', old_rows.candidate.to_list())
        self.assertIn('1 млн 250', rows.candidate.to_list())
        self.assertEqual(int(labels.sum()), 1)
        frame['target'] = 'NONE'
        other_rows, other_labels = make_candidate_rows(frame, candidate_mode='expanded')
        pd.testing.assert_frame_equal(rows, other_rows)
        self.assertEqual(int(other_labels.sum()), 0)
        with self.assertRaises(ValueError):
            make_candidate_rows(frame, candidate_mode='invalid')


if __name__ == '__main__':
    unittest.main()
