"""Проверки encoder без скачивания весов или использования реальных переписок."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from negotiation_price_extraction.models.candidate_classifier import make_candidate_rows

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Установите дополнительную группу encoder")
class EncoderTests(unittest.TestCase):
    """Проверяет подготовку входов и порядок вероятностей при инференсе."""

    def test_candidate_context(self):
        """Вход содержит точную цену, категорию, роли и выделенный кандидат."""
        from negotiation_price_extraction.models.encoder_classifier import candidate_texts

        frame = pd.DataFrame({"vertical": ["Goods"], "target": ["12,5К"], "payload": [[
            {"side": True, "text": "Отдам за 15 тысяч"},
            {"side": False, "text": "За 12,5К заберу, доставка 500?"},
            {"side": True, "text": "Нет"},
        ]]})
        rows, labels = make_candidate_rows(frame)
        texts = candidate_texts(rows)
        self.assertEqual(len(texts), len(labels))
        for row, text in zip(rows.itertuples(), texts):
            self.assertIn(f"Кандидат: {row.candidate}.", text)
            self.assertIn(f"[цена: {row.candidate}]", text)
            self.assertIn("Предыдущий продавец", text)
            self.assertIn("Goods", text)
        # Подстановка target не меняет текстовый вход модели.
        frame["target"] = "NONE"
        self.assertEqual(texts, candidate_texts(make_candidate_rows(frame)[0]))

    def test_balanced_candidate_weights(self):
        """Редкая группа получает больший вес, одинаковые группы — одинаковый."""
        from negotiation_price_extraction.models.encoder_classifier import balanced_candidate_weights

        rows = pd.DataFrame({"features": [{"vertical=Goods": 1}] * 4 + [{"vertical=Services": 1}]})
        weights = balanced_candidate_weights(rows, np.array([0, 0, 0, 1, 1]))
        np.testing.assert_allclose(weights, [1 / np.sqrt(3)] * 3 + [1., 1.])

    def test_probability_order(self):
        """Softmax оценивает класс 1; результаты батчей не перемешиваются."""
        from negotiation_price_extraction.models.encoder_classifier import predict_scores

        class DummyModel(torch.nn.Module):
            """Возвращает известные logits из входных тензоров для теста."""

            def forward(self, input_ids):
                """Принимает готовые logits и возвращает объект с полем logits."""
                return SimpleNamespace(logits=input_ids.float())

        batches = [{"input_ids": torch.tensor([[0, 2], [2, 0]])},
                   {"input_ids": torch.tensor([[0, 0]])}]
        scores = predict_scores(DummyModel(), batches, torch.device("cpu"))
        np.testing.assert_allclose(scores, [0.880797, 0.119203, 0.5], atol=1e-6)
        self.assertEqual(predict_scores(DummyModel(), [], torch.device("cpu")).size, 0)


if __name__ == "__main__":
    unittest.main()
