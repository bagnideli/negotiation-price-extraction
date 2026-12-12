"""Проверки генеративного метода без загрузки весов или реальных переписок."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Установите extra generative")
class GenerativeTests(unittest.TestCase):
    """Проверяет маскирование loss, границы контекста и сохранение текста."""

    class Tokenizer:
        """Минимальный тестовый токенизатор с посимвольным кодированием."""
        eos_token_id = 1
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            """Преобразовать символы в условные ID, отличные от EOS и PAD."""
            return [ord(c) + 2 for c in text]

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            """Составить условный чат; последнее значение обозначает ответ."""
            return self.encode(' '.join(m['content'] for m in messages)) + [42]

        def decode(self, tokens, **kwargs):
            """Восстановить исходные символы без нормализации."""
            return ''.join(chr(t - 2) for t in tokens if t > 1)

    def test_completion_mask(self):
        """Loss включает только ответ и EOS; общий лимит не превышается."""
        from negotiation_price_extraction.models.generative_extractor import make_training_example
        tokenizer = self.Tokenizer()
        sample = make_training_example(tokenizer, 'Goods', [{"side": False, "text": "За 12,5К?"}], '12,5К', 512)
        target = tokenizer.encode('12,5К') + [1]
        self.assertEqual(sample['labels'][-len(target):], target)
        self.assertEqual(sample['labels'][:-len(target)], [-100] * (len(sample['input_ids']) - len(target)))
        self.assertLessEqual(len(sample['input_ids']), 512)
        self.assertEqual(sample['input_ids'][-len(target):], target)

    def test_price_validation(self):
        """Сохраняются внутренние пробелы и регистр, цена продавца отклоняется."""
        from negotiation_price_extraction.models.generative_extractor import validate_generated_price
        payload = [{"side": True, "text": "За 15 тысяч"}, {"side": False, "text": "12  500Р?"}]
        self.assertEqual(validate_generated_price('12  500Р', payload), ('12  500Р', False))
        self.assertEqual(validate_generated_price('15 тысяч', payload), ('NONE', True))
        self.assertEqual(validate_generated_price('12500', payload), ('NONE', True))
        self.assertEqual(validate_generated_price('NONE', payload), ('NONE', False))

    def test_batch_generation(self):
        """Оценки соответствуют ответам, EOS/PAD исключаются из текста."""
        from negotiation_price_extraction.models.generative_extractor import generate_prices
        tokenizer = self.Tokenizer()

        class Model:
            """Подставляет заранее известные токены вместо реальной LLM."""
            def eval(self):
                """Поддержать интерфейс перевода модели в режим оценки."""
                return self

            def generate(self, input_ids, **kwargs):
                """Вернуть два ответа и logits выбранных токенов."""
                result = torch.tensor([tokenizer.encode('12') + [1, 0, 0], tokenizer.encode('NONE') + [1]])
                scores = tuple(torch.zeros(2, 256).scatter_(1, result[:, i:i+1], 10.) for i in range(5))
                return SimpleNamespace(sequences=torch.cat([input_ids, result], dim=1), scores=scores)

        frame = pd.DataFrame({'vertical': ['Goods', 'Goods'], 'payload': [[{'side': False, 'text': '12?'}], [{'side': True, 'text': '25'}]]})
        best, conf, invalid = generate_prices(Model(), tokenizer, frame, torch.device('cpu'), 512, 2)
        self.assertEqual(best.tolist(), ['12', 'NONE'])
        self.assertGreater(conf[0], .98)
        self.assertTrue(np.isneginf(conf[1]))
        self.assertEqual(invalid, 0)


if __name__ == '__main__':
    unittest.main()
