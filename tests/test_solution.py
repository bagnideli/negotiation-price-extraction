"""Минимальные тесты критичных требований; используются только вымышленные данные."""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from negotiation_price_extraction.core.dataset import evaluate_predictions, save_predictions, VERTICALS
from negotiation_price_extraction.core.price_candidates import extract_candidates
from negotiation_price_extraction.models.candidate_classifier import calibrate_thresholds, apply_thresholds


class SolutionTests(unittest.TestCase):
    """Проверяет точное извлечение, метрику, калибровку и сериализацию CSV."""

    def test_exact_spans(self):
        """Кандидаты сохраняют регистр, запятую, пробелы; продавец исключён."""
        messages=[{'side':False,'text':'За 12,5К? Максимум 13 тысяч.'},
                  {'side':True,'text':'Отдам за 15 000'}]
        candidates=extract_candidates(messages)
        self.assertIn('12,5К',[c.text for c in candidates])
        self.assertIn('13 тысяч',[c.text for c in candidates])
        self.assertTrue(all(c.message_index==0 and messages[0]['text'][c.start:c.end]==c.text for c in candidates))

    def test_official_metric(self):
        """Воспроизвести пример расчёта метрики и одинаковый вес вертикалей."""
        targets=['13 тысяч','NONE','8.5к','шесть сотен','NONE']+['100']*3
        predictions=['13 тысяч','1 лям','8к','NONE','NONE','100','NONE','100']
        frame=pd.DataFrame({'vertical':['Goods']*5+list(VERTICALS[1:]),'target':targets})
        scores=evaluate_predictions(frame,predictions)
        self.assertAlmostEqual(scores['Goods'],1/3)
        self.assertAlmostEqual(scores['macro_f1'],(1/3+1+0+1)/4)

    def test_csv_roundtrip(self):
        """CSV сохраняет ведущие нули идентификатора и запятые в цене."""
        frame=pd.DataFrame({'chat_id':['007','012']})
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'answer.csv'
            save_predictions(frame,['NONE','12,5к'],path)
            self.assertIn('012,"12,5к"',path.read_text(encoding='utf-8'))

    def test_calibration(self):
        """При одинаковых оценках порог включает всю группу, а не часть."""
        frame=pd.DataFrame({'vertical':['Goods']*3,'target':['100','NONE','200']})
        best=np.array(['100','300','200'])
        confidence=np.array([.9,.9,.5])
        thresholds=calibrate_thresholds(frame,best,confidence)
        self.assertEqual(apply_thresholds(frame,best,confidence,thresholds),['100','300','200'])


if __name__=='__main__':
    unittest.main()
