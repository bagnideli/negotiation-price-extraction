"""Чтение исходных CSV, метрика точного совпадения и проверка формата ответа."""
from pathlib import Path
import json
import pandas as pd

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
NONE = 'NONE'


def load_dialogues(path: str | Path, *, training: bool = False) -> pd.DataFrame:
    """Прочитать CSV и разобрать payload в список сообщений.

    path: путь к train.csv, val.csv или test.csv.
    training: разрешить очистку дубликатов только для обучающей выборки.
    Возвращает DataFrame с исходными полями и разобранным payload. ID и
    target читаются строками без автоматического преобразования пропусков.
    Противоречивые train ID исключаются целиком; точные дубли удаляются.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8')
    required = {'chat_id', 'vertical', 'payload'} | ({'target'} if training else set())
    if not required <= set(frame.columns):
        raise ValueError(f'Отсутствуют колонки: {required - set(frame.columns)}')
    if not frame.vertical.isin(VERTICALS).all() or frame.chat_id.eq('').any():
        raise ValueError('Неверная вертикаль или пустой chat_id')
    if training:
        frame = frame.drop_duplicates()
        frame = frame.loc[~frame.chat_id.duplicated(keep=False)].copy()
    elif frame.chat_id.duplicated().any():
        raise ValueError('Повторяющиеся chat_id вне train')
    if 'target' in frame and frame.target.eq('').any():
        raise ValueError('Пустой target')
    frame = frame.reset_index(drop=True)
    frame['payload'] = frame.payload.map(json.loads)
    return frame


def evaluate_predictions(frame: pd.DataFrame, predictions: list[str]) -> dict[str, float]:
    """Рассчитать F1 по точному совпадению цены для каждой вертикали.

    frame: размеченный DataFrame с vertical и target; predictions: строки
    в том же порядке, точный фрагмент или NONE. Возвращает словарь из
    четырёх F1 и macro_f1. При отсутствии и цен, и предсказаний F1=0;
    в официальном тесте каждая вертикаль содержит положительные примеры.
    """
    if len(predictions) != len(frame) or any(not isinstance(p,str) or not p for p in predictions):
        raise ValueError('Требуется один непустой строковый ответ на диалог')
    predicted = pd.Series(predictions, index=frame.index)
    scores = {}
    for vertical in VERTICALS:
        mask = frame.vertical.eq(vertical)
        truth = frame.target[mask]
        pred = predicted[mask]
        p, t = pred.ne(NONE).sum(), truth.ne(NONE).sum()
        c = (pred.eq(truth) & truth.ne(NONE)).sum()
        scores[vertical] = float(2*c/(p+t)) if p+t else 0.0
    scores['macro_f1'] = sum(scores.values()) / len(VERTICALS)
    return scores


def save_predictions(frame: pd.DataFrame, predictions: list[str], path: str | Path) -> None:
    """Записать answer.csv с точными строковыми ID и проверить обратное чтение.

    frame: входные диалоги; predictions: ответ в порядке строк; path:
    выходной путь. Ничего не возвращает, при нарушении формата — ошибка.
    """
    if len(predictions) != len(frame) or any(not isinstance(p,str) or not p for p in predictions):
        raise ValueError('Некорректные предсказания')
    output = pd.DataFrame({'chat_id': frame.chat_id, 'target_price': predictions})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False, encoding='utf-8')
    reread = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not reread.equals(output.reset_index(drop=True)) or reread.chat_id.duplicated().any():
        raise ValueError('Ошибка проверки answer.csv')
