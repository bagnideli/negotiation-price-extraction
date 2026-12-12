"""EDA без публикации исходных переписок: размеры, баланс и покрытие кандидатов.

Запуск: uv run python -m negotiation_price_extraction.workflows.analyze_dataset --data-dir data
"""
import argparse
from pathlib import Path
import json
import pandas as pd
from negotiation_price_extraction.core.price_candidates import extract_candidates, extract_expanded_candidates


def analyze_file(path: Path) -> dict:
    """Получить агрегаты CSV по пути path, не сохраняя тексты или ID.

    Возвращает размеры, число дубликатов, баланс вертикалей, квантили
    длины и для размеченных данных — покрытие цены среди кандидатов.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    messages = df.payload.map(json.loads)
    info = {'rows': len(df), 'unique_ids': int(df.chat_id.nunique()),
            'duplicate_rows': int(df.duplicated().sum()),
            'verticals': df.vertical.value_counts().to_dict(),
            'message_count_quantiles': messages.map(len).quantile([.5,.9,.99,1]).to_dict(),
            'character_count_quantiles': messages.map(lambda a: sum(len(m['text']) for m in a)).quantile([.5,.9,.99,1]).to_dict()}
    if 'target' in df:
        positive = df.target.ne('NONE')
        info['positive_count'] = int(positive.sum())
        info['positive_by_vertical'] = df.assign(positive=positive).groupby('vertical').positive.agg(['sum','mean']).to_dict('index')
        info['positive_without_exact_buyer_span'] = sum(t!='NONE' and not any(t in m['text'] for m in a if m['side'] is False) for t,a in zip(df.target,messages))
        # Сравнение полноты извлечения не требует обучения модели.
        info['candidate_extraction'] = {}
        for mode, extractor in [('original', extract_candidates), ('expanded', extract_expanded_candidates)]:
            candidates = messages.map(extractor)
            found = pd.Series([t != 'NONE' and any(c.text == t for c in cs)
                               for t, cs in zip(df.target, candidates)], index=df.index)
            totals = df.loc[positive].groupby('vertical').size()
            covered = df.loc[found].groupby('vertical').size().reindex(totals.index, fill_value=0)
            info['candidate_extraction'][mode] = {
                'total_candidates': int(candidates.map(len).sum()),
                'covered_prices': int(found.sum()),
                'coverage': float(found.sum() / positive.sum()) if positive.any() else 0.0,
                'coverage_by_vertical': (covered / totals).to_dict(),
            }
        info['candidate_coverage'] = info['candidate_extraction']['original']['coverage']
    return info


def main() -> None:
    """Прочитать три CSV из --data-dir и вывести EDA в формате JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    print(json.dumps({name: analyze_file(args.data_dir / name) for name in ('train.csv','val.csv','test.csv')}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
