"""Получение answer.csv из обученного классификатора или правил, encoder и генеративной LLM.

По умолчанию используется линейный классификатор. Для воспроизведения
baseline можно передать --method rules. Пороги берутся из metrics.json,
полученного при локальном сравнении, а не подбираются на test.
"""
import argparse
from pathlib import Path
import json
import joblib
import numpy as np
from negotiation_price_extraction.core.dataset import load_dialogues, save_predictions, evaluate_predictions
from negotiation_price_extraction.models.candidate_classifier import make_candidate_rows, rule_scores, best_candidates, apply_thresholds


def predict(input_path: Path, artifact_dir: Path, output_path: Path, method: str) -> None:
    """Извлечь цены из CSV и записать проверенный файл предсказаний.

    input_path: test.csv или размеченный CSV; artifact_dir: каталог
    metrics.json и обученного pipeline; output_path: путь answer.csv;
    method: rules, classifier, encoder или generative. При наличии target печатает метрику.
    Ничего не возвращает; ошибки формата не скрываются.
    """
    frame=load_dialogues(input_path)
    if method == 'generative':
        import torch
        from negotiation_price_extraction.models.generative_extractor import load_generative_model, generate_prices
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Для генеративного инференса необходима CUDA с BF16')
        device = torch.device('cuda')
        report = json.loads((artifact_dir / 'generative_metrics.json').read_text(encoding='utf-8'))
        model, tokenizer = load_generative_model(report['settings']['model'], artifact_dir / 'generative', device)
        best, conf, invalid = generate_prices(model, tokenizer, frame, device, report['settings']['max_length'], 8)
        predictions = apply_thresholds(frame, best, conf, report['thresholds'])
        save_predictions(frame, predictions, output_path)
        print(f'Записано {len(frame)} строк в {output_path}; отклонено генераций: {invalid}')
        if 'target' in frame:
            print(evaluate_predictions(frame, predictions))
        return
    candidate_mode = "original"
    if method == 'encoder':
        report = json.loads((artifact_dir / 'encoder_metrics.json').read_text(encoding='utf-8'))
        thresholds = report['thresholds']
        candidate_mode = report['settings'].get('candidate_mode', 'original')
    else:
        thresholds=json.loads((artifact_dir/'metrics.json').read_text(encoding='utf-8'))[method]['thresholds']
    rows, _ = make_candidate_rows(frame, candidate_mode=candidate_mode)
    if rows.empty:
        scores=np.array([])
    elif method == 'encoder':
        from negotiation_price_extraction.models.encoder_classifier import load_encoder_scores
        scores = load_encoder_scores(rows, artifact_dir / 'encoder', max_length=report['settings']['max_length'])
    elif method=='rules':
        scores=rule_scores(rows)
    else:
        model=joblib.load(artifact_dir/'candidate_classifier.joblib')
        scores=model.predict_proba(rows)[:,1]
    best,conf=best_candidates(rows,scores,len(frame))
    predictions=apply_thresholds(frame,best,conf,thresholds)
    save_predictions(frame,predictions,output_path)
    print(f'Записано {len(frame)} строк в {output_path}')
    if 'target' in frame:
        print(evaluate_predictions(frame,predictions))


def main() -> None:
    """Прочитать аргументы CLI и вызвать predict."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('data/test.csv'))
    parser.add_argument('--artifact-dir',type=Path,default=Path('artifacts'))
    parser.add_argument('--output',type=Path,default=Path('answer.csv'))
    parser.add_argument('--method',choices=['rules','classifier','encoder','generative'],default='classifier')
    args=parser.parse_args()
    predict(args.input,args.artifact_dir,args.output,args.method)

if __name__=='__main__':
    main()
