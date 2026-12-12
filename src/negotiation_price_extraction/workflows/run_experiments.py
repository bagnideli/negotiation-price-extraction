"""Обучение и локальное сравнение двух первых решений задачи извлечения цен.

Калибровка порогов на половине val; вторая половина используется для
сравнения. После оценки сохраняется лучший классификатор и пороги.
"""
import argparse
from pathlib import Path
import json
import joblib
from sklearn.model_selection import train_test_split
from negotiation_price_extraction.core.dataset import load_dialogues, evaluate_predictions
from negotiation_price_extraction.models.candidate_classifier import (make_candidate_rows, rule_scores, train_classifier,
                                  best_candidates, calibrate_thresholds, apply_thresholds)


def run(data_dir: Path, artifact_dir: Path) -> dict:
    """Обучить ML на train, сравнить с правилами на val и сохранить модели.

    data_dir: каталог исходных CSV; artifact_dir: локальный каталог
    результатов. Возвращает словарь метрик и порогов обоих методов.
    Стратификация учитывает вертикаль и наличие цены; test не используется.
    """
    train=load_dialogues(data_dir/'train.csv',training=True)
    val=load_dialogues(data_dir/'val.csv')
    # Дубликаты payload между train/val не используются для обучения.
    val_payloads={json.dumps(p,sort_keys=True,ensure_ascii=False) for p in val.payload}
    train=train.loc[~train.payload.map(lambda p:json.dumps(p,sort_keys=True,ensure_ascii=False)).isin(val_payloads)].reset_index(drop=True)
    print('Train:',len(train),'Val:',len(val),flush=True)
    train_rows, y=make_candidate_rows(train)
    val_rows,_=make_candidate_rows(val)
    print('Train candidates:',len(train_rows),'Positive candidates:',int(y.sum()),flush=True)
    model=train_classifier(train_rows,y)
    print('Classifier fitted',flush=True)
    calibration,evaluation=train_test_split(list(range(len(val))),test_size=.5,random_state=42,stratify=val.vertical+'_'+val.target.ne('NONE').astype(str))
    report={}
    artifact_dir.mkdir(parents=True,exist_ok=True)
    for name,scores in [('rules',rule_scores(val_rows)),('classifier',model.predict_proba(val_rows)[:,1])]:
        best,conf=best_candidates(val_rows,scores,len(val))
        thresholds=calibrate_thresholds(val.iloc[calibration],best[calibration],conf[calibration])
        metrics=evaluate_predictions(val.iloc[evaluation],apply_thresholds(val.iloc[evaluation],best[evaluation],conf[evaluation],thresholds))
        full=evaluate_predictions(val,apply_thresholds(val,best,conf,thresholds))
        report[name]={'evaluation':metrics,'full_val_exploratory':full,'thresholds':thresholds}
        print(name,json.dumps(report[name],ensure_ascii=False),flush=True)
    joblib.dump(model,artifact_dir/'candidate_classifier.joblib')
    (artifact_dir/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def main() -> None:
    """Разобрать аргументы командной строки и запустить run."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    parser.add_argument('--artifact-dir',type=Path,default=Path('artifacts'))
    args=parser.parse_args()
    run(args.data_dir,args.artifact_dir)

if __name__=='__main__':
    main()
