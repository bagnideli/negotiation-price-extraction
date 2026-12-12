"""Сравнить сохранённые encoder-модели и простые ансамбли на фиксированной val.

Веса не обучаются. Порог каждой конфигурации и выбор победителя определяются
на прежней calibration. Evaluation служит диагностикой; test не читается
без --predict-test. Переписки и тексты ошибок не попадают в отчёт.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from negotiation_price_extraction.core.dataset import NONE, VERTICALS, evaluate_predictions, load_dialogues, save_predictions
from negotiation_price_extraction.models.candidate_classifier import (
    apply_thresholds, best_candidates, calibrate_thresholds, make_candidate_rows,
)


def error_counts(frame: pd.DataFrame, rows: pd.DataFrame, predictions: list[str]) -> dict:
    """Посчитать причины ошибок для каждой вертикали без раскрытия переписок.

    Args:
        frame: размеченные диалоги с индексом 0..N-1.
        rows: кандидаты make_candidate_rows для этого frame.
        predictions: ответы в порядке frame.
    Returns:
        Словарь по вертикалям с количеством правильных цен, правильных NONE,
        лишних цен, пропусков и неверно выбранных цен. Отдельно указывает,
        в скольких положительных диалогах точного target нет среди кандидатов
        (эта диагностическая группа может пересекаться с ошибками).
    """
    available = set(zip(rows.dialogue, rows.candidate))
    result = {}
    for vertical in VERTICALS:
        counts = dict(correct_price=0, correct_none=0, false_price=0,
                      missed_price=0, wrong_price=0, missing_candidate=0, positive=0)
        for i in np.flatnonzero(frame.vertical.to_numpy() == vertical):
            truth, pred = frame.target.iloc[i], predictions[i]
            if truth != NONE:
                counts['positive'] += 1
                counts['missing_candidate'] += int((i, truth) not in available)
            if pred == truth:
                key = 'correct_none' if truth == NONE else 'correct_price'
            elif truth == NONE:
                key = 'false_price'
            elif pred == NONE:
                key = 'missed_price'
            else:
                key = 'wrong_price'
            counts[key] += 1
        result[vertical] = counts
    return result


def encoder_directories(artifact_dir: Path, overnight_dir: Path,
                        additional_dirs: list[Path]) -> dict[str, Path]:
    """Найти завершённые, различимые конфигурации encoder с локальными весами.

    Args:
        artifact_dir: корень артефактов с первоначальным encoder.
        overnight_dir: каталог ночного запуска с summary.json.
        additional_dirs: каталоги новых независимых экспериментов.
    Returns:
        Имя -> каталог checkpoint и метрик. Ночной эксперимент с заявленной,
        но не применённой балансировкой пропускается: проверяется фактическое
        значение balance_verticals в отчёте обучения, а не в имени запуска.
    """
    summary = json.loads((overnight_dir / 'summary.json').read_text(encoding='utf-8'))
    dirs = {'encoder_initial': artifact_dir}
    for run in summary['runs']:
        if run['method'] != 'encoder' or run['status'] != 'completed':
            continue
        path = overnight_dir / run['artifact_dir']
        report = json.loads((path / 'encoder_metrics.json').read_text(encoding='utf-8'))
        if run.get('balance_verticals') and not report['settings'].get('balance_verticals', False):
            print(f"Пропуск {run['name']}: балансировка не была применена", flush=True)
            continue
        dirs[run['name']] = path
    for path in additional_dirs:
        name = path.name
        if name in dirs:
            raise ValueError(f'Повторное имя конфигурации: {name}')
        dirs[name] = path
    for name, path in dirs.items():
        if not (path / 'encoder_metrics.json').is_file() or not (path / 'encoder').is_dir():
            raise FileNotFoundError(f'Нет полного checkpoint {name}: {path}')
    return dirs


def score_models(rows: pd.DataFrame, directories: dict[str, Path], artifact_dir: Path,
                 names: list[str]) -> dict[str, np.ndarray]:
    """Получить вероятности класса 1 для одних и тех же ценовых кандидатов.

    Args:
        rows: общая таблица кандидатов; порядок строк не меняется.
        directories: каталоги сохранённых encoder.
        artifact_dir: каталог исходного линейного классификатора.
        names: имена моделей, которые нужно загрузить.
    Returns:
        Словарь массивов вероятностей. Encoder загружаются последовательно,
        а не одновременно; инференс не обновляет веса.
    """
    from negotiation_price_extraction.models.encoder_classifier import load_encoder_scores

    scores = {}
    for name in names:
        print(f'Инференс: {name}', flush=True)
        if rows.empty:
            scores[name] = np.array([], dtype=float)
        elif name == 'classifier':
            model = joblib.load(artifact_dir / 'candidate_classifier.joblib')
            scores[name] = model.predict_proba(rows)[:, 1]
        else:
            directory = directories[name]
            report = json.loads((directory / 'encoder_metrics.json').read_text(encoding='utf-8'))
            if report['settings'].get('candidate_mode', 'original') != 'original':
                raise ValueError(f'{name}: сравнение ансамблей требует исходных кандидатов; '
                                 'expanded оценивается отдельно в encoder_metrics.json')
            scores[name] = load_encoder_scores(rows, directory / 'encoder',
                                               max_length=report['settings']['max_length'])
    return scores


def combine_scores(scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Усреднить оценки одного кандидата от нескольких моделей.

    Args:
        scores: массивы вероятностей для одинаковых строк кандидатов.
        weights: имена моделей и неотрицательные веса, сумма которых равна 1.
    Returns:
        Массив взвешенных оценок в исходном порядке кандидатов. Это баллы
        для ранжирования и настройки порога, не калиброванные вероятности.
    """
    if not weights or min(weights.values()) < 0 or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Веса ансамбля должны быть неотрицательными и суммироваться в 1')
    return sum(scores[name] * weight for name, weight in weights.items())


def run(data_dir: Path, artifact_dir: Path, overnight_dir: Path,
        additional_dirs: list[Path], output_path: Path | None = None) -> dict:
    """Сравнить одиночные модели и два заранее заданных варианта ансамбля.

    Args:
        data_dir: каталог исходных CSV.
        artifact_dir: корень существующих артефактов.
        overnight_dir: ночной запуск с summary.json и checkpoint.
        additional_dirs: дополнительные encoder (например, исправленный balanced).
        output_path: если указан, записать прогноз победителя на test.csv.
    Returns:
        Отчёт с метриками, порогами, весами ансамблей, именем победителя и
        агрегированным анализом ошибок. Сохраняется в encoder_comparison.json.
        Победитель определяется только по calibration; evaluation не участвует.
    """
    directories = encoder_directories(artifact_dir, overnight_dir, additional_dirs)
    val = load_dialogues(data_dir / 'val.csv')
    rows, _ = make_candidate_rows(val)
    calibration, evaluation = train_test_split(
        np.arange(len(val)), test_size=.5, random_state=42,
        stratify=val.vertical + '_' + val.target.ne(NONE).astype(str),
    )
    cal_frame = val.iloc[calibration].reset_index(drop=True)
    eval_frame = val.iloc[evaluation].reset_index(drop=True)
    eval_rows, _ = make_candidate_rows(eval_frame)
    names = ['classifier', *directories]
    scores = score_models(rows, directories, artifact_dir, names)
    variants = {name: {name: 1.} for name in names}
    variants['encoder_average'] = {name: 1. / len(directories) for name in directories}
    variants['encoder_linear_average'] = {'classifier': .25, **{
        name: .75 / len(directories) for name in directories}}
    report = {'selection': 'calibration_macro_f1', 'runs': {}}
    for name, weights in variants.items():
        best, conf = best_candidates(rows, combine_scores(scores, weights), len(val))
        thresholds = calibrate_thresholds(cal_frame, best[calibration], conf[calibration])
        cal_pred = apply_thresholds(cal_frame, best[calibration], conf[calibration], thresholds)
        eval_pred = apply_thresholds(eval_frame, best[evaluation], conf[evaluation], thresholds)
        result = {'weights': weights, 'thresholds': thresholds,
                  'calibration': evaluate_predictions(cal_frame, cal_pred),
                  'evaluation': evaluate_predictions(eval_frame, eval_pred),
                  'evaluation_errors': error_counts(eval_frame, eval_rows, eval_pred)}
        report['runs'][name] = result
        print(f"{name}: calibration={result['calibration']['macro_f1']:.4f}, "
              f"evaluation={result['evaluation']['macro_f1']:.4f}", flush=True)
    winner = max(report['runs'], key=lambda name: report['runs'][name]['calibration']['macro_f1'])
    report['best_model'] = winner
    report['encoder_directories'] = {name: str(path) for name, path in directories.items()}
    report_path = artifact_dir / 'encoder_comparison.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Выбран {winner} по calibration; отчёт: {report_path}', flush=True)
    if output_path is not None:
        test = load_dialogues(data_dir / 'test.csv')
        test_rows, _ = make_candidate_rows(test)
        chosen = report['runs'][winner]
        test_scores = score_models(test_rows, directories, artifact_dir, list(chosen['weights']))
        best, conf = best_candidates(test_rows, combine_scores(test_scores, chosen['weights']), len(test))
        predictions = apply_thresholds(test, best, conf, chosen['thresholds'])
        save_predictions(test, predictions, output_path)
        print(f'Записано {len(test)} строк: {output_path}', flush=True)
    return report


def main() -> None:
    """Разобрать CLI; по умолчанию только оценка, без обработки test.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--artifact-dir', type=Path, default=Path('artifacts'))
    parser.add_argument('--overnight-dir', type=Path, required=True)
    parser.add_argument('--additional-encoder-dir', type=Path, action='append', default=[])
    parser.add_argument('--predict-test', type=Path, default=None, metavar='OUTPUT_CSV')
    args = parser.parse_args()
    run(args.data_dir, args.artifact_dir, args.overnight_dir, args.additional_encoder_dir, args.predict_test)


if __name__ == '__main__':
    main()
