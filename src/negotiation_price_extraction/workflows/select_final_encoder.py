"""Выбор финального RuBERT по устойчивости и проверка длинного обучения.

Четыре прежние конфигурации сравниваются на seed 42, 43, 44. Четыре
варианта с восьмью эпохами сначала проверяются на seed 42; лучший из них
проверяется ещё на seed 43 и 44. Все конфигурации финального сравнения
имеют три запуска. Выбор использует только calibration, а не evaluation
или скрытые тесты. После выбора пороги подбираются на всей val.
"""
import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

# Параметры каждого опыта: режим кандидатов, балансировка, эпохи и начальный LR.
CONFIGURATIONS = {
    'original': ('original', False, 4, 1e-5),
    'original_balanced': ('original', True, 4, 1e-5),
    'expanded': ('expanded', False, 4, 1e-5),
    'expanded_balanced': ('expanded', True, 4, 1e-5),
}
LONG_CONFIGURATIONS = {
    'expanded_8epochs_lr1e-5': ('expanded', False, 8, 1e-5),
    'expanded_balanced_8epochs_lr1e-5': ('expanded', True, 8, 1e-5),
    'expanded_8epochs_lr5e-6': ('expanded', False, 8, 5e-6),
    'expanded_balanced_8epochs_lr5e-6': ('expanded', True, 8, 5e-6),
}
SEEDS = (42, 43, 44)


def read_report(directory: Path, mode: str, balanced: bool, seed: int,
                epochs: int = 4, learning_rate: float = 1e-5) -> dict:
    """Прочитать метрики и убедиться, что checkpoint соответствует эксперименту.

    Args:
        directory: каталог encoder_metrics.json и сохранённых весов encoder.
        mode: режим извлечения original или expanded.
        balanced: применялась ли взвешенная выборка кандидатов.
        seed: ожидаемый seed обучения.
        epochs: ожидаемое число эпох, на которое рассчитан scheduler.
        learning_rate: ожидаемый начальный LR.
    Returns:
        Отчёт обучения. Несовпадение параметров, незавершённая история или
        отсутствие весов вызывает исключение: такой запуск не участвует в выборе.
    """
    report = json.loads((directory / 'encoder_metrics.json').read_text(encoding='utf-8'))
    expected = {'model': 'DeepPavlov/rubert-base-cased', 'epochs': epochs,
                'batch_size': 16, 'max_length': 256, 'learning_rate': learning_rate,
                'seed': seed, 'balance_verticals': balanced, 'candidate_mode': mode}
    settings = report['settings']
    for key, value in expected.items():
        actual = settings.get(key, 'original' if key == 'candidate_mode' else None)
        if actual != value:
            raise ValueError(f'{directory}: {key}={actual!r}, ожидалось {value!r}')
    if [entry['epoch'] for entry in report['history']] != list(range(1, epochs + 1)):
        raise ValueError(f'{directory}: неполная история обучения')
    if not 1 <= report['best_epoch'] <= epochs:
        raise ValueError(f'{directory}: некорректный номер лучшей эпохи')
    for split in ('calibration', 'evaluation'):
        if not 0 <= report[split]['macro_f1'] <= 1:
            raise ValueError(f'{directory}: некорректная метрика {split}')
    checkpoint = directory / 'encoder'
    if not (checkpoint / 'config.json').is_file() or not any(
        (checkpoint / filename).is_file() for filename in ('model.safetensors', 'pytorch_model.bin')
    ):
        raise FileNotFoundError(f'Нет полного checkpoint: {checkpoint}')
    return report


def train_or_load(data_dir: Path, directory: Path, configuration: tuple,
                  seed: int) -> dict:
    """Запустить один опыт с исходных весов или повторно использовать готовый.

    Args:
        data_dir: каталог train.csv и val.csv.
        directory: отдельный каталог весов и метрик этого опыта.
        configuration: (режим кандидатов, балансировка, эпохи, начальный LR).
        seed: seed инициализации и порядка обучения.
    Returns:
        Запись для итогового отчёта с путём, параметрами и метриками.
        Ошибка обучения или несовпадение параметров останавливает сценарий.
        Существующий завершённый опыт не перезаписывается.
    """
    mode, balanced, epochs, learning_rate = configuration
    if not (directory / 'encoder_metrics.json').is_file():
        print(f'Обучение: {directory.name}, seed={seed}, эпох={epochs}, LR={learning_rate:g}', flush=True)
        command = [sys.executable, '-u', '-m', 'negotiation_price_extraction.workflows.train_encoder',
                   '--data-dir', str(data_dir), '--artifact-dir', str(directory),
                   '--epochs', str(epochs), '--learning-rate', str(learning_rate),
                   '--seed', str(seed), '--candidate-mode', mode]
        if balanced:
            command.append('--balance-verticals')
        subprocess.run(command, check=True)
    else:
        print(f'Используем готовый запуск: {directory}', flush=True)
    report = read_report(directory, mode, balanced, seed, epochs, learning_rate)
    return {'seed': seed, 'directory': str(directory), 'epochs': epochs,
            'learning_rate': learning_rate, 'candidate_mode': mode,
            'balance_verticals': balanced, 'best_epoch': report['best_epoch'],
            'calibration': report['calibration'], 'evaluation': report['evaluation']}


def choose_long_finalist(screening: dict) -> str:
    """Выбрать один длинный режим для повторения на двух дополнительных seed.

    Args:
        screening: результаты четырёх LONG_CONFIGURATIONS при seed=42,
            каждый с ключами seed и calibration.macro_f1.
    Returns:
        Название режима с максимальным calibration F1. При равенстве
        используется порядок LONG_CONFIGURATIONS. Evaluation не используется.
    """
    if set(screening) != set(LONG_CONFIGURATIONS) or any(
        entry['seed'] != 42 for entry in screening.values()
    ):
        raise ValueError('Нужны четыре длинных запуска с seed=42')
    return max(LONG_CONFIGURATIONS, key=lambda name: screening[name]['calibration']['macro_f1'])


def choose_configuration(runs: dict, long_finalist: str) -> tuple[str, dict]:
    """Выбрать конфигурацию по среднему Calibration F1 и медианный запуск.

    Args:
        runs: четыре короткие конфигурации и один прошедший отбор длинный
            режим, у каждого три записи с seed, calibration, evaluation.
        long_finalist: название длинного режима, прошедшего первичный отбор.
    Returns:
        Имя конфигурации с максимальным средним calibration и её медианный
        по calibration запуск. Evaluation не влияет ни на один из выборов.
    """
    if long_finalist not in LONG_CONFIGURATIONS:
        raise ValueError('Неизвестный длинный режим')
    names = (*CONFIGURATIONS, long_finalist)
    if set(runs) != set(names):
        raise ValueError('Нужны четыре короткие конфигурации и длинный финалист')
    for entries in runs.values():
        if sorted(e['seed'] for e in entries) != list(SEEDS):
            raise ValueError('Для каждой конфигурации нужны три разных фиксированных seed')
    winner = max(names, key=lambda name: statistics.mean(
        e['calibration']['macro_f1'] for e in runs[name]))
    chosen = sorted(runs[winner], key=lambda e: (e['calibration']['macro_f1'], e['seed']))[1]
    return winner, chosen


def prepare_final_checkpoint(data_dir: Path, source_dir: Path, final_dir: Path) -> dict:
    """Скопировать выбранные веса и откалибровать пороги по всей размеченной val.

    Args:
        data_dir: папка с val.csv и test.csv.
        source_dir: каталог выбранного encoder и первоначальных метрик.
        final_dir: новый каталог для окончательных весов, метрик и answer_test.csv.
    Returns:
        Отчёт с исходной оценкой и метрикой подбора порогов по всей val.
        Последняя является in-sample результатом калибровки, а не независимым
        тестом. Веса не обновляются; test обрабатывается без подбора параметров.
    """
    from negotiation_price_extraction.core.dataset import load_dialogues, evaluate_predictions
    from negotiation_price_extraction.models.candidate_classifier import (
        make_candidate_rows, best_candidates, calibrate_thresholds, apply_thresholds,
    )
    from negotiation_price_extraction.models.encoder_classifier import load_encoder_scores
    from negotiation_price_extraction.workflows.predict_prices import predict

    if final_dir.exists():
        raise FileExistsError(f'Финальный каталог уже существует: {final_dir}')
    report = json.loads((source_dir / 'encoder_metrics.json').read_text(encoding='utf-8'))
    val = load_dialogues(data_dir / 'val.csv')
    mode = report['settings'].get('candidate_mode', 'original')
    rows, _ = make_candidate_rows(val, candidate_mode=mode)
    scores = load_encoder_scores(rows, source_dir / 'encoder', max_length=report['settings']['max_length'])
    best, confidence = best_candidates(rows, scores, len(val))
    thresholds = calibrate_thresholds(val, best, confidence)
    report['original_thresholds'] = report['thresholds']
    report['thresholds'] = thresholds
    report['threshold_fit'] = 'full_validation'
    report['full_validation_fitted'] = evaluate_predictions(
        val, apply_thresholds(val, best, confidence, thresholds))
    # Исходные calibration/evaluation относятся к original_thresholds.
    # Готовим каталог отдельно, чтобы не перезаписать checkpoint эксперимента.
    staging = final_dir.with_name(final_dir.name + '_staging')
    if staging.exists():
        raise FileExistsError(f'Удалите незавершённый каталог перед повтором: {staging}')
    staging.mkdir(parents=True)
    shutil.copytree(source_dir / 'encoder', staging / 'encoder')
    (staging / 'encoder_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    predict(data_dir / 'test.csv', staging, staging / 'answer_test.csv', 'encoder')
    staging.rename(final_dir)
    return report


def run(data_dir: Path, artifact_dir: Path, overnight_dir: Path) -> None:
    """Выполнить двухэтапный поиск и подготовить финальную модель.

    Args:
        data_dir: каталог исходных CSV.
        artifact_dir: корень артефактов предыдущих запусков.
        overnight_dir: каталог ночного запуска с original seed=42.
    Returns:
        None. Пишет final_search/summary.json и final_encoder с весами,
        порогами и прогнозом на исходном test. План включает восемь новых
        коротких опытов, четыре длинных с seed=42 и два повторения лучшего
        длинного режима. При перезапуске готовые отчёты используются повторно.
        При ошибке сценарий останавливается, не выбирая неполный набор.
    """
    seed42_dirs = {
        'original': overnight_dir / 'encoder_4epochs_lr1e-5',
        'original_balanced': artifact_dir / 'encoder_balanced_fixed',
        'expanded': artifact_dir / 'encoder_expanded',
        'expanded_balanced': artifact_dir / 'encoder_expanded_balanced',
    }
    for file in ('train.csv', 'val.csv', 'test.csv'):
        if not (data_dir / file).is_file():
            raise FileNotFoundError(data_dir / file)
    final_dir = artifact_dir / 'final_encoder'
    if final_dir.exists():
        raise FileExistsError(f'Финальная модель уже существует: {final_dir}')
    # Проверяем все исходные модели до дорогого обучения.
    for name, (mode, balanced, epochs, lr) in CONFIGURATIONS.items():
        read_report(seed42_dirs[name], mode, balanced, 42, epochs, lr)
    root = artifact_dir / 'final_search'
    root.mkdir(parents=True, exist_ok=True)
    summary = {'selection': 'long_screen_seed42_then_mean_calibration_macro_f1_then_median_seed',
               'long_screening': {}, 'runs': {}}
    summary_path = root / 'summary.json'

    # Сначала проверяем все длинные режимы. Один лучший повторяем, чтобы
    # не сравнивать результат удачного одиночного seed со средними трёх seed.
    print('Этап 1: проверка восьми эпох и меньшего LR', flush=True)
    for name, config in LONG_CONFIGURATIONS.items():
        summary['long_screening'][name] = train_or_load(
            data_dir, root / f'{name}_seed42', config, 42)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    long_finalist = choose_long_finalist(summary['long_screening'])
    summary['long_finalist'] = long_finalist
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Лучший длинный режим на seed=42: {long_finalist}', flush=True)

    print('Этап 2: проверка пяти конфигураций на трёх seed', flush=True)
    finalists = {**CONFIGURATIONS, long_finalist: LONG_CONFIGURATIONS[long_finalist]}
    for name, config in finalists.items():
        entries = []
        summary['runs'][name] = entries
        for seed in SEEDS:
            directory = (seed42_dirs[name] if seed == 42 and name in seed42_dirs
                         else root / f'{name}_seed{seed}')
            entries.append(train_or_load(data_dir, directory, config, seed))
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'{name}: mean calibration={statistics.mean(e["calibration"]["macro_f1"] for e in entries):.4f}', flush=True)
    winner, chosen = choose_configuration(summary['runs'], long_finalist)
    summary['configuration_statistics'] = {
        name: {f'{split}_{stat}': fn(e[split]['macro_f1'] for e in entries)
               for split in ('calibration', 'evaluation')
               for stat, fn in (('mean', statistics.mean), ('std', statistics.stdev))}
        for name, entries in summary['runs'].items()
    }
    summary['winner'] = winner
    summary['chosen_run'] = chosen
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Выбран {winner}, seed={chosen["seed"]}', flush=True)
    report = prepare_final_checkpoint(data_dir, Path(chosen['directory']), final_dir)
    summary['full_validation_fitted'] = report['full_validation_fitted']
    summary['final_directory'] = str(final_dir)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Готово: {final_dir}; отчёт: {summary_path}', flush=True)


def main() -> None:
    """Прочитать пути из CLI и запустить финальный эксперимент."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--artifact-dir', type=Path, default=Path('artifacts'))
    parser.add_argument('--overnight-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.data_dir, args.artifact_dir, args.overnight_dir)


if __name__ == '__main__':
    main()
