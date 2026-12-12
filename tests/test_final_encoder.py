"""Проверки двухэтапного выбора финальной модели без реального обучения."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from negotiation_price_extraction.workflows import select_final_encoder as selection


def write_report(directory: Path, config: tuple, seed: int, score: float = .8) -> None:
    """Создать синтетический отчёт и файлы-заглушки checkpoint для теста.

    Args:
        directory: каталог имитации завершённого запуска.
        config: режим кандидатов, балансировка, эпохи, LR.
        seed: имитируемый seed.
        score: условная метрика calibration.
    Returns:
        None; записывает только синтетические метрики и пустые файлы весов.
    """
    mode, balanced, epochs, lr = config
    checkpoint = directory / 'encoder'
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / 'config.json').write_text('{}')
    (checkpoint / 'model.safetensors').touch()
    report = {'settings': {'model': 'DeepPavlov/rubert-base-cased', 'epochs': epochs,
                           'batch_size': 16, 'max_length': 256, 'learning_rate': lr,
                           'seed': seed, 'balance_verticals': balanced, 'candidate_mode': mode},
              'best_epoch': epochs, 'calibration': {'macro_f1': score},
              'evaluation': {'macro_f1': .99 - score},
              'history': [{'epoch': i} for i in range(1, epochs + 1)]}
    (directory / 'encoder_metrics.json').write_text(json.dumps(report))


class FinalEncoderTests(unittest.TestCase):
    """Проверить протокол отбора, параметры CLI и повторное использование весов."""

    def test_screening(self):
        """Из четырёх длинных режимов выбирается максимум calibration, не evaluation."""
        names = list(selection.LONG_CONFIGURATIONS)
        screening = {name: {'seed': 42, 'calibration': {'macro_f1': score},
                            'evaluation': {'macro_f1': 1-score}}
                     for name, score in zip(names, (.8, .85, .9, .87))}
        self.assertEqual(selection.choose_long_finalist(screening), names[2])
        screening.pop(names[0])
        with self.assertRaises(ValueError):
            selection.choose_long_finalist(screening)

    def test_selection(self):
        """Выигрывает наибольшее среднее; берётся медианный запуск, не максимум."""
        long_name = next(iter(selection.LONG_CONFIGURATIONS))
        scores = {'original': (.8, .9, .7), 'original_balanced': (.83, .84, .82),
                  'expanded': (.86, .87, .85), 'expanded_balanced': (.9, .8, .7),
                  long_name: (.99, .7, .7)}
        runs = {name: [{'seed': seed, 'calibration': {'macro_f1': score},
                        'evaluation': {'macro_f1': 1.0 if name == 'original' else .1}}
                       for seed, score in zip(selection.SEEDS, values)]
                for name, values in scores.items()}
        winner, chosen = selection.choose_configuration(runs, long_name)
        self.assertEqual(winner, 'expanded')
        self.assertEqual(chosen['seed'], 42)
        runs[long_name] = [{'seed': seed, 'calibration': {'macro_f1': score}}
                           for seed, score in zip(selection.SEEDS, (.9, .88, .89))]
        winner, chosen = selection.choose_configuration(runs, long_name)
        self.assertEqual(winner, long_name)
        self.assertEqual(chosen['seed'], 44)
        runs['expanded'].pop()
        with self.assertRaises(ValueError):
            selection.choose_configuration(runs, long_name)

    def test_report_validation(self):
        """Запуск с четырьмя эпохами не выдаётся за восьмиэпоховый; проверяется LR."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_report(path, ('expanded', True, 8, 5e-6), 42)
            selection.read_report(path, 'expanded', True, 42, 8, 5e-6)
            with self.assertRaises(ValueError):
                selection.read_report(path, 'expanded', True, 42, 4, 5e-6)
            with self.assertRaises(ValueError):
                selection.read_report(path, 'expanded', True, 42, 8, 1e-5)

    def test_workflow_and_reuse(self):
        """Сценарий запускает ровно 14 новых обучений и использует их повторно."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, artifacts = root / 'data', root / 'artifacts'
            overnight = artifacts / 'overnight'
            data.mkdir()
            for name in ('train.csv', 'val.csv', 'test.csv'):
                (data / name).touch()
            seed42_dirs = {'original': overnight / 'encoder_4epochs_lr1e-5',
                           'original_balanced': artifacts / 'encoder_balanced_fixed',
                           'expanded': artifacts / 'encoder_expanded',
                           'expanded_balanced': artifacts / 'encoder_expanded_balanced'}
            for name, directory in seed42_dirs.items():
                write_report(directory, selection.CONFIGURATIONS[name], 42)
            long_finalist = 'expanded_balanced_8epochs_lr5e-6'

            def fake_train(command, *, check):
                """Имитировать subprocess: параметры читаются из реальной команды."""
                def arg(key):
                    return command[command.index(key) + 1]
                directory = Path(arg('--artifact-dir'))
                seed = int(arg('--seed'))
                config = (arg('--candidate-mode'), '--balance-verticals' in command,
                          int(arg('--epochs')), float(arg('--learning-rate')))
                score = .9 if directory.name.startswith(long_finalist) else .8
                self.assertTrue(check)
                write_report(directory, config, seed, score)

            with patch.object(selection.subprocess, 'run', side_effect=fake_train) as train, \
                 patch.object(selection, 'prepare_final_checkpoint',
                              return_value={'full_validation_fitted': {'macro_f1': .91}}) as finalize:
                selection.run(data, artifacts, overnight)
                self.assertEqual(train.call_count, 14)
                summary = json.loads((artifacts / 'final_search' / 'summary.json').read_text())
                self.assertEqual(summary['long_finalist'], long_finalist)
                self.assertEqual(summary['winner'], long_finalist)
                self.assertEqual(summary['chosen_run']['seed'], 43)
                self.assertEqual(len(summary['long_screening']), 4)
                self.assertEqual(len(summary['runs']), 5)
                self.assertTrue(all(len(entries) == 3 for entries in summary['runs'].values()))
                finalize.assert_called_once_with(data, Path(summary['chosen_run']['directory']),
                                                 artifacts / 'final_encoder')
                # Имитируем повтор после незавершённой финальной калибровки.
                selection.run(data, artifacts, overnight)
                self.assertEqual(train.call_count, 14)


if __name__ == '__main__':
    unittest.main()
