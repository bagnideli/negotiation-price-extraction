"""Последовательно запустить расширенные эксперименты RuBERT и Qwen.

Каждый запуск начинает обучение с исходной предобученной модели и
сохраняет лучший по calibration checkpoint отдельно. Исходные artifacts
не перезаписываются. Бюджет времени мягкий: завершение текущего обучения
важнее принудительного прерывания, поэтому длительность может отличаться
от запрошенной. Test не используется.
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

# Порядок фиксируется до запуска; оценочная половина val не управляет очередью.
EXPERIMENTS = (
    ("encoder_5epochs_lr2e-5", "encoder", 5, 2e-5),
    ("generative_3epochs_lr1e-4", "generative", 3, 1e-4),
    ("encoder_4epochs_balanced", "encoder", 4, 2e-5),
    ("generative_2epochs_lr5e-5", "generative", 2, 5e-5),
    ("encoder_4epochs_lr1e-5", "encoder", 4, 1e-5),
    ("encoder_4epochs_lr3e-5", "encoder", 4, 3e-5),
)


def estimated_minutes(method: str, epochs: int, observed: dict[str, float]) -> float:
    """Оценить длительность следующего полного обучения и оценки в минутах.

    method: encoder или generative; epochs: число эпох; observed: измеренная
    длительность в минутах на эпоху для завершённых запусков каждого метода,
    включая усреднённые накладные расходы. Возвращает приблизительный прогноз
    с запасом 10%. До первого запуска использует ориентиры 10 и 38 мин/эпоху.
    """
    default = {"encoder": 10.0, "generative": 38.0}
    return 1.1 * epochs * observed.get(method, default[method])


def make_command(method: str, epochs: int, learning_rate: float,
                 data_dir: Path, artifact_dir: Path, balanced: bool = False) -> list[str]:
    """Сформировать CLI существующего сценария обучения.

    method: encoder или generative; epochs и learning_rate: гиперпараметры;
    data_dir: каталог CSV; artifact_dir: отдельная папка этого эксперимента.
    Возвращает аргументы subprocess для текущего Python из окружения uv.
    balanced: включить взвешенную выборку encoder. Остальные настройки
    соответствуют ранее проверенным конфигурациям.
    """
    command = [sys.executable, "-u", "-m",
            f"negotiation_price_extraction.workflows.train_{method}",
            "--data-dir", str(data_dir), "--artifact-dir", str(artifact_dir),
            "--epochs", str(epochs), "--learning-rate", str(learning_rate)]
    if balanced:
        command.append("--balance-verticals")
    return command


def run_experiments(data_dir: Path, artifact_dir: Path, budget_hours: float,
                    dry_run: bool = False) -> Path | None:
    """Запустить последовательность независимых экспериментов с мягким бюджетом.

    Args:
        data_dir: каталог train.csv и val.csv.
        artifact_dir: родительский каталог существующих артефактов проекта.
        budget_hours: целевое время работы в часах, включая оценку.
        dry_run: только вывести команды, не запускать обучение и не писать файлы.

    Returns:
        Путь к summary.json с результатами каждого запуска, в том числе
        статусами ошибок и пропусков, либо None при dry_run. Логи и модели
        сохраняются в отдельных каталогах. Ошибка одного дочернего процесса
        не уничтожает уже завершённые эксперименты.
    """
    if budget_hours <= 0:
        raise ValueError("Бюджет должен быть положительным")
    root = artifact_dir / "overnight" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if dry_run:
        for name, method, epochs, lr in EXPERIMENTS:
            print(subprocess.list2cmdline(make_command(method, epochs, lr, data_dir, root / name, name.endswith("_balanced"))))
        return None
    for filename in ("train.csv", "val.csv"):
        if not (data_dir / filename).is_file():
            raise FileNotFoundError(data_dir / filename)
    root.mkdir(parents=True, exist_ok=False)
    summary_path = root / "summary.json"
    started = time.monotonic()
    observed = {}
    summary = {"budget_hours": budget_hours, "runs": [], "selection": "calibration_macro_f1"}
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1")
    print(f"Результаты: {root.resolve()}", flush=True)
    for name, method, epochs, lr in EXPERIMENTS:
        remaining = budget_hours * 60 - (time.monotonic() - started) / 60
        estimate = estimated_minutes(method, epochs, observed)
        run_dir = root / name
        entry = {"name": name, "method": method, "epochs": epochs, "learning_rate": lr,
                 "artifact_dir": name, "estimated_minutes": round(estimate, 1),
                 "balance_verticals": name.endswith("_balanced")}
        if remaining < estimate:
            entry.update(status="skipped_budget", remaining_minutes=round(remaining, 1))
            print(f"Пропуск {name}: осталось {remaining:.1f} мин, оценка {estimate:.1f} мин", flush=True)
        else:
            run_dir.mkdir()
            command = make_command(method, epochs, lr, data_dir, run_dir, entry["balance_verticals"])
            print(f"\n=== {name} | осталось {remaining:.1f} мин | оценка {estimate:.1f} мин ===", flush=True)
            before = time.monotonic()
            # UTF-8 лог остаётся на диске, даже если дочерний процесс завершится ошибкой.
            with (run_dir / "training.log").open("w", encoding="utf-8", buffering=1) as log:
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace", env=env) as process:
                    for line in process.stdout:
                        log.write(line)
                        print(line, end="", flush=True)
                    returncode = process.wait()
            elapsed = (time.monotonic() - before) / 60
            entry.update(elapsed_minutes=round(elapsed, 2), returncode=returncode)
            report_path = run_dir / f"{method}_metrics.json"
            if returncode == 0 and report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                entry.update(status="completed", best_epoch=report["best_epoch"],
                             calibration=report["calibration"], evaluation=report["evaluation"])
                # Измеренное время включает загрузку, калибровку и финальную оценку.
                observed[method] = elapsed / epochs
            else:
                entry.update(status="failed")
                print(f"Эксперимент {name} завершился ошибкой; см. {run_dir / 'training.log'}", flush=True)
        summary["runs"].append(entry)
        completed = [item for item in summary["runs"] if item["status"] == "completed"]
        summary["best_new_run"] = max(completed, key=lambda x: x["calibration"]["macro_f1"])["name"] if completed else None
        summary["elapsed_minutes"] = round((time.monotonic() - started) / 60, 2)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nИтоговый отчёт: {summary_path.resolve()}", flush=True)
    return summary_path


def main() -> None:
    """Прочитать аргументы CLI и запустить эксперименты из корня проекта."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--budget-hours", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_experiments(args.data_dir, args.artifact_dir, args.budget_hours, args.dry_run)


if __name__ == "__main__":
    main()
