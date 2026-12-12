"""Дообучение BERT для извлечения цены и сравнение с линейной моделью.

Train используется для обновления весов. Чекпойнт и пороги выбираются
только по калибровочной половине val; оценочная половина используется
один раз после выбора. Разбиение совпадает с run_experiments.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from negotiation_price_extraction.core.dataset import load_dialogues, evaluate_predictions
from negotiation_price_extraction.models.candidate_classifier import (
    make_candidate_rows, best_candidates, calibrate_thresholds, apply_thresholds,
)
from negotiation_price_extraction.models.encoder_classifier import (
    DEFAULT_MODEL, DEFAULT_MAX_LENGTH, make_loader, predict_scores, balanced_candidate_weights,
)


def run(
    data_dir: Path,
    artifact_dir: Path,
    model_name: str,
    epochs: int,
    batch_size: int,
    max_length: int,
    learning_rate: float,
    seed: int = 42,
    balance_verticals: bool = False,
    candidate_mode: str = "original",
) -> dict:
    """Дообучить encoder и сохранить лучший checkpoint с порогами.

    Args:
        data_dir: папка train.csv и val.csv; test для обучения не читается.
        artifact_dir: папка локальных артефактов; старые baseline не меняются.
        model_name: ID базовой модели Hugging Face или локальный путь.
        epochs: количество полных проходов по обучающим кандидатам.
        batch_size: число кандидатов на шаг AdamW.
        max_length: максимальная длина входа в токенах.
        learning_rate: начальный LR для полного дообучения.
        seed: генератор случайных чисел (разбиение val всегда фиксировано 42).
        balance_verticals: умеренно увеличивать частоту редких групп
            (вертикаль, бинарная метка) при выборке обучающих кандидатов.
        candidate_mode: original или expanded; один и тот же режим используется
            на train, calibration, evaluation и последующем инференсе.

    Returns:
        Словарь метрик выбранного checkpoint, порогов и параметров обучения.
        Записывает веса и токенизатор в artifacts/encoder, метрики в
        artifacts/encoder_metrics.json. При ошибке CUDA не переключается
        скрытно на CPU и не выдаёт незавершённую модель за успешный результат.
    """
    if epochs < 1 or batch_size < 1 or max_length < 8 or max_length % 8 or learning_rate <= 0:
        raise ValueError("Некорректные параметры; max_length должен быть кратен 8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Проверьте установку PyTorch и драйвер NVIDIA.")
    device = torch.device("cuda")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    use_bf16 = torch.cuda.is_bf16_supported()
    print(f"GPU: {torch.cuda.get_device_name(0)} | BF16: {use_bf16}", flush=True)

    train = load_dialogues(data_dir / "train.csv", training=True)
    val = load_dialogues(data_dir / "val.csv")
    val_payloads = {json.dumps(p, sort_keys=True, ensure_ascii=False) for p in val.payload}
    train = train.loc[~train.payload.map(lambda p: json.dumps(p, sort_keys=True, ensure_ascii=False)).isin(val_payloads)].reset_index(drop=True)
    calibration_indices, evaluation_indices = train_test_split(
        list(range(len(val))), test_size=.5, random_state=42,
        stratify=val.vertical + "_" + val.target.ne("NONE").astype(str),
    )
    calibration = val.iloc[calibration_indices].reset_index(drop=True)
    evaluation = val.iloc[evaluation_indices].reset_index(drop=True)
    train_rows, train_labels = make_candidate_rows(train, candidate_mode=candidate_mode)
    calibration_rows, _ = make_candidate_rows(calibration, candidate_mode=candidate_mode)
    print(f"Train: {len(train)} диалогов, {len(train_rows)} кандидатов; calibration: {len(calibration)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    weights = balanced_candidate_weights(train_rows, train_labels) if balance_verticals else None
    train_loader = make_loader(train_rows, tokenizer, batch_size=batch_size,
                               max_length=max_length, labels=train_labels, shuffle=True,
                               sample_weights=weights, seed=seed)
    calibration_loader = make_loader(calibration_rows, tokenizer, batch_size=batch_size,
                                     max_length=max_length)
    # Не применяем weight decay к bias и нормализующим одномерным весам.
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": .01},
                                    {"params": no_decay, "weight_decay": 0.}], lr=learning_rate)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.06 * total_steps), total_steps)
    checkpoint = artifact_dir / "encoder"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.
    history = []
    report = {}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.
        for step, batch in enumerate(train_loader, 1):
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**inputs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            running_loss += loss.detach().item()
            if step % 200 == 0 or step == len(train_loader):
                print(f"Epoch {epoch}/{epochs} | {step}/{len(train_loader)} | loss {running_loss/step:.4f}", flush=True)
        scores = predict_scores(model, calibration_loader, device)
        best, conf = best_candidates(calibration_rows, scores, len(calibration))
        thresholds = calibrate_thresholds(calibration, best, conf)
        metrics = evaluate_predictions(calibration, apply_thresholds(calibration, best, conf, thresholds))
        history.append({"epoch": epoch, "train_loss": running_loss / len(train_loader), "calibration": metrics})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            report = {"best_epoch": epoch, "thresholds": thresholds, "calibration": metrics}

    # Выбранные веса и пороги заморожены. Оценочная половина val не
    # участвовала ни в вычислении градиентов, ни в выборе checkpoint.
    del model, optimizer, scheduler, decay, no_decay
    torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    evaluation_rows, _ = make_candidate_rows(evaluation, candidate_mode=candidate_mode)
    evaluation_loader = make_loader(evaluation_rows, tokenizer, batch_size=batch_size, max_length=max_length)
    scores = predict_scores(model, evaluation_loader, device)
    best, conf = best_candidates(evaluation_rows, scores, len(evaluation))
    report["evaluation"] = evaluate_predictions(evaluation, apply_thresholds(evaluation, best, conf, report["thresholds"]))
    report["history"] = history
    report["settings"] = {"model": model_name, "epochs": epochs, "batch_size": batch_size,
                          "max_length": max_length, "learning_rate": learning_rate, "seed": seed, "bf16": use_bf16,
                          "balance_verticals": balance_verticals,
                          "candidate_mode": candidate_mode}
    (artifact_dir / "encoder_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    """Разобрать аргументы командной строки и запустить обучение."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--balance-verticals", action="store_true")
    parser.add_argument("--candidate-mode", choices=["original", "expanded"], default="original")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data_dir, args.artifact_dir, args.model, args.epochs,
        args.batch_size, args.max_length, args.learning_rate,
        seed=args.seed, balance_verticals=args.balance_verticals,
        candidate_mode=args.candidate_mode)


if __name__ == "__main__":
    main()
