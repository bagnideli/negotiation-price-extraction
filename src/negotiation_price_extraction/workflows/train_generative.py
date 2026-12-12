"""Локальный completion-only SFT Qwen с LoRA и оценка по метрике точного совпадения.

Разбиение train/calibration/evaluation совпадает с предыдущими подходами.
Для каждой эпохи на calibration выбираются пороги отказа по вертикалям.
Оценочная половина используется после выбора лучшего адаптера.
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from negotiation_price_extraction.core.dataset import load_dialogues, evaluate_predictions
from negotiation_price_extraction.models.candidate_classifier import calibrate_thresholds, apply_thresholds
from negotiation_price_extraction.models.generative_extractor import (
    DEFAULT_MODEL, DEFAULT_MAX_LENGTH, make_training_loader, generate_prices, load_generative_model,
)


def run(data_dir: Path, artifact_dir: Path, model_name: str, epochs: int, batch_size: int,
        accumulation_steps: int, max_length: int, learning_rate: float,
        eval_batch_size: int, seed: int = 42) -> dict:
    """Обучить LoRA-адаптер и записать метрики и настройки инференса.

    Args:
        data_dir: папка train.csv и val.csv; test не используется.
        artifact_dir: каталог весов и отчёта generative_metrics.json.
        model_name: Hugging Face ID Qwen instruction-модели.
        epochs: число проходов по train.
        batch_size: размер микробатча на GPU.
        accumulation_steps: число микробатчей на шаг оптимизатора.
        max_length: общий бюджет токенов входа и ответа, кратный 8.
        learning_rate: начальный LR адаптеров LoRA.
        eval_batch_size: размер батча авторегрессионной генерации.
        seed: seed инициализации и перемешивания train.

    Returns:
        Отчёт с историей, лучшей эпохой, порогами, результатом оценки и
        гиперпараметрами. Сохраняет только адаптер, не базовую модель.
        Требует CUDA с BF16; не переключается на CPU автоматически.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    if min(epochs, batch_size, accumulation_steps, eval_batch_size) < 1 or max_length < 288 or max_length % 8 or learning_rate <= 0:
        raise ValueError("Некорректные параметры обучения")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Для этого эксперимента необходима CUDA с BF16")
    device = torch.device("cuda")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    train = load_dialogues(data_dir / "train.csv", training=True)
    val = load_dialogues(data_dir / "val.csv")
    val_payloads = {json.dumps(p, sort_keys=True, ensure_ascii=False) for p in val.payload}
    train = train.loc[~train.payload.map(lambda p: json.dumps(p, sort_keys=True, ensure_ascii=False)).isin(val_payloads)].reset_index(drop=True)
    cal_idx, eval_idx = train_test_split(list(range(len(val))), test_size=.5, random_state=42,
                                         stratify=val.vertical + "_" + val.target.ne("NONE").astype(str))
    calibration = val.iloc[cal_idx].reset_index(drop=True)
    evaluation = val.iloc[eval_idx].reset_index(drop=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    loader, skipped = make_training_loader(train, tokenizer, max_length, batch_size, seed)
    print(f"Train: {len(train)}, skipped long targets: {skipped}, calibration: {len(calibration)}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
                                            lora_dropout=.05, target_modules="all-linear", bias="none"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=.01)
    total_steps = epochs * math.ceil(len(loader) / accumulation_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.05 * total_steps), total_steps)
    checkpoint = artifact_dir / "generative"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    history, report = [], {}
    best_score = -1.
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.
        for step, batch in enumerate(loader, 1):
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            # Последняя группа может быть меньше accumulation_steps.
            group_size = min(accumulation_steps, len(loader) - ((step - 1) // accumulation_steps) * accumulation_steps)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**inputs, use_cache=False).loss
            (loss / group_size).backward()
            running_loss += loss.detach().item()
            if step % accumulation_steps == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 100 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{epochs} | {step}/{len(loader)} | loss {running_loss/step:.4f}", flush=True)
        best, conf, invalid = generate_prices(model, tokenizer, calibration, device, max_length, eval_batch_size)
        thresholds = calibrate_thresholds(calibration, best, conf)
        metrics = evaluate_predictions(calibration, apply_thresholds(calibration, best, conf, thresholds))
        history.append({"epoch": epoch, "train_loss": running_loss / len(loader), "calibration": metrics,
                        "calibration_raw": evaluate_predictions(calibration, best.tolist()), "invalid_generation": invalid})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            report = {"best_epoch": epoch, "thresholds": thresholds, "calibration": metrics}
    del model, optimizer, scheduler, loss, inputs
    torch.cuda.empty_cache()
    model, tokenizer = load_generative_model(model_name, checkpoint, device)
    best, conf, invalid = generate_prices(model, tokenizer, evaluation, device, max_length, eval_batch_size)
    report["evaluation"] = evaluate_predictions(evaluation, apply_thresholds(evaluation, best, conf, report["thresholds"]))
    report["evaluation_raw"] = evaluate_predictions(evaluation, best.tolist())
    report["evaluation_invalid_generation"] = invalid
    report["history"] = history
    report["settings"] = {"model": model_name, "epochs": epochs, "batch_size": batch_size,
                          "accumulation_steps": accumulation_steps, "max_length": max_length,
                          "learning_rate": learning_rate, "seed": seed, "lora_rank": 16,
                          "skipped_train_targets": skipped}
    (artifact_dir / "generative_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    """Прочитать параметры CLI и запустить обучение и оценку."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    args = parser.parse_args()
    run(args.data_dir, args.artifact_dir, args.model, args.epochs, args.batch_size,
        args.accumulation_steps, args.max_length, args.learning_rate, args.eval_batch_size)


if __name__ == "__main__":
    main()
