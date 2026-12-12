"""Контекстное ранжирование цен с помощью предобученного BERT.

Модель получает выделенный кандидат и соседние реплики, предсказывает
вероятность точного совпадения кандидата с целевой ценой. Возвращаемый
текст берётся из исходного сообщения, а не генерируется нейросетью.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

DEFAULT_MODEL = "DeepPavlov/rubert-base-cased"
DEFAULT_MAX_LENGTH = 256


def candidate_texts(rows: pd.DataFrame) -> list[str]:
    """Сформировать текстовые входы encoder из таблицы кандидатов.

    Args:
        rows: результат make_candidate_rows, включая candidate, features,
            context и neighbor. Каждая строка описывает одно вхождение цены.

    Returns:
        Список строк в исходном порядке. Перед соседними репликами указаны
        категория, сам кандидат и его положение относительно других сумм.
        Маркер в локальном контексте выделяет именно оцениваемое вхождение.
    """
    texts = []
    for row in rows.itertuples(index=False):
        f = row.features
        vertical = next(k.split("=", 1)[1] for k in f if k.startswith("vertical="))
        maximum = "да" if f["is_max"] else "нет"
        previous_role = "продавец" if f["previous_seller"] else "покупатель"
        next_role = "продавец" if f["next_seller"] else "покупатель"
        # Сведения о самом кандидате помещаем первыми, чтобы при усечении
        # длинного текста они сохранялись. Контекст не содержит target.
        context = row.context.replace("<PRICE>", f"[цена: {row.candidate}]")
        neighbor = row.neighbor.replace("<BUYER>", "| покупатель:").replace(
            "<NEXT>", f"| {next_role}:"
        )
        neighbor = neighbor.replace("<PRICE>", f"[цена: {row.candidate}]")
        texts.append(
            f"Категория: {vertical}. Кандидат: {row.candidate}. "
            f"Максимальная сумма: {maximum}. Реплика покупателя: {context} "
            f"| Предыдущий {previous_role}: {neighbor}"
        )
    return texts


def balanced_candidate_weights(rows: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """Получить веса для умеренного увеличения доли редких групп кандидатов.

    Args:
        rows: таблица кандидатов, содержащая категорию в features.
        labels: бинарные метки точного совпадения в порядке rows.

    Returns:
        Массив положительных весов, обратно пропорциональных квадратному
        корню числа кандидатов соответствующей группы (вертикаль, метка).
        В отличие от полного выравнивания, сохраняет часть исходного
        распределения. Используется только для train.
    """
    verticals = [next(k for k in features if k.startswith("vertical="))
                 for features in rows.features]
    groups = pd.Series([f"{vertical}:{label}" for vertical, label in zip(verticals, labels)])
    return 1.0 / np.sqrt(groups.map(groups.value_counts()).to_numpy(dtype=float))


def make_loader(
    rows: pd.DataFrame,
    tokenizer,
    *,
    batch_size: int,
    max_length: int = DEFAULT_MAX_LENGTH,
    labels: np.ndarray | None = None,
    shuffle: bool = False,
    sample_weights: np.ndarray | None = None,
    seed: int = 42,
) -> DataLoader:
    """Токенизировать кандидатов и создать DataLoader с динамическим padding.

    Args:
        rows: таблица кандидатов в порядке, требуемом для итоговых оценок.
        tokenizer: токенизатор Hugging Face выбранного checkpoint.
        batch_size: количество кандидатов в одном батче.
        max_length: предел числа токенов на кандидата, включая спецтокены.
        labels: бинарные метки 0/1 для обучения; None при инференсе.
        shuffle: перемешивать ли кандидатов; False обязателен при инференсе.
        sample_weights: необязательные веса выборки кандидатов для обучения.
            При наличии весов используется выборка с возвращением; число
            кандидатов за эпоху не меняется. При инференсе передавать None.
        seed: seed генератора взвешенной выборки.

    Returns:
        DataLoader, выдающий словари тензоров input_ids, attention_mask,
        token_type_ids (если поддерживаются) и labels при обучении.
    """
    from transformers import DataCollatorWithPadding

    texts = candidate_texts(rows)
    samples = []
    # Ограничиваем промежуточный объём токенизации, padding выполняется
    # отдельно для каждого батча, а не до максимума всего датасета.
    for start in range(0, len(texts), 1024):
        encoded = tokenizer(texts[start:start + 1024], truncation=True, max_length=max_length)
        for i in range(len(encoded["input_ids"])):
            sample = {k: v[i] for k, v in encoded.items()}
            if labels is not None:
                sample["labels"] = int(labels[start + i])
            samples.append(sample)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    sampler = None
    if sample_weights is not None:
        if labels is None or len(sample_weights) != len(samples):
            raise ValueError("Взвешенная выборка требует метки и вес каждого кандидата")
        sampler = WeightedRandomSampler(sample_weights, len(samples), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    return DataLoader(samples, batch_size=batch_size, shuffle=shuffle and sampler is None,
                      sampler=sampler, collate_fn=collator, num_workers=0,
                      pin_memory=torch.cuda.is_available())


@torch.inference_mode()
def predict_scores(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Получить вероятности класса 1 в исходном порядке кандидатов.

    Args:
        model: AutoModelForSequenceClassification с двумя выходами.
        loader: DataLoader без shuffle, созданный функцией make_loader.
        device: устройство, на котором размещены веса модели.

    Returns:
        Одномерный numpy-массив оценок для best_candidates; пустой массив,
        если в исходной выборке нет ни одного кандидата.
    """
    model.eval()
    probabilities = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for batch in loader:
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(**inputs).logits
        probabilities.append(logits.float().softmax(dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.array([], dtype=np.float32)


def load_encoder_scores(
    rows: pd.DataFrame,
    checkpoint: Path,
    *,
    batch_size: int = 32,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> np.ndarray:
    """Загрузить сохранённый encoder и оценить новые кандидаты.

    Args:
        rows: кандидаты, полученные make_candidate_rows.
        checkpoint: локальный каталог весов, config и токенизатора.
        batch_size: размер батча инференса.
        max_length: ограничение длины, использованное при обучении.

    Returns:
        Вероятности точного совпадения для всех кандидатов.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if rows.empty:
        return np.array([], dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    loader = make_loader(rows, tokenizer, batch_size=batch_size, max_length=max_length)
    return predict_scores(model, loader, device)
