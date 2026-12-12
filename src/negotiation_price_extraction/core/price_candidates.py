"""Извлечение возможных цен из исходных реплик без изменения текста.

Кандидат не обязательно является ценой покупки: это решает следующий этап.
Регулярные выражения поддерживают числа, валюты, разрядности и некоторые
числительные. Индексы всегда относятся к исходному сообщению Python.
"""
from dataclasses import dataclass
import re

# Горизонтальные пробелы: не соединяем числа из разных строк сообщения.
SPACE = r"[ \t\u00a0\u202f]"
NUMBER = rf"\d+(?:(?:{SPACE}+|[.,])\d{{3}})*(?:[.,]\d+)?"
CURRENCY = r"(?:руб(?:лей|ля|ль)?\.?|р\.?|₽|\$|€|доллар(?:ов|а)?|евро)"
SCALE = rf"(?:тыс(?:яч(?:а|и|у)?|ч)?\.?|тыщ(?:а|и|у)?|тисич|тыч|т\.?{SPACE}*р\.?|тр\.?|[ткkт]\.?|млн\.?|мил(?:лион(?:а|ов)?)?\.?|мл\.?|лям(?:ов|а)?|мильон(?:а|ов)?|кк|м)"
SUFFIX = rf"(?:{SCALE}(?:{SPACE}*{CURRENCY})?|{CURRENCY})"
DIGITS = re.compile(NUMBER, re.I)
SUFFIX_RE = re.compile(rf"{SPACE}*{SUFFIX}(?![а-яёa-z])", re.I)
WORDS = r"(?:нол[ьья]|од(?:ин|на|но|ну)|дв[аеух]|тр(?:и|ех|ёх)|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тысяч[ауи]?|миллион(?:а|ов)?|мильон|лям(?:а|ов)?|полмиллиона|полтора|сотк[ау]|полтинник|десятк[ау]|двестиписят)"
WORD_RE = re.compile(rf"\b{WORDS}(?:{SPACE}+{WORDS})*(?:{SPACE}+{CURRENCY})?\b",re.I)

@dataclass(frozen=True)
class PriceCandidate:
    """Фрагмент реплики покупателя.

    message_index: индекс сообщения в диалоге; start/end: границы с
    исключённой правой границей; text: точная подстрока сообщения.
    """
    message_index: int
    start: int
    end: int
    text: str


def extract_candidates(messages: list[dict]) -> list[PriceCandidate]:
    """Вернуть уникальные по координатам кандидаты из реплик покупателя.

    messages: список словарей с полями side (False — покупатель) и text.
    Возвращает список PriceCandidate в порядке сообщений и координат.
    Генерирует варианты с суффиксом и без него: эталонный формат может
    отличаться даже при одинаковом числовом значении.
    """
    result = []
    for idx, message in enumerate(messages):
        if message['side'] is not False:
            continue
        text = message['text']
        spans = set()
        for match in DIGITS.finditer(text):
            start, end = match.span()
            spans.add((start,end))
            suffix = SUFFIX_RE.match(text,end)
            if suffix:
                stop = suffix.end()
                spans.add((start,stop))
                # Аннотация часто оставляет точку за границей цены.
                if text[stop-1] == '.':
                    spans.add((start,stop-1))
                # Вариант только с разрядностью, без валюты.
                scale = re.match(rf"{SPACE}*{SCALE}(?![а-яёa-z])",text[end:],re.I)
                if scale:
                    s = end+scale.end()
                    spans.add((start,s))
                    if text[s-1]=='.': spans.add((start,s-1))
        for match in WORD_RE.finditer(text):
            spans.add(match.span())
        result.extend(PriceCandidate(idx,s,e,text[s:e]) for s,e in sorted(spans))
    return result


def numeric_value(text: str) -> float:
    """Приблизительно нормализовать цифры и разрядность для сравнения.

    text: исходный кандидат. Возвращает число или 0 для неизвестного
    словесного выражения. Не применяется для формирования ответа.
    """
    m = DIGITS.match(text)
    if not m:
        return 0.0
    raw = re.sub(SPACE,'',m.group())
    if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+',raw):
        raw = re.sub(r'[.,]','',raw)
    else:
        raw = raw.replace(',','.')
    try: value = float(raw)
    except ValueError: return 0.0
    suffix = text[m.end():].strip().lower()
    if re.match(r'мл|мил|лям|миль|кк|м$',suffix): value *= 1_000_000
    elif re.match(r'ты|тис|т|к|k',suffix): value *= 1000
    return value


# Дополнительные формы выделены в отдельный режим: уже обученные модели
# должны получать ровно те же признаки, что и при исходном обучении.
EXTENDED_SCALE = rf"(?:тысяч(?:а|и|у|е)?|тыс\.?|тыщ(?:а|и|у)?|тысч|тисяч|тис(?:ич)?|тыр|тсч|тч|ты|т\.?(?:{SPACE}*р\.?)?|[кk]|млн\.?|мл\.?|мил[л]?(?:ион(?:а|ов)?|ьон(?:а|ов)?)?|миль|лям(?:а|ов|он)?|лимон(?:а|ов)?|кк|[мл])"
EXTENDED_CURRENCY = r"(?:руб(?:лей|ля|ль|ле)?\.?|рэ|р\.?|дирхам(?:ов|а)?|доллар(?:ов|а)?|евро|₽|\$|€)"
# Записи с пробелом после разделителя и нестандартными группами цифр.
EXTENDED_NUMBER = rf"\d+(?:(?:{SPACE}*[.,:/-]{SPACE}*|{SPACE}+)\d+){{0,2}}"
EXTENDED_SUFFIX = rf"(?:{EXTENDED_SCALE}(?:{SPACE}*{EXTENDED_CURRENCY})?|{EXTENDED_CURRENCY}|нал(?:ичными)?|штук|сот|десятка|тысяче)"
EXTENDED_SUFFIX_RE = re.compile(
    rf"(?:{SPACE}*[.,]?{SPACE}*){EXTENDED_SUFFIX}(?![а-яёa-z])|{SPACE}*[₽$€]", re.I
)
# Вторая часть составной суммы: «1 млн 200», «миллион 700».
COMPOUND_RE = re.compile(
    rf"(?<![\w])(?:{NUMBER}{SPACE}*)?{EXTENDED_SCALE}{SPACE}+"
    rf"(?:за{SPACE}+)?{NUMBER}(?:{SPACE}*{EXTENDED_SUFFIX}(?![а-яёa-z]))?", re.I
)
EXTENDED_DIGITS_RE = re.compile(EXTENDED_NUMBER)
BILLING_RE = re.compile(
    rf"{SPACE}*(?:/{SPACE}*(?:мес(?:яц)?\.?|час|кг|м[²2]|сутки)|"
    rf"в{SPACE}+(?:месяц|сутки|час)|за{SPACE}+(?:квадрат|куб|человека|1{SPACE}+кв\.{SPACE}*м)|"
    rf"\+{SPACE}*(?:ку\b|коммуналк[ау]|сч[её]тчики)|с{SPACE}+(?:ку\b|ндс\b))", re.I
)
EXTENDED_WORDS = rf"(?:{WORDS}|тыс\.?|тыщу|тыщ[аиу]|сотен|тр[её]хсот|лимон(?:а|ов)?|милион(?:а|ов)?|лямон|единичку|пят[её]рку|пару|пятьсят|млн\.?)"
EXTENDED_WORD_RE = re.compile(
    rf"\b{EXTENDED_WORDS}(?:{SPACE}+{EXTENDED_WORDS})*(?:{SPACE}*{EXTENDED_SUFFIX}(?![а-яёa-z]))?\b", re.I
)


def extract_expanded_candidates(messages: list[dict]) -> list[PriceCandidate]:
    """Расширить исходный набор кандидатов, сохраняя точные подстроки.

    Args:
        messages: сообщения диалога; side=False означает покупателя,
            text содержит оригинальный текст без нормализации.

    Returns:
        Все исходные кандидаты и дополнительные варианты по координатам.
        Добавляются составные суммы, нестандартные разделители, словесные
        формы, единицы расчёта и варианты валюты. Наличие такого фрагмента
        не означает, что это цена покупки: это определяет классификатор.
        Исходные кандидаты не удаляются; ответы продавца не добавляются.
    """
    candidates = set(extract_candidates(messages))
    for index, message in enumerate(messages):
        if message['side'] is not False:
            continue
        text = message['text']
        spans = {(c.start, c.end) for c in candidates if c.message_index == index}
        for pattern in (EXTENDED_DIGITS_RE, COMPOUND_RE, EXTENDED_WORD_RE):
            for match in pattern.finditer(text):
                start, end = match.span()
                # Пробелы внутри цены сохраняем, на внешних границах — нет.
                end = start + len(text[start:end].rstrip())
                spans.add((start, end))
                suffix = EXTENDED_SUFFIX_RE.match(text, end)
                if suffix:
                    spans.add((start, suffix.end()))
        # Расширения единиц расчёта применяем и к исходным, и к новым формам.
        for start, end in list(spans):
            if text[end-1:end] == '.':
                spans.add((start, end-1))
            billing = BILLING_RE.match(text, end)
            if billing:
                stop = billing.end()
                spans.add((start, stop))
                if text[stop-1:stop] == '.':
                    spans.add((start, stop-1))
        # Даже если регулярное выражение захватило крайний пробел, новый
        # кандидат не должен включать его в ответ.
        spans = {(start, start + len(text[start:end].rstrip())) for start, end in spans}
        candidates.update(PriceCandidate(index, start, end, text[start:end])
                          for start, end in spans if start < end)
    return sorted(candidates, key=lambda c: (c.message_index, c.start, c.end))
