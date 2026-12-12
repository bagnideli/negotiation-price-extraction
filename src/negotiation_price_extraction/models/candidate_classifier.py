"""Два метода оценки кандидатов: правила и обучаемый линейный классификатор.

Классификатор оценивает вероятность точного совпадения кандидата с target,
а не просто наличие цены. Используются словесные/символьные n-граммы
контекста и небольшое число интерпретируемых признаков. Исходный текст
кандидата возвращается без нормализации.
"""
import math
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from negotiation_price_extraction.core.price_candidates import extract_candidates, extract_expanded_candidates, numeric_value
from negotiation_price_extraction.core.dataset import NONE, VERTICALS, evaluate_predictions

OFFER = re.compile(r'забер|возьм|куплю|купим|готов|предлага|отдад|уступ|соглас|торг|максимум|бюджет|могу|устро|рассмотр|сдела|давайте|за\s|потолок|есть\s',re.I)
EXCLUDE = re.compile(r'доставк|скидк|доплат|обмен|пробег|размер|номер|телефон|адрес|км\b|год[ау]?\b|час[аов]?\b|процент|%',re.I)


def make_candidate_rows(frame: pd.DataFrame, *, candidate_mode: str = "original") -> tuple[pd.DataFrame, np.ndarray]:
    """Преобразовать диалоги в строки для ранжирования кандидатов.

    frame: результат load_dialogues; candidate_mode: original (исходный
    набор) или expanded (расширенное извлечение). Возвращает DataFrame кандидатов с
    координатами, текстовыми и числовыми признаками и бинарный массив
    меток точного совпадения. Для test метки фиктивно равны нулю и не
    используются. Номер dialogue — позиция строки исходного DataFrame.
    """
    if candidate_mode not in {"original", "expanded"}:
        raise ValueError(f"Неизвестный режим кандидатов: {candidate_mode}")
    extractor = extract_candidates if candidate_mode == "original" else extract_expanded_candidates
    rows, labels = [], []
    for i, record in enumerate(frame.itertuples(index=False)):
        messages = record.payload
        candidates = extractor(messages)
        values = [numeric_value(c.text) for c in candidates]
        maximum = max(values, default=0)
        for c, value in zip(candidates,values):
            j = c.message_index
            text = messages[j]['text']
            left, right = text[:c.start], text[c.end:]
            previous = messages[j-1]['text'][-220:] if j else ''
            following = messages[j+1]['text'][:120] if j+1<len(messages) else ''
            # Маркер позволяет отличать одно число от другого в одной реплике.
            masked = left[-120:]+' <PRICE> '+right[:120]
            local = left[-40:]+' <PRICE> '+right[:40]
            logvalue = math.log1p(min(value,1e15)) if math.isfinite(value) else 35.
            features = {'vertical='+record.vertical: 1, 'log_value': logvalue,
                        'value_bucket='+str(int(logvalue)): 1,
                        'has_digits': int(bool(re.search(r'\d',c.text))),
                        'has_suffix': int(bool(re.search(r'[а-яёa-z₽$€]',c.text,re.I))),
                        'length': len(c.text)/20,
                        'relative_message': j/max(1,len(messages)-1),
                        'relative_char': c.start/max(1,len(text)),
                        'is_max': int(value==maximum and value>0),
                        'offer': int(bool(OFFER.search(masked))),
                        'exclude': int(bool(EXCLUDE.search(local))),
                        'question': int('?' in text),
                        'single_message': int(text.strip(' .!?')==c.text),
                        'ends_period': int(c.text.endswith('.')),
                        'previous_seller': int(j>0 and messages[j-1]['side'] is True),
                        'next_seller': int(j+1<len(messages) and messages[j+1]['side'] is True),
                        'message_count': math.log1p(len(messages)),
                        'candidate_count': math.log1p(len(candidates)),
                        'same_start_longer': int(any(other.message_index==j and other.start==c.start and other.end>c.end for other in candidates))}
            rows.append({'dialogue':i,'candidate':c.text,'value':value,'features':features,
                         'context':masked,'local':local,'neighbor':previous+' <BUYER> '+masked+' <NEXT> '+following})
            labels.append(int(getattr(record,'target',NONE)!=NONE and c.text==getattr(record,'target',NONE)))
    return pd.DataFrame(rows,columns=['dialogue','candidate','value','features','context','local','neighbor']), np.asarray(labels,dtype=np.int8)


def rule_scores(rows: pd.DataFrame) -> np.ndarray:
    """Оценить кандидатов простыми правилами, без обучаемых параметров.

    rows: таблица make_candidate_rows. Возвращает по одному числу на
    кандидата. Более высокий балл означает более правдоподобное предложение.
    """
    scores=[]
    for f in rows.features:
        score = 2*f['offer'] + 1.5*f['single_message'] + .45*f['has_suffix'] + .35*f['is_max']
        score += .15*f['relative_message'] + .015*f['log_value']
        score -= 2*f['exclude'] + .3*f['same_start_longer'] + .15*f['ends_period']
        scores.append(score)
    return np.asarray(scores)


def train_classifier(rows: pd.DataFrame, labels: np.ndarray) -> Pipeline:
    """Обучить логистическую регрессию на кандидатах и контексте.

    rows: таблица make_candidate_rows; labels: бинарная разметка той же
    длины. Возвращает Pipeline с преобразованием признаков и классификатором.
    """
    features = ColumnTransformer([
        ('numeric',DictVectorizer(),'features'),
        ('local_chars',TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,max_features=35000,sublinear_tf=True),'local'),
        ('words',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=40000,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b'),'context'),
        ('neighbor_chars',TfidfVectorizer(analyzer='char',ngram_range=(3,3),min_df=5,max_features=20000,sublinear_tf=True),'neighbor'),
        ('price_chars',TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=5000,sublinear_tf=True),'candidate')], sparse_threshold=1.0)
    pipeline=Pipeline([('features',features),('classifier',SGDClassifier(loss='log_loss',alpha=0.00005,max_iter=30,tol=0.001,random_state=42))])
    return pipeline.fit(rows,labels)


def best_candidates(rows: pd.DataFrame, scores: np.ndarray, count: int) -> tuple[np.ndarray,np.ndarray]:
    """Выбрать лучший по баллу фрагмент в каждом диалоге.

    rows: таблица кандидатов; scores: оценки по строкам; count: число
    исходных диалогов. Возвращает массив текстов и массив максимальных
    оценок. При равенстве баллов предпочитается большая числовая цена;
    для диалогов без кандидатов — NONE и -inf.
    """
    best=np.full(count,NONE,dtype=object)
    confidence=np.full(count,-np.inf)
    best_value=np.full(count,-np.inf)
    for i,text,value,score in zip(rows.dialogue,rows.candidate,rows.value,scores):
        if score>confidence[i] or (score==confidence[i] and value>best_value[i]):
            best[i],confidence[i],best_value[i]=text,score,value
    return best,confidence


def calibrate_thresholds(frame: pd.DataFrame, best: np.ndarray, confidence: np.ndarray) -> dict[str,float]:
    """Найти порог отдельно для каждой вертикали по точной метрике точного совпадения.

    frame: размеченная калибровочная выборка; best/confidence: массивы
    best_candidates той же длины. Возвращает словарь vertical -> threshold.
    Перебираются границы между уникальными оценками за один проход.
    """
    thresholds={}
    for vertical in VERTICALS:
        mask=frame.vertical.to_numpy()==vertical
        truth=frame.target.to_numpy()[mask]
        scores=confidence[mask]
        candidates=best[mask]
        finite=np.isfinite(scores)
        order=np.argsort(-scores[finite],kind='stable')
        s=scores[finite][order]
        correct=(candidates[finite][order]==truth[finite][order]) & (truth[finite][order]!=NONE)
        if not len(s):
            thresholds[vertical]=float('inf'); continue
        ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
        f1=2*np.cumsum(correct)[ends]/(ends+1+np.sum(truth!=NONE))
        thresholds[vertical]=float(s[ends[np.argmax(f1)]]) if f1.max()>0 else float('inf')
    return thresholds


def apply_thresholds(frame: pd.DataFrame, best: np.ndarray, confidence: np.ndarray, thresholds: dict[str,float]) -> list[str]:
    """Вернуть исходный кандидат при достижении порога своей вертикали.

    frame: входные диалоги; best/confidence: результаты best_candidates;
    thresholds: пороги калибровки. Выход — список строк для answer.csv.
    """
    return [str(t) if np.isfinite(s) and s>=thresholds[v] else NONE for t,s,v in zip(best,confidence,frame.vertical)]
