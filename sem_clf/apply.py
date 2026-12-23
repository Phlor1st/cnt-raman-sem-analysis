"""Применение классификатора к таблице сечений measure_image.

Для каждого годного сечения считается вероятность, что это не целая
тонкая трубка (кромка толстой трубки или не трубка):
    p < 0.5 - тонкая трубка, остаётся D2 сечения;
    p >= 0.5 и рядом есть толстая трубка - сечение заменяется
        сечением толстой трубки (её центр и D2 по Jackman), если её
        D2 не больше 120 нм; центры ближе 6 пикс - одна трубка;
    иначе сечение отбраковывается («классификатор: не трубка»).
Таблица на выходе того же вида, что у measure_image, поэтому
дальше её можно обрабатывать как обычно. Добавлены столбцы
p_not_thin и kind.
"""
import json
import os

import numpy as np
import pandas as pd

from sem_clf.features import get_features
from sem_clf.medial import get_medial_map

MODEL_FILE = os.path.join(os.path.dirname(__file__), 'model.json')
THICK_MAX_NM = 120.0   # как радиусы медиального отклика: до 120 нм
SAME_TUBE_PX = 6       # центры ближе - одна и та же толстая трубка


def load_model(path=MODEL_FILE):
    """Коэффициенты логистической регрессии из model.json."""
    with open(path) as file:
        return json.load(file)


def get_probability(model, features):
    """p = 1 / (1 + exp(-(b + sum w_i (x_i - mean_i) / std_i)))."""
    x = features[model['features']].values
    z = (x - np.array(model['mean'])) / np.array(model['std'])
    score = model['intercept'] + z @ np.array(model['coef'])
    return 1 / (1 + np.exp(-score))


def classify_table(img, nm_per_px, table, model=None):
    """Таблица сечений после классификатора (см. описание модуля)."""
    if model is None:
        model = load_model()
    kept = table[table.keep]
    if kept.empty:
        return apply_model(table, kept, model)
    maps = get_medial_map(img, nm_per_px)
    features = get_features(img, kept, nm_per_px, maps)
    return apply_model(table, features, model)


def apply_model(table, features, model):
    """Решение по сечениям; features - признаки годных сечений."""
    table = table.copy()
    table['p_not_thin'] = np.nan
    table['kind'] = ''
    if features.empty:
        return table
    prob = get_probability(model, features)
    table.loc[features.index, 'p_not_thin'] = prob
    table.loc[features.index, 'kind'] = 'тонкая'
    centers = []
    new_rows = []
    for i, p in zip(features.index, prob):
        if p < 0.5:
            continue
        table.loc[i, 'keep'] = False
        table.loc[i, 'reason'] = 'классификатор: не трубка'
        table.loc[i, 'kind'] = 'отброшено'
        thick = features.loc[i]
        if not thick['thick_dj'] <= THICK_MAX_NM:
            continue
        table.loc[i, 'reason'] = 'классификатор: кромка'
        table.loc[i, 'kind'] = 'кромка'
        y, x = thick['thick_y'], thick['thick_x']
        if any(np.hypot(y - a, x - b) <= SAME_TUBE_PX for a, b in centers):
            continue
        centers.append((y, x))
        row = table.loc[i].copy()
        row['cy'], row['cx'], row['dj'] = y, x, thick['thick_dj']
        row['keep'], row['reason'], row['kind'] = True, '', 'толстая'
        new_rows.append(row)
    if new_rows:
        table = pd.concat([table, pd.DataFrame(new_rows)],
                          ignore_index=True)
    return table
