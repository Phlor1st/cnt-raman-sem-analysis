"""Классификатор сечений СЭМ: тонкая трубка или нет (кромка, мусор).

Запуск из папки diplom:
    python -m sem_clf.train data sem_clf/labels.csv

Метки - ручная разметка сечений (16.12.2026, страница «Разметка
сечений СЭМ»: 250 сечений и 40 спорных, размеченных заново по
протоколу): thin - сечение целой тонкой трубки; edge, edge_bad -
кромка толстой трубки; junk - не трубка; unsure - не понять (в
обучение не идут). Номер в id метки - номер строки таблицы
cnt.sem.measure_image для этого кадра. Признаки - sem_clf.features.

Почему так обучаем.
1. Модель - логистическая регрессия с L2-штрафом на 6 признаках.
   Размеченных трубок мало (около 60 тонких). По van Smeden et al.
   2019 (Stat. Methods Med. Res. 28(8), 2455-2474,
   doi:10.1177/0962280218784726) при малом числе событий надёжнее
   простая модель с малым числом предикторов и штрафом, а сложные
   модели переобучаются (мы это проверили: квадратичные признаки
   ухудшили проверку); правило 10 событий на признак - Peduzzi et al.
   1996 (J. Clin. Epidemiol. 49(12), 1373-1379). Признаки
   стандартизуются, штраф C = 1 не подбирается. Тонких меньше, чем
   остальных, поэтому классы взвешены обратно частоте
   (class_weight='balanced').
2. Проверка по целым кадрам. Сечения одного кадра похожи (одна
   фокусировка, контраст, образец), и случайное деление даёт
   завышенную точность. Roberts et al. 2017 (Ecography 40(8), 913-929,
   doi:10.1111/ecog.02881) советуют блочную проверку: модель учится
   на всех кадрах, кроме одного, и проверяется на нём; так по очереди
   для каждого кадра. Для кадров с ручными замерами (ImageJ)
   сравниваются медианы диаметров, тест Колмогорова - Смирнова и
   расстояние Вассерштейна. Итоговая модель учится на всех метках.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from cnt.sem import measure_image, read_sem
from sem_clf.apply import MODEL_FILE, apply_model, get_probability
from sem_clf.features import FEATURES, get_features
from sem_clf.medial import get_medial_map

NOT_THIN = ['edge', 'edge_bad', 'junk']
# ручные замеры диаметров (ImageJ, Length), путь от папки с данными
MANUAL = {'13135': 'Results.csv', '13140': 'Results2.csv',
          '13648': os.path.join('M2310', 'Results_13648.csv')}


def find_frame(folder, frame):
    """Путь к снимку 50000X с номером frame (ищет и в подпапках)."""
    pattern = os.path.join(folder, '**', '*50000X*' + frame + '.tif*')
    paths = glob.glob(pattern, recursive=True)
    if not paths:
        raise FileNotFoundError('нет снимка ' + frame + ' в ' + folder)
    return paths[0]


def load_labels(path):
    """Метки: frame, row (строка measure_image), y (1 - не тонкая)."""
    labels = pd.read_csv(path, dtype=str)
    labels = labels[labels.label.isin(['thin'] + NOT_THIN)].copy()
    labels['frame'] = labels.id.str.split('_').str[0]
    labels['row'] = labels.id.str.split('_').str[1].astype(int)
    labels['y'] = (labels.label != 'thin').astype(int)
    return labels


def collect(folder, labels):
    """Таблицы и признаки всех годных сечений размеченных кадров."""
    frames = {}
    for frame in sorted(labels.frame.unique()):
        print('кадр', frame, '- признаки (около минуты)')
        img, px, _ = read_sem(find_frame(folder, frame))
        table = measure_image(img, px)
        kept = table[table.keep]
        maps = get_medial_map(img, px)
        features = get_features(img, kept, px, maps)
        frames[frame] = (table, features)
    return frames


def get_train_data(frames, labels):
    """Признаки и ответы размеченных сечений."""
    parts = []
    for frame, group in labels.groupby('frame'):
        features = frames[frame][1]
        rows = group[group.row.isin(features.index)]
        part = features.loc[rows.row, FEATURES].copy()
        part['frame'] = frame
        part['y'] = rows.y.values
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def fit(data):
    """Стандартизация и логистическая регрессия с L2-штрафом."""
    mean = data[FEATURES].mean()
    std = data[FEATURES].std(ddof=0)
    model = LogisticRegression(class_weight='balanced')
    model.fit((data[FEATURES] - mean) / std, data.y)
    return {'features': FEATURES, 'coef': list(model.coef_[0]),
            'intercept': float(model.intercept_[0]),
            'mean': list(mean), 'std': list(std)}


def compare_manual(folder, frame, table):
    """Медиана, KS и Вассерштейн против ручных замеров кадра."""
    manual = pd.read_csv(os.path.join(folder, MANUAL[frame])).Length.values
    auto = table[table.keep].dj.values
    return '  медиана %.1f (вручную %.1f)  KS p=%.2f  W=%.1f нм' % (
        np.median(auto), np.median(manual),
        stats.ks_2samp(auto, manual).pvalue,
        stats.wasserstein_distance(auto, manual))


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'data'
    label_file = sys.argv[2] if len(sys.argv) > 2 else 'sem_clf/labels.csv'
    labels = load_labels(label_file)
    frames = collect(folder, labels)
    data = get_train_data(frames, labels)
    print('\nпроверка: модель учится без кадра, на котором проверяется')
    y_all, pred_all = [], []
    for frame in sorted(frames):
        model = fit(data[data.frame != frame])
        test = data[data.frame == frame]
        pred = (get_probability(model, test) >= 0.5).astype(int)
        y_all += list(test.y)
        pred_all += list(pred)
        line = '%s  n=%3d  точность %.2f' % (
            frame, len(test), balanced_accuracy_score(test.y, pred))
        if frame in MANUAL:
            table, features = frames[frame]
            line += compare_manual(folder, frame,
                                   apply_model(table, features, model))
        print(line)
    print('все кадры: сбалансированная точность %.2f' %
          balanced_accuracy_score(y_all, pred_all))
    model = fit(data)
    print('\nитоговая модель (все метки), стандартизованные веса:')
    for name, coef in zip(FEATURES, model['coef']):
        print('  %-10s %+.3f' % (name, coef))
    print('  свободный член %+.3f' % model['intercept'])
    with open(MODEL_FILE, 'w') as file:
        json.dump(model, file, indent=2)
    print('модель сохранена:', MODEL_FILE)


if __name__ == '__main__':
    main()
