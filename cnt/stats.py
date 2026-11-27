"""Статистика диаметров по образцам: сводки, бутстреп, тест КС."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def get_boot_medians(sections, rng, n_boot):
    """Иерархический бутстреп медианы диаметра.

    Сечения одного кадра не независимы, поэтому сначала с возвращением
    выбираются кадры, потом сечения внутри каждого выбранного кадра.
    """
    groups = []
    for _, group in sections.groupby('frame'):
        groups.append(group.dj.to_numpy())
    medians = np.empty(n_boot)
    for step in range(n_boot):
        picked = rng.integers(0, len(groups), len(groups))
        parts = []
        for index in picked:
            parts.append(rng.choice(groups[index], groups[index].size))
        medians[step] = np.median(np.concatenate(parts))
    return medians


def compare_samples(first, second, n_boot=5000, seed=0):
    """Разность медиан second - first и её 95 % интервал."""
    rng = np.random.default_rng(seed)
    diff = (get_boot_medians(second, rng, n_boot)
            - get_boot_medians(first, rng, n_boot))
    return {
        'delta': second.dj.median() - first.dj.median(),
        'ci_low': np.percentile(diff, 2.5),
        'ci_high': np.percentile(diff, 97.5),
        'p_thinner': (diff < 0).mean(),
        'ks_p': ks_2samp(first.dj, second.dj).pvalue,
    }


def get_q25(values):
    """Нижний квартиль."""
    return values.quantile(0.25)


def get_q75(values):
    """Верхний квартиль."""
    return values.quantile(0.75)


def summarize_diameters(kept):
    """Сводка диаметров по кадрам и по образцу целиком."""
    by_frame = kept.groupby(['sample', 'frame']).dj.agg(
        n='size', median='median', q25=get_q25, q75=get_q75).reset_index()
    total = kept.groupby('sample').dj.agg(
        n='size', median='median', q25=get_q25, q75=get_q75).reset_index()
    total['frame'] = 'всего'
    return pd.concat([by_frame, total], ignore_index=True)


def summarize_by_sample(kept):
    """Одна строка на образец: кадров, сечений, медиана и квартили."""
    return kept.groupby('sample').agg(
        frames=('frame', 'nunique'),
        n=('dj', 'size'),
        median=('dj', 'median'),
        q25=('dj', get_q25),
        q75=('dj', get_q75),
    ).reset_index()


def get_mean_sd(values):
    """Среднее и стандартное отклонение без пропусков."""
    values = values.dropna()
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return values.mean(), np.nan
    return values.mean(), values.std(ddof=1)
