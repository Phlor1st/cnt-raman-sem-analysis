"""Признаки сечения для классификатора «тонкая трубка / нет».

Сечение - строка таблицы cnt.sem.measure_image (центр, нормаль, D2).
Признаки (все считаются по снимку, без ручных порогов):

    log_dj    - логарифм D2 по Jackman, нм;
    log_elong - логарифм вытянутости участка оси (длина / D2);
    log_m     - логарифм медиального отклика в центре сечения
                (sem_clf.medial, Pock 2005, Krissian 2000);
    log_ratio - логарифм отношения отклика толстой трубки рядом к
                своему. Толстая трубка - точка медиальной оси на
                нормали к сечению, радиус которой больше 1.5 своего,
                направление то же (до 20 градусов), а сечение лежит
                внутри неё. Если её нет, отношение равно 1;
    asym      - антисимметрия краёв |g+ - g-| / (g+ + g-), где g+ и
                g- - производные яркости внутрь на расстоянии D2/2
                по обе стороны. В центре трубки края одинаковы (0),
                у кромки толстой трубки один край намного сильнее
                (Law, Chung 2010, IEEE TMI 29(12): антисимметрия
                потока у края);
    mbl       - какая модель профиля подходит лучше: логарифм
                отношения остатка модели «тонкая трубка в центре» к
                остатку модели «край толстой трубки». Модельные
                профили - по Jackman et al. 2013 (функции из
                tests/test_sem_synth.py), подгонка a + b * модель
                (идея библиотеки модельных профилей NIST, Villarrubia
                et al. 2005, Proc. SPIE 5752). Больше 0 - похоже на
                край.

Для сечений, у которых есть толстая трубка рядом, сохраняется её
центр и диаметр D2, измеренный той же функцией measure_profile
поперёк толстой трубки.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from cnt.sem import measure_profile
from sem_clf.medial import get_gradient, get_ridge_mask
from tests.test_sem_synth import INNER_RATIO, get_probe_kernel, get_se_yield

FEATURES = ['log_ratio', 'log_dj', 'asym', 'log_elong', 'log_m', 'mbl']
SEARCH_PX = 75         # поиск толстой трубки вдоль нормали, пикс
MAX_ANGLE = np.deg2rad(20)
THICK_FACTOR = 1.5     # радиус толстой трубки больше своего в 1.5 раза
WINDOW_NM = 50.0       # профиль для mbl: +-50 нм с шагом 0.5 нм
STEP_NM = 0.5


def get_model_profile(x, center, d):
    """Профиль трубки диаметра d с осью в center по Jackman 2013."""
    signal = get_se_yield(x - center, d / 2, INNER_RATIO * d / 2)
    return np.convolve(signal, get_probe_kernel(STEP_NM), mode='same')


def normalize(profiles):
    """Профили без среднего и с единичной нормой (для подгонки)."""
    profiles = profiles - profiles.mean(axis=1, keepdims=True)
    return profiles / np.linalg.norm(profiles, axis=1, keepdims=True)


def get_library():
    """Модели: тонкая трубка в центре и край толстой трубки."""
    x = np.arange(-WINDOW_NM, WINDOW_NM + STEP_NM, STEP_NM)
    thin = []
    for d in np.arange(6, 92, 2):
        for shift in np.arange(-3, 4, 1):
            thin.append(get_model_profile(x, shift, d))
    edge = []
    for d in np.arange(40, 135, 5):
        for e in np.arange(-4, 5, 1):
            for side in (-1, 1):
                edge.append(get_model_profile(x, side * (d / 2 + e), d))
    return x, normalize(np.array(thin)), normalize(np.array(edge))


X_NM, THIN_LIB, EDGE_LIB = get_library()


def get_residual(y, library):
    """Наименьший остаток подгонки y = a + b * модель, b >= 0."""
    y = y - y.mean()
    proj = np.clip(library @ y, 0, None)
    return y @ y - proj.max() ** 2


def get_mbl(smooth, center, normal, along_half, nm_per_px):
    """Признак mbl: тонкая трубка (< 0) или край толстой (> 0)."""
    along = np.array([-normal[1], normal[0]])
    u = X_NM / nm_per_px
    lines = []
    for t in np.linspace(-along_half, along_half, 9):
        ys = center[0] + t * along[0] + u * normal[0]
        xs = center[1] + t * along[1] + u * normal[1]
        lines.append(ndi.map_coordinates(smooth, [ys, xs], order=1,
                                         mode='nearest'))
    y = np.median(lines, axis=0)
    thin = get_residual(y, THIN_LIB)
    edge = get_residual(y, EDGE_LIB)
    return np.log((thin + 1e-9) / (edge + 1e-9))


def get_asym(grad, center, normal, r):
    """Антисимметрия производных внутрь на +-r от центра."""
    plus = center + r * normal
    minus = center - r * normal
    values = []
    for point, sign in ((plus, -1), (minus, 1)):
        gy = ndi.map_coordinates(grad[0], [[point[0]], [point[1]]], order=1)
        gx = ndi.map_coordinates(grad[1], [[point[0]], [point[1]]], order=1)
        values.append(max(sign * (gy[0] * normal[0] + gx[0] * normal[1]), 0))
    return abs(values[0] - values[1]) / (values[0] + values[1] + 1e-9)


def find_thick(maps, ridge, center, normal, r_own):
    """Точка медиальной оси толстой трубки на нормали или None."""
    M, R, T = maps
    u = np.arange(-SEARCH_PX, SEARCH_PX + 0.5, 0.5)
    ys = np.round(center[0] + u * normal[0]).astype(int)
    xs = np.round(center[1] + u * normal[1]).astype(int)
    inside = (ys >= 0) & (ys < M.shape[0]) & (xs >= 0) & (xs < M.shape[1])
    u, ys, xs = u[inside], ys[inside], xs[inside]
    angle = np.arctan2(normal[0], normal[1]) % np.pi
    # разница направлений по модулю pi
    turn = np.abs((T[ys, xs] - angle + np.pi / 2) % np.pi - np.pi / 2)
    good = (ridge[ys, xs] & (turn < MAX_ANGLE)
            & (np.abs(u) < R[ys, xs] + 3)
            & (R[ys, xs] > THICK_FACTOR * r_own) & (M[ys, xs] > 0))
    if not good.any():
        return None
    j = np.where(good)[0]
    j = j[np.argmax(M[ys[j], xs[j]])]
    return ys[j], xs[j]


def get_features(img, table, nm_per_px, maps):
    """Признаки сечений таблицы measure_image (тот же индекс).

    maps - карты (M, R, T) из sem_clf.medial.get_medial_map.
    """
    M, R, T = maps
    ridge = get_ridge_mask(M, T)
    grad = get_gradient(img)
    smooth = ndi.gaussian_filter(img.astype(float), 0.7)
    rows = []
    for _, row in table.iterrows():
        center = np.array([row['cy'], row['cx']])
        normal = np.array([row['ny'], row['nx']])
        normal = normal / np.linalg.norm(normal)
        along_half = min(0.4 * row['seg_len_nm'] / nm_per_px, 15)
        r_own = row['dj'] / nm_per_px / 2
        m_own = M[int(round(center[0])), int(round(center[1]))]
        out = {'log_dj': np.log(row['dj']),
               'log_elong': np.log(row['elong']),
               'log_m': np.log(max(m_own, 0.1)),
               'asym': get_asym(grad, center, normal, r_own),
               'mbl': get_mbl(smooth, center, normal, along_half, nm_per_px),
               'log_ratio': 0.0, 'thick_y': np.nan, 'thick_x': np.nan,
               'thick_dj': np.nan}
        thick = find_thick(maps, ridge, center, normal, r_own)
        if thick is not None:
            ty, tx = thick
            ratio = M[ty, tx] / max(m_own, 1e-6)
            out['log_ratio'] = np.log(np.clip(ratio, 0.05, 20))
            angle = T[ty, tx]
            thick_normal = np.array([np.sin(angle), np.cos(angle)])
            meas = measure_profile(img, np.array([ty, tx], float),
                                   thick_normal, along_half, nm_per_px)
            out.update({'thick_y': ty, 'thick_x': tx,
                        'thick_dj': meas['dj']})
        rows.append(out)
    return pd.DataFrame(rows, index=table.index)
