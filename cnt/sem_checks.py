"""Случаи, в которых сечение СЭМ измерено, но диаметр неверный.

process_image - полная обработка снимка: measure_image, классификатор
(если нужен) и проверки этого модуля:
    полосы развёртки (зарядка) - сдвиг яркости строк вычитается, если
        полоса идёт через весь кадр; сечения на коротких полосах
        отбрасываются;
    две одинаковые трубки вплотную - профиль с узкой щелью или лишним
        гребнем посередине, такое сечение отбрасывается;
    трубки толще 120 нм - ищутся отдельно на уменьшенном снимке, а
        ложные тонкие сечения внутри них отбрасываются;
    кадр не в фокусе - по спектру снимка видно, какие мелкие детали
        ещё выше шума; если они крупнее DETAIL_MAX_NM, кадр не даёт ни
        одного годного сечения.

Что взято из литературы, а какие пороги подобраны нами на синтетике и
на семи своих кадрах, - в README, раздел «Источники проверок».
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import find_peaks, peak_widths

from cnt.sem import (
    align_profiles,
    find_edges,
    get_reject_reason,
    get_segment_geometry,
    measure_image,
    measure_profile,
    sample_profiles,
    segment_ridge,
    split_skeleton,
)

SUB = 0.25               # шаг профиля, пикс
STREAK_SIGMA = 8.0       # полоса: строка ярче соседних на столько шумов
STREAK_WIN = 31          # окно по вертикали, строк
STREAK_EDGE_PX = 1.0     # край полосы резче одного пикселя
RIDGE_DIP = 0.08         # глубина каждого из двух провалов, доля высоты
NOTCH_DIP = 0.15         # глубина одной узкой щели
PAIR_REASON = 'похоже на две трубки вплотную'
NOTCH_WIDTH = 0.25       # щель уже четверти D
WIDE_MIN_NM = 120.0      # тоньше меряют measure_image и классификатор
WIDE_MAX_NM = 300.0
WIDE_SPREAD = 0.55       # разброс D вдоль широкой трубки
WIDE_HOLLOW_SPREAD = 0.05
WIDE_HOLLOW_DIP = 0.65
WIDE_SCALE = 3           # во сколько раз уменьшается снимок
# Резкие кадры 50000X дают детали 12-15 нм, размытые зондом 12 нм и
# шире - от 20 нм (tests/test_sem_checks.py).
DETAIL_MAX_NM = 19.0
DETAIL_MAX_PX = 6.0      # на малом увеличении предел задаёт пиксель


def remove_streaks(img):
    """Вычитает сдвиг яркости строк, если полоса идёт через весь кадр.

    Сдвиг строки - медиана по строке разности с вертикальной медианой.
    Трубка так сдвинуть медиану целой строки не может.
    """
    diff = img - ndi.median_filter(img, size=(STREAK_WIN, 1))
    shift = np.median(diff, axis=1)
    sigma = 1.4826 * np.median(np.abs(shift - np.median(shift)))
    # Медиана ~1500 точек шумит слабо; меньше 5 уровней - не полоса.
    bad = np.abs(shift) > max(STREAK_SIGMA * sigma, 5.0)
    if not bad.any():
        return img, 0
    clean = img.copy()
    clean[bad] -= shift[bad, None]
    return np.clip(clean, 0, 255), int(bad.sum())


def get_profile(img, row, nm_per_px, half_nm=None):
    """Средний профиль поперёк сечения над фоном и его координаты, нм."""
    center = np.array([row['cy'], row['cx']], float)
    normal = np.array([row['ny'], row['nx']], float)
    along = np.array([-normal[1], normal[0]])
    along_half = min(0.4 * row['seg_len_nm'] / nm_per_px, 15)
    half = int(np.ceil((half_nm or 120.0) / nm_per_px))
    xs = np.arange(-half, half + SUB, SUB)
    lines = sample_profiles(img, center, along, normal,
                            np.linspace(-along_half, along_half, 15), xs)
    lines = align_profiles(lines, SUB)
    y = ndi.gaussian_filter1d(np.median(lines, 0), 0.8 / SUB)
    return xs, y - np.percentile(y, 10)


def get_detail_size(img, nm_per_px, size=512):
    """Наименьший период деталей выше шума, нм.

    Средний по блокам спектр мощности сравнивается с уровнем шума на
    самых высоких частотах; берётся первая частота, где сигнал меньше
    трёх уровней шума.
    """
    size = min(size, *img.shape)
    window = np.hanning(size)
    window = window[:, None] * window[None]
    power = 0.0
    count = 0
    for y in range(0, img.shape[0] - size + 1, size // 2):
        for x in range(0, img.shape[1] - size + 1, size // 2):
            part = img[y:y + size, x:x + size]
            part = (part - part.mean()) * window
            power = power + np.abs(np.fft.rfft2(part)) ** 2
            count += 1
    freq = np.hypot(np.fft.fftfreq(size)[:, None],
                    np.fft.rfftfreq(size)[None])
    bins = (freq * 200).astype(int).ravel()
    mean = (np.bincount(bins, (power / count).ravel())
            / np.maximum(np.bincount(bins), 1))[:100]
    centers = (np.arange(len(mean)) + 0.5) / 200
    noise = np.median(mean[centers > 0.42])
    weak = np.nonzero((mean < 3 * noise) & (centers > 0.02))[0]
    if len(weak) == 0:
        return 2 * nm_per_px
    return float(nm_per_px / centers[weak[0]])


def is_pair(img, row, nm_per_px):
    """Похоже ли сечение на две трубки вплотную, измеренные как одна.

    Признаки, которых у одной трубки нет:
        узкая щель - тёмная линия уже NOTCH_WIDTH от D;
        два и больше провала - яркие края соседних трубок сошлись в
            месте касания, и между краями появился ещё один гребень.
    У полой трубки провал один и широкий, у обычной вершина одна.
    """
    _, y = get_profile(img, row, nm_per_px, max(120.0, 1.5 * row['dj']))
    edges = find_edges(y, SUB)
    if edges is None or edges[3] - edges[2] < 12:
        return False
    part = y[edges[2]:edges[3] + 1]
    size = len(part) - 1
    dips, info = find_peaks(-part, prominence=RIDGE_DIP * part.max())
    inside = (dips > 0.12 * size) & (dips < 0.88 * size)
    dips = dips[inside]
    depth = info['prominences'][inside] / part.max()
    if len(dips) >= 2:
        return True
    if len(dips) == 0 or depth[0] < NOTCH_DIP:
        return False
    width = peak_widths(-part, dips, rel_height=0.5)[0][0]
    return bool(0.25 * size < dips[0] < 0.75 * size
                and width < NOTCH_WIDTH * size)


def reject_pairs(img, nm_per_px, table):
    """Отбрасывает сечения, похожие на две трубки вплотную.

    Делить их на две трубки нельзя: на реальных снимках так же выглядит
    часть одиночных трубок с полосой вдоль оси.
    """
    table = table.copy()
    for i, row in table[table.keep].iterrows():
        if is_pair(img, row, nm_per_px):
            table.loc[i, 'keep'] = False
            table.loc[i, 'reason'] = PAIR_REASON
    return table


def reject_thick_pairs(table, nm_per_px):
    """Отбрасывает «толстые» трубки классификатора на месте пар."""
    table = table.copy()
    pairs = table[table.reason == PAIR_REASON]
    for i, row in table[table.keep & (table.kind == 'толстая')].iterrows():
        shift = np.hypot(pairs.cy - row['cy'], pairs.cx - row['cx'])
        if (shift * nm_per_px < 0.5 * row['dj']).any():
            table.loc[i, 'keep'] = False
            table.loc[i, 'reason'] = PAIR_REASON
    return table


def add_rows(table, rows):
    """Добавляет строки в конец таблицы (номера прежних не меняются)."""
    if not rows:
        return table
    return pd.concat([table, pd.DataFrame(rows)], ignore_index=True)


def is_streak(img, row):
    """Сечение на короткой горизонтальной полосе развёртки.

    У полосы яркость меняется скачком между соседними строками, край
    трубки размыт зондом на 2-3 строки.
    """
    if abs(row['ny']) < 0.985:
        return False
    y0, x0 = int(round(row['cy'])), int(round(row['cx']))
    part = img[max(y0 - 12, 0):y0 + 13, max(x0 - 15, 0):x0 + 16]
    line = np.median(part, axis=1)
    step = np.diff(line)
    if len(step) < 6:
        return False
    height = np.ptp(line)
    up, down = step.max(), -step.min()
    return min(up, down) * STREAK_EDGE_PX > 0.75 * height


def find_wide(img, nm_per_px, elong_min):
    """Трубки толще WIDE_MIN_NM: таблица сечений как у measure_image."""
    small = ndi.gaussian_filter(img, WIDE_SCALE / 2)
    small = small[::WIDE_SCALE, ::WIDE_SCALE]
    step = nm_per_px * WIDE_SCALE
    _, skel, _ = segment_ridge(small, step, d_min_nm=WIDE_MIN_NM,
                               d_max_nm=WIDE_MAX_NM)
    rows = []
    for coords in split_skeleton(skel, min_len=20):
        center, normal, along_half = get_segment_geometry(coords)
        row = measure_profile(small, center, normal, min(along_half, 30),
                              step, half_len_nm=1.5 * WIDE_MAX_NM)
        row.update({'seg_len_nm': len(coords) * step,
                    'cy': center[0], 'cx': center[1],
                    'ny': normal[0], 'nx': normal[1], 'focus': 1.0})
        row['elong'] = row['seg_len_nm'] / row['dj']
        # Полая толстая трубка даёт глубокий провал, но её края идут
        # строго параллельно; у двух далёких трубок ширина гуляет.
        hollow = (row['spread'] < WIDE_HOLLOW_SPREAD
                  and row['dip'] < WIDE_HOLLOW_DIP
                  and row['elong'] >= max(elong_min, 2.5))
        checked = dict(row, dip=0.0) if hollow else row
        if (get_reject_reason(checked, elong_min, WIDE_MAX_NM)
                or row['dj'] < WIDE_MIN_NM or row['spread'] > WIDE_SPREAD
                or is_pair(small, row, step)):
            continue
        row.update({'reason': '', 'keep': True, 'kind': 'толще 120 нм',
                    'cy': center[0] * WIDE_SCALE,
                    'cx': center[1] * WIDE_SCALE})
        rows.append(row)
    return rows


def replace_inside_wide(table, wide, nm_per_px):
    """Отбрасывает сечения внутри широких трубок, добавляет сами трубки."""
    table = table.copy()
    for tube in wide:
        dy, dx = table.cy - tube['cy'], table.cx - tube['cx']
        across = np.abs(dy * tube['ny'] + dx * tube['nx']) * nm_per_px
        along = np.abs(dx * tube['ny'] - dy * tube['nx']) * nm_per_px
        same = np.abs(table.ny * tube['ny'] + table.nx * tube['nx']) > 0.9
        inside = (table.keep & same & (across < 0.55 * tube['dj'])
                  & (along < 0.5 * tube['seg_len_nm'] + tube['dj']))
        table.loc[inside, 'keep'] = False
        table.loc[inside, 'reason'] = 'внутри трубки толще 120 нм'
    return add_rows(table, wide)


def process_image(img, nm_per_px, elong_min=2.0, classify=None):
    """Полная обработка снимка, таблица как у measure_image.

    classify - функция (img, nm_per_px, table) -> table, обычно
    sem_clf.apply.classify_table, или None. Столбец kind - откуда
    взялось сечение.
    """
    img, _ = remove_streaks(img)
    table = measure_image(img, nm_per_px, elong_min=elong_min)
    if table.empty:
        return table
    table['kind'] = ''
    for i, row in table[table.keep].iterrows():
        if is_streak(img, row):
            table.loc[i, ['keep', 'reason']] = [False, 'полоса развёртки']
    detail = get_detail_size(img, nm_per_px)
    table.attrs['detail_nm'] = detail
    if detail > max(DETAIL_MAX_NM, DETAIL_MAX_PX * nm_per_px):
        table.loc[table.keep, 'reason'] = 'кадр не в фокусе или зашумлён'
        table['keep'] = False
        return table
    # Пары отбрасываются до классификатора: он принимает их за толстую.
    table = reject_pairs(img, nm_per_px, table)
    if classify is not None:
        table = classify(img, nm_per_px, table)
        table = reject_thick_pairs(table, nm_per_px)
    table = replace_inside_wide(table, find_wide(img, nm_per_px, elong_min),
                                nm_per_px)
    return table
