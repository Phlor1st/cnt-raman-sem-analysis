"""Обработка СЭМ-снимков трубок.

Масштаб читается из метаданных, оси трубок находятся фильтром Сато,
поперёк каждой оси снимается усреднённый профиль яркости, диаметр
считается по Jackman 2013 (между точками максимального наклона).
"""
import re

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage import filters, measure, morphology

UNITS_NM = {'nm': 1, 'µm': 1e3, 'um': 1e3, 'mm': 1e6}

# Отбраковка сечений по качеству (подобрано на 13135, 13140 и синтетике,
# см. методичку). Пороги общие для всех снимков, без подстройки под кадр.
ELONG_MIN = 2.0      # прямой участок оси длиннее 2 диаметров
DIP_MAX = 0.20       # провал внутри трубки, доля высоты: две трубки рядом,
DIP_OFFSET = 0.10    # если провал не посередине (посередине - полый канал)
SPREAD_MAX = 1.0     # (Q75 - Q25) / медиана D2 по 15 профилям вдоль оси
FOCUS_MIN = 0.60     # локальная резкость, доля от медианы по кадру
D_MAX_NM = 80.0      # верхняя граница фильтра Сато, толще - не меряем
# Столбцы пустой таблицы, когда на снимке ничего не найдено.
EMPTY_COLUMNS = (
    'fwhm', 'dj', 'dip', 'dip_offset', 'spread', 'inside', 'seg_len_nm', 'cy',
    'cx', 'ny', 'nx', 'focus', 'elong', 'reason', 'keep')
# Тег TIFF, в который SM-50 пишет параметры съёмки текстом.
SEM_TAG = 34682


def read_sem(path):
    """Читает снимок SM-50: кадр без инфо-панели, нм/пикс, метаданные.

    HFW - ширина кадра, ResolutionX/Y - размер кадра без инфо-панели.
    """
    image = Image.open(path)
    text = str(image.tag_v2.get(SEM_TAG, ''))
    meta = dict(re.findall(r'^\s*(\w+)=(.*?)\s*$', text, flags=re.M))
    hfw = meta.get('HFW', '')
    match = re.match(r'([\d.]+)\s*(nm|µm|um|mm)', hfw)
    if not match:
        raise ValueError('нет HFW в метаданных: ' + repr(hfw))
    hfw_nm = float(match.group(1)) * UNITS_NM[match.group(2)]
    width = int(meta.get('ResolutionX', image.size[0]))
    height = int(meta.get('ResolutionY', image.size[1]))
    # Часть снимков сохранена в цвете с одинаковыми каналами.
    if image.mode != 'L' and len(image.getbands()) > 1:
        image = image.convert('L')
    img = np.asarray(image, dtype=float)[:height, :width]
    return img, hfw_nm / width, meta


def count_neighbours(skel):
    """Число соседей у каждого пикселя скелета."""
    kernel = np.ones((3, 3), int)
    return ndi.convolve(skel.astype(int), kernel, mode='constant') - 1


def remove_short(mask, min_len):
    """Убирает объекты с коротким скелетом.

    Отбор по длине скелета, а не по площади, иначе теряются тонкие
    трубки.
    """
    skel = morphology.skeletonize(mask)
    labels = measure.label(mask)
    lengths = ndi.sum(skel, labels, index=np.arange(labels.max() + 1))
    keep = lengths >= min_len
    keep[0] = False
    return keep[labels]


def segment_ridge(img, nm_per_px, d_min_nm=8.0, d_max_nm=80.0, q=0.80,
                  min_len=15):
    """Маска и скелет трубок по фильтру Сато (Sato 1998).

    Фильтр откликается на яркие вытянутые структуры шириной
    d_min..d_max, порог - верхние 20 % отклика. Маска нужна только чтобы
    найти оси трубок, диаметр по ней не меряется.
    """
    sigma_min = max(1.0, d_min_nm / nm_per_px / 2 / np.sqrt(3))
    sigma_max = max(sigma_min + 1, d_max_nm / nm_per_px / 2 / np.sqrt(3))
    sigmas = np.geomspace(sigma_min, sigma_max, 5)
    ridge = filters.sato(img, sigmas=sigmas, black_ridges=False)
    mask = ridge > np.quantile(ridge, q)
    mask = morphology.opening(mask, morphology.disk(1))
    mask = remove_short(mask, min_len)
    return mask, morphology.skeletonize(mask), ridge


def split_skeleton(skel, min_len=15):
    """Ветви скелета между узлами и концами (массивы координат)."""
    branches = skel & (count_neighbours(skel) <= 2)
    labels = measure.label(branches, connectivity=2)
    segments = []
    for region in measure.regionprops(labels):
        if region.area >= min_len:
            segments.append(region.coords.astype(float))
    return segments


def get_segment_geometry(coords):
    """Центр, нормаль к оси и полудлина прямого участка, пикс."""
    center = coords.mean(0)
    _, _, vt = np.linalg.svd(coords - center, full_matrices=False)
    tangent = vt[0]
    proj = (coords - center) @ tangent
    normal = np.array([-tangent[1], tangent[0]])
    return center, normal, 0.4 * (proj.max() - proj.min())


def sample_profiles(img, center, along, across, shifts, xs):
    """Профили яркости поперёк трубки в нескольких точках вдоль неё."""
    profiles = []
    for shift in shifts:
        points = center + shift * along + xs[:, None] * across
        profiles.append(ndi.map_coordinates(img, points.T, order=1,
                                            mode='nearest'))
    return np.array(profiles)


def align_profiles(profiles, sub):
    """Сдвигает профили к медианному по максимуму корреляции.

    Так компенсируется дрожание строк развёртки.
    """
    ref = np.median(profiles, axis=0)
    ref = ref - ref.mean()
    max_shift = int(round(3 / sub))
    aligned = []
    for profile in profiles:
        centered = profile - profile.mean()
        corr = []
        for shift in range(-max_shift, max_shift + 1):
            corr.append(np.dot(ref, np.roll(centered, shift)))
        best = int(np.argmax(corr)) - max_shift
        aligned.append(np.roll(profile, best))
    return np.array(aligned)


def find_edges(y, sub):
    """Края трубки на профиле y (профиль уже над фоном).

    Трубка - связная область выше полувысоты около центра (центра, а не
    максимума: на большом увеличении максимум яркости на кромке).
    left, right - края на полувысоте (FWHM); left_j, right_j - точки
    максимального наклона на внешних фронтах, то есть нули второй
    производной (Jackman 2013, ур. 1), между ними диаметр D2.
    """
    mid = len(y) // 2
    w0 = int(2 / sub)
    half = 0.5 * y[mid - w0:mid + w0 + 1].max()
    labels, _ = ndi.label(y > half)
    ids = set(labels[mid - w0:mid + w0 + 1]) - {0}
    if not ids:
        return None
    inside = np.nonzero(np.isin(labels, list(ids)))[0]
    left = inside[0]
    right = inside[-1]
    if left == 0 or right == len(y) - 1:
        return None
    fwhm = (right - left) * sub
    grad = np.gradient(y, sub)
    window = max(2, int(round(0.5 * fwhm / sub)))
    start = max(1, left - window)
    left_j = start + int(np.argmax(grad[start:left + window]))
    start = max(left + 1, right - window)
    stop = min(len(grad) - 1, right + window)
    right_j = start + int(np.argmin(grad[start:stop]))
    return left, right, left_j, right_j, grad


def get_dip(y, left_j, right_j):
    """Самый глубокий провал между краями трубки: глубина и смещение.

    Глубина - доля высоты профиля, смещение - расстояние от провала до
    середины трубки в долях диаметра. Полая трубка с яркими стенками
    даёт провал ровно посередине (смещение ~0), две трубки рядом -
    провал там, где они касаются, обычно не посередине.
    """
    part = y[left_j:right_j + 1]
    if len(part) < 3 or part.max() <= 0:
        return 0.0, 0.0
    dip = 0.0
    where = (len(part) - 1) / 2
    for i in range(1, len(part) - 1):
        depth = min(part[:i].max(), part[i + 1:].max()) - part[i]
        if depth > dip:
            dip = depth
            where = i
    offset = abs(where - (len(part) - 1) / 2) / (len(part) - 1)
    return dip / part.max(), offset


def get_spread(aligned, sub, nm_per_px):
    """Разброс D2 по отдельным профилям вдоль оси: (Q75 - Q25) / медиана.

    У ровной трубки все профили дают один диаметр. Большой разброс -
    пересечение, развилка, конец трубки или шум.
    """
    diameters = []
    for profile in aligned:
        y = ndi.gaussian_filter1d(profile, 0.8 / sub)
        edges = find_edges(y - np.percentile(y, 10), sub)
        if edges is not None and edges[3] > edges[2]:
            diameters.append((edges[3] - edges[2]) * sub * nm_per_px)
    if len(diameters) < len(aligned) // 2:
        return np.nan
    q25, q50, q75 = np.percentile(diameters, [25, 50, 75])
    return (q75 - q25) / q50


def get_focus_map(img, nm_per_px, window_nm=40.0):
    """Локальная резкость (Tenengrad), в долях медианы по кадру.

    Квадрат градиента яркости, усреднённый по окну ~window_nm. На
    размытых участках (трубка не в фокусе) градиенты слабее.
    """
    smooth = ndi.gaussian_filter(img, 1.0)
    grad2 = ndi.sobel(smooth, 0) ** 2 + ndi.sobel(smooth, 1) ** 2
    focus = ndi.gaussian_filter(grad2, window_nm / nm_per_px)
    return focus / max(np.median(focus), 1e-9)


def is_inside(shape, center, normal, along_half, half_width):
    """Лежит ли прямоугольник замера (по оси и поперёк) внутри кадра."""
    along = np.array([-normal[1], normal[0]])
    for a in (-along_half, along_half):
        for b in (-half_width, half_width):
            y, x = center + a * along + b * normal
            if y < 0 or x < 0 or y > shape[0] - 1 or x > shape[1] - 1:
                return False
    return True


def measure_profile(img, center, normal, along_half, nm_per_px,
                    half_len_nm=120.0, n_samples=15, sub=0.25):
    """Диаметр трубки по профилю поперёк оси и признаки качества.

    n_samples профилей вдоль участка оси выравниваются, усредняются
    медианой и сглаживаются; фон - 10-й перцентиль профиля.
    Возвращает словарь: fwhm и dj (D2 по Jackman), нм; dip - провал
    внутри трубки; spread - разброс D2 вдоль оси; inside - замер
    целиком в кадре.
    """
    out = {'fwhm': np.nan, 'dj': np.nan, 'dip': np.nan, 'dip_offset': np.nan,
           'spread': np.nan, 'inside': False}
    center = np.asarray(center, float)
    normal = np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    along = np.array([-normal[1], normal[0]])
    half = int(np.ceil(half_len_nm / nm_per_px))
    xs = np.arange(-half, half + sub, sub)
    shifts = np.linspace(-along_half, along_half, n_samples)
    profiles = sample_profiles(img, center, along, normal, shifts, xs)
    aligned = align_profiles(profiles, sub)
    profile = ndi.gaussian_filter1d(np.median(aligned, 0), 0.8 / sub)
    y = profile - np.percentile(profile, 10)
    mid = len(xs) // 2
    w0 = int(2 / sub)
    if y[mid - w0:mid + w0 + 1].max() <= 0:
        return out
    edges = find_edges(y, sub)
    if edges is None:
        return out
    left, right, left_j, right_j, _ = edges
    out['fwhm'] = (right - left) * sub * nm_per_px
    if right_j <= left_j:
        return out
    out['dj'] = (right_j - left_j) * sub * nm_per_px
    out['dip'], out['dip_offset'] = get_dip(y, left_j, right_j)
    out['spread'] = get_spread(aligned, sub, nm_per_px)
    half_width = max(abs(left_j - mid), abs(right_j - mid)) * sub
    out['inside'] = is_inside(img.shape, center, normal, along_half,
                              half_width + 2)
    return out


def get_reject_reason(row, elong_min, d_max_nm):
    """Почему сечение не учитывается; пустая строка - сечение годное."""
    if np.isnan(row['dj']):
        return 'нет краёв'
    if not row['inside']:
        return 'край кадра'
    if row['elong'] < elong_min:
        return 'короткий участок'
    if row['dj'] > d_max_nm:
        return 'толще диапазона'
    if row['dip'] > DIP_MAX and row['dip_offset'] > DIP_OFFSET:
        return 'две трубки'
    if not row['spread'] <= SPREAD_MAX:
        return 'неровный профиль'
    if row['focus'] < FOCUS_MIN:
        return 'размыто'
    return ''


def measure_image(img, nm_per_px, elong_min=ELONG_MIN, d_max_nm=D_MAX_NM,
                  return_segments=False):
    """Диаметры трубок на снимке: таблица по сечениям.

    Оси трубок (Сато) -> прямые участки скелета -> профиль поперёк ->
    D2 по Jackman -> отбраковка по качеству (get_reject_reason).
    Столбец reason - причина отбраковки, keep - сечение годное.
    """
    _, skel, _ = segment_ridge(img, nm_per_px, d_max_nm=d_max_nm)
    focus_map = get_focus_map(img, nm_per_px)
    rows = []
    segments = []
    for coords in split_skeleton(skel, min_len=20):
        center, normal, along_half = get_segment_geometry(coords)
        row = measure_profile(img, center, normal,
                              along_half=min(along_half, 15),
                              nm_per_px=nm_per_px)
        iy = int(round(center[0]))
        ix = int(round(center[1]))
        row.update({'seg_len_nm': len(coords) * nm_per_px,
                    'cy': center[0], 'cx': center[1],
                    'ny': normal[0], 'nx': normal[1],
                    'focus': focus_map[iy, ix]})
        rows.append(row)
        along = np.array([normal[1], -normal[0]])
        order = np.argsort((coords - center) @ along)
        segments.append(coords[order])
    if not rows:   # на снимке нет ни одного участка оси
        table = pd.DataFrame(columns=list(EMPTY_COLUMNS))
        table['keep'] = table['keep'].astype(bool)
        return (table, segments) if return_segments else table
    table = pd.DataFrame(rows)
    table['elong'] = table.seg_len_nm / table.dj
    reasons = []
    for _, row in table.iterrows():
        reasons.append(get_reject_reason(row, elong_min, d_max_nm))
    table['reason'] = reasons
    table['keep'] = table.reason == ''
    if return_segments:
        return table, segments
    return table
