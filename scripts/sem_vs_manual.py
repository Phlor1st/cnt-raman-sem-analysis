"""Ручной эталон (отрезки поперёк трубок в Fiji) против программы
на тех же трубках.

Профиль снимается вдоль ручного отрезка, но окно в 1.5 раза длиннее
отрезка, чтобы программа сама нашла края.
Запуск из папки diplom:
    python3 -m scripts.sem_vs_manual <снимок.tiff> <Results.csv из Fiji>
        <папка с .roi> [папка вывода]
Выход: <кадр>_compare.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import roifile
from scipy import ndimage as ndi

from cnt.sem import find_edges, read_sem

# Сетка 8 x 5 точек, по которой снимали эталон.
GRID_X = 8
GRID_Y = 5
N_SAMPLES = 15
ALONG_PX = 8.0
SUB = 0.25


def read_segments(folder):
    """Отрезки из .roi: x1, y1, x2, y2 в пикселях."""
    segments = []
    for path in sorted(glob.glob(os.path.join(folder, '*.roi'))):
        roi = roifile.ImagejRoi.fromfile(path)
        segments.append((roi.x1, roi.y1, roi.x2, roi.y2))
    return np.array(segments, float)


def match_segments(manual, segments, px):
    """Порядок отрезков ROI, совпадающий со строками Results.

    Если в Results есть X, Y - по центру отрезка, иначе по длине и углу.
    """
    mid_x = (segments[:, 0] + segments[:, 2]) / 2 * px
    mid_y = (segments[:, 1] + segments[:, 3]) / 2 * px
    order = []
    if 'X' in manual:
        for x, y in zip(manual.X, manual.Y):
            order.append(int(np.argmin(np.hypot(mid_x - x, mid_y - y))))
        return order
    dx = segments[:, 2] - segments[:, 0]
    dy = segments[:, 3] - segments[:, 1]
    lengths = np.hypot(dx, dy) * px
    angles = np.degrees(np.arctan2(-dy, dx))
    for length, angle in zip(manual.Length, manual.Angle):
        angle_diff = np.abs((angles - angle + 180) % 360 - 180)
        score = np.abs(lengths - length) + 0.05 * angle_diff
        order.append(int(np.argmin(score)))
    if len(set(order)) != len(order):
        sys.exit('неоднозначное сопоставление ROI и строк Results')
    manual['X'] = mid_x[order]
    manual['Y'] = mid_y[order]
    return order


def add_grid_points(manual, img, px):
    """Номер ближайшей точки сетки и расстояние до неё, нм."""
    width_nm = img.shape[1] * px
    height_nm = img.shape[0] * px
    grid_x = (np.arange(GRID_X) + 0.5) * width_nm / GRID_X
    grid_y = (np.arange(GRID_Y) + 0.5) * height_nm / GRID_Y
    points = np.array([(x, y) for y in grid_y for x in grid_x])
    dist = np.hypot(points[None, :, 0] - manual.X.to_numpy()[:, None],
                    points[None, :, 1] - manual.Y.to_numpy()[:, None])
    manual['grid_pt'] = dist.argmin(1) + 1
    manual['dist_nm'] = dist.min(1).round(0)


def measure_along_segment(img, px, x1, y1, x2, y2):
    """FWHM и D2 (нм) по профилю вдоль ручного отрезка.

    Центр - середина отрезка, окно +-(1.5 L + 15 нм), усредняются 15
    параллельных профилей вдоль оси трубки (+-8 пикс), без выравнивания.
    """
    center = np.array([(y1 + y2) / 2, (x1 + x2) / 2])
    vector = np.array([y2 - y1, x2 - x1])
    length = np.hypot(*vector)
    across = vector / length
    along = np.array([-across[1], across[0]])
    half = int(np.ceil(1.5 * length + 15 / px))
    xs = np.arange(-half, half + SUB, SUB)
    profiles = []
    for shift in np.linspace(-ALONG_PX, ALONG_PX, N_SAMPLES):
        points = (center + shift * along)[None, :] + xs[:, None] * across
        profiles.append(ndi.map_coordinates(img, points.T, order=1,
                                            mode='nearest'))
    profile = ndi.gaussian_filter1d(np.median(profiles, 0), 0.8 / SUB)
    edges = find_edges(profile - np.percentile(profile, 10), SUB)
    if edges is None:
        return np.nan, np.nan
    left, right, left_j, right_j, _ = edges
    fwhm = (right - left) * SUB * px
    if right_j > left_j:
        return fwhm, (right_j - left_j) * SUB * px
    return fwhm, np.nan


def print_agreement(manual):
    """Смещение, средняя ошибка и корреляция с ручным замером."""
    for key in ['auto_fwhm', 'auto_jackman']:
        diff = (manual[key] - manual.Length).dropna()
        reference = manual.Length[diff.index]
        relative = diff / reference * 100
        corr = np.corrcoef(reference, manual[key][diff.index])[0, 1]
        print(key + ': n =', len(diff), ', средняя разность',
              round(diff.mean(), 1), 'нм (медиана', round(diff.median(), 1),
              '), MAE', round(diff.abs().mean(), 1), 'нм, отн. медиана',
              round(relative.median()), '%, r =', round(corr, 2))
    quartiles = manual.Length.quantile([0.25, 0.75]).to_numpy()
    print('ручной: медиана', manual.Length.median(), ', IQR', quartiles)


def main():
    path = sys.argv[1]
    manual = pd.read_csv(sys.argv[2])
    segments = read_segments(sys.argv[3])
    out = sys.argv[4] if len(sys.argv) > 4 else 'report/ref'
    os.makedirs(out, exist_ok=True)
    frame = os.path.basename(path).rsplit('.', 1)[0].split('_')[-1]

    img, px, _ = read_sem(path)
    order = match_segments(manual, segments, px)
    segments = segments[order]
    add_grid_points(manual, img, px)
    fwhms = []
    diameters = []
    for x1, y1, x2, y2 in segments:
        fwhm, dj = measure_along_segment(img, px, x1, y1, x2, y2)
        fwhms.append(fwhm)
        diameters.append(dj)
    manual['auto_fwhm'] = fwhms
    manual['auto_jackman'] = diameters
    manual.to_csv(os.path.join(out, frame + '_compare.csv'), index=False)
    pd.set_option('display.width', 200)
    columns = ['grid_pt', 'dist_nm', 'Angle', 'Length', 'auto_fwhm',
               'auto_jackman']
    print(manual[columns].round(1).to_string())
    print_agreement(manual)


if __name__ == '__main__':
    main()
