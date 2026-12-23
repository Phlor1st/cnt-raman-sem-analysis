"""Медиальный отклик по паре краёв трубки (offset medialness).

Для точки x, направления нормали n и радиуса r берутся производные
яркости вдоль n в двух точках x + r*n и x - r*n. У трубки радиуса r
с центром в x на одной стороне яркость растёт к центру, на другой
падает, и обе производные направлены внутрь. Отклик - меньшая из
двух сторон (Pock et al. 2005, «A multiscale medialness function
for robust centerline extraction», Proc. CVWW), поэтому одиночный край
отклика не даёт. Отклик усредняется по трём точкам вдоль оси на
длине r (Krissian et al. 2000, CVIU 80(2), 130-171: offset
medialness). Максимум ищется по направлениям и радиусам; в каждой
точке запоминаются отклик M, радиус R (пикс) и направление нормали T.

Медиальная ось - локальные максимумы M поперёк трубки (Pizer et al.
1998, IJCV 30(2), 81-107: cores).
"""
import numpy as np
from scipy import ndimage as ndi

N_ANGLES = 16          # направлений нормали на полуокружности
R_MIN_NM = 4.0         # радиусы пары краёв: от 4 до 60 нм,
R_MAX_NM = 60.0        # то есть трубки диаметром до 120 нм
R_STEP_NM = 2.0
N_ALONG = 3            # точек вдоль оси для усреднения
ALONG = 0.5            # полудлина усреднения вдоль оси, доли r


def get_gradient(img):
    """Градиент сглаженного снимка (Гаусс 1 пикс, Собель)."""
    smooth = ndi.gaussian_filter(img.astype(float), 1.0)
    return ndi.sobel(smooth, 0) / 8, ndi.sobel(smooth, 1) / 8


def get_medial_map(img, nm_per_px):
    """Карты M, R, T медиального отклика по всему снимку."""
    grad_y, grad_x = get_gradient(img)
    radii = np.arange(R_MIN_NM, R_MAX_NM + R_STEP_NM, R_STEP_NM) / nm_per_px
    best = np.zeros(img.shape)
    best_r = np.zeros(img.shape)
    best_t = np.zeros(img.shape)
    for angle in np.arange(N_ANGLES) * np.pi / N_ANGLES:
        ny, nx = np.sin(angle), np.cos(angle)
        ty, tx = nx, -ny
        # производная вдоль нормали
        deriv = grad_y * ny + grad_x * nx
        for r in radii:
            total = np.zeros(img.shape)
            for s in np.linspace(-ALONG * r, ALONG * r, N_ALONG):
                shift_plus = (-(r * ny + s * ty), -(r * nx + s * tx))
                plus = ndi.shift(deriv, shift_plus, order=1,
                                 mode='nearest')
                minus = ndi.shift(deriv, (r * ny - s * ty, r * nx - s * tx),
                                  order=1, mode='nearest')
                # край на +r: яркость вдоль n падает (производная < 0),
                # край на -r: яркость вдоль n растёт (производная > 0)
                total += np.minimum(-plus, minus)
            response = total / N_ALONG
            better = response > best
            best[better] = response[better]
            best_r[better] = r
            best_t[better] = angle
    return best, best_r, best_t


def get_ridge_mask(M, T):
    """Медиальная ось: точки, где M не меньше соседей по нормали."""
    ny, nx = np.sin(T), np.cos(T)
    yy, xx = np.mgrid[:M.shape[0], :M.shape[1]].astype(float)
    ahead = ndi.map_coordinates(M, [yy + ny, xx + nx], order=1)
    behind = ndi.map_coordinates(M, [yy - ny, xx - nx], order=1)
    return (M >= ahead) & (M >= behind) & (M > 0)
