"""Проверка метода Jackman на синтетических СЭМ-снимках.

Трубки известного диаметра рисуются по модели Jackman 2013 и
измеряются той же функцией measure_image, что и реальные снимки.

Модель Jackman 2013: I = delta * i (ур. 1), delta = delta_t * delta_phi
(ур. 7), зонд i = 1/2 Лоренц + 1/2 Гаусс (ур. 9), Gamma = 2 нм.
delta_t - выход вторичных электронов по толщине (ур. 5, из
Voreades 1976):
    delta_t ~ 1/(2a) * [1 - exp(-at)(1 - at) - (at)^2 E1(at)].
delta_phi ~ sec(phi) (ур. 6), для цилиндра
sec(phi) = R / sqrt(R^2 - x^2).
t(x) - путь пучка через стенки полой трубки (наше допущение, в статье
формулы нет): t = 2 sqrt(R^2 - x^2) - 2 sqrt(Ri^2 - x^2), второе
слагаемое только при |x| < Ri; Ri = 0.35 R.

Запуск из папки diplom: python3 -m tests.test_sem_synth
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import exp1

from cnt.sem import measure_image

# Поглощение вторичных электронов в углероде, нм^-1.
ALPHA = 1 / 20.0
# Ширина зонда у Jackman, нм.
GAMMA = 2.0
# Внутренний радиус в долях внешнего.
INNER_RATIO = 0.35


def get_delta_t(t, model='jackman'):
    """Выход вторичных электронов от толщины t, нм."""
    u = ALPHA * np.asarray(t, float)
    if model == 'simple':
        return 1 - np.exp(-u)
    out = np.zeros_like(u)
    positive = u > 0
    up = u[positive]
    out[positive] = (1 - np.exp(-up) * (1 - up) - up ** 2 * exp1(up)) / (
        2 * ALPHA)
    return out


def get_se_yield(r, radius, inner, model='jackman'):
    """Сигнал на расстоянии r от оси трубки."""
    r = np.abs(r)
    outer_wall = np.clip(radius ** 2 - r ** 2, 0, None)
    inner_wall = np.clip(inner ** 2 - r ** 2, 0, None)
    t = np.where(r < radius, 2 * np.sqrt(outer_wall), 0.0)
    t -= np.where(r < inner, 2 * np.sqrt(inner_wall), 0.0)
    cos_phi = np.sqrt(np.clip(radius ** 2 - r ** 2, 1e-3, None))
    sec = np.where(r < radius, radius / cos_phi, 0.0)
    sec = np.minimum(sec, 6.0)
    return get_delta_t(t, model) * sec


def get_probe_kernel(dx):
    """Ядро зонда: половина гаусса, половина лоренца, ширина GAMMA."""
    x = np.arange(-6 * GAMMA, 6 * GAMMA + dx, dx)
    sigma = GAMMA / (2 * np.sqrt(2 * np.log(2)))
    gauss = np.exp(-x ** 2 / (2 * sigma ** 2))
    gauss /= gauss.sum()
    lorentz = 1 / (x ** 2 + (GAMMA / 2) ** 2)
    lorentz /= lorentz.sum()
    return 0.5 * gauss + 0.5 * lorentz


def render_image(d_nm, px_nm, n_tubes=8, size_px=400, noise=0.08, seed=0,
                 model='jackman'):
    """Снимок size_px x size_px с прямыми трубками диаметра d_nm."""
    rng = np.random.default_rng(seed)
    fine_nm = 0.5
    up = max(1, int(round(px_nm / fine_nm)))
    n_fine = size_px * up
    yy, xx = np.mgrid[0:n_fine, 0:n_fine] * (px_nm / up)
    img = np.zeros((n_fine, n_fine))
    side = size_px * px_nm
    for _ in range(n_tubes):
        angle = rng.uniform(0, np.pi)
        center = rng.uniform(0.2 * side, 0.8 * side, 2)
        dist = ((xx - center[0]) * np.sin(angle)
                - (yy - center[1]) * np.cos(angle))
        tube = get_se_yield(dist, d_nm / 2, INNER_RATIO * d_nm / 2, model)
        img = np.maximum(img, tube)
    kernel = get_probe_kernel(px_nm / up)
    img = ndi.convolve1d(img, kernel, axis=0, mode='nearest')
    img = ndi.convolve1d(img, kernel, axis=1, mode='nearest')
    img = img.reshape(size_px, up, size_px, up).mean(axis=(1, 3))
    img = 0.2 + img / img.max()
    img += rng.normal(0, noise, img.shape)
    return 255 * np.clip(img / 1.3, 0, 1)


DIAMETERS_NM = [10, 15, 20, 30, 50]
# Шаг 1.67 нм/пикс - как на снимках 50000X.
PIXEL_NM = 1.67


def main():
    for diameter in DIAMETERS_NM:
        seed = int(diameter * 10 + PIXEL_NM * 100)
        img = render_image(diameter, PIXEL_NM, seed=seed)
        table = measure_image(img, PIXEL_NM)
        kept = table[table.keep]
        if len(kept) == 0:
            print('d =', diameter, 'нм: сечений не найдено')
            continue
        median = kept.dj.median()
        error = (median / diameter - 1) * 100
        print('d =', diameter, 'нм: найдено', len(kept), 'сечений, D2 =',
              '%.1f' % median, 'нм, ошибка', '%+.0f' % error, '%')


if __name__ == '__main__':
    main()
