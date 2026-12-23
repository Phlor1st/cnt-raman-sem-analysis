"""Испорченные снимки и спектры: программа исправляет или молчит.

Каждый случай - синтетика с известным ответом. Проверка пройдена, если
результат близок к верному или программа ничего не выдала (NaN, нет
годных сечений). Неверное число - ошибка.

Запуск: python3 -m tests.test_errors
"""
import sys

import numpy as np
from scipy import ndimage as ndi

from cnt.raman import analyze_spectrum
from cnt.sem_checks import process_image
from tests.test_sem_synth import (
    INNER_RATIO,
    get_probe_kernel,
    get_se_yield,
    render_image,
)

PX = 1.67
X = np.arange(150.0, 3300.0, 1.5)
LASER_NM = 532.0
TRUE_RATIO = 0.5


def lorentz(x, center, width, height):
    half = width / 2
    return height * half ** 2 / ((x - center) ** 2 + half ** 2)


def get_spectrum(seed=0, scale=1000.0):
    """Спектр МУНТ с I_D/I_G = TRUE_RATIO и пуассоновским шумом."""
    y = np.full(len(X), 200.0)
    for center, width, height in ((1350, 45, TRUE_RATIO), (1582, 35, 1.0),
                                  (1620, 22, 0.2), (2695, 60, 0.7),
                                  (2935, 80, 0.1)):
        y = y + lorentz(X, center, width, height * scale)
    y = y + lorentz(X, 0.0, 5.0, 0.0)
    return np.random.default_rng(seed).poisson(y).astype(float)


def spoil_spectrum(name, y):
    rng = np.random.default_rng(1)
    if name == 'выброс на D':
        y = y.copy()
        y[np.argmin(np.abs(X - 1352))] += 1500
    elif name == 'срезанный G':
        y = np.minimum(y, 800.0)
    elif name == 'гематит':
        for center, width, height in ((226, 8, 80), (293, 12, 160),
                                      (411, 14, 140), (612, 16, 50),
                                      (1322, 80, 160)):
            y = y + rng.poisson(lorentz(X, center, width, height))
    elif name == 'аморфный углерод':
        y = y + rng.poisson(200 * np.exp(-((X - 1360) / 170) ** 2)
                            + 250 * np.exp(-((X - 1545) / 90) ** 2))
    elif name == 'кривой фон':
        y = y + rng.poisson(1000 * np.exp(-((X - 2000) / 800) ** 2))
    elif name == 'пустое место':
        y = rng.poisson(np.full(len(X), 200.0)).astype(float)
    return y


def get_median(img):
    table = process_image(img, PX)
    return float(table.dj[table.keep].median()) if table.keep.any() \
        else np.nan


def render_pair(d_nm, seed, gap_nm=0.0, size=400):
    """Четыре пары одинаковых трубок вплотную."""
    rng = np.random.default_rng(seed)
    side = size * PX
    yy, xx = np.mgrid[0:2 * size, 0:2 * size] * (PX / 2)
    img = np.zeros(xx.shape)
    shift = (d_nm + gap_nm) / 2
    for _ in range(4):
        angle = rng.uniform(0, np.pi)
        cx, cy = rng.uniform(0.25 * side, 0.75 * side, 2)
        dist = (xx - cx) * np.sin(angle) - (yy - cy) * np.cos(angle)
        for offset in (-shift, shift):
            img = np.maximum(img, get_se_yield(dist - offset, d_nm / 2,
                                               INNER_RATIO * d_nm / 2))
    kernel = get_probe_kernel(PX / 2)
    for axis in (0, 1):
        img = ndi.convolve1d(img, kernel, axis=axis, mode='nearest')
    img = img.reshape(size, 2, size, 2).mean(axis=(1, 3))
    img = 0.2 + img / img.max() + rng.normal(0, 0.08, (size, size))
    return 255 * np.clip(img / 1.3, 0, 1)


def add_streaks(img):
    rng = np.random.default_rng(2)
    img = img.copy()
    for y in rng.integers(0, len(img), 12):
        img[y:y + rng.integers(2, 6)] += 40
    return np.clip(img, 0, 255)


def defocus(img, sigma_px):
    noise = np.random.default_rng(3).normal(0, 15, img.shape)
    return np.clip(ndi.gaussian_filter(img, sigma_px) + noise, 0, 255)


def main():
    failed = 0

    def check(name, value, true, tol):
        nonlocal failed
        good = np.isnan(value) or abs(value / true - 1) <= tol
        failed += not good
        text = 'не выдано' if np.isnan(value) else '%.2f' % value
        print('%-34s верно %6.2f  получено %9s  %s'
              % (name, true, text, 'да' if good else 'ОШИБКА'))

    for name in ('чистый', 'выброс на D', 'срезанный G', 'гематит',
                 'аморфный углерод', 'кривой фон', 'пустое место'):
        y = spoil_spectrum(name, get_spectrum())
        result = analyze_spectrum(X, y, LASER_NM, zero=0.0)
        check('КР ' + name, float(result['ID_IG']), TRUE_RATIO, 0.16)
    tube = render_image(30, PX, seed=5)
    check('СЭМ чистый', get_median(tube), 30, 0.1)
    check('СЭМ полосы зарядки', get_median(add_streaks(tube)), 30, 0.1)
    check('СЭМ расфокус', get_median(defocus(tube, 6)), 30, 0.1)
    for d in (20, 30):
        check('СЭМ пара %d+%d' % (d, d), get_median(render_pair(d, d)),
              d, 0.15)
    for d in (15, 20, 30):
        check('СЭМ пара %d+%d, щель 4 нм' % (d, d),
              get_median(render_pair(d, d, 4)), d, 0.15)
    check('СЭМ пустой кадр', get_median(np.full((400, 400), 90.0)), 30, 0.1)
    # Предел метода: у пары 15+15 без щели граница тоньше размытия
    # зонда, часть таких сечений проходит как одна трубка 30 нм.
    print('Предел, пара 15+15 без щели: медиана %.1f нм'
          % get_median(render_pair(15, 15)))
    return failed


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
