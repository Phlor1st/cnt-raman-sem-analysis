"""Проверка поиска нуля по лазерной линии.

Синтетическая линия - гаусс FWHM 5-9 см^-1, шаг 1.03 см^-1, сдвиг
-3...+5 см^-1, пуассоновский шум как в данных 02.11.2026.
Запуск из папки diplom: python3 -m tests.test_zero
"""
import numpy as np

from cnt.raman import calibrate_zero

N_TRIALS = 300


def main():
    rng = np.random.default_rng(2)
    x = -14.669 + 1.0338 * np.arange(60)
    for shape in ['lorentz', 'gauss']:
        errors = []
        for _ in range(N_TRIALS):
            shift = rng.uniform(-3, 5)
            width = rng.uniform(5, 9)
            amp = rng.uniform(300, 1200)
            y = amp * np.exp(-4 * np.log(2) * (x - shift) ** 2 / width ** 2)
            y = rng.poisson(y + 10).astype(float)
            errors.append(calibrate_zero(x, y, shape)['x0'] - shift)
        errors = np.array(errors)
        print(shape + ': смещение', '%+.3f' % errors.mean(), ', SD',
              '%.3f' % errors.std(), ', макс |ошибка|',
              '%.3f' % np.abs(errors).max(), 'см⁻¹')
    print('нет линии ->', calibrate_zero(np.arange(800.0, 3200.0),
                                         np.ones(2400)))


if __name__ == '__main__':
    main()
