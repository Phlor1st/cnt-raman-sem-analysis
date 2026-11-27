"""Проверка обработки КР на синтетических спектрах МУНТ.

Спектры строятся при разных лазерах.

Истинные параметры известны, поэтому считается ошибка восстановления
положения D, I_D/I_G и I_2D/I_D.
Параметры синтетики взяты из литературы, где она есть:
FWHM D 40-60, G 30-45, D' 25-40, D3 (около 1475) 45-110, полоса около
1160 80-180, 2D 60-80, D+D' 70-95 - Vollebregt 2012, рис. 8 (МУНТ CVD
500-750 °C, 514/633 нм); дисперсия D' 12 см^-1/эВ - Antunes 2006;
полоса около 1160 без дисперсии - Vollebregt 2012; D+D'' около 2452
(514 нм) и 2469 (633 нм), D+D' 2940 и 2920 - там же.
Высоты, доля лоренца, фон и шум - тестовые значения.
Запуск из папки diplom:
    python3 -m tests.test_raman_synth [файл csv] [спектров на лазер]
"""
import sys

import numpy as np
import pandas as pd

from cnt.raman import (
    E_REF,
    analyze_spectrum,
    gauss_peak,
    get_peak_height,
    get_photon_energy,
    voigt_peak,
)

LASERS_NM = [488, 532, 633, 785]
X = np.arange(800.0, 3200.0, 1.0)


def make_spectrum(rng, laser_nm):
    """Синтетический спектр и его истинные параметры."""
    energy = get_photon_energy(laser_nm)
    shift = energy - E_REF
    peaks = {
        'G': dict(c=1582 + rng.normal(0, 2), w=rng.uniform(30, 45), h=1.0,
                  eta=rng.uniform(0.3, 0.9)),
        'D': dict(c=1350 + 53 * shift + rng.normal(0, 5),
                  w=rng.uniform(40, 60), h=rng.uniform(0.3, 1.5),
                  eta=rng.uniform(0.3, 0.9)),
        'Dp': dict(c=1620 + 12 * shift + rng.normal(0, 3),
                   w=rng.uniform(25, 40), h=rng.uniform(0.1, 0.4), eta=0.3),
        'D3': dict(c=1475 + rng.normal(0, 10), w=rng.uniform(45, 110),
                   h=rng.uniform(0.03, 0.12), eta=None),
    }
    has_d4 = rng.random() < 0.5
    d4_center = 1160 + rng.normal(0, 15)
    d4_width = rng.uniform(80, 180)
    d4_height = rng.uniform(0.04, 0.12) if has_d4 else 0.0
    peaks['D4'] = dict(c=d4_center, w=d4_width, h=d4_height, eta=0.5)
    peaks['2D'] = dict(c=2700 + 106 * shift + rng.normal(0, 4),
                       w=rng.uniform(60, 80), h=rng.uniform(0.3, 1.0),
                       eta=0.7)
    # Второй порядок рядом с 2D: D+D'' (дисперсия отрицательная) и D+D'.
    peaks['DDpp'] = dict(c=2452 - 37 * shift + rng.normal(0, 5),
                         w=rng.uniform(40, 70), h=rng.uniform(0.02, 0.06),
                         eta=0.7)
    peaks['DDp'] = dict(c=2940 + 60 * shift + rng.normal(0, 5),
                        w=rng.uniform(70, 95), h=rng.uniform(0.05, 0.2),
                        eta=0.7)
    y = np.zeros_like(X)
    for peak in peaks.values():
        if peak['h'] == 0:
            continue
        if peak['eta'] is None:
            area = peak['h'] / get_peak_height('gauss', 1.0, peak['w'])
            y += gauss_peak(X, area, peak['c'], peak['w'])
        else:
            area = peak['h'] / get_peak_height('voigt', 1.0, peak['w'],
                                               peak['eta'])
            y += voigt_peak(X, area, peak['c'], peak['w'], peak['eta'])
    # Фон: линейный и слабая кривизна (флуоресценция), SNR около 50.
    y += 0.2 + 0.05 * (X - 800) / 2400 + 0.03 * ((X - 2000) / 1200) ** 2
    y += rng.normal(0, 0.02, X.size)
    truth = {
        'D_pos': peaks['D']['c'],
        'Dp_pos': peaks['Dp']['c'],
        '2D_pos': peaks['2D']['c'],
        'ID_IG': peaks['D']['h'],
        'I2D_ID': peaks['2D']['h'] / peaks['D']['h'],
        'has_d4': has_d4,
    }
    return y, truth


def check_one(y, truth, laser, mode, laser_nm):
    """Одна строка результата: ошибки относительно истины."""
    try:
        result = analyze_spectrum(X, y, laser_nm)
    except (RuntimeError, ValueError) as error:
        return {'laser': laser, 'mode': mode, 'fail': str(error)[:60]}
    return {
        'laser': laser,
        'mode': mode,
        'fail': '',
        'dD': result['D_pos'] - truth['D_pos'],
        'dDp': result['Dp_pos'] - truth['Dp_pos'],
        'd2D': result.get('2D_pos', np.nan) - truth['2D_pos'],
        'eIDIG': (result['ID_IG'] / truth['ID_IG'] - 1) * 100,
        'eI2D': (result['I2D_ID'] / truth['I2D_ID'] - 1) * 100,
        'd4_true': truth['has_d4'],
        'd4_found': 'D4' in result['model'],
        'warn_lambda': 'проверить λ' in result['warnings'],
        'at_bound': bool(result['flags']),
        'flags': result['flags'],
    }


def get_abs_median(values):
    """Медиана модуля."""
    return values.abs().median()


def get_abs_p90(values):
    """90-й перцентиль модуля."""
    return values.abs().quantile(0.9)


def summarize(table):
    """Сводка ошибок по режиму и лазеру."""
    good = table[table.fail == '']
    good = good.assign(d4_ok=good.d4_true == good.d4_found)
    groups = good.groupby(['mode', 'laser'])
    summary = pd.DataFrame({
        'n': groups.size(),
        '|ΔD| мед': groups.dD.agg(get_abs_median),
        '|ΔD| макс': groups.dD.agg(lambda s: s.abs().max()),
        '|ΔD′| мед': groups.dDp.agg(get_abs_median),
        '|Δ2D| мед': groups.d2D.agg(get_abs_median),
        'ID/IG мед %': groups.eIDIG.agg(get_abs_median),
        'ID/IG p90 %': groups.eIDIG.agg(get_abs_p90),
        'I2D/ID мед %': groups.eI2D.agg(get_abs_median),
        'I2D/ID p90 %': groups.eI2D.agg(get_abs_p90),
        'D4 угадан %': groups.d4_ok.mean() * 100,
        'предупр. λ %': groups.warn_lambda.mean() * 100,
        'граница %': groups.at_bound.mean() * 100,
    })
    return summary.round(1)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'report/test_raman_synth.csv'
    n_per_laser = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    rng = np.random.default_rng(1)
    rows = []
    for laser in LASERS_NM:
        wrong = 532 if laser != 532 else 785
        modes = [('λ верная', laser), ('λ нет', None),
                 ('λ = ' + str(wrong) + ' (ошибка)', wrong)]
        for _ in range(n_per_laser):
            y, truth = make_spectrum(rng, laser)
            for mode, laser_nm in modes:
                rows.append(check_one(y, truth, laser, mode, laser_nm))
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(summarize(table))
    print('сбоев подгонки:', (table.fail != '').sum())


if __name__ == '__main__':
    main()
