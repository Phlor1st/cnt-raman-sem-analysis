"""Обработка КР-спектров многостенных УНТ.

Ноль шкалы находится по лазерной линии, первый порядок подгоняется
совместно пиками D, G, D', D3 (и D4, если он оправдан по BIC), второй
порядок - пиками 2D, D+D'' и D+D'. По результатам считаются отношения
интенсивностей.

Окна дисперсионных пиков считаются от длины волны лазера
(Dresselhaus 2005): D = 1350 + 53 (E - 2.41),
2D = 2700 + 106 (E - 2.41).
Пределы ширин и положений взяты по МУНТ у Vollebregt 2012,
Antunes 2006, Sadezky 2005, Couzi 2016. У Sadezky и Rebelo пределов нет,
здесь они только защищают подгонку от вырождения.
"""
import re

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

HC_EV_NM = 1239.84193
# Опорная энергия фотона в формулах дисперсии, эВ.
E_REF = 2.41

# center_ref - положение при E_REF, см^-1; disp - дисперсия, см^-1/эВ;
# tol - полуширина окна для центра; w - пределы FWHM.
PEAKS_FIRST = {
    'D': {'center_ref': 1350.0, 'disp': 53.0, 'tol': 25.0,
          'w': (20, 200), 'shape': 'voigt'},
    'G': {'center_ref': 1582.0, 'disp': 0.0, 'tol': 15.0,
          'w': (10, 120), 'shape': 'voigt'},
    # D', Antunes 2006.
    'Dp': {'center_ref': 1620.0, 'disp': 12.0, 'tol': 15.0,
           'w': (8, 80), 'shape': 'voigt'},
    # Аморфный углерод, гаусс по Sadezky 2005.
    'D3': {'center_ref': 1500.0, 'disp': 0.0, 'tol': 50.0,
           'w': (40, 250), 'shape': 'gauss'},
    # Огибающая полос 1100-1250 см^-1, Couzi 2016.
    'D4': {'center_ref': 1170.0, 'disp': 0.0, 'tol': 70.0,
           'w': (40, 320), 'shape': 'voigt'},
}
PEAKS_SECOND = {
    '2D': {'center_ref': 2700.0, 'disp': 106.0, 'tol': 30.0,
           'w': (30, 200), 'shape': 'voigt'},
    # D+D''.
    'DDpp': {'center_ref': 2452.0, 'disp': -30.0, 'tol': 40.0,
             'w': (20, 150), 'shape': 'voigt'},
    # D+D'.
    'DDp': {'center_ref': 2940.0, 'disp': 50.0, 'tol': 40.0,
            'w': (30, 200), 'shape': 'voigt'},
}

# Если лазер не указан, центр берётся как для 532 нм, а окно шире
# на |disp| * 0.8 эВ (лазеры 488-785 нм отстоят от 532 нм до 0.75 эВ).
WIDE_DE = 0.8
REGION_1 = (1000.0, 1800.0)
REGION_2 = (2350.0, 3080.0)
ZERO_WIN = (-25.0, 25.0)
NOISE_WIN = (1850.0, 2350.0)


def get_photon_energy(laser_nm):
    """Энергия фотона лазера, эВ."""
    return HC_EV_NM / laser_nm


def get_expected_center(peak, laser_nm):
    """Ожидаемое положение пика при данном лазере, см^-1."""
    if laser_nm is None:
        laser_nm = 532.0
    shift = get_photon_energy(laser_nm) - E_REF
    return peak['center_ref'] + peak['disp'] * shift


def get_center_bounds(peak, laser_nm):
    """Окно, в котором ищется центр пика."""
    center = get_expected_center(peak, laser_nm)
    tol = peak['tol']
    if laser_nm is None:
        tol += abs(peak['disp']) * WIDE_DE
    return center - tol, center + tol


def get_laser_from_name(name):
    """Длина волны из имени файла вида <ID>_KR_<лямбда>_pNN.txt."""
    match = re.search(r'_KR_(\d{3,4})', name)
    if match:
        return float(match.group(1))
    return None


def lorentz_line(t, amp, center, width, base):
    """Лоренциан с постоянным фоном (для лазерной линии)."""
    half = width / 2
    return amp * half ** 2 / ((t - center) ** 2 + half ** 2) + base


def gauss_line(t, amp, center, width, base):
    """Гауссиан с постоянным фоном (для лазерной линии)."""
    power = -4 * np.log(2) * (t - center) ** 2 / width ** 2
    return amp * np.exp(power) + base


def calibrate_zero(x, y, shape='lorentz', win=ZERO_WIN):
    """Находит центр лазерной линии подгонкой профиля с константой.

    Видимая линия - аппаратная функция спектрометра, форма здесь нужна
    только чтобы найти центр: лоренциан и гаусс расходятся не больше
    чем на 0.16 см^-1. Шкала дрейфует с температурой (Nose 2013,
    Hutsebaut 2005), поэтому ноль ищется в каждом спектре.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = (x >= win[0]) & (x <= win[1])
    if mask.sum() < 10:
        return None
    x_win = x[mask]
    y_win = y[mask]
    lowest = y_win[np.argsort(y_win)[:max(3, mask.sum() // 4)]]
    base = np.median(lowest)
    amp = y_win.max() - base
    if amp <= 5 * (np.std(np.diff(lowest)) + 1e-9):
        return None
    if shape == 'lorentz':
        line = lorentz_line
    elif shape == 'gauss':
        line = gauss_line
    else:
        raise ValueError('shape: lorentz или gauss, получено ' + repr(shape))
    start = [amp, x_win[y_win.argmax()], 8.0, base]
    low = [0, win[0], 0.5, -np.inf]
    high = [np.inf, win[1], 60, np.inf]
    popt, pcov = curve_fit(line, x_win, y_win, p0=start,
                           bounds=(low, high), maxfev=20000)
    if np.isfinite(pcov[1, 1]):
        err = float(np.sqrt(pcov[1, 1]))
    else:
        err = np.nan
    return {'x0': float(popt[1]), 'x0_err': err,
            'fwhm': float(popt[2]), 'shape': shape}


def voigt_peak(x, area, center, fwhm, eta):
    """Фойгт через полную ширину и долю лоренца eta.

    FWHM делится между гауссом и лоренцем по Olivero, Longbothum 1977
    (ур. 4a): fV = 0.5346 fL + sqrt(0.2166 fL^2 + fG^2),
    точность 0.02 %.
    """
    fl = eta * fwhm
    fg2 = (fwhm - 0.5346 * fl) ** 2 - 0.2166 * fl ** 2
    fg = np.sqrt(max(fg2, 1e-12))
    sigma = fg / (2 * np.sqrt(2 * np.log(2)))
    return area * voigt_profile(x - center, max(sigma, 1e-9), fl / 2)


def gauss_peak(x, area, center, fwhm):
    """Гауссиан, заданный площадью и полной шириной."""
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    norm = sigma * np.sqrt(2 * np.pi)
    return area * np.exp(-0.5 * ((x - center) / sigma) ** 2) / norm


def get_peak_height(shape, area, fwhm, eta=0.5):
    """Высота пика по его площади и ширине."""
    if shape == 'gauss':
        return float(gauss_peak(0.0, area, 0.0, fwhm))
    return float(voigt_peak(np.array([0.0]), area, 0.0, fwhm, eta)[0])


def build_model(peaks, x, y, laser_nm, bg='lin'):
    """Собирает модель: сумма пиков плюс линейный или квадратичный фон.

    Возвращает имена параметров, начальные значения, границы и функцию.
    """
    names = []
    start = []
    low = []
    high = []

    def add_param(name, value, low_value, high_value):
        names.append(name)
        start.append(min(max(value, low_value), high_value))
        low.append(low_value)
        high.append(high_value)

    y_max = max(np.max(y), 1e-9)
    for name, peak in peaks.items():
        center_low, center_high = get_center_bounds(peak, laser_nm)
        width = float(np.clip(np.mean(peak['w']) * 0.5, *peak['w']))
        add_param(name + '_area', y_max * width * 0.5, 0.0, y_max * 2000)
        add_param(name + '_c', get_expected_center(peak, laser_nm),
                  center_low, center_high)
        add_param(name + '_w', width, *peak['w'])
        if peak['shape'] == 'voigt':
            add_param(name + '_eta', 0.5, 0.0, 1.0)
    add_param('bg_a', float(np.min(y)), -y_max, y_max)
    add_param('bg_b', 0.0, -y_max / 100, y_max / 100)
    if bg == 'quad':
        add_param('bg_c', 0.0, -y_max / 1e4, y_max / 1e4)
    x_mid = float(np.mean(x))

    def model(t, *params):
        out = np.zeros_like(t, dtype=float)
        i = 0
        for peak in peaks.values():
            if peak['shape'] == 'voigt':
                out += voigt_peak(t, *params[i:i + 4])
                i += 4
            else:
                out += gauss_peak(t, *params[i:i + 3])
                i += 3
        out += params[i] + params[i + 1] * (t - x_mid)
        if bg == 'quad':
            out += params[i + 2] * (t - x_mid) ** 2
        return out

    return names, start, low, high, model


def fit_region(x, y, peaks, laser_nm, noise=None, bg='lin'):
    """Подгоняет участок спектра набором пиков, считает chi2 и BIC."""
    names, start, low, high, model = build_model(peaks, x, y, laser_nm, bg)
    popt, pcov = curve_fit(model, x, y, p0=start, bounds=(low, high),
                           maxfev=40000)
    resid = y - model(x, *popt)
    n_points = len(x)
    n_params = len(popt)
    dof = max(n_points - n_params, 1)
    rss = float(np.sum(resid ** 2))
    sigma = noise if noise else np.sqrt(rss / dof)
    chi2r = rss / sigma ** 2 / dof
    bic = n_points * np.log(rss / n_points) + n_params * np.log(n_points)
    if np.all(np.isfinite(pcov)):
        errors = np.sqrt(np.clip(np.diag(pcov), 0, None))
    else:
        errors = np.full(n_params, np.nan)
    # Параметр упёрся в границу - модель этому спектру не подходит.
    flags = []
    for name, value, low_value, high_value in zip(names, popt, low, high):
        span = high_value - low_value
        if not name.endswith(('_c', '_w')) or span <= 0:
            continue
        if min(value - low_value, high_value - value) < 0.01 * span:
            flags.append(name)
    params = {}
    for name, value, error in zip(names, popt, errors):
        params[name] = (float(value), float(error))
    return {'par': params, 'flags': flags, 'chi2r': chi2r, 'bic': bic,
            'rss': rss, 'model': model, 'popt': popt}


def estimate_noise(x, y, win=NOISE_WIN):
    """Шум по пустой области между первым и вторым порядком."""
    mask = (x >= win[0]) & (x <= win[1])
    if mask.sum() < 20:
        return None
    return float(np.std(np.diff(y[mask])) / np.sqrt(2))


def check_positions(result, laser_nm):
    """Предупреждения, если D или 2D далеко от ожидаемого для лазера."""
    warnings = []
    pairs = (('D', PEAKS_FIRST['D']), ('2D', PEAKS_SECOND['2D']))
    for name, peak in pairs:
        if name + '_pos' not in result:
            continue
        expected = get_expected_center(peak, laser_nm)
        found = result[name + '_pos']
        if abs(found - expected) > 0.6 * peak['tol']:
            warnings.append(
                name + ' = ' + str(round(found)) + ' см⁻¹, ожидалось '
                + str(round(expected)) + ' для ' + str(round(laser_nm))
                + ' нм — проверить λ'
            )
    return warnings


def analyze_spectrum(x, y, laser_nm, try_d4=True, zero='lorentz', bg='lin',
                     return_fits=False):
    """Полная обработка одного спектра, результат - словарь."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    zero_fit = calibrate_zero(x, y, zero) if zero else None
    if zero_fit is not None:
        x = x - zero_fit['x0']
    noise = estimate_noise(x, y)
    mask_1 = (x >= REGION_1[0]) & (x <= REGION_1[1])
    without_d4 = {}
    for name, peak in PEAKS_FIRST.items():
        if name != 'D4':
            without_d4[name] = peak
    fit_4 = fit_region(x[mask_1], y[mask_1], without_d4, laser_nm, noise, bg)
    fit_5 = None
    if try_d4:
        fit_5 = fit_region(x[mask_1], y[mask_1], PEAKS_FIRST, laser_nm,
                           noise, bg)
    # D4 берётся, только если BIC меньше хотя бы на 10: dBIC ~ 2 ln B,
    # больше 10 - очень сильное свидетельство по Kass, Raftery 1995
    # (с. 777-778). Если D4 упёрся в границу, выбор условный.
    use_d4 = try_d4 and fit_5['bic'] < fit_4['bic'] - 10
    if use_d4:
        fit_1 = fit_5
        peaks_1 = PEAKS_FIRST
    else:
        fit_1 = fit_4
        peaks_1 = without_d4

    mask_2 = (x >= REGION_2[0]) & (x <= REGION_2[1])
    fit_2 = None
    if mask_2.sum() > 20:
        fit_2 = fit_region(x[mask_2], y[mask_2], PEAKS_SECOND, laser_nm,
                           noise, bg)

    params = dict(fit_1['par'])
    shapes = {}
    for name, peak in peaks_1.items():
        shapes[name] = peak['shape']
    if fit_2:
        params.update(fit_2['par'])
        for name, peak in PEAKS_SECOND.items():
            shapes[name] = peak['shape']

    def get_height(name):
        if name + '_area' not in params:
            return np.nan
        eta = params.get(name + '_eta', (0.5, 0))[0]
        return get_peak_height(shapes[name], params[name + '_area'][0],
                               params[name + '_w'][0], eta)

    def get_area(name):
        if name + '_area' not in params:
            return np.nan
        return params[name + '_area'][0]

    def get_rel_error(name):
        area, error = params.get(name + '_area', (np.nan, np.nan))
        return error / area if area else np.nan

    flags = fit_1['flags'] + (fit_2['flags'] if fit_2 else [])
    result = {
        'laser_nm': laser_nm,
        'model': 'D,D3,G,D′' + (',D4' if use_d4 else ''),
        'bg': bg,
        'zero_shift': zero_fit['x0'] if zero_fit else np.nan,
        'zero_err': zero_fit['x0_err'] if zero_fit else np.nan,
        'zero_fwhm': zero_fit['fwhm'] if zero_fit else np.nan,
        'chi2r_1': fit_1['chi2r'],
        'chi2r_2': fit_2['chi2r'] if fit_2 else np.nan,
        'dBIC_D4': fit_5['bic'] - fit_4['bic'] if try_d4 else np.nan,
        'flags': ';'.join(flags),
    }
    for name in shapes:
        result[name + '_pos'], result[name + '_pos_err'] = params[name + '_c']
        result[name + '_fwhm'], result[name + '_fwhm_err'] = (
            params[name + '_w'])
    # I - высоты, A - площади. I_D/I_G сравнивать только при одном
    # лазере (Vollebregt 2012), I_2D/I_D от лазера почти не зависит
    # (DiLeo 2007).
    result['ID_IG'] = get_height('D') / get_height('G')
    result['AD_AG'] = get_area('D') / get_area('G')
    result['AD_AG_err'] = result['AD_AG'] * np.hypot(get_rel_error('D'),
                                                     get_rel_error('G'))
    result['AD3_AG'] = get_area('D3') / get_area('G')
    if fit_2:
        result['I2D_IG'] = get_height('2D') / get_height('G')
        result['I2D_ID'] = get_height('2D') / get_height('D')
        result['A2D_AD'] = get_area('2D') / get_area('D')
    else:
        result['I2D_IG'] = np.nan
        result['I2D_ID'] = np.nan
        result['A2D_AD'] = np.nan

    warnings = []
    if zero and zero_fit is None:
        warnings.append('лазерная линия не найдена — ноль не скорректирован')
    if laser_nm is None:
        warnings.append(
            'λ не указана: широкие окна, I_D/I_G не сравнивать между образцами'
        )
    else:
        warnings += check_positions(result, laser_nm)
    if result['flags']:
        warnings.append('параметры на границе: ' + result['flags'])
    result['warnings'] = ' | '.join(warnings)
    if return_fits:
        fits = {'x': x, 'fit1': fit_1, 'fit2': fit_2, 'peaks1': peaks_1}
        return result, fits
    return result


def get_fit_curves(fits, y):
    """Кривые для графика: спектр, сумма, фон и пики поверх фона."""
    x = fits['x']
    curves = []
    orders = (('1-й порядок', fits['fit1'], REGION_1, fits['peaks1']),
              ('2-й порядок', fits['fit2'], REGION_2, PEAKS_SECOND))
    for order, fit, region, peaks in orders:
        if fit is None:
            continue
        mask = (x >= region[0]) & (x <= region[1])
        x_reg = x[mask]
        popt = fit['popt']
        x_mid = float(np.mean(x_reg))
        i = 0
        parts = {}
        for name, peak in peaks.items():
            if peak['shape'] == 'voigt':
                parts[name] = voigt_peak(x_reg, *popt[i:i + 4])
                i += 4
            else:
                parts[name] = gauss_peak(x_reg, *popt[i:i + 3])
                i += 3
        background = popt[i] + popt[i + 1] * (x_reg - x_mid)
        if len(popt) > i + 2:
            background = background + popt[i + 2] * (x_reg - x_mid) ** 2
        total = fit['model'](x_reg, *popt)
        curves.append((order, x_reg, y[mask], total, background, parts,
                       fit['chi2r']))
    return curves


def load_spectrum(path):
    """Читает спектр из txt: два столбца, иногда строка заголовка."""
    try:
        data = np.loadtxt(path)
    except ValueError:
        data = np.loadtxt(path, skiprows=1)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError('в файле нет двух столбцов чисел')
    data = data[np.argsort(data[:, 0])]
    return data[:, 0], data[:, 1]
