"""КР-спектры из папки: таблица по файлам, сводка по образцам, графики.

Запуск из папки diplom:
    python3 -m scripts.raman_run [папка спектров] [папка вывода]
        [лямбда, нм]
Если длина волны есть в имени файла (_KR_532_), берётся она.
Обрабатываются только образцы из data/samples.json (раздел raman).
Выход: raman_files.csv, raman_samples.csv, fits_<образец>.png.
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

from cnt import plots  # noqa: F401 (задаёт оформление графиков)
from cnt.raman import (
    analyze_spectrum,
    get_fit_curves,
    get_laser_from_name,
    load_spectrum,
)
from cnt.samples import find_raman_files, load_samples
from cnt.stats import get_mean_sd

LASER_NM = 532.0
METRICS = ['ID_IG', 'AD_AG', 'AD3_AG', 'I2D_IG', 'I2D_ID',
           'D_pos', 'G_pos', '2D_pos', 'G_fwhm']
# Постоянный цвет и подпись каждого пика на всех рисунках. Цвета не
# повторяются: легенда общая на обе колонки. C3 (красный) - сумма,
# C7 (серый) - не используется, чтобы не путать со спектром.
PEAK_STYLE = {
    'D': ('C0', 'D'), 'G': ('C1', 'G'), 'Dp': ('C2', 'D′'),
    'D3': ('C4', 'D3'), 'D4': ('C5', 'D4'), '2D': ('C9', '2D'),
    'DDpp': ('C8', 'D+D″'), 'DDp': ('C6', 'D+D′'),
}
TABLE_COLUMNS = ['name', 'sample', 'zero_shift', 'model', 'D_pos', 'G_pos',
                 'Dp_pos', '2D_pos', 'D_fwhm', 'G_fwhm', 'ID_IG', 'AD_AG',
                 'AD_AG_err', 'AD3_AG', 'I2D_IG', 'I2D_ID', 'chi2r_1',
                 'dBIC_D4', 'warnings']


def process_folder(folder, laser_nm):
    """Обрабатывает спектры известных образцов, возвращает таблицу и
    кривые."""
    rules = load_samples()
    known = set()
    for rule in rules['raman']:
        known.add(str(rule['sample']))
    rows = []
    curves = {}
    for path, name, sample in find_raman_files(folder, rules):
        if sample not in known:
            print('пропуск', name, '- образец не задан в samples.json')
            continue
        laser = get_laser_from_name(name) or laser_nm
        x, y = load_spectrum(path)
        result, fits = analyze_spectrum(x, y, laser, return_fits=True)
        row = {'name': name, 'sample': sample}
        row.update(result)
        rows.append(row)
        curves[name] = get_fit_curves(fits, y)
        print(name, '(' + sample + '): ID/IG =', round(result['ID_IG'], 3),
              ', I2D/ID =', round(result['I2D_ID'], 3),
              ', ноль сдвинут на', round(result['zero_shift'], 2), 'см⁻¹')
        if result['warnings']:
            print('   ', result['warnings'])
    return pd.DataFrame(rows), curves


def summarize_samples(table):
    """Среднее и SD метрик по точкам одного образца."""
    rows = []
    for sample, group in table.groupby('sample'):
        row = {'sample': sample, 'n': len(group)}
        for metric in METRICS:
            mean, sd = get_mean_sd(group[metric])
            row[metric] = mean
            row[metric + '_sd'] = sd
        rows.append(row)
    return pd.DataFrame(rows)


def plot_sample(table, curves, sample, path):
    """Подгонка всех спектров одного образца: строка - точка,
    слева первый порядок, справа второй."""
    names = list(table[table['sample'] == sample]['name'])
    fig, axes = plt.subplots(len(names), 2, figsize=(12, 3.4 * len(names)),
                             squeeze=False, layout='constrained')
    legend = {}
    for row, name in enumerate(names):
        result = table[table['name'] == name].iloc[0]
        for col, curve in enumerate(curves[name]):
            order, x, y, total, background, parts, chi2r = curve
            ax = axes[row, col]
            lines = [ax.plot(x, y, color='0.3', lw=0.6, label='спектр')[0]]
            for peak, values in parts.items():
                color, label = PEAK_STYLE[peak]
                lines += ax.plot(x, values + background, color=color,
                                 lw=1.2, label=label)
            lines += ax.plot(x, background, ':', color='0.5', lw=1,
                             label='фон')
            lines += ax.plot(x, total, color='C3', lw=1.4, label='сумма')
            for line in lines:
                legend.setdefault(line.get_label(), line)
            ax.set_ylabel('интенсивность, отн. ед.')
            ax.set_title(name + ', ' + order + ':  χ²r = '
                         + '%.1f' % chi2r)
        axes[row, 0].text(0.02, 0.85,
                          '$I_D/I_G$ = ' + '%.2f' % result['ID_IG'],
                          transform=axes[row, 0].transAxes)
        axes[row, 1].text(0.02, 0.85,
                          '$I_{2D}/I_D$ = ' + '%.2f' % result['I2D_ID'],
                          transform=axes[row, 1].transAxes)
    for ax in axes[-1]:
        ax.set_xlabel('рамановский сдвиг, см⁻¹')
    fig.legend(legend.values(), legend.keys(), loc='outside lower center',
               ncol=7)
    fig.suptitle('КР-спектры образца ' + sample + ' и их разложение на пики')
    fig.savefig(path)
    plt.close(fig)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'data/raman'
    out = sys.argv[2] if len(sys.argv) > 2 else 'report/raman'
    laser_nm = float(sys.argv[3]) if len(sys.argv) > 3 else LASER_NM
    os.makedirs(out, exist_ok=True)
    table, curves = process_folder(folder, laser_nm)
    if table.empty:
        sys.exit('нет спектров .txt в ' + folder)
    table.to_csv(os.path.join(out, 'raman_files.csv'), index=False,
                 encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    print(table[TABLE_COLUMNS].round(3).to_string(index=False))
    summary = summarize_samples(table)
    summary.round(3).to_csv(os.path.join(out, 'raman_samples.csv'),
                            index=False, encoding='utf-8-sig')
    print('\nпо образцам, среднее и SD по точкам:')
    print(summary.round(3).to_string(index=False))
    for sample in sorted(table['sample'].unique()):
        plot_sample(table, curves, sample,
                    os.path.join(out, 'fits_' + sample + '.png'))
    print('готово:', out)


if __name__ == '__main__':
    main()
