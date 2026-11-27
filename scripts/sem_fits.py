"""Распределения диаметров по СЭМ: аппроксимация гауссом.

Гаусс подгоняется к гистограмме (curve_fit), из него центр и полуширина
FWHM = 2 sqrt(2 ln 2) sigma = 2.355 sigma.

Запуск из папки diplom (после scripts.sem_samples):
    python3 -m scripts.sem_fits [папка с diam_by_section.csv]
Выход: diam_fits.csv, diam_fits.png, diam_fits_frames.png.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from cnt import plots

BIN_NM = 4
D_MAX = 120
FWHM_K = 2 * np.sqrt(2 * np.log(2))


def gauss(x, amp, center, sigma):
    """Гаусс с амплитудой amp (для подгонки к плотности гистограммы)."""
    return amp * np.exp(-(x - center) ** 2 / (2 * sigma ** 2))


def get_hist(d):
    """Плотность гистограммы и центры бинов."""
    edges = np.arange(0, D_MAX + BIN_NM, BIN_NM)
    dens, edges = np.histogram(d, bins=edges, density=True)
    mids = (edges[:-1] + edges[1:]) / 2
    return mids, dens


def fit_gauss(d):
    """Гаусс по гистограмме: центр, sigma, FWHM и их ошибки."""
    mids, dens = get_hist(d)
    # ошибка бина по Пуассону, пустые бины - как один отсчёт
    counts = dens * len(d) * BIN_NM
    err = np.sqrt(np.maximum(counts, 1)) / (len(d) * BIN_NM)
    p0 = [dens.max(), np.median(d), np.std(d)]
    popt, pcov = curve_fit(gauss, mids, dens, p0=p0, sigma=err,
                           absolute_sigma=True)
    perr = np.sqrt(np.diag(pcov))
    sigma = abs(popt[2])
    return {'center': popt[1], 'center_err': perr[1], 'sigma': sigma,
            'fwhm': FWHM_K * sigma, 'fwhm_err': FWHM_K * perr[2],
            'amp': popt[0]}


def describe(d):
    """Гаусс и простые характеристики одной выборки диаметров."""
    g = fit_gauss(d)
    row = {'n': len(d), 'mean': d.mean(), 'sd': d.std(ddof=1),
           'median': np.median(d),
           'g_center': g['center'], 'g_center_err': g['center_err'],
           'g_fwhm': g['fwhm'], 'g_fwhm_err': g['fwhm_err']}
    return row, g


def make_table(sections):
    """Таблица по образцам (все кадры) и по отдельным кадрам."""
    rows = []
    for sample, part in sections.groupby('sample'):
        for frame, sub in part.groupby('frame'):
            row, _ = describe(sub.dj.values)
            rows.append({'sample': sample, 'frame': str(frame), **row})
        row, _ = describe(part.dj.values)
        rows.append({'sample': sample, 'frame': 'всего', **row})
    return pd.DataFrame(rows)


def plot_one(ax, d, label):
    """Гистограмма числа трубок и гаусс, параметры - в углу панели."""
    _, g = describe(d)
    mids, dens = get_hist(d)
    counts = dens * len(d) * BIN_NM
    ax.bar(mids, counts, width=BIN_NM, color='0.85', edgecolor='k', lw=0.6)
    x = np.linspace(0, D_MAX, 600)
    scale = len(d) * BIN_NM
    ax.plot(x, scale * gauss(x, g['amp'], g['center'], g['sigma']),
            color='r', lw=1.5)
    text = ('%s\nN = %d\n$d_c$ = %.1f ± %.1f нм\nFWHM = %.1f ± %.1f нм'
            % (label, len(d), g['center'], g['center_err'], g['fwhm'],
               g['fwhm_err']))
    ax.text(0.97, 0.95, text, transform=ax.transAxes, ha='right',
            va='top', fontsize=9)
    ax.set_xlim(0, D_MAX)
    ax.set_ylim(0, counts.max() * 1.25)
    ax.grid(False)
    ax.set_xlabel('диаметр, нм')
    ax.set_ylabel('число трубок')


def plot_samples(sections, path):
    """По панели на образец, все кадры вместе."""
    samples = sorted(sections['sample'].unique())
    fig, axes = plt.subplots(1, len(samples), figsize=(3.6 * len(samples),
                                                       3.0), squeeze=False)
    letters = 'абвгде'
    for i, sample in enumerate(samples):
        part = sections[sections['sample'] == sample]
        plot_one(axes[0, i], part.dj.values, 'образец ' + sample)
        plots.add_panel_letter(axes[0, i], letters[i])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_frames(sections, path):
    """По панели на каждый кадр: видно, насколько кадры совпадают."""
    groups = list(sections.groupby(['sample', 'frame']))
    ncol = 3
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow),
                             squeeze=False)
    for k, ((sample, frame), part) in enumerate(groups):
        plot_one(axes[k // ncol, k % ncol], part.dj.values,
                 sample + ', кадр ' + str(frame))
    for k in range(len(groups), nrow * ncol):
        axes[k // ncol, k % ncol].axis('off')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'report/samples'
    sections = pd.read_csv(os.path.join(out, 'diam_by_section.csv'),
                           dtype={'sample': str})
    table = make_table(sections)
    table.round(3).to_csv(os.path.join(out, 'diam_fits.csv'), index=False)
    print(table.round(1).to_string(index=False))
    plot_samples(sections, os.path.join(out, 'diam_fits.png'))
    plot_frames(sections, os.path.join(out, 'diam_fits_frames.png'))
    print('\nготово:', out)


if __name__ == '__main__':
    main()
