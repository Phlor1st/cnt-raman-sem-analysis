"""Диаметры трубок по образцам по всем кадрам 50000X.

Запуск из папки diplom:
    python3 -m scripts.sem_samples [папка со снимками] [папка вывода]
Выход: diam_by_section.csv, diam_summary.csv, compare_samples.png.
"""
import itertools
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cnt import plots
from cnt.samples import find_sem_files, load_samples
from cnt.sem import read_sem
from cnt.sem_checks import process_image
from cnt.stats import compare_samples, summarize_diameters

N_BOOT = 5000
COLORS = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']


def collect_sections(folder):
    """Отобранные сечения со всех кадров с известным образцом."""
    rules = load_samples()
    parts = []
    for path, frame, sample in find_sem_files(folder, rules):
        if sample is None:
            print('пропуск', os.path.basename(path), '- образец не задан')
            continue
        img, px, _ = read_sem(path)
        table = process_image(img, px)
        table = table[table.keep].copy()
        table['frame'] = frame
        table['sample'] = sample
        table['nm_per_px'] = px
        print(frame, '(' + sample + '):', round(px, 3), 'нм/пикс, отобрано',
              len(table), 'сечений, медиана', round(table.dj.median(), 1),
              'нм')
        parts.append(table)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def print_comparisons(sections):
    """Попарное сравнение образцов бутстрепом."""
    samples = sorted(sections['sample'].unique())
    for first, second in itertools.combinations(samples, 2):
        result = compare_samples(sections[sections['sample'] == first],
                                 sections[sections['sample'] == second],
                                 N_BOOT)
        print()
        print(second, '-', first, ': разность медиан',
              round(result['delta'], 1), 'нм, 95 % ДИ [',
              round(result['ci_low'], 1), ';', round(result['ci_high'], 1),
              '], P(' + second, 'тоньше) =', round(result['p_thinner'], 2))
        print('КС по сечениям: p =', round(result['ks_p'], 4),
              '(сечения не независимы - только для справки)')


def plot_samples(sections, path):
    """Гистограммы и функции распределения диаметров по образцам."""
    samples = sorted(sections['sample'].unique())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.arange(0, 101, 4)
    for color, sample in zip(COLORS, samples):
        part = sections[sections['sample'] == sample]
        label = ('образец ' + sample + ': ' + str(len(part))
                 + ' сечений, кадров ' + str(part.frame.nunique())
                 + ', медиана ' + str(round(part.dj.median())) + ' нм')
        ax[0].hist(part.dj, bins=bins, alpha=0.5, density=True, color=color,
                   label=label)
        ax[1].plot(*plots.get_ecdf(part.dj), color=color, lw=2,
                   label='образец ' + sample + ', все кадры')
        for _, frame in part.groupby('frame'):
            ax[1].plot(*plots.get_ecdf(frame.dj), color=color, lw=0.7,
                       alpha=0.5)
    ax[1].plot([], [], color='0.5', lw=0.7, label='отдельные кадры')
    ax[0].set_xlabel('диаметр трубки D₂ (Jackman), нм')
    ax[0].set_ylabel('плотность вероятности, нм⁻¹')
    ax[0].set_title('гистограммы диаметров')
    ax[0].legend(loc='upper right')
    ax[1].set_xlabel('диаметр трубки D₂ (Jackman), нм')
    ax[1].set_ylabel('функция распределения F(D)')
    ax[1].set_title('функции распределения')
    ax[1].set_xlim(0, 100)
    ax[1].legend(loc='lower right')
    plots.add_panel_letter(ax[0], 'а')
    plots.add_panel_letter(ax[1], 'б')
    fig.suptitle('диаметры УНТ по образцам: ' + ', '.join(samples))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'data'
    out = sys.argv[2] if len(sys.argv) > 2 else 'report/samples'
    os.makedirs(out, exist_ok=True)
    sections = collect_sections(folder)
    if sections is None:
        sys.exit('нет снимков 50000X с заданным образцом в ' + folder)
    sections.to_csv(os.path.join(out, 'diam_by_section.csv'), index=False)
    summary = summarize_diameters(sections).round(1)
    summary.to_csv(os.path.join(out, 'diam_summary.csv'), index=False)
    print(summary.to_string(index=False))
    print_comparisons(sections)
    plot_samples(sections, os.path.join(out, 'compare_samples.png'))
    print('\nготово:', out)


if __name__ == '__main__':
    main()
