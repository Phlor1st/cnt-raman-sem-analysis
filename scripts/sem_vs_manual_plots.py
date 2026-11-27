"""Графики «программа против ручного эталона» для образца 13.10
(снимки 13135 и 13140).

Запуск из папки diplom после sem_vs_manual и sem_samples:
    python3 -m scripts.sem_vs_manual_plots [папка с *_compare.csv]
        [diam_by_section.csv] [папка вывода]
Выход: manual_vs_auto.png (те же трубки), distributions.png (весь кадр
с отбором против ручного).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from cnt import plots

FRAMES = ['13135', '13140']
COLORS = ['C0', 'C1']


def get_agreement(compare, key):
    """Смещение, средняя ошибка и корреляция с ручным замером."""
    diff = compare[key] - compare.Length
    corr = np.corrcoef(compare.Length, compare[key])[0, 1]
    return diff.mean(), diff.abs().mean(), corr


def plot_same_tubes(compare, path):
    """Диаметр одних и тех же трубок: программа против ручного."""
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    limits = (10, 80)
    ax.plot(limits, limits, 'k--', lw=1, label='полное совпадение')
    styles = [('auto_fwhm', 's', '0.6', 22, 'ширина на полувысоте'),
              ('auto_jackman', 'o', 'C0', 30, 'метод Jackman')]
    for key, marker, color, size, name in styles:
        bias, mae, _ = get_agreement(compare, key)
        label = (name + ': в среднем ' + '%+.1f' % bias + ' нм, ошибка ±'
                 + '%.1f' % mae + ' нм')
        ax.scatter(compare.Length, compare[key], s=size, marker=marker,
                   c=color, edgecolor='k', linewidth=0.3, zorder=3,
                   label=label)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect('equal')
    ax.set_xlabel('ручной замер, нм')
    ax.set_ylabel('программа, нм')
    ax.set_title('диаметр одних и тех же трубок: программа и ручной замер\n'
                 'образец 13.10, ' + str(len(compare)) + ' трубок')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_distributions(compare, sections, path):
    """Распределения по всему кадру: программа против ручного."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for frame, color in zip(FRAMES, COLORS):
        auto = sections[sections.frame == int(frame)].dj
        hand = compare[compare.frame == frame].Length
        p_value = ks_2samp(auto, hand).pvalue
        xs, ys = plots.get_ecdf(auto)
        ax[0].step(xs, ys, where='post', color=color, lw=2,
                   label='снимок ' + frame + ', программа (N = '
                   + str(len(auto)) + '); КС: p = ' + '%.2f' % p_value)
        xs, ys = plots.get_ecdf(hand)
        ax[0].step(xs, ys, where='post', color=color, ls='--', lw=1.4,
                   label='снимок ' + frame + ', вручную (N = '
                   + str(len(hand)) + ')')
    ax[0].set_xlim(0, 100)
    ax[0].set_ylim(0, 1.02)
    ax[0].set_xlabel('диаметр трубки D, нм')
    ax[0].set_ylabel('функция распределения F(D)')
    ax[0].set_title('функции распределения по снимкам')
    ax[0].legend(loc='lower right')

    auto = sections.dj
    hand = compare.Length
    bins = np.arange(0, 101, 5)
    ax[1].hist(auto, bins, density=True, alpha=0.55, color='C0',
               edgecolor='white',
               label='программа, D₂ (Jackman): N = ' + str(len(auto))
               + ', медиана ' + str(round(auto.median())) + ' нм')
    ax[1].hist(hand, bins, density=True, histtype='step', lw=1.8, color='k',
               label='вручную (Fiji): N = ' + str(len(hand)) + ', медиана '
               + str(round(hand.median())) + ' нм')
    ax[1].set_xlim(0, 100)
    ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.25)
    ax[1].set_xlabel('диаметр трубки D, нм')
    ax[1].set_ylabel('плотность вероятности, нм⁻¹')
    ax[1].set_title('образец 13.10 целиком; КС: p = '
                    + '%.2f' % ks_2samp(auto, hand).pvalue)
    ax[1].legend(loc='upper right')
    plots.add_panel_letter(ax[0], 'а')
    plots.add_panel_letter(ax[1], 'б')
    fig.suptitle('распределение диаметров УНТ: программа (все сечения '
                 'кадра) и ручной эталон')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    compare_dir = sys.argv[1] if len(sys.argv) > 1 else 'report/ref'
    sections_file = (sys.argv[2] if len(sys.argv) > 2
                     else 'report/samples/diam_by_section.csv')
    out = sys.argv[3] if len(sys.argv) > 3 else 'report/ref'
    os.makedirs(out, exist_ok=True)
    parts = []
    for frame in FRAMES:
        part = pd.read_csv(os.path.join(compare_dir,
                                        frame + '_compare.csv'))
        part['frame'] = frame
        parts.append(part)
    # Ручные замеры все; для сравнения на тех же трубках - только те,
    # где программа нашла края.
    manual = pd.concat(parts)
    compare = manual.dropna(subset=['auto_jackman'])
    sections = pd.read_csv(sections_file)
    sections = sections[sections.frame.isin([int(f) for f in FRAMES])]

    plot_same_tubes(compare, os.path.join(out, 'manual_vs_auto.png'))
    plot_distributions(manual, sections,
                       os.path.join(out, 'distributions.png'))
    for key in ['auto_jackman', 'auto_fwhm']:
        bias, mae, corr = get_agreement(compare, key)
        print(key + ': n =', len(compare), ', смещение', '%+.2f' % bias,
              'нм, MAE', '%.2f' % mae, 'нм, r =', '%.3f' % corr)
    print('готово:', out)


if __name__ == '__main__':
    main()
