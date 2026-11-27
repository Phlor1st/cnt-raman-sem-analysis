"""Что программа нашла на снимке: оси трубок, принятые и отброшенные
участки, измеренный диаметр.

Запуск из папки diplom:
    python3 -m scripts.sem_detected <снимок.tiff> <папка вывода>
        [папка с ручными .roi] [X,Y[,W]]
X,Y - центр фрагмента (б) в пикселях, как в строке состояния Fiji;
W - размер окна, пикс (по умолчанию 300). Без X,Y окно выбирается там,
где больше всего принятых участков.
Выход: detected_<снимок>.png.
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import roifile
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from cnt import plots
from cnt.sem import measure_image, read_sem

CROP_SIZE = 300
CROP_STEP = 50
CMAP = plt.cm.plasma
NORM = plt.Normalize(10, 80)


def read_rois(folder):
    """Ручные отрезки из Fiji: ((x1, y1), (x2, y2)) в пикселях."""
    lines = []
    if not folder:
        return lines
    for path in sorted(glob.glob(os.path.join(folder, '*.roi'))):
        roi = roifile.ImagejRoi.fromfile(path)
        lines.append(((roi.x1, roi.y1), (roi.x2, roi.y2)))
    return lines


def choose_crop(img, table, size, user_center):
    """Фрагмент (верх, лево, высота, ширина) для панели (б)."""
    if user_center:
        top = int(np.clip(user_center[1] - size // 2, 0, img.shape[0] - size))
        left = int(np.clip(user_center[0] - size // 2, 0,
                           img.shape[1] - size))
        return top, left, size, size
    kept = table[table.keep]
    best_count = -1
    crop = (0, 0, size, size)
    for top in range(0, img.shape[0] - size, CROP_STEP):
        for left in range(0, img.shape[1] - size, CROP_STEP):
            inside = ((kept.cy > top) & (kept.cy < top + size)
                      & (kept.cx > left) & (kept.cx < left + size))
            if inside.sum() > best_count:
                best_count = inside.sum()
                crop = (top, left, size, size)
    return crop


def draw_tubes(ax, img, px, table, segments, manual, crop=None,
               labels=False):
    """Снимок с осями трубок, отрезками D2 и ручными замерами."""
    if crop:
        top, left, height, width = crop
        ax.imshow(img[top:top + height, left:left + width], cmap='gray',
                  interpolation='nearest')
    else:
        top, left = 0, 0
        height, width = img.shape
        ax.imshow(img, cmap='gray', interpolation='nearest')
    rejected = []
    for keep, coords in zip(table.keep, segments):
        if not keep:
            rejected.append(coords[:, ::-1] - [left, top])
    ax.add_collection(LineCollection(rejected, colors='0.75',
                                     linewidths=0.8,
                                     linestyles=(0, (2, 2)), alpha=0.8))
    for row, coords in zip(table.itertuples(), segments):
        if not row.keep:
            continue
        color = CMAP(NORM(row.dj))
        ax.plot(coords[:, 1] - left, coords[:, 0] - top, color=color, lw=1.4)
        half = 0.5 * row.dj / px
        xs = [row.cx - half * row.nx - left, row.cx + half * row.nx - left]
        ys = [row.cy - half * row.ny - top, row.cy + half * row.ny - top]
        ax.plot(xs, ys, color=color, lw=2.6, solid_capstyle='butt')
        ax.plot(xs, ys, color='k', lw=0.5)
        x_text = row.cx - left
        y_text = row.cy - top
        if labels and 0 < x_text < width and 0 < y_text < height:
            box = dict(boxstyle='round,pad=0.12', fc=color, ec='none',
                       alpha=0.85)
            ax.text(x_text + 6, y_text - 6, str(round(row.dj)),
                    color='white', fontsize=8, fontweight='bold', bbox=box)
    for (xa, ya), (xb, yb) in manual:
        ax.plot([xa - left, xb - left], [ya - top, yb - top], color='lime',
                lw=1.6)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def main():
    path = sys.argv[1]
    out = sys.argv[2]
    roi_folder = sys.argv[3] if len(sys.argv) > 3 else None
    user_crop = None
    if len(sys.argv) > 4:
        user_crop = [int(float(value)) for value in sys.argv[4].split(',')]
    os.makedirs(out, exist_ok=True)
    name = os.path.basename(path).rsplit('.', 1)[0].split('_')[-1]

    img, px, _ = read_sem(path)
    table, segments = measure_image(img, px, return_segments=True)
    kept = table[table.keep]
    median = kept.dj.median()
    print(name + ': участков оси', len(table), ', принято', len(kept),
          ', медиана D2', round(median, 1), 'нм')
    reasons = table.reason[table.reason != ''].value_counts()
    for reason, count in reasons.items():
        print('   отброшено (' + reason + '):', count)
    manual = read_rois(roi_folder)

    size = CROP_SIZE
    if user_crop and len(user_crop) > 2:
        size = user_crop[2]
    crop = choose_crop(img, table, size, user_crop)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6.3), layout='constrained',
                           gridspec_kw={'width_ratios':
                                        [img.shape[1] / img.shape[0], 1]})
    draw_tubes(ax[0], img, px, table, segments, manual)
    ax[0].add_patch(plt.Rectangle((crop[1], crop[0]), size, size,
                                  fill=False, ec='cyan', lw=1.5))
    plots.add_scalebar(ax[0], px, 500, img.shape)
    ax[0].set_title('весь кадр: принято ' + str(len(kept)) + ' участков из '
                    + str(len(table)) + ', медиана D₂ = '
                    + str(round(median)) + ' нм')
    draw_tubes(ax[1], img, px, table, segments, manual, crop, labels=True)
    plots.add_scalebar(ax[1], px, 100 if size <= 400 else 200, (size, size))
    ax[1].set_title('фрагмент (голубая рамка), подписи — D₂, нм')
    plots.add_panel_letter(ax[0], 'а')
    plots.add_panel_letter(ax[1], 'б')

    handles = [
        Line2D([], [], color=CMAP(0.6), lw=2.6,
               label='принятый участок: ось и отрезок длиной D₂ поперёк'),
        Line2D([], [], color='0.75', lw=1, ls=(0, (2, 2)),
               label='отброшенный участок оси (причины - scripts.sem_rejected)'),
    ]
    if manual:
        handles.append(Line2D([], [], color='lime', lw=1.6,
                              label='ручной замер в Fiji ('
                              + str(len(manual)) + ' отрезков)'))
    fig.legend(handles=handles, loc='outside lower center',
               ncol=len(handles), frameon=False)
    mappable = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    colorbar = fig.colorbar(mappable, ax=ax, fraction=0.02, pad=0.01,
                            shrink=0.9)
    colorbar.set_label('диаметр D₂ (Jackman), нм')
    fig.suptitle('трубки, найденные программой на СЭМ-снимке ' + name + ' ('
                 + str(round(px, 2)) + ' нм/пикс)')
    result = os.path.join(out, 'detected_' + name + '.png')
    fig.savefig(result)
    plt.close(fig)
    print('готово:', result)


if __name__ == '__main__':
    main()
