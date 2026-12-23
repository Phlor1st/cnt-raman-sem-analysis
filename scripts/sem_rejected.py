"""Галерея отброшенных сечений: проверить глазами, что отбраковка верна.

На каждом фрагменте красный отрезок - где и какой диаметр намерила
программа, в заголовке - причина отбраковки. Нужна для каждой новой
партии снимков: если отброшены нормальные трубки, пороги в cnt/sem.py
надо пересмотреть.

Запуск из папки diplom:
    python3 -m scripts.sem_rejected <снимок.tiff> [папка вывода]
Выход: rejected_<кадр>.png.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from cnt import plots  # noqa: F401 (общее оформление графиков)
from cnt.sem import read_sem
from cnt.sem_checks import process_image

N_COLS = 6
WINDOW_NM = 300
# Без «короткий участок» и «нет краёв»: их слишком много и они понятны.
SHOWN = ['две трубки', 'толще диапазона', 'неровный профиль', 'размыто',
         'край кадра']


def draw_section(ax, img, px, row):
    """Фрагмент снимка вокруг сечения и отрезок намеренного диаметра."""
    half = int(WINDOW_NM / px)
    top = int(max(0, row.cy - half))
    left = int(max(0, row.cx - half))
    ax.imshow(img[top:int(row.cy) + half, left:int(row.cx) + half],
              cmap='gray', interpolation='nearest')
    length = 0.5 * row.dj / px
    xs = [row.cx - length * row.nx - left, row.cx + length * row.nx - left]
    ys = [row.cy - length * row.ny - top, row.cy + length * row.ny - top]
    ax.plot(xs, ys, color='r', lw=2)
    ax.set_title(row.reason + ', ' + str(round(row.dj)) + ' нм', fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def main():
    path = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else 'report/rejected'
    os.makedirs(out, exist_ok=True)
    name = os.path.basename(path).rsplit('.', 1)[0].split('_')[-1]
    img, px, _ = read_sem(path)
    table = process_image(img, px)
    shown = table[table.reason.isin(SHOWN)].sort_values('reason')
    print(name + ': принято', table.keep.sum(), ', показано отброшенных',
          len(shown))
    if len(shown) == 0:
        return
    n_rows = int(np.ceil(len(shown) / N_COLS))
    fig, axes = plt.subplots(n_rows, N_COLS,
                             figsize=(2.6 * N_COLS, 2.8 * n_rows),
                             squeeze=False)
    for ax, row in zip(axes.flat, shown.itertuples()):
        draw_section(ax, img, px, row)
    for ax in axes.flat[len(shown):]:
        ax.axis('off')
    fig.suptitle('кадр ' + name + ': отброшенные сечения')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'rejected_' + name + '.png'))
    plt.close(fig)


if __name__ == '__main__':
    main()
