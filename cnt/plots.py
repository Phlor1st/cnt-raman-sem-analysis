"""Одно оформление для всех графиков диплома."""
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

matplotlib.use('Agg')

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 8.5,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.6,
    'legend.frameon': True,
    'legend.framealpha': 0.9,
    'legend.edgecolor': '0.7',
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
})


def add_panel_letter(ax, letter):
    """Буква панели (а), (б) ... в левом верхнем углу."""
    box = dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.8)
    ax.text(0.02, 0.97, '(' + letter + ')', transform=ax.transAxes,
            va='top', ha='left', fontsize=11, fontweight='bold', bbox=box)


def add_scalebar(ax, nm_per_px, length_nm, img_shape, color='white'):
    """Масштабная линейка в правом нижнем углу снимка."""
    height, width = img_shape[:2]
    length = length_nm / nm_per_px
    x0 = width - length - 0.04 * width
    y0 = height - 0.06 * height
    ax.add_patch(Rectangle((x0 - 0.02 * width, y0 - 0.08 * height),
                           length + 0.04 * width, 0.11 * height,
                           color='black', alpha=0.55, lw=0))
    ax.add_patch(Rectangle((x0, y0), length, 0.012 * height, color=color))
    ax.text(x0 + length / 2, y0 - 0.015 * height, '%g нм' % length_nm,
            color=color, ha='center', va='bottom', fontsize=9,
            fontweight='bold')


def get_ecdf(values):
    """Эмпирическая функция распределения: x и F(x)."""
    xs = sorted(values)
    n = len(xs)
    ys = []
    for i in range(n):
        ys.append((i + 1) / n)
    return xs, ys
