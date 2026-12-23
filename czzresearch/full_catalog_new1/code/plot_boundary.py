"""Redraw both JUST boundary panels from the original 5 and 1 degree bins."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.backends.backend_agg import FigureCanvasAgg

REPORT = Path(__file__).resolve().parents[1] / 'results/full_spherical_v2/report'
BLUE, GREEN, GREY = '#305776', '#008579', '#536572'
SMALL = 10  # Annotation threshold only. All non-empty bins are plotted.


def series(rows, width, scope):
    part = sorted((r for r in rows if int(r['bin_width_deg']) == width
                   and r['scope'] == scope), key=lambda r: float(r['b_low_deg']))
    x = np.array([(float(r['b_low_deg']) + float(r['b_high_deg'])) / 2 for r in part])
    n = np.array([int(r['n_initially_blind']) for r in part])
    k = np.array([int(r['n_solved']) for r in part])
    if not (np.all(np.diff(x) == width) and np.all((0 <= k) & (k <= n))):
        raise ValueError('Missing bins or invalid counts')
    pct = np.divide(100.0*k, n, out=np.full(x.shape, np.nan), where=n>0)
    return x, n, pct


def panel(ax, rows, width):
    x, n, y = series(rows, width, 'all')
    gx, gn, gy = series(rows, width, 'interior')
    assert np.array_equal(x, gx) and np.all(gn <= n)
    small = (gn > 0) & (gn < SMALL)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#DDE3E5', linewidth=.65)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#454D52')
    ax.set_ylim(0, 107)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel('旋转解决率（%）', labelpad=8)
    ax.set_xlabel('中央星银纬 b（°）', labelpad=6)
    ax.tick_params(axis='both', length=3.5, pad=5)
    # Keep the rim of the blue circle visible wherever the two series coincide.
    ax.plot(x, y, color=BLUE, lw=2, marker='o', ms=5.5, zorder=2)
    overlap = np.isfinite(y) & np.isclose(y, gy)
    ax.plot(x[overlap], y[overlap], 'o', color=BLUE, ms=9, zorder=3)
    ax.plot(gx, gy, color=GREEN, lw=2.1, zorder=4)
    regular = gn >= SMALL
    ax.plot(gx[regular], gy[regular], 's', ms=5.9, color=GREEN, mec='white',
            mew=.55, zorder=5)
    ax.plot(gx[small], gy[small], 's', ms=7.0, mfc='white', mec=GREEN, mew=1.7, zorder=6)
    for px, py, count in zip(gx[small], gy[small], gn[small]):
        ax.annotate(str(count), (px,py), xytext=(0,-9), textcoords='offset points',
                    ha='center', va='top', fontsize=12, weight='bold', color='#006E65')
    if width == 5:
        ax.set_xlim(-90,90)
        ax.set_xticks(range(-90,91,15))
        ax.set_title('不同银纬的旋转解决率（5° 分箱）', loc='left', pad=15, weight='bold', fontsize=17)
        ax.text(0, 55, '无中央星样本', ha='center', va='center', fontsize=11, color=GREY)
    else:
        ax.set_xlim(37,49)
        ax.set_xticks(range(37,50))
        ax.set_title('北侧赤纬边界附近的旋转解决率（1° 分箱）',loc='left',
                     pad=13, fontsize=15, weight='bold')
        ax.axvline(42.60, color='#AE4D25', ls='--', lw=1.6, zorder=1)
        ax.text(42.78, 40, '赤纬边界影响的理论最北界\nb = +42.60°', color='#A44923',
                fontsize=11.5, va='center', linespacing=1.45)


def draw(report=REPORT, output=None, dpi=200):
    with (report/'rotation_boundary_latitude_bins.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    with mpl.rc_context({'font.family':'sans-serif',
                         'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','Noto Sans SC','DejaVu Sans'],
                         'font.size':11.5, 'axes.labelsize':12, 'axes.unicode_minus':False}):
        fig = Figure(figsize=(12.8,9.4),dpi=dpi,facecolor='white')
        FigureCanvasAgg(fig)
        a = fig.add_axes([.078,.557,.9,.351])
        b = fig.add_axes([.078,.095,.9,.312])
        panel(a,rows,5)
        panel(b,rows,1)
        handles=[Line2D([],[],color=BLUE,marker='o',lw=2,ms=6,label='全部初始盲视场'),
                 Line2D([],[],color=GREEN,marker='s',lw=2,ms=6,label='扫掠范围完全在覆盖区内'),
                 Line2D([],[],color=GREEN,marker='s',mfc='white',mew=1.6,ls='none',
                        ms=7,label='少于 10 个（数字为样本数）')]
        fig.legend(handles=handles, loc='center right', bbox_to_anchor=(.99,.941),
                   frameon=False, ncol=3, columnspacing=1.25, handletextpad=.55, fontsize=10.5)
        fig.savefig(output or report/'rotation_boundary_comparison.png',dpi=dpi)


if __name__ == '__main__':
    draw()

