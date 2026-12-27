"""Plot style of the report. One colour has one meaning everywhere: blue = starting design, red = optimised design."""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
BLUE, RED, GREY = '#1f4e8c', '#c0392b', '#8a8f98'
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 10, 'axes.linewidth': .7, 'pdf.fonttype': 42, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'legend.frameon': False, 'savefig.dpi': 300, 'lines.linewidth': 1.4})
BANDS = [(0, 0, 1), (0, .36, 1), (0, .725, 1), (0, 1, .91), (0, 1, .545), (0, 1, .18), (.18, 1, 0), (.545, 1, 0), (.91, 1, 0), (1, .725, 0), (1, .36, 0), (1, 0, 0)]


def colourbar(fig, box, vmax=72., fontsize=8, title='von Mises\nstress (MPa)', horizontal=False):
    a = fig.add_axes(box); n = len(BANDS)
    for i, c in enumerate(BANDS): a.add_patch(Rectangle((i, 0) if horizontal else (0, i), 1, 1, fc=c, ec='k', lw=.35))
    a.set_xlim(*((0, n) if horizontal else (0, 1))); a.set_ylim(*((0, 1) if horizontal else (0, n))); k = np.arange(0, n+1, 2); lab = ['%g' % v for v in k*vmax/n]
    if horizontal: a.set_xticks(k); a.set_xticklabels(lab, fontsize=fontsize); a.set_yticks([]); a.set_title(title.replace('\n', ' '), fontsize=fontsize, pad=3); a.tick_params(length=0, pad=2, top=False)
    else: a.set_yticks(k); a.set_yticklabels(lab, fontsize=fontsize); a.yaxis.tick_right(); a.set_xticks([]); a.set_title(title, fontsize=fontsize, pad=6); a.tick_params(length=0, pad=3)
    return a
