"""Plots of the report, drawn only from the files in results/.

    python3 src/figures.py            all figures
    python3 src/figures.py geometry   one figure
"""
import sys, os, re
from style import *
from geometry import Design, outline, key_points, hook_length, LENGTH, WIDTH
from simulate import summary
START = Design(); path = lambda n: 'results/%s.txt' % n
table = lambda n: np.atleast_2d(np.loadtxt(path(n)))
VAR = ['$h_0$', '$\\tau$', '$r$', '$\\alpha$', '$\\beta$']


def best_design(): return Design(*table('recommended')[0, 1:6])


def save(fig, name): fig.savefig('figs/%s.pdf' % name); fig.savefig('figs/%s.png' % name, dpi=200); plt.close(fig)


def dim(a, p, q, text, off=(0, 0), ha='center', va='center'):
    """Dimension arrow from p to q."""
    a.annotate('', q, p, arrowprops=dict(arrowstyle='<|-|>', lw=.6, color='k', shrinkA=0, shrinkB=0, mutation_scale=7)); a.text((p[0]+q[0])/2+off[0], (p[1]+q[1])/2+off[1], text, ha=ha, va=va, fontsize=9)


def geometry():
    fig, ax = plt.subplots(2, 1, figsize=(6.7, 5.3)); fig.subplots_adjust(.01, .01, .99, .97, hspace=.03)
    for a, d, c, t in zip(ax, (START, best_design()), (BLUE, RED), ('(a) Starting design', '(b) Optimised design')):
        o, p = outline(d), key_points(d); wall = np.array([p['w1'], (0, -2.55), (-.8, -2.55), (-.8, 1.55), (0, 1.55), p['w2']]); P = np.vstack([o, wall[::-1][0:0], ])
        full = np.vstack([o, [(0, 1.55), (-.8, 1.55), (-.8, -2.55), (0, -2.55)]]); a.fill(*full.T, fc=c, alpha=.16, ec='none'); a.plot(*np.vstack([[(0, -2.55)], o, [(0, 1.55)]]).T, color=c, lw=1.5)
        for y in np.arange(-2.55, 1.4, .3): a.plot([-.8, -1.], [y+.2, y], color='.4', lw=.6)
        a.plot([-.8, -.8], [-2.55, 1.55], color='.3', lw=1)
        tip = p['b2'][0]; ext = lambda x, y0, y1: a.plot([x, x], [y0, y1], color='.45', lw=.45)
        ext(0, .35, 2.05); ext(LENGTH, .1, 2.05); dim(a, (0, 1.95), (LENGTH, 1.95), '$L$ = 8 mm', (0, .17)); ext(tip, .1, 2.05); dim(a, (LENGTH, 1.95), (tip, 1.95), '%.2f mm' % hook_length(d), (0, .17))
        x = 1.5; low = np.interp(x, [p['t1'][0], LENGTH], [p['t1'][1], p['b1'][1]]); dim(a, (.95, p['t1'][1]+.0), (.95, 0), '$h_0$ = %.4g mm' % d.h0, (.12, 0), 'left')
        dim(a, (7.55, p['b1'][1]), (7.55, 0), '$\\tau h_0$ = %.2f mm' % (d.h0*d.taper), (-.12, 0), 'right')
        a.annotate('$r$ = %.4g mm' % d.r, p['c1']+d.r*np.array([-.7071, .7071]), (1.0, -2.2), fontsize=9, va='center', arrowprops=dict(arrowstyle='-|>', lw=.6, color='k', mutation_scale=7))
        for q, s, ang, lab in ((p['b0'], 1, d.a_out, '$\\beta$ = %.4g°' % d.a_out), (p['b3'], -1, d.a_in, '$\\alpha$ = %.4g°' % d.a_in)):
            th = np.radians(np.linspace(0, ang, 30)); R = .42 if s > 0 else .75; a.plot(q[0]+s*R*np.cos(th), q[1]+R*np.sin(th), color='k', lw=.6); a.plot([q[0], q[0]+s*(R+.12)], [q[1]]*2, color='.45', lw=.45, ls='--')
        a.annotate('return angle '+'$\\beta$ = %.4g°' % d.a_out, p['b0']+.42*np.array([np.cos(np.radians(d.a_out/2)), np.sin(np.radians(d.a_out/2))]), (6.6, 1.1), fontsize=9, ha='right', va='center', arrowprops=dict(arrowstyle='-', lw=.5, color='.3'))
        a.annotate('lead-in angle\n'+'$\\alpha$ = %.4g°' % d.a_in, p['b3']+.75*np.array([-np.cos(np.radians(d.a_in/2)), np.sin(np.radians(d.a_in/2))]), (10.95, .85), fontsize=9, ha='left', va='center', arrowprops=dict(arrowstyle='-', lw=.5, color='.3'))
        a.text(-1., 2.62, t, fontsize=10.5, va='center', color=c, weight='bold'); a.set_xlim(-1.1, 12.4); a.set_ylim(-2.75, 2.85); a.set_aspect('equal'); a.axis('off')
    save(fig, 'geometry')


def richardson(h, f):
    """Observed order, extrapolated value and grid convergence index (%) from the three finest levels, Roache (1994)."""
    from scipy.optimize import brentq
    (h1, h2, h3), (f1, f2, f3) = h[-3:][::-1], f[-3:][::-1]; e21, e32 = f2-f1, f3-f2
    if e21*e32 <= 0: return np.nan, np.nan, 125*abs(e21/f1)                       # not monotonic: safety factor on the last change
    g = lambda p: e32/e21-(h3**p-h2**p)/(h2**p-h1**p)
    try: p = brentq(g, .2, 12)
    except ValueError: return np.nan, np.nan, 125*abs(e21/f1)
    p_used = min(p, 2.); r = (h2/h1)**p_used-1
    return p, f1-e21/((h2/h1)**p-1), 100*1.25*abs(e21/f1)/r


def levels(kind): return [l for l in range(1, 9) if os.path.exists(path(kind % l))]


def convergence():
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.45)); fig.subplots_adjust(.07, .19, .99, .90, wspace=.33); rows = []
    for kind, lab, m, c, fc in (('conv2d_%d', '2D, 8-node quadrilateral', 'o', 'k', 'w'), ('start3d_%d', '3D, 20-node hexahedron', 's', BLUE, BLUE)):
        L = levels(kind); S = np.array([summary(table(kind % l)) for l in L]); h = 1/np.array(L, float)
        for a, cols, f in ((ax[0], (2,), 100), (ax[1], (3,), 1), (ax[2], (0, 1), 1)):
            for j in cols: a.plot(h, f*S[:, j], '-'+m, color=c, mfc=fc, ms=4.5, label=lab if j != 1 else None)
        rows += [(kind[:-3], l, *s) for l, s in zip(L, S)]
        if len(L) > 2:
            for j in (2, 3):
                p, ex, gci = richardson(h, S[:, j]); print(kind, 'strain' if j == 2 else 'mises', 'order %.2f extrapolated %.5g GCI %.2f %%' % (p, ex, gci)); 
    for a, t in zip(ax, ('(a) Largest beam strain (%)', '(b) Largest beam stress (MPa)', '(c) Peak forces (N)')): a.set_title(t, fontsize=9.5); a.set_xlim(0, 1.08); a.set_xlabel('Relative element size'); a.tick_params(labelsize=8.5)
    ax[0].legend(fontsize=7.6, loc='lower left', handlelength=1.5, borderaxespad=.2); ax[0].set_ylim(1.4, 2.7); ax[2].set_ylim(4.5, 7.2); ax[2].text(.55, 6.68, 'insertion', ha='center', fontsize=8.5); ax[2].text(.55, 5.05, 'pull-out', ha='center', fontsize=8.5)
    save(fig, 'convergence')


def history():
    T = table('designs'); T = T[np.isfinite(T).all(1)]; n = np.arange(1, len(T)+1); ok = (T[:, 7] >= .995*T[0, 7]) & (T[:, 6] <= 1.005*T[0, 6]); e = 100*T[:, 8]; run = np.minimum.accumulate(np.where(ok, e, 99)); s = np.sum(T[:, 0] < 2)
    fig, a = plt.subplots(1, 2, figsize=(6.9, 2.75)); fig.subplots_adjust(.07, .16, .99, .93, wspace=.22); b = a[0]
    b.axvspan(0, s+.5, color='.94', lw=0); b.plot(n[~ok], e[~ok], 'x', color=GREY, ms=4, label='violates a force limit'); b.plot(n[ok], e[ok], 'o', color='k', mfc='w', ms=4, label='meets all limits'); b.step(n, run, where='post', color=RED, label='best so far')
    b.set_xlim(0, len(T)+1); b.set_ylim(.8, 3.5); b.set_xlabel('Finite element evaluation'); b.set_ylabel('Largest beam strain (%)'); b.legend(fontsize=8, loc='upper right'); b.text(s/2, .88, 'Latin hypercube', ha='center', fontsize=8.5); b.text((s+len(T))/2, .88, 'EGO search', ha='center', fontsize=8.5)
    b = a[1]; g = ~ok; r = table('recommended')[0]; o = table('tradeoff'); b.plot(T[g, 7], e[g], 'x', color=GREY, ms=4); b.plot(T[ok, 7], e[ok], 'o', color='k', mfc='w', ms=4)
    b.plot(o[:, 0], 100*o[:, 8], '-', color=RED, lw=1.2, label='least strain (Kriging)'); f = np.isfinite(o[:, 9]); b.plot(o[f, 10], 100*o[f, 11], 'D', color=RED, mfc='w', ms=4.5, label='least strain (FE check)')
    b.plot(T[0, 7], e[0], 's', color=BLUE, ms=7, label='starting design'); b.plot(r[7], 100*r[8], '*', color=RED, ms=12, label='optimised design'); b.axvline(T[0, 7], color=BLUE, lw=.7, ls=':'); b.set_xlim(1, 11); b.set_ylim(.8, 3.5); b.set_xlabel('Peak pull-out force (N)'); b.legend(fontsize=8, loc='upper right', numpoints=1)
    for b, t in zip(a, 'ab'): b.text(.02, .96, '(%s)' % t, transform=b.transAxes, va='top')
    save(fig, 'history')


def curves():
    fig, a = plt.subplots(1, 2, figsize=(6.9, 2.7)); fig.subplots_adjust(.07, .16, .99, .97, wspace=.22)
    for run, c, l in (('start3d_3', BLUE, 'starting design'), ('optimum3d_3', RED, 'optimised design')):
        t = table(run); i, o = t[t[:, 0] == 0], t[t[:, 0] == 1]; s = lambda v: np.r_[v[0, 1]*0, v[:, 1]]
        a[0].plot(i[:, 1], i[:, 2], color=c, label=l+', insertion'); a[0].plot(o[:, 1], o[:, 2], color=c, ls='--', label=l+', pull-out'); a[1].plot(i[:, 1], i[:, 6], color=c, label=l)
    a[0].axhline(0, color='.5', lw=.6); a[0].set_ylim(-7.5, 11.5); a[0].legend(fontsize=7.8, loc='upper right', ncol=1); a[0].set_ylabel('Axial force on the catch (N)'); a[1].set_ylabel('Largest beam stress (MPa)'); a[1].axhline(53, color='.5', lw=.9, ls='--'); a[1].text(2.95, 54.6, 'yield stress of a\ntypical unfilled PBT', fontsize=7.8, ha='center'); a[1].set_ylim(0, 90); a[1].legend(fontsize=8, loc='upper right')
    for b, t in zip(a, 'ab'): b.set_xlabel('Catch travel (mm)'); b.set_xlim(0, 5.4); b.text(.02, .96, '(%s)' % t, transform=b.transAxes, va='top')
    save(fig, 'curves')


def sensitivity():
    N, r, F = table('neighbours'), table('recommended')[0], table('friction'); base = {0: table('designs')[0, 6:10], 1: r[6:10]}
    fig, a = plt.subplots(1, 2, figsize=(6.9, 2.1)); fig.subplots_adjust(.075, .18, .99, .97, wspace=.24); b = a[0]
    for j, (col, c, h, l) in enumerate(((7, 'k', '', 'insertion force'), (8, '.55', '', 'pull-out force'), (9, RED, '', 'largest strain'))):
        s = [(N[2*k+1, col]-N[2*k, col])/2/r[col-1]*100 for k in range(5)]; b.bar(np.arange(5)+(j-1)*.26, s, .24, color=c, label=l)
    b.axhline(0, color='k', lw=.6); b.set_xticks(range(5)); b.set_xticklabels(['root\nthickness '+VAR[0], 'taper\n'+VAR[1], 'fillet\n'+VAR[2], 'lead-in\n'+VAR[3], 'return\n'+VAR[4]], fontsize=8.5); b.set_ylabel('Change of the result (%)'); b.legend(fontsize=8, loc='upper right')
    b = a[1]
    for k, c, l in ((0, BLUE, 'starting design'), (1, RED, 'optimised design')):
        f = F[F[:, 0] == k][:, 1:4]; f = np.vstack([f, [.25, *base[k][:2]]]); f = f[f[:, 0].argsort()]; b.plot(f[:, 0], f[:, 1], '-o', color=c, ms=4, label=l+', insertion'); b.plot(f[:, 0], f[:, 2], '--o', color=c, mfc='w', ms=4, label=l+', pull-out')
    b.set_xlabel('Friction coefficient'); b.set_ylabel('Peak force (N)'); b.legend(fontsize=7.8, loc='upper left'); b.set_ylim(2, None)
    top = b.get_ylim()[1]; b.set_ylim(2, top*1.45)
    a[0].text(.40, .96, '(a)', transform=a[0].transAxes, va='top'); b.text(.98, .96, '(b)', transform=b.transAxes, va='top', ha='right'); save(fig, 'sensitivity')


if __name__ == '__main__':
    for n in sys.argv[1:] or ('geometry', 'convergence', 'history', 'curves', 'sensitivity'): globals()[n]()
