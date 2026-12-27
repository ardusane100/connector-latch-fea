"""Finite element runs after the optimisation: rounding, neighbours of the optimum, trade-off and friction.

    python3 src/studies.py final        recommended design = optimum rounded to drawing dimensions, results/recommended.txt
    python3 src/studies.py neighbours   one variable at a time, plus and minus 10 % of its range
    python3 src/studies.py tradeoff     least strain for other pull-out forces: predicted by Kriging, checked by FE
    python3 src/studies.py friction     both designs with friction coefficients from 0.15 to 0.35
"""
import sys, itertools
from multiprocessing import Pool
import numpy as np
from optimise import load, best, models, optimum, unit, real, fits, evaluate, LOW, HIGH, WORKERS, LEVEL, START, NAMES
from geometry import Design
from simulate import cycle, summary

STEP = np.array([.05, .05, .05, 1., 1.])         # rounding: 0.05 mm, 0.05, 1 degree


def save(name, head, rows): np.savetxt('results/%s.txt' % name, rows, fmt='%.6g', header=head); print(open('results/%s.txt' % name).read(), flush=True)


def recommended(): return np.loadtxt('results/recommended.txt')[1:6]


def final():
    """All 32 round-off corners of the optimum that fit the envelope, ranked by Kriging. The best three are checked by FE."""
    T, X, Y = load(); M = models(X, Y); b = best(X, Y); lo = np.floor(X[b]/STEP+1e-9)*STEP
    c = np.clip(np.array([lo+STEP*k for k in itertools.product((0, 1), repeat=5)]), LOW, HIGH); c = np.unique(c.round(6), axis=0); c = c[fits(c)]
    i, o, e = [np.exp(m.predict(unit(c))[0]) for m in M]; cost = np.log(e)+30*np.maximum(np.log(.997*Y[0, 1]/o), 0)+30*np.maximum(np.log(i/Y[0, 0]), 0); c = c[cost.argsort()[:3]]
    with Pool(3) as p: y = np.array(p.map(evaluate, c))
    ok = (y[:, 1] >= .99*Y[0, 1]) & (y[:, 0] <= Y[0, 0]); k = np.where(ok)[0][y[ok, 2].argmin()]
    print(c, y); save('recommended', 'recommended design (optimum rounded to 0.05 mm, 0.05 and 1 degree)\nrow h0_mm taper r_mm a_in_deg a_out_deg insertion_N pullout_N strain mises_MPa', [np.r_[0, c[k], y[k]]])


def neighbours():
    x = recommended(); D = []
    for k in range(5):
        for s in (-.1, .1): v = x.copy(); v[k] += s*(HIGH-LOW)[k]; D.append(v)
    with Pool(WORKERS) as p: y = p.map(evaluate, D)
    save('neighbours', 'variable (0 h0, 1 taper, 2 r, 3 a_in, 4 a_out)  sign  h0_mm taper r_mm a_in_deg a_out_deg insertion_N pullout_N strain mises_MPa', [np.r_[i//2, 2*(i % 2)-1, d, v] for i, (d, v) in enumerate(zip(D, y))])


def tradeoff():
    T, X, Y = load(); M = models(X, Y); F = np.arange(3.5, 9.01, .5); seeds = unit(X[np.argsort(Y[:, 2])[:20]]); D = np.array([optimum(M, Y[0, 0], f, seeds) for f in F])
    p = np.array([[np.exp(m.predict(unit(d)[None])[0][0]) for m in M] for d in D]); pick = np.arange(1, len(F), 2); y = np.full((len(F), 4), np.nan)
    with Pool(WORKERS) as pool: y[pick] = pool.map(evaluate, D[pick])
    save('tradeoff', 'target_pullout_N h0_mm taper r_mm a_in_deg a_out_deg | Kriging: insertion_N pullout_N strain | FE: insertion_N pullout_N strain mises_MPa', np.c_[F, D, p, y])


def _friction(a): t = cycle(Design(*a[0]), LEVEL, mu=a[1]); return summary(t) if t is not None else np.full(4, np.nan)


def friction():
    J = [(k, x, m) for k, x in enumerate((START.vector(), recommended())) for m in (.15, .2, .3, .35)]
    with Pool(WORKERS) as p: y = p.map(_friction, [j[1:] for j in J], chunksize=1)
    save('friction', 'design (0 start, 1 recommended) friction insertion_N pullout_N strain mises_MPa', [np.r_[k, m, v] for (k, _, m), v in zip(J, y)])


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
