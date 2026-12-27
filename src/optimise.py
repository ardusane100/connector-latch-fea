"""Shape optimisation of the latch with Efficient Global Optimization (EGO).

    minimise    largest principal strain in the beam
    subject to  pull-out force  >= pull-out force of the starting design
                insertion force <= insertion force of the starting design
                hook length     <= hook length of the starting design (same envelope)
                strain, forces  from a full nonlinear mating cycle

Steps: Latin hypercube sample, one Kriging model for each response, then repeated batches of new designs that maximise
the expected improvement times the probability of meeting the constraints (Jones, Schonlau and Welch 1998).
A batch is filled with the Kriging believer rule (Ginsbourger et al. 2010).

    python3 src/optimise.py sample    python3 src/optimise.py search    python3 src/optimise.py report
"""
import sys, os
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from geometry import Design, hook_length
from simulate import cycle, summary
from kriging import Kriging

NAMES = ['h0', 'taper', 'r', 'a_in', 'a_out']
LOW, HIGH = np.array([0.8, 0.4, 0.2, 22., 45.]), np.array([1.6, 1.0, 0.8, 40., 65.])
LEVEL, WORKERS, TABLE = 3, 5, 'results/designs.txt'
HEAD = 'stage h0_mm taper r_mm a_in_deg a_out_deg insertion_N pullout_N strain mises_MPa   (stage 0: start, 1: sample, 2 and more: EGO batches)'
START = Design(); ENVELOPE = hook_length(START)
unit = lambda x: (np.asarray(x)-LOW)/(HIGH-LOW)
real = lambda z: LOW+np.asarray(z)*(HIGH-LOW)
fits = lambda x: np.array([hook_length(Design(*v)) <= ENVELOPE+1e-6 for v in np.atleast_2d(x)])


def evaluate(x):
    t = cycle(Design(*x), LEVEL); return np.full(4, np.nan) if t is None else summary(t)


def run(stage, designs):
    """Evaluate designs in parallel and append them to the table as they finish."""
    with Pool(WORKERS) as pool:
        for x, y in zip(designs, pool.imap(evaluate, designs)):
            new = not os.path.exists(TABLE)
            with open(TABLE, 'a') as f:
                if new: f.write('# '+HEAD+'\n')
                f.write(' '.join('%.6g' % v for v in [stage, *x, *y])+'\n')
            print(stage, np.round(x, 3), 'in %.2f N  out %.2f N  strain %.2f %%' % (y[0], y[1], 100*y[2]), flush=True)


def latin_hypercube(n, seed=7):
    """Latin hypercube of the unit cube. The return angle is redrawn above the smallest value the envelope allows."""
    rng = np.random.RandomState(seed); z = np.stack([(rng.permutation(n)+rng.rand(n))/n for _ in LOW], 1); x = real(z)
    room = ENVELOPE-hook_length(Design(a_in=30., a_out=50.))+1/np.tan(np.radians(30.))+1/np.tan(np.radians(50.))
    least = np.degrees(np.arctan(1/np.maximum(room-1/np.tan(np.radians(x[:, 3])), 1e-3)))
    x[:, 4] = np.maximum(least, LOW[4])+z[:, 4]*(HIGH[4]-np.maximum(least, LOW[4]))
    return x[least < HIGH[4]]


def load():
    T = np.atleast_2d(np.loadtxt(TABLE)); T = T[np.isfinite(T).all(1)]
    return T, T[:, 1:6], T[:, 6:10]


def models(X, Y):
    """Kriging models of the logarithm of insertion force, pull-out force and strain."""
    return [Kriging(unit(X), np.log(Y[:, k])) for k in range(3)]


def best(X, Y, tol=.005):
    ok = (Y[:, 1] >= Y[0, 1]*(1-tol)) & (Y[:, 0] <= Y[0, 0]*(1+tol)) & fits(X)
    return np.where(ok)[0][Y[ok, 2].argmin()]


def acquisition(z, M, eps, limit_in, limit_out):
    """Log of expected improvement times probability of feasibility (to be maximised)."""
    (i, si), (o, so), (e, se) = [m.predict(z) for m in M]; g = (np.log(eps)-e)/se
    ei = se*(g*norm.cdf(g)+norm.pdf(g))
    return np.log(np.maximum(ei, 1e-300))+norm.logcdf((o-np.log(limit_out))/so)+norm.logcdf((np.log(limit_in)-i)/si)


def propose(X, Y, q, seed):
    rng = np.random.RandomState(seed); X, Y, new = X.copy(), Y.copy(), []; M = models(X, Y); lim = Y[0, 0], Y[0, 1]
    for _ in range(q):
        b = best(X, Y); eps = Y[b, 2]
        z = np.concatenate([rng.rand(20000, 5), np.clip(unit(X[b])+rng.randn(10000, 5)*.08, 0, 1)]); z = z[fits(real(z))]
        a = acquisition(z, M, eps, *lim); top = z[np.argsort(-a)[:4]]
        cost = lambda v: -acquisition(np.clip(v, 0, 1)[None], M, eps, *lim)[0]+(0 if fits(real(np.clip(v, 0, 1)))[0] else 1e3)
        z = np.clip(min((minimize(cost, t, method='Nelder-Mead', options=dict(maxiter=250, initial_simplex=np.vstack([t, t+np.eye(5)*.03]))) for t in top), key=lambda r: r.fun).x, 0, 1)
        new.append(real(z)); y = [np.exp(m.predict(z[None])[0][0]) for m in M]            # believe the prediction, then continue
        X, Y = np.vstack([X, new[-1]]), np.vstack([Y, y+[0.]]); M = [Kriging(unit(X), np.log(Y[:, k]), M[k].theta) for k in range(3)]
    return np.array(new)


def optimum(M, limit_in, limit_out, seeds, seed=1):
    """Design of least predicted strain that meets the constraints, from the Kriging mean only."""
    rng = np.random.RandomState(seed); p = lambda z: [np.exp(m.predict(z)[0]) for m in M]
    z = np.concatenate([rng.rand(40000, 5)]+[np.clip(s+rng.randn(5000, 5)*.06, 0, 1) for s in seeds]); z = z[fits(real(z))]
    def cost(z):
        i, o, e = p(z); return np.log(e)+30*np.maximum(np.log(limit_out/o), 0)+30*np.maximum(np.log(i/limit_in), 0)
    f = lambda v: cost(np.clip(v, 0, 1)[None])[0]+(0 if fits(real(np.clip(v, 0, 1)))[0] else 1e3)
    r = min((minimize(f, t, method='Nelder-Mead', options=dict(maxiter=600, xatol=1e-4, fatol=1e-6)) for t in z[np.argsort(cost(z))[:5]]), key=lambda r: r.fun)
    return real(np.clip(r.x, 0, 1))


if __name__ == '__main__':
    if sys.argv[1] == 'sample':
        run(0, [START.vector()]); run(1, latin_hypercube(48))
    if sys.argv[1] == 'search':
        for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 8):
            T, X, Y = load(); stage = max(2, int(T[:, 0].max())+1); run(stage, propose(X, Y, WORKERS, stage))
            T, X, Y = load(); b = best(X, Y); print('batch', stage, 'best', X[b].round(3), Y[b].round(4), flush=True)
    if sys.argv[1] == 'report':
        T, X, Y = load(); b = best(X, Y); print(len(X), 'designs, best', X[b].round(3), Y[b].round(4), 'start', Y[0].round(4))
        S = T[:, 0] < 2; X, Y = X[S], Y[S]                     # the sample only: the search adds near copies of the optimum, which would flatter the test
        for n, m, y in zip(('insertion', 'pull-out', 'strain'), models(X, Y), np.log(Y.T)):
            p = m.leave_one_out(); print('%-10s leave-one-out error %.2f %% (rms), R2 %.4f' % (n, 100*np.sqrt(np.mean((np.exp(p-y)-1)**2)), 1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)))
