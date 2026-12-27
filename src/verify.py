"""Checks of the finite element code against exact or independent results. Writes results/verification.txt.

    python3 src/verify.py
"""
import numpy as np
from scipy.sparse.linalg import splu
from geometry import Design, mesh, outline, blocks, LENGTH, WIDTH, WALL
import fe
from fe import Latch, E_MOD

lines = []
def note(text, value):
    lines.append('%-78s %s' % (text, value)); print(lines[-1], flush=True)


def exact_area(d):
    x, y = outline(d, 2000).T; latch = .5*abs(x @ np.roll(y, -1)-y @ np.roll(x, -1)); return latch+WALL*6.0


def patch_test(m, dim):
    """A linear displacement field on the curved mesh must give a uniform stress and no internal nodal force."""
    H = 1e-2*np.array([[1., .4, .2], [-.3, .7, .1], [.2, -.5, -.6]])[:dim, :dim]; f, _ = m.internal((m.X @ H.T).ravel(), False)
    from fe import boundary
    inner = np.setdiff1d(np.arange(m.n), boundary(m.C, dim)); f = f.reshape(-1, dim)
    S = np.concatenate(m.Sgp); return np.abs(f[inner]).max()/np.abs(f).max(), np.ptp(S, 0).max()/np.abs(S).max()


for dim, layers in ((2, 0), (3, 2)):
    d = Design(1.2, .5, .6); X, C = mesh(d, 2, layers); m = Latch(X, C); name = 'Q8' if dim == 2 else 'HEX20'
    note(name+': mesh volume / exact volume', '%.6f' % (sum(w.sum() for w in m.W)/exact_area(d)/(WIDTH if dim == 2 else WIDTH/2)))
    a, b = patch_test(m, dim); note(name+': patch test, force at inner nodes / largest force', '%.1e' % a); note(name+': patch test, scatter of the uniform stress', '%.1e' % b)
    c, s = np.cos(.7), np.sin(.7); Q = np.eye(dim); Q[:2, :2] = [[c, -s], [s, c]]
    note(name+': rigid rotation by 40 deg, largest nodal force (N)', '%.1e' % np.abs(m.internal((X @ Q.T-X).ravel(), False)[0]).max())
    # consistent tangent, elements and contact together, against central differences in a state with contact
    rng = np.random.RandomState(1); u = 1e-3*rng.randn(X.size); v = rng.randn(X.size); h = 1e-6; catch = np.array([10.6, 1.5+.6])
    g = lambda u: m.internal(u, False)[0]-m.contact(u, np.zeros(X.size), catch, catch+[.01, 0])[0]
    K = m.internal(u)[1]-(-m.contact(u, np.zeros(X.size), catch, catch+[.01, 0])[1]); n = (g(u+h*v)-g(u-h*v))/(2*h)
    err = np.abs(n-K @ v)/np.abs(n).max()
    note(name+': tangent against finite differences, with sliding contact at %d points' % m.on.sum(), '%.1e' % err.max())

# small tip load on the uniform beam against Timoshenko beam theory (sag of the middle below the chord, so the wall does not matter)
for dim, layers, nu in ((2, 0, .38), (3, 2, 0.), (3, 2, .38)):      # nu = 0 removes the plate effect that beam theory does not know
    fe.NU = nu; X, C = mesh(Design(), 3, layers); m = Latch(X, C); e = np.where(np.abs(X[:, 0]-X[:, 0].max()) < 1e-6)[0]
    load, w = -.01, np.zeros(X.size); f = np.zeros(X.size); f[dim*e+1] = load/len(e)*(1 if dim == 2 else .5)
    K = m.internal(m.u)[1]; w[m.free] = splu(K[m.free][:, m.free].tocsc()).solve(f[m.free]); w = w.reshape(-1, dim)[:, 1]
    top = np.where((np.abs(X[:, 1]) < 1e-9) & (X[:, 0] > 1) & (X[:, 0] < 7.99) & (True if dim == 2 else X[:, 2] < 1e-9))[0]; top = top[X[top, 0].argsort()]
    k = top[[2, len(top)//2, -3]]; x = X[k, 0]; h0, a = 1.2, X[:, 0].max(); I = WIDTH*h0**3/12
    beam = load/(E_MOD*I)*(a*x**2/2-x**3/6)+load*x/(5/6*E_MOD/2/(1+nu)*WIDTH*h0)
    sag = lambda v: v[1]-np.interp(x[1], x[[0, 2]], v[[0, 2]])
    note('%s, nu = %.2f: bending of the uniform beam, FE / beam theory' % ('Q8' if dim == 2 else 'HEX20', nu), '%.4f' % (sag(w[k])/sag(beam)))
open('results/verification.txt', 'w').write('\n'.join(lines)+'\n')
