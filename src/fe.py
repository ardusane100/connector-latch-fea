"""Finite element model: large displacements, frictional contact with a rigid catch, Newton iterations.

* 8-node plane-stress quadrilaterals (2D) or 20-node hexahedra (3D), both with reduced 2-point Gauss integration
* total Lagrangian formulation, linear elastic law between Green strain and second Piola-Kirchhoff stress
* the catch is a rigid rounded rectangle. Contact is found from its signed distance function and enforced
  by a penalty at many points along each element edge, with regularised Coulomb friction (return mapping)
"""
import itertools
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from geometry import NODES2, NODES3, WIDTH, WALL, LENGTH

E_MOD, NU = 2600.0, 0.38                      # representative unfilled PBT at room temperature
CATCH, CATCH_R = np.array([1.0, 1.5]), 0.2    # half size and edge radius of the catch
KN, KT = 4e4, 2e4                             # penalty stiffness, normal and tangential, per length of contact line (N/mm^2)
VOIGT = {2: ((0, 0), (1, 1), (0, 1)), 3: ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))}


def shape(x):
    """Serendipity shape functions and derivatives at the reference point x, for 2D and 3D."""
    x = np.asarray(x, float); dim = len(x); S = NODES2 if dim == 2 else NODES3
    N, dN = np.zeros(len(S)), np.zeros((len(S), dim)); f = 2**dim
    for a, s in enumerate(S):
        t = 1+x*s
        if a < f:                                             # corner node
            c, p = x @ s-(dim-1), np.prod(t); N[a] = p*c/f
            for i in range(dim): dN[a, i] = s[i]*(np.prod(np.delete(t, i))*c+p)/f
        else:                                                 # mid-side node
            m = int(np.where(s == 0)[0][0]); t[m] = 1-x[m]**2; N[a] = 2*np.prod(t)/f
            for i in range(dim): dN[a, i] = 2*np.prod(np.delete(t, i))*(s[i] if i != m else -2*x[m])/f
    return N, dN


def boundary(C, dim):
    """Element edges (2D) or faces (3D) that belong to one element only."""
    local = ([[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7]] if dim == 2 else
             [[0, 3, 2, 1, 11, 10, 9, 8], [4, 5, 6, 7, 12, 13, 14, 15], [0, 1, 5, 4, 8, 17, 12, 16],
              [1, 2, 6, 5, 9, 18, 13, 17], [2, 3, 7, 6, 10, 19, 14, 18], [3, 0, 4, 7, 11, 16, 15, 19]])
    count, corners = {}, 2 if dim == 2 else 4
    for c in C:
        for f in local: count.setdefault(tuple(sorted(c[f[:corners]])), []).append(c[f])
    return np.array([v[0] for v in count.values() if len(v) == 1])


class Latch:
    def __init__(self, X, C, mu=0.25, points=12):
        self.X, self.C, self.mu = X, C, mu
        self.n, self.dim = X.shape
        self.u = np.zeros(X.size)
        self.pairs = VOIGT[self.dim]
        self._elements(); self._supports(); self._contact_points(points)

    # ---- set-up -------------------------------------------------------------------------------------------------

    def _elements(self):
        X, C, dim, ne = self.X, self.C, self.dim, len(self.C)
        gauss = np.array(NODES2[:4] if dim == 2 else NODES3[:8])/np.sqrt(3)
        self.G, self.W, self.Ngp = [], [], [shape(g)[0] for g in gauss]
        for g in gauss:
            dN = shape(g)[1]; J = np.einsum('eai,aj->eij', X[C], dN); det = np.linalg.det(J)
            assert det.min() > 0, 'inverted element'
            self.G.append(np.einsum('aj,eji->eai', dN, np.linalg.inv(J)))
            self.W.append(det*(WIDTH if dim == 2 else 1.0))
        shear = E_MOD/2/(1+NU)
        if dim == 2:                                          # plane stress
            self.D = E_MOD/(1-NU**2)*np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1-NU)/2]])
        else:
            self.D = np.diag([2*shear]*3+[shear]*3); self.D[:3, :3] += E_MOD*NU/(1+NU)/(1-2*NU)
        self.dof = (dim*C[:, :, None]+np.arange(dim)).reshape(ne, -1); m = self.dof.shape[1]
        self.I, self.J = np.repeat(self.dof, m, 1).ravel(), np.tile(self.dof, (1, m)).ravel()
        # extrapolation from Gauss points to nodes: (bi/tri)linear in each element, then averaged between elements
        lin = lambda p: np.prod(1+np.asarray(p)*(NODES2[:4] if dim == 2 else NODES3[:8]), 1)/2**dim
        self.to_nodes = np.array([lin(p) for p in (NODES2 if dim == 2 else NODES3)]) @ np.linalg.inv(np.array([lin(g) for g in gauss]))
        self.valence = np.bincount(C.ravel(), minlength=self.n)

    def _supports(self):
        X, dim = self.X, self.dim
        fixed = [dim*np.where(X[:, 0] < -WALL+1e-6)[0]+i for i in range(dim)]
        if dim == 3: fixed.append(3*np.where(X[:, 2] < 1e-9)[0]+2)                # symmetry plane z = 0
        self.free = np.setdiff1d(np.arange(X.size), np.concatenate(fixed))

    def _contact_points(self, m):
        """Points on the upper surface that can meet the catch, with their tributary share of the contact line."""
        X, dim = self.X, self.dim; F = boundary(self.C, dim)
        near = (X[F, 0].min(1) > LENGTH/2) & (X[F, 1].min(1) > -1e-9)
        if dim == 3: near &= np.ptp(X[F, 2], 1) > 1e-6
        F = F[near]; q = -1+(2*np.arange(m)+1)/m; rows, vals, weight = [], [], []
        for f in F:
            if dim == 2:
                size = np.linalg.norm(X[f[1]]-X[f[0]])
                for a in q:
                    rows.append(f); vals.append([a*(a-1)/2, a*(a+1)/2, 1-a*a]); weight.append(size/m)
            else:
                area = np.linalg.norm(np.cross(X[f[1]]-X[f[0]], X[f[3]]-X[f[0]])); along = np.ptp(X[f[[0, 1]], 2]) < 1e-9
                for a in q:
                    for g, w in ((-.6**.5, 5/18), (0., 8/18), (.6**.5, 5/18)):
                        rows.append(f); vals.append(shape((a, g) if along else (g, a))[0]); weight.append(area*w/m/WIDTH)
        nc = len(rows); k = len(rows[0])
        P = sp.csr_matrix((np.ravel(vals), (np.repeat(np.arange(nc), k), np.ravel(rows))), shape=(nc, self.n))
        self.Xc, self.nc, self.wc = P @ X[:, :2], nc, np.array(weight)
        self.P = sp.kron(P, sp.csr_matrix(np.eye(dim)[:2])).tocsr()
        self.ft = self.ft_new = np.zeros((nc, 2))             # friction force at each contact point

    # ---- forces and stiffness -----------------------------------------------------------------------------------

    def internal(self, u, tangent=True):
        dim, C = self.dim, self.C; U = u[self.dof].reshape(len(C), -1, dim); nd = self.dof.shape[1]
        f, K = np.zeros(len(u)), 0.0; self.F, self.Egp, self.Sgp, self.energy = [], [], [], 0.0
        for G, W in zip(self.G, self.W):
            F = np.eye(dim)+np.einsum('eai,eaj->eij', U, G)
            E = .5*(np.swapaxes(F, 1, 2) @ F-np.eye(dim))
            ev = np.stack([E[:, i, j]*(1 if i == j else 2) for i, j in self.pairs], 1); S = ev @ self.D
            B = np.empty((len(C), len(self.pairs), nd))
            for c in range(dim):
                for v, (i, j) in enumerate(self.pairs):
                    B[:, v, c::dim] = F[:, c, i, None]*G[:, :, j]+(F[:, c, j, None]*G[:, :, i] if i != j else 0)
            f += np.bincount(self.dof.ravel(), np.einsum('eki,ek->ei', B, S*W[:, None]).ravel(), len(u))
            self.F.append(F); self.Egp.append(E); self.Sgp.append(S); self.energy += .5*np.einsum('ek,ek,e', S, ev, W)
            if tangent:
                SM = np.empty((len(C), dim, dim))
                for v, (i, j) in enumerate(self.pairs): SM[:, i, j] = SM[:, j, i] = S[:, v]
                k = np.swapaxes(B, 1, 2) @ (self.D @ B*W[:, None, None])                 # material part
                g = (G @ SM) @ np.swapaxes(G, 1, 2)*W[:, None, None]                     # geometric part
                for c in range(dim): k[:, c::dim, c::dim] += g
                K = K+k
        return f, sp.csc_matrix((K.ravel(), (self.I, self.J)), shape=(len(u),)*2) if tangent else None

    def contact(self, u, u0, c, c0, soft=1.0):
        """Contact force on the latch, its tangent and the resultant. c and c0: catch centre now and at the last step."""
        kn, kt, mu = KN*soft*self.wc, KT*soft*self.wc, self.mu
        x, x0 = (self.P @ u).reshape(-1, 2), (self.P @ u0).reshape(-1, 2)
        p = self.Xc+x-c; q = np.abs(p)-(CATCH-CATCH_R); sgn = np.where(p < 0, -1., 1.)
        qp = np.maximum(q, 0); dist = np.hypot(*qp.T); gap = dist+np.minimum(q.max(1), 0)-CATCH_R
        flat = np.where(q[:, :1] > q[:, 1:], [[1., 0.]], [[0., 1.]])
        n = np.where(dist[:, None] > 1e-12, qp/np.maximum(dist, 1e-12)[:, None], flat)*sgn
        t = np.stack([-n[:, 1], n[:, 0]], 1); on, rounded = gap < 0, (q > 0).all(1)
        fn = np.where(on, -kn*gap, 0.); slide = ((x-x0-(c-c0))*t).sum(1)
        trial = (self.ft*t).sum(1)-kt*slide; slip = np.abs(trial) > mu*fn
        ft = np.where(slip, mu*fn*np.sign(trial), trial)*on
        self.ft_new, self.on = ft[:, None]*t, on
        self.dissipated = -np.sum((ft*(slide+(ft-(self.ft*t).sum(1))/kt))[on])      # friction force times plastic slip
        self.penalty_energy = np.sum(np.where(on, .5*fn**2/kn+.5*ft**2/kt, 0))
        force = fn[:, None]*n+self.ft_new
        nn, tt, tn = (np.einsum('ni,nj->nij', a, b) for a, b in ((n, n), (t, t), (t, n))); w = lambda v: v[:, None, None]
        # on a rounded edge of the catch, normal and tangent rotate when the point moves: curv = 1/distance to the edge centre
        curv = np.where(rounded & on, 1/np.maximum(dist, 1e-9), 0); nt = np.swapaxes(tn, 1, 2)
        dtrial = kt*(1-((x-x0-(c-c0))*n).sum(1)*curv)+(self.ft*n).sum(1)*curv
        k = (w(kn*on)*nn-w(fn*curv)*tt+w(ft*curv)*nt
             + w(dtrial*(on & ~slip))*tt+w(mu*kn*np.sign(trial)*(on & slip))*tn)
        i = np.arange(2*self.nc).reshape(-1, 2)
        Kc = sp.csr_matrix((k.ravel(), (np.repeat(i, 2, 1).ravel(), np.tile(i, (1, 2)).ravel())), shape=(2*self.nc,)*2)
        return self.P.T @ force.ravel(), (self.P.T @ Kc @ self.P).tocsc(), force.sum(0)

    # ---- solution -----------------------------------------------------------------------------------------------

    def _newton(self, u, u0, c, c0, stages, itmax):
        fr = self.free
        for soft in stages:
            for it in range(itmax):
                fi, K = self.internal(u); fc, Kc, R = self.contact(u, u0, c, c0, soft); r = (fc-fi)[fr]
                if np.abs(r).max() < 1e-6*max(1, np.abs(fc).max()) and (it or soft < 1): break
                A = (K+Kc)[fr][:, fr].tocsc()
                du = splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.01, options=dict(SymmetricMode=True)).solve(r)
                if not np.isfinite(du).all() or np.abs(du).max() > 3: return None
                u[fr] += du*min(1, .3/max(np.abs(du).max(), 1e-12))
            else:
                return None
        self.u, self.ft = u, self.ft_new
        return R

    def step(self, c, c0, guess=None):
        """Move the catch from c0 to c. First a quick try from the extrapolated displacement. If that fails, the
        contact starts soft and is then stiffened, so the touching points settle before the stiff solution."""
        u0 = self.u.copy()
        if guess is not None:
            R = self._newton(guess.copy(), u0, c, c0, (1.,), 7)
            if R is not None: return R
        return self._newton(u0.copy(), u0, c, c0, (.03, 1.), 14)

    # ---- results at the nodes ----------------------------------------------------------------------------------

    def _average(self, gp):
        e = np.einsum('ag,ge...->ea...', self.to_nodes, np.array(gp)); out = np.zeros((self.n,)+e.shape[2:])
        np.add.at(out, self.C, e); return out/self.valence.reshape((-1,)+(1,)*(e.ndim-2))

    def nodal(self):
        """Von Mises stress (Cauchy) and largest principal strain (nominal) at the nodes, for the last solution."""
        s = []
        for F, S in zip(self.F, self.Sgp):
            SM = np.zeros((len(S), 3, 3)); F3 = np.tile(np.eye(3), (len(S), 1, 1)); F3[:, :self.dim, :self.dim] = F
            for v, (i, j) in enumerate(self.pairs): SM[:, i, j] = SM[:, j, i] = S[:, v]
            if self.dim == 2:                                 # thickness change in plane stress
                E = .5*(np.swapaxes(F, 1, 2) @ F-np.eye(2)); F3[:, 2, 2] = np.sqrt(1-2*NU/(1-NU)*np.trace(E, axis1=1, axis2=2))
            s.append(F3 @ SM @ np.swapaxes(F3, 1, 2)/np.linalg.det(F3)[:, None, None])
        s = self._average(s); dev = s-np.trace(s, axis1=1, axis2=2)[:, None, None]*np.eye(3)/3
        E = self._average(self.Egp)
        return np.sqrt(1.5*(dev**2).sum((1, 2))), np.sqrt(1+2*np.linalg.eigvalsh(E)[:, -1])-1
