"""Kriging (Gaussian process) surrogate with a Matern 5/2 kernel, one length scale per variable and a noise term.

The hyperparameters maximise the likelihood. The mean is constant. Variables are expected in the unit cube.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


class Kriging:
    def __init__(self, X, y, theta=None, seed=0):
        self.X, self.m, self.s = np.asarray(X, float), np.mean(y), np.std(y)
        self.y = (np.asarray(y, float)-self.m)/self.s; k = self.X.shape[1]
        if theta is None:                                       # log length scales, then log noise variance
            rng = np.random.RandomState(seed); starts = [np.r_[np.zeros(k), -9.]]+[np.r_[rng.uniform(-1, 2, k), rng.uniform(-13, -5)] for _ in range(5)]
            bounds = [(-2.5, 4.)]*k+[(-16., -3.)]
            theta = min((minimize(self._nll, t, bounds=bounds, method='L-BFGS-B') for t in starts), key=lambda r: r.fun).x
        self.theta = theta; self._nll(theta)

    def _corr(self, A, B):
        d = np.sqrt(((A[:, None]-B[None])**2*np.exp(-2*self.theta[:-1])).sum(-1)+1e-30)*5**.5
        return (1+d+d*d/3)*np.exp(-d)

    def _nll(self, theta):
        """Negative log likelihood with the best mean and process variance inserted."""
        self.theta = theta; n = len(self.y); R = self._corr(self.X, self.X)+np.eye(n)*(np.exp(theta[-1])+1e-10)
        try: self.L = cho_factor(R, lower=True)
        except np.linalg.LinAlgError: return 1e9
        one = np.ones(n); a = cho_solve(self.L, one); self.mu = a @ self.y/(a @ one)
        self.w = cho_solve(self.L, self.y-self.mu); self.var = (self.y-self.mu) @ self.w/n
        return .5*n*np.log(self.var)+np.log(np.diag(self.L[0])).sum()

    def predict(self, Z):
        """Mean and standard deviation at the points Z."""
        k = self._corr(np.atleast_2d(Z), self.X); v = cho_solve(self.L, k.T)
        sd = np.sqrt(np.maximum(self.var*(1-np.einsum('ij,ji->i', k, v)), 1e-14))
        return self.m+self.s*(self.mu+k @ self.w), self.s*sd

    def leave_one_out(self):
        """Prediction of every sample from all the others, with fixed hyperparameters (closed form)."""
        Ri = cho_solve(self.L, np.eye(len(self.y))); return self.m+self.s*(self.y-self.w/np.diag(Ri))
