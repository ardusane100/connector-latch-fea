"""One full mating cycle: the catch is pushed over the hook until it snaps in, then pulled back until the hook releases.

    python3 src/simulate.py NAME LEVEL LAYERS [h0 taper r a_in a_out]     LAYERS = 0 for the 2D model
"""
import sys, time
import numpy as np
from geometry import Design, mesh, LENGTH, key_points
from fe import Latch, CATCH

CLEARANCE = 0.1                                       # between the catch and the top of the beam
COLUMNS = ('leg travel_mm axial_N normal_N deflection_mm beam_strain beam_mises_MPa '
           'strain_energy_mJ friction_work_mJ contact_energy_mJ external_work_mJ catch_x_mm')


def cycle(d, level=2, layers=0, mu=0.25, step=0.05, history=None, verbose=False, legs=2, points=12):
    """Returns a table with one row per converged step (see COLUMNS), or None if the solution stops."""
    t0 = time.time(); X, C = mesh(d, level, layers); m = Latch(X, C, mu, points); full = 2 if layers else 1
    if verbose: print(len(C), 'elements,', len(X), 'nodes', flush=True)
    p = key_points(d); y = CLEARANCE+CATCH[1]; beam = X[:, 0] < LENGTH-1.0          # the beam without the hook region
    start = pos = p['b3'][0]+.05+CATCH[0]; seated = LENGTH-.35-CATCH[0]
    end = p['h1'][0]+.1+CATCH[0]*.35                                                # catch edge is past the return face
    rows, U, c0, work, heat, R0 = [], [], np.array([pos, y]), 0., 0., np.zeros(2)
    for leg, (goal, sign) in enumerate(((seated, -1), (end, 1))[:legs]):
        h, before, last, fine, tried, states = step, None, 1., None, set(), []
        while abs(goal-pos) > 1e-9:
            limit = step/8 if fine is not None and (pos-fine)*sign < 0 else 1e9     # inside the refined window of a force peak
            new = pos+sign*min(h, limit, abs(goal-pos)); c = np.array([new, y]); old = m.u
            states = states[-2:]+[(m.u, m.ft, pos, c0, work, heat, R0, len(rows))]
            R = m.step(c, c0, None if before is None else m.u+(m.u-before)*abs(new-pos)/last)
            if R is None:
                h, before = abs(new-pos)/2, None
                if h < 1e-5:
                    if verbose: print('stopped at', pos)
                    return None
                continue
            R = full*R
            # The axial force has a sharp peak when the catch reaches a corner of the hook. When a coarse step has passed
            # a peak, go back up to three steps and cross it again with steps eight times smaller.
            if limit > 1e8 and abs(R0[0]) > .5 and abs(R[0]) < .97*abs(R0[0]) and leg not in tried and len(states) > 1:
                tried.add(leg); fine = new
                m.u, m.ft, pos, c0, work, heat, R0, k = states[0]; rows, U, before = rows[:k], U[:k], None
                states = []; continue
            work += .5*(R+R0)[0]*(c-c0)[0]; heat += full*m.dissipated
            before, last, pos, c0 = old, abs(new-pos), new, c
            mises, strain = m.nodal()
            rows.append([leg, abs(pos-start), -R[0], -R[1], -m.u.reshape(-1, m.dim)[:, 1].min(), strain[beam].max(), mises[beam].max(),
                         full*m.energy, heat, full*m.penalty_energy, work, pos])
            if history is not None: U.append(m.u.astype(np.float32))
            h = min(3*step if np.abs(R-R0).max() < .01 else step, 1.6*h) if limit > 1e8 else step/8; R0 = R
            if verbose and len(rows) % 10 == 0: print('leg %d  travel %.2f mm  axial %.2f N  %.0f s' % (leg, rows[-1][1], rows[-1][2], time.time()-t0), flush=True)
        if history: np.savez_compressed(history, X=X, C=C, u=np.array(U), catch=np.array(rows)[:, -1])
    return np.array(rows)


def summary(t):
    """Peak insertion force, peak pull-out force, largest strain and von Mises stress in the beam."""
    i, o = t[t[:, 0] == 0], t[t[:, 0] == 1]
    return np.array([i[:, 2].max(), -o[:, 2].min() if len(o) else np.nan, t[:, 5].max(), t[:, 6].max()])


if __name__ == '__main__':
    name, level, layers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    d = Design(*map(float, sys.argv[4:9])) if len(sys.argv) > 4 else Design()
    t = cycle(d, level, layers, history='results/%s_history.npz' % name, verbose=True)
    np.savetxt('results/%s.txt' % name, t, fmt='%.6g', header='%s\n%s' % (d, COLUMNS))
    s = summary(t); print('%s: insertion %.3f N, pull-out %.3f N, strain %.3f %%, Mises %.2f MPa' % (name, s[0], s[1], 100*s[2], s[3]))
    e = t[-1]; print('energy: external work %.4f = strain %.4f + friction %.4f + contact %.4f mJ' % (e[10], e[7], e[8], e[9]))
