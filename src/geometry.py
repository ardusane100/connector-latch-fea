"""Geometry of the cantilever latch and its structured mesh. Units: mm, N, MPa.

One block layout is used for every design and every refinement level. The 2D model uses the blocks
directly as 8-node quadrilaterals. The 3D model extrudes the same blocks over half of the width into
20-node hexahedra. A 2D and a 3D result can therefore be compared on the same in-plane mesh.
"""
from dataclasses import dataclass, astuple
import numpy as np
from scipy.optimize import brentq

# Fixed by the connector envelope
LENGTH = 8.0     # free length of the beam, wall to hook
WIDTH = 4.0      # width of the latch
HOOK = 1.0       # hook height (undercut)
FLAT = 0.3       # flat top of the hook
WALL = 2.0       # depth of the wall that carries the latch


@dataclass
class Design:
    """The five shape variables. The default is the starting design."""
    h0: float = 1.2       # beam thickness at the root
    taper: float = 1.0    # thickness at the hook divided by h0
    r: float = 0.3        # root fillet radius
    a_in: float = 30.0    # lead-in angle (deg)
    a_out: float = 50.0   # return angle (deg)

    def vector(self):
        return np.array(astuple(self))


def hook_length(d):
    """Length of the hook at its base. The optimisation may not exceed the starting value."""
    return HOOK/np.tan(np.radians(d.a_in))+FLAT+HOOK/np.tan(np.radians(d.a_out))


def key_points(d):
    """Corner points, fillet centres and tangent points of the outline. The top of the beam is y = 0."""
    slope = d.h0*(1-d.taper)/LENGTH                 # slope of the tapered lower face
    q = np.sqrt(1+slope**2)
    yc = -d.h0+slope*d.r-d.r*q                      # centre height of the lower fillet
    x1 = LENGTH+HOOK/np.tan(np.radians(d.a_out))    # hook top, side of the return face
    x2 = x1+FLAT                                    # hook top, side of the lead-in face
    x3 = LENGTH+hook_length(d)                      # tip
    tip = -d.h0*d.taper
    p = dict(w1=(0, yc), c1=(d.r, yc), t1=(d.r-d.r*slope/q, yc+d.r/q),
             w2=(0, d.r), c2=(d.r, d.r), t2=(d.r, 0),
             b1=(LENGTH, tip), b2=(x3, tip), b3=(x3, 0), h2=(x2, HOOK), h1=(x1, HOOK), b0=(LENGTH, 0))
    return {k: np.array(v, float) for k, v in p.items()}


def outline(d, n=60):
    """Closed polygon of the latch without the wall block, for drawings."""
    p = key_points(d)
    a1 = np.arctan2(*(p['t1']-p['c1'])[::-1])
    arc = lambda c, a, b: c+d.r*np.stack([np.cos(np.linspace(a, b, n)), np.sin(np.linspace(a, b, n))], 1)
    return np.concatenate([arc(p['c1'], np.pi, a1), [p[k] for k in ('b1', 'b2', 'b3', 'h2', 'h1', 'b0')],
                           arc(p['c2'], -np.pi/2, -np.pi)])


def _mid(t):
    """Move the mid-side positions (odd entries) half way between their corner nodes."""
    t = t.copy(); t[1::2] = (t[:-2:2]+t[2::2])/2; return t


def _towards_surfaces(n, g=1.3):
    """Positions 0 to 1 through the thickness, finer at both surfaces, where bending stress is highest."""
    return _mid(.5*(1+np.tanh(g*np.linspace(-1, 1, n+1))/np.tanh(g)))


def _growing(n, first):
    """Positions 0 to 1 with geometric growth, so that the first element has the relative length `first`."""
    f = lambda a: a/np.expm1(a)-first*n/2                       # slope at the start, n counts half elements
    a = brentq(f, 1e-6, 12) if f(1e-6) > 0 else 1e-6
    return _mid(np.expm1(a*np.linspace(0, 1, n+1))/np.expm1(a))


def _line(p, q, n, t=None):
    t = (np.linspace(0, 1, n+1) if t is None else t)[:, None]
    return np.asarray(p, float)+t*(np.asarray(q, float)-np.asarray(p, float))


def _patch(bottom, top, left, right):
    """Transfinite (Coons) interpolation of a grid from its four boundary curves."""
    u = np.linspace(0, 1, len(bottom))[:, None, None]
    v = np.linspace(0, 1, len(left))[None, :, None]
    corners = (1-u)*(1-v)*bottom[0]+u*(1-v)*bottom[-1]+(1-u)*v*top[0]+u*v*top[-1]
    return (1-v)*bottom[:, None]+v*top[:, None]+(1-u)*left[None]+u*right[None]-corners


def blocks(d, level):
    """Node grids of the seven blocks. Every edge division grows in proportion to `level`,
    so the levels form a systematic refinement. Grids include the mid-side nodes."""
    p = key_points(d)
    nt, nf, nx, nh, nv, nb = [2*level*k for k in (3, 4, 8, 4, 8, 2)]
    a1 = np.arctan2(*(p['t1']-p['c1'])[::-1])
    arc = lambda c, a, b: c+d.r*np.stack([np.cos(np.linspace(a, b, nf+1)), np.sin(np.linspace(a, b, nf+1))], 1)
    low, up = arc(p['c1'], np.pi, a1), arc(p['c2'], -np.pi, -np.pi/2)
    low[0], low[-1], up[0], up[-1] = p['w1'], p['t1'], p['w2'], p['t2']
    # curved interface between the wall block and the root
    s = _towards_surfaces(nt); th = -np.pi/2-np.pi*s
    mid, half = (p['w1'][1]+p['w2'][1])/2, (p['w2'][1]-p['w1'][1])/2
    el = np.stack([1.05*np.cos(th), mid+half*np.sin(th)], 1)
    el[0], el[-1] = p['w1'], p['w2']
    x = _growing(nx, 1.2*np.pi/2*d.r/(nf/2)/(LENGTH-d.r))          # beam elements grow away from the fillet
    g = [_patch(low, up, el, _line(p['t1'], p['t2'], nt, s)),                                        # root with fillets
         _patch(_line(p['t1'], p['b1'], nx, x), _line(p['t2'], p['b0'], nx, x),
                _line(p['t1'], p['t2'], nt, s), _line(p['b1'], p['b0'], nt, s)),                        # beam
         _patch(_line(p['b1'], p['b2'], nh), _line(p['b0'], p['b3'], nh),
                _line(p['b1'], p['b0'], nt, s), _line(p['b2'], p['b3'], nt, s)),                        # beam below the hook
         _patch(_line(p['b0'], p['b3'], nh), _line(p['h1'], p['h2'], nh),
                _line(p['b0'], p['h1'], nv), _line(p['b3'], p['h2'], nv))]                        # hook
    n3 = nt//3
    lo, hi, a, b = (0, -3.5), (0, 2.5), (-WALL, -3.5), (-WALL, 2.5)
    fan = lambda s, e: _line(s, e, nb, _mid(np.linspace(0, 1, nb+1)**.8))
    g += [_patch(_line(lo, a, n3), el[:n3+1], fan(lo, p['w1']), fan(a, el[n3])),
          _patch(_line(a, b, n3), el[n3:2*n3+1], fan(a, el[n3]), fan(b, el[2*n3])),
          _patch(_line(b, hi, n3), el[2*n3:], fan(b, el[2*n3]), fan(hi, p['w2']))]                # wall
    return g


# Reference coordinates of the serendipity nodes: corners first, then mid-side nodes
NODES2 = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]])
NODES3 = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
                   [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1], [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
                   [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])


def mesh(d, level, layers=0):
    """Nodes and elements. layers = 0 gives the 2D mesh, layers > 0 the number of hexahedra over half the width."""
    ids, X, C = {}, [], []

    def node(*p):
        key = tuple(round(float(v), 6) for v in p)
        if key not in ids:
            ids[key] = len(X); X.append(p)
        return ids[key]

    z = np.linspace(0, WIDTH/2, 2*layers+1)
    for g in blocks(d, level):
        for i in range(0, g.shape[0]-1, 2):
            for j in range(0, g.shape[1]-1, 2):
                e1, e2 = g[i+2, j]-g[i, j], g[i, j+2]-g[i, j]
                ccw = e1[0]*e2[1]-e1[1]*e2[0] > 0              # keep the element orientation positive
                at = lambda s: g[i+1+(s[0] if ccw else s[1]), j+1+(s[1] if ccw else s[0])]
                if not layers:
                    C.append([node(*at(s)) for s in NODES2])
                for k in range(0, 2*layers, 2):
                    C.append([node(*at(s), z[k+1+s[2]]) for s in NODES3])
    return np.array(X, float), np.array(C)
