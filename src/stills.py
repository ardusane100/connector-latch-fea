"""The 3D images of the report. Run through render.py. Every image is drawn alone, with one stress scale for all of them."""
import numpy as np
from render import Scene, Result

VMAX = 72.                                       # 12 bands of 6 MPa
ISO = dict(focus=(4.85, -.05, 0), height=9.0, azimuth=32., elevation=24.)
RUNS = {'start': 'start3d_3', 'optimum': 'optimum3d_3'}


def picture(r, i, name, size=(2400, 1440), zero=False, half=False, line=2.6, **cam):
    s = Scene(size, VMAX); u = r.U[i].reshape(-1, 3)
    if zero: s.latch(r.X, r.faces, 0*u, np.zeros(len(r.X)), line, color=(.62, .76, .88)); s.catch(r.X[:, 0].max()+1.05)
    else: s.latch(r.X, r.all_faces if half else r.faces, u, r.mises(i), line, half=half); s.catch(r.catch[i], half)
    s.shoot('figs/raw/%s.png' % name, **(cam or ISO)); s.close()


def crop(names, margin=16):
    """Cut the white border, with one common frame for all images so that they stay comparable."""
    from PIL import Image
    im = [np.array(Image.open(n)) for n in names]; ink = np.any([(a < 250).any(2) for a in im], 0); r, c = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    for n, a in zip(names, im): Image.fromarray(a[max(r[0]-margin, 0):r[-1]+margin, max(c[0]-margin, 0):c[-1]+margin]).save(n)


def main():
    for n, run in RUNS.items():
        r = Result(run); k = r.moments(); print(n, k, {a: (round(float(r.force[i]), 2), round(float(r.t[i, 6]), 1), round(float(r.mises(i).max()), 1)) for a, i in k.items()}, flush=True)
        picture(r, 0, 'mesh_'+n, zero=True)
        for a in ('contact', 'insert', 'bent', 'pull', 'seated'): picture(r, k[a], a+'_'+n)
        picture(r, k['bent'], 'root_'+n, size=(1600, 1400), focus=(.75, -.75, 1), height=3.3, azimuth=28., elevation=20., line=3.)
        picture(r, k['pull'], 'hook_'+n, size=(1600, 1400), focus=(8.9, -.1, 1), height=3.6, azimuth=0., elevation=0., line=3.)
    whole = ['figs/raw/%s_%s.png' % (a, n) for a in ('contact', 'insert', 'bent', 'pull', 'seated') for n in RUNS]
    crop(whole); crop(['figs/raw/mesh_%s.png' % n for n in RUNS])
