"""Animation of the mating cycle, starting design and optimum side by side at the same catch position.

    pvpython --force-offscreen-rendering src/render.py frames K N      3D images of every N-th frame, from K
    python3 src/animation.py                                           adds labels and force curves, writes media/*.gif and *.mp4
"""
import sys, os, subprocess
import numpy as np

INSERT, PULL, HOLD = 84, 60, 14                  # frames of insertion, pull-out and the pauses
NAMES = ('start', 'optimum'); RUNS = ('start3d_3', 'optimum3d_3'); RAW = 'media/raw'
SIZE = (960, 640)
VIEW = dict(focus=(5.65, .1, 0), height=10.1, azimuth=32., elevation=24.)      # wide enough for the catch at both ends of its path


def timeline(t):
    """Catch travel to show in every frame, as an index (with fraction) into the saved steps of the curve t."""
    a, b = t[t[:, 0] == 0], t[t[:, 0] == 1]; ease = lambda n: .5-.5*np.cos(np.pi*np.linspace(0, 1, n))
    mix = lambda n: .6*np.linspace(0, 1, n)+.4*ease(n); i = np.arange(len(a))
    first = np.interp(a[0, 1]+(a[-1, 1]-a[0, 1])*mix(INSERT), a[:, 1], i)
    x = np.r_[a[-1, -1], b[:, -1]]; back = len(a)-1+np.interp(x[0]+(x[-1]-x[0])*mix(PULL), x, np.arange(len(x)))
    return np.r_[first, np.full(HOLD, first[-1]), back, np.full(HOLD, back[-1])]


def between(A, s): k = min(int(s), len(A)-2); w = s-k; return (1-w)*A[k]+w*A[k+1]


def render(k0, n):
    from render import Scene, Result; from stills import VMAX
    for name, run in zip(NAMES, RUNS):
        r = Result(run); T = timeline(r.t)
        for f in range(k0, len(T), n):
            out = '%s/%s_%03d.png' % (RAW, name, f)
            if os.path.exists(out): continue
            u = between(r.U, T[f]); s = Scene(SIZE, VMAX); s.latch(r.X, r.faces, u.reshape(-1, 3), r.at(u), 1.6); s.catch(between(r.catch, T[f])); s.shoot(out, **VIEW); s.close()


def compose():
    from multiprocessing import Pool
    os.makedirs('media/frames', exist_ok=True); n = len(timeline(np.loadtxt('results/%s.txt' % RUNS[0])))
    with Pool(4) as p: p.map(frame, range(n))
    src = ['-framerate', '20', '-i', 'media/frames/%03d.png']; ff = ['ffmpeg', '-y', '-v', 'error']
    subprocess.run(ff+src+['-vf', 'scale=1920:-2:flags=lanczos,format=yuv420p', '-c:v', 'libx264', '-crf', '15', '-preset', 'slow', 'media/connector_latch.mp4'], check=True)
    subprocess.run(ff+src+['-vf', 'fps=20,scale=1200:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle', '-loop', '0', 'media/connector_latch.gif'], check=True)


def frame(f):
    import style; from style import plt, colourbar, BLUE, RED; from PIL import Image
    t = [np.loadtxt('results/%s.txt' % r) for r in RUNS]; s = [timeline(v)[f] for v in t]
    fig = plt.figure(figsize=(12.8, 7.2)); fig.text(.5, .955, 'Connector latch: insertion, snap-in and pull-out', ha='center', va='center', fontsize=19)
    for k, (name, label) in enumerate(zip(NAMES, ('Starting design', 'Optimised design'))):
        a = fig.add_axes([.005+.445*k, .355, .445, .53]); a.imshow(np.array(Image.open('%s/%s_%03d.png' % (RAW, name, f)))); a.axis('off')
        fig.text(.2275+.445*k, .905, label, ha='center', va='center', fontsize=15, color=(BLUE, RED)[k])
        fig.text(.2275+.445*k, .355, 'highest beam stress  %4.1f MPa      force  %+.1f N' % (between(t[k][:, 6], s[k]), round(between(t[k][:, 2], s[k]), 1)+0.), ha='center', va='center', fontsize=12.5)
    colourbar(fig, [.905, .42, .016, .43], fontsize=11)
    a = fig.add_axes([.075, .075, .84, .235]); i0 = [np.sum(v[:, 0] == 0) for v in t]; w = lambda v, i: np.r_[v[:i, 1], 2*v[i-1, 1]-v[i:, 1]]
    for v, c, i, q in zip(t, (BLUE, RED), i0, s):
        x = w(v, i); a.plot(x, v[:, 2], color=c, lw=.9, alpha=.3); k = int(np.ceil(q)); xs, ys = between(x, q), between(v[:, 2], q); a.plot(np.r_[x[:k], xs], np.r_[v[:k, 2], ys], color=c, lw=2); a.plot(xs, ys, 'o', color=c, ms=7)
    e = t[0][i0[0]-1, 1]; a.axhline(0, color='.5', lw=.6); a.axvline(e, color='.5', lw=.6, ls=':'); a.set_xlim(0, w(t[0], i0[0])[-1]); a.set_ylim(-7.5, 7.5); a.set_ylabel('Axial force (N)'); a.set_xlabel('Catch path: insertion, then pull-out (mm)')
    a.text(e-.06, 6.9, 'insertion', ha='right', va='top', fontsize=12); a.text(e+.06, 6.9, 'pull-out', ha='left', va='top', fontsize=12)
    fig.savefig('media/frames/%03d.png' % f, dpi=150); plt.close(fig)


if __name__ == '__main__': compose()
