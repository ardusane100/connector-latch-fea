"""3D images of the finite element results with VTK: von Mises contours on the deformed hexahedral mesh.

Works with ParaView's Python (pvpython). Every 8-node element face is drawn with its quadratic shape functions,
so curved edges and the stress field look as they were solved. The half model is mirrored about the symmetry plane.

    pvpython --force-offscreen-rendering src/render.py stills     images for the report, into figs/raw
    pvpython --force-offscreen-rendering src/render.py frames K N frames K, K+N, K+2N ... of the animation
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
np.bool = bool                                   # alias that this VTK version still expects
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from geometry import WIDTH, LENGTH
from fe import Latch, shape, boundary, CATCH, CATCH_R

BANDS = [(0, 0, 1), (0, .36, 1), (0, .725, 1), (0, 1, .91), (0, 1, .545), (0, 1, .18), (.18, 1, 0), (.545, 1, 0), (.91, 1, 0), (1, .725, 0), (1, .36, 0), (1, 0, 0)]
CATCH_Y = 0.1+CATCH[1]
SUB = 6                                          # subdivisions of each element face


def polydata(points, polys=None, lines=None, scalars=None):
    pd = vtk.vtkPolyData(); p = vtk.vtkPoints(); p.SetData(numpy_to_vtk(np.ascontiguousarray(points, float), deep=True)); pd.SetPoints(p)
    for cells, put in ((polys, pd.SetPolys), (lines, pd.SetLines)):
        if cells is None: continue
        a = np.hstack([np.full((len(cells), 1), cells.shape[1]), cells]).astype(np.int64).ravel(); c = vtk.vtkCellArray()
        c.SetCells(len(cells), numpy_to_vtk(a, deep=True, array_type=vtk.VTK_ID_TYPE)); put(c)
    if scalars is not None: s = numpy_to_vtk(np.ascontiguousarray(scalars, float), deep=True); pd.GetPointData().SetScalars(s)
    return pd


class Scene:
    def __init__(self, size, vmax, bands=True):
        self.size, self.vmax = size, vmax; self.ren = vtk.vtkRenderer(); self.ren.SetBackground(1, 1, 1)
        self.win = vtk.vtkRenderWindow(); self.win.SetOffScreenRendering(1); self.win.SetMultiSamples(0); self.win.SetSize(2*size[0], 2*size[1]); self.win.AddRenderer(self.ren)
        self.lut = vtk.vtkLookupTable(); self.lut.SetNumberOfTableValues(12); self.lut.SetRange(0, vmax)
        for i, c in enumerate(BANDS): self.lut.SetTableValue(i, *c, 1.)
        self.lut.Build(); self.ren.RemoveAllLights()
        for pos, power in (((3, 8, 10), .55), ((-8, 3, 6), .25)):
            l = vtk.vtkLight(); l.SetLightTypeToCameraLight(); l.SetPosition(*pos); l.SetIntensity(power); self.ren.AddLight(l)

    def _actor(self, pd, color=None, width=None, normals=False, ambient=.55):
        if normals:
            f = vtk.vtkPolyDataNormals(); f.SetInputData(pd); f.SetFeatureAngle(35); f.SplittingOn(); f.ConsistencyOff(); f.Update(); pd = f.GetOutput()
        m = vtk.vtkPolyDataMapper(); m.SetInputData(pd)
        if color is None: m.SetLookupTable(self.lut); m.SetScalarRange(0, self.vmax); m.InterpolateScalarsBeforeMappingOn(); m.ScalarVisibilityOn()
        else: m.ScalarVisibilityOff()
        if width: m.SetResolveCoincidentTopologyToPolygonOffset(); m.SetRelativeCoincidentTopologyLineOffsetParameters(-1, -1)
        a = vtk.vtkActor(); a.SetMapper(m); p = a.GetProperty()
        if color is not None: p.SetColor(*color)
        if width: p.SetLineWidth(width); p.LightingOff()
        else: p.SetAmbient(ambient); p.SetDiffuse(.75); p.SetSpecular(.06); p.SetSpecularPower(25)
        self.ren.AddActor(a); return a

    def latch(self, X, faces, u, value, line=2.2, color=None, half=False):
        g = np.linspace(-1, 1, SUB+1); N = np.array([shape((a, b))[0] for a in g for b in g]); x = X+u; n = SUB+1
        cell = np.array([[i*n+j, (i+1)*n+j, (i+1)*n+j+1, i*n+j+1] for i in range(SUB) for j in range(SUB)])
        rim = np.r_[np.arange(n)*n, SUB*n+np.arange(1, n), (np.arange(SUB)[::-1])*n+SUB, np.arange(SUB)[::-1]]
        for s in (1,) if half else (1, -1):
            y = x*[1, 1, s]; P = np.einsum('ka,fac->fkc', N, y[faces]).reshape(-1, 3); V = np.einsum('ka,fa->fk', N, value[faces]).ravel()
            base = np.arange(len(faces))[:, None]*len(N); quads = (base[:, None]+cell[None]).reshape(-1, 4)
            # weld the points of neighbouring faces so that the surface is shaded smoothly
            key, first, inv = np.unique(np.round(P, 6), axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
            q = inv[quads]; q = q[:, ::-1] if s < 0 else q
            self._actor(polydata(P[first], polys=q, scalars=V[first]), normals=True, color=color)
            if line: self._actor(polydata(P[first], lines=inv[base+rim[None]]), color=(.05, .05, .05), width=line)

    def catch(self, x, half=False, color=(.70, .73, .77)):
        t = np.linspace(0, np.pi/2, 13); b = CATCH-CATCH_R
        o = np.concatenate([np.array([x, CATCH_Y])+np.array([sx, sy])*b+CATCH_R*np.stack([np.cos(t+a), np.sin(t+a)], 1)
                            for sx, sy, a in ((1, 1, 0), (-1, 1, np.pi/2), (-1, -1, np.pi), (1, -1, 1.5*np.pi))])
        k = len(o); lo, hi = (0. if half else -WIDTH/2)-(0 if half else .4), WIDTH/2+.4; P = np.vstack([np.c_[o, np.full(k, lo)], np.c_[o, np.full(k, hi)]]); i = np.arange(k); j = np.roll(i, -1)
        self._actor(polydata(P, polys=np.stack([i, j, j+k, i+k], 1)), color=color, normals=True, ambient=.35)
        for s in (0, k): self._actor(polydata(P, polys=(i+s)[None]), color=color, ambient=.35); self._actor(polydata(P, lines=np.r_[i, 0][None]+s), color=(.15, .15, .15), width=2.5)

    def shoot(self, name, focus, height, azimuth=30., elevation=22.):
        """Parallel projection. height: visible height of the image in mm. Returns the image, also saved as PNG."""
        a, e = np.radians(azimuth), np.radians(elevation); d = np.array([np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e)]); c = self.ren.GetActiveCamera()
        c.ParallelProjectionOn(); c.SetFocalPoint(*focus); c.SetPosition(*(np.array(focus)+60*d)); c.SetViewUp(0, 1, 0); c.SetParallelScale(height/2); self.ren.ResetCameraClippingRange()
        self.win.Render(); g = vtk.vtkWindowToImageFilter(); g.SetInput(self.win); g.ReadFrontBufferOff(); g.Update(); im = g.GetOutput(); w, h, _ = im.GetDimensions()
        A = vtk_to_numpy(im.GetPointData().GetScalars()).reshape(h, w, -1)[::-1, :, :3].astype(np.uint16)
        A = ((A[::2, ::2]+A[1::2, ::2]+A[::2, 1::2]+A[1::2, 1::2])//4).astype(np.uint8)                    # 2 x 2 supersampling
        from PIL import Image
        os.makedirs(os.path.dirname(name), exist_ok=True); Image.fromarray(A).save(name); return A

    def close(self): self.ren.RemoveAllViewProps(); self.win.Finalize()


class Result:
    """A saved 3D run: mesh, displacement history, curve and the nodal stress of any step."""
    def __init__(self, name):
        h = np.load('results/%s_history.npz' % name); self.X, self.U, self.catch = h['X'], h['u'].astype(float), h['catch']; self.t = np.loadtxt('results/%s.txt' % name)
        self.m = Latch(self.X, h['C']); F = boundary(h['C'], 3); self.faces = F[~(self.X[F, 2] < 1e-9).all(1)]; self.all_faces = F; self.memo = {}
        self.leg = self.t[:, 0]; self.force = self.t[:, 2]

    def mises(self, i):
        if i not in self.memo: self.m.internal(self.U[i], False); self.memo[i] = self.m.nodal()[0]
        return self.memo[i]

    def at(self, u):
        self.m.internal(u, False); return self.m.nodal()[0]

    def moments(self):
        """Steps of interest: first contact, insertion peak, highest beam stress, seated, pull-out peak."""
        i = np.arange(len(self.t)); a, b = i[self.leg == 0], i[self.leg == 1]
        return dict(contact=a[np.argmax(self.force[a] > .3)], insert=a[self.force[a].argmax()], bent=i[self.t[:, 6].argmax()], seated=a[-1], pull=b[self.force[b].argmin()])


if __name__ == '__main__':
    import json
    if sys.argv[1] == 'stills': import stills; stills.main()
    if sys.argv[1] == 'frames': import animation; animation.render(int(sys.argv[2]), int(sys.argv[3]))
