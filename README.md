# Connector latch: finite element analysis and shape optimisation

Mating force, holding force and root stress of a plastic snap-fit latch, computed with large displacements and frictional contact, and a latch shape that does the same job with 40 % less strain.

![Insertion, snap-in and pull-out of the starting and the optimised latch](media/connector_latch.gif)

- Report, 7 pages: [report/Dusane_Connector_Latch_FEA_Optimisation.pdf](report/Dusane_Connector_Latch_FEA_Optimisation.pdf)
- Video, 1080p: [media/connector_latch.mp4](media/connector_latch.mp4)

A latch has to bend during mating and hold the connector afterwards. A stiffer latch holds better but is strained more. I wanted to know how much of that conflict is caused by the shape, so I computed the full mating cycle and let an optimiser search for the shape with the lowest strain at the same pull-out force.

## Results

| 3D model, 20-node hexahedra | Starting design | Optimised design | Change |
|---|---|---|---|
| Largest von Mises stress in the beam (MPa) | 71.7 | 42.1 | −41 % |
| Largest principal strain in the beam (%) | 2.59 | 1.56 | −40 % |
| Peak insertion force (N) | 6.5 | 5.3 | −19 % |
| Peak pull-out force (N) | 5.7 | 5.9 | +3 % |

The optimised latch has a tapered beam, a larger root fillet, a steeper return face and a flatter lead-in. Beam length, width and hook height are the same and the hook is not longer. It needs a root that is 0.15 mm thicker and room for the 0.8 mm fillets.

A typical unfilled PBT yields at 53 MPa (BASF Ultradur B 4520 data sheet). The starting design goes above that value during mating, the optimised design stays below it.

| Starting design | Optimised design |
|---|---|
| ![Starting design, von Mises stress](figs/raw/bent_start.png) | ![Optimised design, von Mises stress](figs/raw/bent_optimum.png) |

Von Mises stress at the highest beam stress, same scale (0 to 72 MPa), true deformation.

## Model

- Total Lagrangian finite elements, linear elastic law in Green strain, E = 2600 MPa and ν = 0.38 (representative unfilled PBT).
- 3D: 20-node hexahedra with reduced integration, half width with a symmetry plane, 2322 elements. 2D: 8-node plane-stress quadrilaterals on the same in-plane mesh, used for the many runs of the optimisation.
- Rigid catch with rounded edges, penalty contact at 12 points along each element edge, Coulomb friction with return mapping.
- Newton iterations with the exact tangent of elements and contact. The step is refined automatically where the force peaks.

## Checks

| Check | Result |
|---|---|
| Patch test on the graded mesh, 2D and 3D | 1e-14 |
| Tangent with sliding contact against finite differences | 4e-9 (2D), 8e-9 (3D) |
| Bending against Timoshenko beam theory (3D with ν = 0) | 1.0001 |
| Energy balance over the full cycle, including friction | 0.01 % (2D), 0.24 % (3D) |
| Mesh convergence, five levels in 2D | observed order 2.2, uncertainty of the strain 0.6 % (GCI) |
| Mating force from the Bayer snap-fit guide | 5.7 N by hand, 6.5 N in 3D |

![Mesh convergence](figs/convergence.png)

## Optimisation

Efficient Global Optimization (Jones, Schonlau and Welch, 1998), written from scratch in [src/kriging.py](src/kriging.py) and [src/optimise.py](src/optimise.py):

1. Latin hypercube sample of five shape variables: root thickness, taper, fillet radius, lead-in angle, return angle.
2. One Kriging model each for strain, insertion force and pull-out force. The leave-one-out error is about 0.5 %.
3. New designs maximise the expected improvement times the probability of meeting the force limits, five at a time.

![Optimisation history and trade-off](figs/history.png)

The right plot can be used for sizing: it gives the lowest strain that a latch of this length can reach for a required pull-out force. Three variables (taper, fillet, return angle) end at the limits I set for moulding and release, so those limits decide the final shape.

![Sensitivity](figs/sensitivity.png)

Root thickness is the dimension to control in production. The optimised design keeps its advantage for friction coefficients from 0.15 to 0.35.

## Limits

The material is linear elastic, so the stress of the starting design above yield is an upper estimate. Relaxation, moisture, glass fibres and repeated mating are not included, and the results are not compared with a test. The geometry is generic and comes from no company.

## Files

```
src/geometry.py     shape variables, outline, structured mesh
src/fe.py           elements, contact, Newton solver, nodal stresses
src/simulate.py     one mating cycle
src/verify.py       checks of the code
src/kriging.py      Kriging surrogate
src/optimise.py     sampling and EGO search
src/studies.py      rounding, tolerances, trade-off, friction
src/render.py       3D images with VTK (stills.py, animation.py)
src/figures.py      plots
results/            result tables as text, with units in the header
```

## Running it

Python 3.8, NumPy 1.24, SciPy 1.8, Matplotlib 3.1. The 3D images need ParaView 5.7 (`pvpython`), the video needs ffmpeg and the report needs LaTeX.

```bash
python3 src/simulate.py test 2 0                     # one 2D cycle, under a minute
python3 src/simulate.py test3d 2 2 1.35 .4 .8 26 65  # optimised design in 3D, about 10 minutes
./run_all.sh                                         # everything, a few hours
./run_all.sh figures                                 # one part: convergence, optimise, studies, figures or animation
```

Ajinkya Dusane · [ajinkyadusane.com](https://ajinkyadusane.com) · [LinkedIn](https://www.linkedin.com/in/ajinkya-dusane-7503a076/) · [Google Scholar](https://scholar.google.com/citations?user=jLiwOusAAAAJ)

Please ask before reusing the code or figures. To cite this work, use the "Cite this repository" button (CITATION.cff). A related study: [O-ring seal FEA](https://github.com/ardusane100/oring-seal-fea).
