#!/bin/bash
# Repeats the whole study. Several hours on a laptop with six cores.
set -e
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; mkdir -p results/log figs media report

part_convergence() {                     # starting design: 2D and 3D mesh refinement, then the code checks
    python3 src/verify.py
    for l in 1 2 3 4 6; do python3 src/simulate.py conv2d_$l $l 0 > results/log/conv2d_$l.log; done
    for l in 1 2 3; do python3 src/simulate.py start3d_$l $l $l > results/log/start3d_$l.log; done
}
part_optimise() {
    rm -f results/designs.txt
    python3 src/optimise.py sample; python3 src/optimise.py search 8; python3 src/optimise.py report > results/surrogate.txt
}
part_studies() {                         # final design in 3D, and the runs around it
    python3 src/studies.py final
    d=$(awk '!/^#/ {print $2, $3, $4, $5, $6}' results/recommended.txt)
    python3 src/simulate.py optimum3d_3 3 3 $d > results/log/optimum3d_3.log &
    python3 src/studies.py neighbours tradeoff friction
    for l in 2 4; do python3 src/simulate.py optimum2d_$l $l 0 $d > results/log/optimum2d_$l.log; done
    wait
}
part_figures() {
    pvpython --force-offscreen-rendering src/render.py stills
    python3 src/figures.py; python3 src/build_report.py
}
part_animation() {
    for k in 0 1 2; do pvpython --force-offscreen-rendering src/render.py frames $k 3 & done; wait
    python3 src/animation.py
}
for p in ${@:-convergence optimise studies figures animation}; do part_$p; done
