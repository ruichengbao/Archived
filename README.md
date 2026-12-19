# Optimal finite-time control of nonreciprocally interacting systems

Numerical code for Ruicheng Bao, *Optimal Finite-Time Control of Nonreciprocally Interacting Systems: Thermodynamic Anomaly and Multiple Transitions*, [arXiv:2607.20420v2](https://arxiv.org/abs/2607.20420v2), revised December 14, 2026. The figure numbers below follow the [v2 PDF](https://arxiv.org/pdf/2607.20420v2).

Two harmonic traps translate a pair of interacting Brownian particles. How does the least work depend on the time allowed? The code computes the optimal protocols, locates the loss of a finite minimum and compares ways of bounding the motion. A three-particle example shows how the preferred protocol switches as the duration increases.

The scripts generate the ten numerical figures in the paper and Supplemental Material. Figure 1 is a schematic. It is available in the [paper source](https://arxiv.org/src/2607.20420v2). The calculations require no external data.

## Start with a short run

Use Python 3.12 from the repository root. A virtual environment keeps the numerical libraries separate from other projects. The tested versions are in [code/requirements.txt](code/requirements.txt).

~~~sh
git clone https://github.com/ruichengbao/optimal-control-nonreciprocal-systems.git
cd optimal-control-nonreciprocal-systems
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python code/reproduce.py --preview
~~~

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The driver selects a noninteractive Matplotlib backend and limits common numerical libraries to one thread per process.

Open `preview/figures/Fig2.pdf` to compare the two protocols. The work printed for the reciprocal case should be about 0.333333. At nonreciprocity 0.6 it drops to about 0.108675. The preview also draws Figs. 3, S1 and S2, uses a coarser mesh for Fig. S3 and stops the coarse Fig. 5 scan at duration 13. Use the full run for quantitative comparisons.

## Reproduce and check the full calculation

~~~sh
python code/reproduce.py
python code/verify.py
~~~

The [driver](code/reproduce.py) runs the solvers in separate processes. It writes the ten vector PDFs to `results/figures/`, named by the printed figure numbers. The [checks](code/verify.py) compare two calculations of the work, test critical times and pole residues, check the signs of the powers and inspect both three-particle scans. They print the detected transition times.

Allow several minutes on a laptop. The two three-particle sweeps are the most expensive steps. The terminal reports progress. A rerun replaces generated files within the same output directory. To reuse complete Fig. 5 scans from a previous full run, use `python code/reproduce.py --reuse`. The solver checks the grid, model parameters and version before loading a scan, then refines the crossings again. Start fresh after changing a solver. Preview and full outputs are kept separate.

## Figure guide

| Figure and PDF page | Calculation | Source |
|---|---|---|
| 2, p. 3 | Center and separation of the traps and particle means, endpoint jumps, work balance. The target translates by 1 at fixed separation in time 4, with ρ = 3. | [figures.py](code/figures.py) · `fig2_protocols` |
| 3, p. 3 | Work on 170 values of α and 180 durations at ρ = 3. The solid curve gives zero work. The dashed curve marks the first conjugate time. | [landscape.py](code/landscape.py) · `make_work_landscape` |
| 4, p. 4 | Bounded mean separation, a saturating force and bounded trap separation. The lower panels compare competing cyclic protocols. | [figures.py](code/figures.py) · `fig4_regularization` |
| 5, p. 8 | Three particles with cyclic couplings. Panel (a) constrains neighboring trap centers. Panel (b) constrains neighboring particle means. | [fig5_trap_mean_colab.py](code/fig5_trap_mean_colab.py) |
| S1, p. 17 | Signs of the directional couplings and the duration interval with negative optimal work. | [figures.py](code/figures.py) · `figS1_coupling_signs` |
| S2, p. 18 | Shooting coefficients and their simple poles as the duration approaches the first conjugate time from below. | [landscape.py](code/landscape.py) · `make_conjugate_scaling_figure` |
| S3, p. 25 | External power under a finite trap range, force saturation and two quadratic penalties. | [power.py](code/power.py), [bounded.py](code/bounded.py) and [landscape.py](code/landscape.py) |
| S4, p. 31 | Competing branches, angular advance, a circular range with an exact solution, and paths at durations 22 and 29. | [figures.py](code/figures.py) · `figS4_counting` |
| S5, p. 31 | Mean motor force, branch changes and the two slope jumps in cyclic work. | [figures.py](code/figures.py) · `figS5_motor` |
| S6, p. 32 | A force that rises in three steps. Five changes of the optimal protocol appear in the numerical sweep. | [figures.py](code/figures.py) · `figS6_staircase` |

## Interpreting the output

**Linear dimer.** Time and work use the dimensionless units of the paper. The parameters α and ρ describe nonreciprocity and relative relaxation. For α = 1 and ρ = 3 the first conjugate time is 4.2013982331. In Fig. 3, blank work entries on the unstable side of the boundary should stay masked. They correspond to a problem with no finite minimum. In Fig. S2 the rescaled coefficient magnitudes approach 0.635488 and 0.481293. In Fig. 4 the one-wall and two-wall solutions exchange optimality near 6.25016 for a unit bound on mean separation.

**Three particles.** Both panels of Fig. 5 use ρ = 3, κ = 1, a stationary initial state, cyclic trap endpoints and free terminal particle means. The limits are 3 for each neighboring trap separation in (a) and 1 for each neighboring mean separation in (b). The sweep uses 169 durations from 3 to 45 in increments of 0.25. It starts with at least 80 intervals and uses 48 and 3 intervals per unit duration for the trap and mean calculations, respectively. Candidate crossings are refined on fixed meshes. The first transition, at 2(π − arctan(1/3)) ≈ 5.63968, is analytic. Later crossings are numerical estimates from competing locally optimized branches. Mesh refinement and multiple starting paths help resolve short-lived branches. They do not certify global optimality.

**Power.** For the finite trap range of 2 and the saturating force in Fig. S3, the predicted long-time power limits are 2/9 and 1/2. The quadratic penalty modifies the optimized objective. Panel (c) reports the external power after subtracting that penalty from the objective. The full calculation uses 96 intervals for the two nonlinear optimizations and 240 for the penalty. It repeats selected durations at 64 and 128 intervals.

**Numerical variation.** The curves and parameter choices follow v2. The plotting code uses the final axes and panel numbering. Plot spacing, font metrics and PDF bytes can vary. Symmetry-related trajectories may differ by inversion, leaving their work unchanged. The code chooses one representative in the path panels. Near a branch crossing, compare work and slope on either side before interpreting a small shift in its location.

## Inspect the numerical data

The driver keeps the working files in `results/revised_figures/`. The original working filenames there predate the final figure numbering. The copies in `results/figures/` use the published numbers.

| Relative path in the working directory | Contents |
|---|---|
| `data/work_landscape.csv` | α, duration, optimal work, stability flag and critical duration |
| `data/conjugate_scaling.csv` | Exact coefficients, distance to the pole, rescaled amplitudes and residues |
| `data/power_regularizations.csv` | Signed work, external power, mesh size and residuals |
| `data/power_regularizations_mesh.csv` and `data/power_regularizations_summary.json` | Resolution checks, limits and diagnostics |
| `triad/trap_curve.csv` and `triad/mean_curve.csv` | Duration, work, slope, winding in units of π, mesh size and projected gradient |
| `triad/fig5_kinks.json` | Analytic onset, numerical crossings, slope changes and refinement notes |
| `triad/*_scan.json` and `triad/*_paths.npz` | Scan settings and optimized paths for explicit reuse |

## Run selected calculations

These commands run individual scripts from the repository root. Standalone runs write directly to `revised_figures/`. The last command uses a separate directory for the quick three-particle example.

~~~sh
python code/figures.py --only 2 S1
python code/figures.py --only 4 S4 S5 S6
python code/landscape.py
python code/power.py
python code/fig5_trap_mean_colab.py --quick --stop 13 --outdir preview/triad
~~~

For the complete Fig. 5 scan omit `--quick` and `--stop 13` and choose a fresh output directory. The self-contained script also runs in a Colab cell. Its `--help` lists options for mesh densities, duration range and time step.

## Citation and license

Please cite [Ruicheng Bao, arXiv:2607.20420v2](https://arxiv.org/abs/2607.20420v2) when using these calculations. The [MIT license](code/LICENSE) applies to the software in [code/](code/). The separate [archived files](archived%20files/) retain their own rights and are independent of the simulations. The [SHA-256 manifest](SHA256SUMS) uses paths relative to the repository root.
