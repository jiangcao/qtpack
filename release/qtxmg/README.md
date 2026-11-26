# qtxmg 0.1.0

Open-boundary Schrödinger (QTBM) transport on one GPU. A density-matrix mode-space hierarchy acts as the coarse levels of a
multigrid V-cycle, and that cycle preconditions flexible GMRES. The result is the exact T(E) of the tight-binding / ab initio
device, not a mode-space approximation.

## Method

At each energy z = E + iη (Σ at z, every operator at E = Re z):

```
A    = E S − H − Σ_L − Σ_R                                   fine operator (complex128)
M⁻¹r : z₁ = S₀ r;  z₂ = z₁ + P₁ C₁ P₁ᵀ (r − A z₁);  M⁻¹r = z₂ + S₀ (r − A z₂)
C_k  : the same on A_k with S_k, P_{k+1}, C_{k+1};  C_K = A_K⁻¹ (block-tridiagonal LU)
A_k  = E S_k − H_k − Y_kᵀ Σ_L Y_k − Y_kᵀ Σ_R Y_k,  S_k = U_kᵀ S_{k−1} U_k,  Y_k = rows of P₁⋯P_k on a lead face
```

- **Smoothers** (S₀ on the fine level, S_k on level k): restricted additive Schwarz. Each window matrix is closed by an
  absorbing CAP on its artificial cuts and by Σ on the lead faces; only the core rows of its inverse are kept.
- **Bases U_k**: eigenvectors of local density matrices ρ = −(1/π) Im Σ_q w_q [M(z_q)⁻¹], integrated over a complex
  contour that covers the energy window.
  - Level 1: per fine window.
  - Level k+1: per merged pair of level-k blocks (`--up y:CUT,x:CUT,…`).
- **Outer solver**: FGMRES from x₀ = 0, stopping at `--tol`. T = Σ_cols yᴴ Γ_R y on the right face.
- **Lead OBC**: Σ and the injection are computed once, in setup, for all points.
  - Beyn on the periodized lead (default, as in QuaTrEx). The injection is the incoming modes.
  - The folded lead cell, with Sancho decimation (`--obc folded`). The injection is the eigenchannels of Γ_L.

## Files

| file | content |
|---|---|
| `src/qtxmg/single.py` | the solver: device, OBC, fine windows, hierarchy, V-cycle, FGMRES, CLI |
| `src/qtxmg/beyn.py` | Beyn lead self-energy / injection (periodized lead, Woodbury face fixed point) |
| `src/qtxmg/gpu.py` | numpy / cupy helpers used by `beyn` |
| `src/qtxmg/prep/inputs.py` | input set: read / write (`device.xyz`, `norb.txt`, `blocks.txt`, `H.npz`, `S.npz`, `lead_*.npz`, `meta.json`) |
| `src/qtxmg/prep/quatrex.py` | QuaTrEx / deviceBuilder device folder → input set |
| `scripts/daint/` | daint.alps: environment (`setup.sh`, `activate.sh`, `requirements.txt`), jobs (`run.sbatch`, `prep.sbatch`) |

## Install and run

```
pip install -e .[prep,gpu13]                        # or [gpu] for a CUDA 12 driver; CPU only: pip install -e .[prep]
qtxmg-prep-quatrex /path/to/device_MoS2HfO2_2808a_29088o --out inputs/mos2_hfo2
qtxmg --inputs inputs/mos2_hfo2 --dE 0.05,0.15,0.30 --cap-split 2,1 --up y:1e-5,x:1e-5 --mu=-0.15,0.6 --gpu \
      --cache /scratch/$USER/qtxmg/mos2_hfo2 --out T.json
```

Main options:
- `--up AXIS:CUT,…`: merges and their basis cuts.
- `--cut`: cut of level 1.
- `--cap WIDTH,S,D`: fine windows [Å], CAP strength [eV], ramp width [Å].
- `--cap-split`: strips per periodic transverse axis.
- `--mu M1,M2[,NPTS[,W]]`: contour, relative to Ec.
- `--obc beyn|folded`.
- `--tol`, `--maxit`.
- `--cache DIR`: keeps Σ, the injection and the bases, so later runs skip the density matrices.

## daint.alps (GH200)

From the release folder:

```
srun -A <account> -p debug -N1 -t 20 bash scripts/daint/setup.sh                  # once: .venv-daint with cupy (CUDA 13)
SRC=/path/to/quatrex_device DST=$SCRATCH/inputs/dev sbatch -A <account> scripts/daint/prep.sbatch
INPUTS=$SCRATCH/inputs/dev DE=0.05,0.15,0.30 SPLIT=2,1 sbatch -A <account> scripts/daint/run.sbatch
```

`run.sbatch` takes its options from environment variables, with defaults in brackets:
- `INPUTS`
- `DE`
- `UP` [`y:1e-5,x:1e-5`]
- `SPLIT`
- `MU` [`-0.15,0.6`]
- `CUT` [`1e-5`]
- `CAP` [`16,2,2`]
- `OBC` [`beyn`]
- `MAXIT` [`100`]
- `CACHE` [`$SCRATCH/qtxmg_cache/<inputs>`]
- `OUT`
- `EXTRA`: any further solver options

The log and the JSON with T, iterations and residuals per energy are written to `qtxmg_<job>.{log,json}`.

Reference: 2808a MoS2/HfO2 device (22 848 orbitals) on one GH200, 11 energies at Ec … Ec + 0.50, cuts 1e-5,
N = 7335 / 4283 / 1778 per level:

| `--obc` | setup | per energy | iterations | T |
|---|---|---|---|---|
| `beyn` (default) | 104 s (Σ at 35 points 78 s) | 1.5–2.3 s | 13..25 | equal to the distributed development solver to ≤ 7e-12 |
| `folded` | 70 s | 1.7–2.6 s | 11..25 | exact T (folded lead) to 1.3e-6 |

GPU memory: 5–6 GB. Beyn periodizes the lead from its outermost primitive cell (as QuaTrEx); on this device the lead cell
is not exactly periodic, so Beyn and folded are different lead models: T differs by about 1e-3.

Not included (see the development code): several GPUs / MPI, closed boundaries, potential changes on fixed bases, slow-mode
coarse levels.
