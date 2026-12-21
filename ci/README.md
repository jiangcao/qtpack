# Local CI

Tests a commit of this repo on a GPU host, started from the dev host (zijin). Two kinds of target:

| target | how it runs | default stages |
|---|---|---|
| `attelas1` (also `attelas2`) | over ssh on the host itself, 1 GH200 (GPU 0) | unit, release, regress |
| `daint` (CSCS Alps) | one sbatch job: 1 node, 4 GH200, `normal` partition (1 h limit), account `c33` | unit, release, mpi, regress |

```sh
ci/ci.sh                          # HEAD on attelas1
ci/ci.sh -r chebsmoother          # a branch, tag or commit
ci/ci.sh -w                       # the working tree (tracked files incl. uncommitted changes; untracked files are not included)
ci/ci.sh -t daint -s unit,mpi     # daint, selected stages
ci/ci.sh -t daint -d              # submit and return ...
ci/ci.sh -t daint --wait ID       # ... and collect later
```

Stages (`ci/stages.sh`):

- **unit**: `pytest tests/` (CPU and GPU tests; tests that need qttools or several ranks skip).
- **release**: `pytest` of `release/qtx_modespace/tests` and `release/qtxmg/tests`.
- **mpi** (daint): `tests/dist_mpi.py` with the cpu, mpi and nccl halo transports on 4 ranks. The distributed hierarchy must match the serial one.
- **regress**: MoS2/HfO2 2808a with `qtx_ms.hier.run`, using the options of `release/qtxmg/tests/regression/ref/2808a.json` (Beyn OBC, 11 energies). Sigma and bases are built from scratch. `release/qtxmg/tests/regression/compare.py` then checks N, T (relative 1e-8) and the iteration counts against that reference. It runs on 1 GPU on attelas and 4 GPUs with NCCL on daint.

How it works:

- The code under test is a `git archive` snapshot of the commit. The driver's current `ci/` folder is copied into the snapshot, so older commits run the same stages.
- Everything is imported from the snapshot (`PYTHONPATH`). Only the venv and the untracked inputs come from the target's checkout:
  - attelas: `/usr/scratch/zijin/jiacao/qtpack`, `.venv-aarch64`.
  - daint: `/capstor/scratch/cscs/jcao/mg_modespace`, `.venv-daint`.
- Snapshot location:
  - attelas: the shared NFS (`/scratch/jiacao/qtpack_ci` on zijin), written and watched locally.
  - daint: streamed over ssh to `<daint checkout>/ci/<ID>`. The job state is polled with `sacct` once a minute.
- Regression caches:
  - attelas: `/scratch/jiacao/qtpack_ci_cache`, the GH200 host's own disk.
  - daint: `cache_daint/ci`.
- After a pass, the caches and the snapshot are deleted. After a failure, both are kept so you can debug.
- Results go to `results_ms/ci/<ID>/`: `summary.tsv`, one log per stage, `regress_2808a.json`, and on daint the Slurm output. Each run adds one line to `results_ms/ci/history.tsv`.
- The exit code is 0 only if every stage passed.
- One run per target at a time (`flock` on `results_ms/ci/.lock-<target>`).

Settings per target (hosts, paths, account, queue, time limit) are in `ci/config.sh`. Override any of them from the environment, e.g. `CI_DAINT_ACCOUNT=lp82 CI_DAINT_TIME=00:45:00 ci/ci.sh -t daint`.

The daint variant needs a valid CSCS ssh key (`ssh daint` without a prompt), because the CI connects with `BatchMode`. It also needs `.venv-daint` in the daint checkout (`envs/daint/setup.sh`).
