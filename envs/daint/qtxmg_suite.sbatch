#!/bin/bash
# Test suite of the qtxmg 0.2.0 release on daint (sdist unpacked in release/qtxmg-0.2.0), with the release's own scripts.
#  PART=base (default, 1 node, 4 GPUs): setup.sh + setup_mpi.sh (first time), unit tests (pytest, CPU), tests/nccl_probe.py on 4 ranks,
#             then the 2808a regression (tests/regression/regress.sbatch, 4 GPUs)
#  PART=9072a, PART=21600a: regressions against the exact T (4 GPUs)
#  PART=sweep: potential sweep on fixed bases, 12 nm OFF state (6 nodes; gate Vb 0.1 / 0.3 / 0.0, drain Vds 0.1..0.5):
#   PART=sweep sbatch --nodes=6 --uenv=prgenv-gnu/24.11:v1 envs/daint/qtxmg_suite.sbatch
#  (6 nm, 12 nm: fixed cache folder cache_daint/qtxmg_regress/<dev>, so a run cut by the time limit resumes)
#  PART=6nm:  regression 6 nm (4 GPUs)          PART=12nm: regression 12 nm (2 nodes, 8 GPUs; reads the qtx_modespace prep folder cache_daint/12nm/prep directly)
#   A=$(sbatch --parsable envs/daint/qtxmg_suite.sbatch); PART=6nm sbatch --dependency=afterany:$A envs/daint/qtxmg_suite.sbatch
#   PART=12nm sbatch --nodes=2 --partition=debug --time=00:30:00 --uenv=prgenv-gnu/24.11:v1 envs/daint/qtxmg_suite.sbatch
#SBATCH --job-name=qtxmg-suite
#SBATCH --account=c33
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=.tools/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
R=$PWD; O=$R/results_ms/daint/qtxmg_suite; REL=$R/release/qtxmg-0.2.0; J=$SLURM_JOB_ID
mkdir -p $O
cd $REL
export SCRATCH=${SCRATCH:-$R/cache_daint}
case ${PART:-base} in
base)
  [ -x .venv-daint/bin/python ] || bash scripts/daint/setup.sh || exit 1
  .venv-daint/bin/python -c "import mpi4py, pytest" 2>/dev/null || bash scripts/daint/setup_mpi.sh || exit 1
  echo "setup done after $SECONDS s"
  source scripts/daint/activate.sh
  OMP_NUM_THREADS=8 python -m pytest -q tests 2>&1 | tail -5
  echo "=== nccl_probe"
  OMP_NUM_THREADS=4 timeout 600 .venv-daint/bin/mpiexec -launcher fork -n 4 scripts/daint/rank.sh python -u tests/nccl_probe.py 2>&1 | tail -8
  DEV=2808a INPUTS=$R/inputs/mos2_hfo2 OUT=$O/regress_2808a_$J SLURM_SUBMIT_DIR=$REL bash tests/regression/regress.sbatch 2>&1 | tail -25 ;;
9072a|21600a)
  D=${PART}
  CACHE=$R/cache_daint/qtxmg_regress/$D DEV=$D INPUTS=$R/inputs/mos2_hfo2_$D OUT=$O/regress_${D}_$J SLURM_SUBMIT_DIR=$REL bash tests/regression/regress.sbatch 2>&1 | tail -25 ;;
sweep)
  CACHE=$R/cache_daint/qtxmg_regress/12nm_off INPUTS=$R/cache_daint/12nm_off/prep STORE=$R/cache_daint/12nm_off/store POTS=$R/examples \
    OUT=$O/sweep_12nm_off_$J SLURM_SUBMIT_DIR=$REL bash tests/regression/sweep.sbatch 2>&1 | grep -v "^ *$" | tail -80 ;;
6nm)
  CACHE=$R/cache_daint/qtxmg_regress/6nm DEV=6nm INPUTS=$R/inputs/mos2_hfo2_6nm OUT=$O/regress_6nm_$J SLURM_SUBMIT_DIR=$REL bash tests/regression/regress.sbatch 2>&1 | tail -25 ;;
12nm)
  CACHE=$R/cache_daint/qtxmg_regress/12nm_c1e-7 DEV=12nm INPUTS=$R/cache_daint/12nm/prep OUT=$O/regress_12nm_$J SLURM_SUBMIT_DIR=$REL bash tests/regression/regress.sbatch 2>&1 | tail -25 ;;
esac
