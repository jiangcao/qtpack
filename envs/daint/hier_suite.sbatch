#!/bin/bash
# Unit-test suite of qtx_ms (tests/, default tests/test_hier.py tests/test_dist.py) on one daint node (4 GH200, GPU tests included),
# on a code snapshot CODE (qtx_ms + tests copied from zijin):
#   CODE=$PWD/dist_dev41 sbatch envs/daint/hier_suite.sbatch          TESTS="tests" ... for every test file
# Log: .tools/hier-suite-<job>.out
#SBATCH --job-name=hier-suite
#SBATCH --account=c33
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=.tools/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
R=$PWD; CODE=${CODE:?CODE=code snapshot with qtx_ms and tests}
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0
source envs/daint/activate.sh
cd $CODE
echo "$(hostname) job $SLURM_JOB_ID, code $CODE ($(cat COMMIT 2>/dev/null))"; nvidia-smi -L | head -1
python -m pytest -q -rs -p no:cacheprovider ${TESTS:-tests/test_hier.py tests/test_dist.py}; rc=$?
echo "rc $rc after $SECONDS s"; exit $rc
