#!/bin/bash
# CI job on daint (one node, 4 GH200): ci/ci.sh -t daint submits it from the code snapshot with
#   sbatch -A <account> -p <partition> -t <time> --export=ALL,CI_ROOT=...,CI_PY=...,CI_CACHE=...,CI_GPUS=4,CI_ID=... ci/daint.sbatch STAGES
#SBATCH --job-name=ci
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=4
#SBATCH --output=ci-out/slurm-%j.out
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=16
exec bash ci/stages.sh "${1:-unit,release,mpi,regress}"
