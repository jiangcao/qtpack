#!/bin/bash
# Strong scaling of qtxmg 0.2.0 (release/qtxmg-0.2.0) on daint: one regression run (tests/regression/regress.sbatch, reference
# options and energies, PASS / FAIL vs ref/<DEV>.json) per GPU count, fresh cache per job (Sigma and bases built), cache deleted at
# the end (KEEP=1 keeps it). Output: results_ms/daint/qtxmg_scaling/<DEV>_g<GPUs>_<job>.{json,log,mon}, job log .tools/qtxmg-scale-<job>.out
#   DEV=6nm  GPUS=1 sbatch envs/daint/qtxmg_scaling.sbatch                      # 1, 2, 4 GPUs on one node
#   DEV=6nm  sbatch --nodes=2 --uenv=prgenv-gnu/24.11:v1 envs/daint/qtxmg_scaling.sbatch    # 4 GPUs per node
#   DEV=12nm sbatch --nodes=4 --uenv=prgenv-gnu/24.11:v1 envs/daint/qtxmg_scaling.sbatch
# Table: python envs/daint/scaling_table.py results_ms/daint/qtxmg_scaling
#SBATCH --job-name=qtxmg-scale
#SBATCH --account=c33
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=.tools/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
R=$PWD; O=$R/results_ms/daint/qtxmg_scaling; REL=$R/release/qtxmg-0.2.0; J=$SLURM_JOB_ID
: "${DEV:?DEV=3nm (= 21600a) | 6nm | 12nm}"
case $DEV in
  3nm)  DEV=21600a; INPUTS=$R/inputs/mos2_hfo2_21600a ;;   # width series 21600a (y 33 A) / 6 nm / 12 nm
  21600a) INPUTS=$R/inputs/mos2_hfo2_21600a ;;
  6nm)  INPUTS=$R/inputs/mos2_hfo2_6nm ;;
  12nm) INPUTS=$R/cache_daint/12nm/prep ;;
esac
export GPUS=${GPUS:-4}
G=$(( GPUS * SLURM_NNODES ))
CACHE=$R/cache_daint/qtxmg_scaling/${DEV}_g${G}_$J
mkdir -p $O $CACHE
echo "strong scaling $DEV: $SLURM_NNODES node(s) x $GPUS GPUs = $G ranks, cache $CACHE"
cd $REL
rc=0
CACHE=$CACHE DEV=$DEV INPUTS=$INPUTS OUT=$O/${DEV}_g${G}_$J SLURM_SUBMIT_DIR=$REL bash tests/regression/regress.sbatch 2>&1 | tail -30
rc=${PIPESTATUS[0]}
[ "${KEEP:-0}" = 1 ] || rm -rf $CACHE
echo "scaling $DEV g$G: exit $rc after $SECONDS s"
exit $rc
