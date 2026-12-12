#!/bin/bash
# Chebyshev + Woodbury preconditioned GMRES (qtx_ms.chebprec, cupy) on MoS2/HfO2 2808a, one GPU; polynomial in H - E S
# (shift i eta I, no S solve). Sigma from cache_daint/sigma_2808a, T against results_ms/exact/mos2_hfo2.json.
#   CODE=$PWD/cheb_dev1 sbatch -p debug -t 00:30:00 envs/daint/cheb_2808a.sbatch
#   DE=0.15,0.30,0.50 ETA=1.0,0.3 RANKTOL="1e-6 0" PTOL=0.1 (defaults below)
# Log: results_ms/daint/cheb_2808a_r<ranktol>_<job>.{log,json}
#SBATCH --job-name=cheb-2808a
#SBATCH --account=c33
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=.tools/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
R=$PWD; O=$R/results_ms/daint; J=$SLURM_JOB_ID; CODE=${CODE:-$R/cheb_dev1}; C=$R/cache_daint
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=0
source envs/daint/activate.sh
cd $CODE
rc=0
for RT in ${RANKTOL:-1e-6 0}; do
  L=$O/cheb_2808a_r${RT}_$J
  python -u -m qtx_ms.run_cheb_tb --inputs $R/inputs/mos2_hfo2 --sigma-cache $C/sigma_2808a --gpu --no-ref \
    --T-ref $R/results_ms/exact/mos2_hfo2.json --dE ${DE:-0.15,0.30,0.50} --eta ${ETA:-1.0,0.3} --forms ${FORMS:-free} \
    --ptol ${PTOL:-0.1} --rank-tol $RT --ncol ${NCOL:-0} --maxit ${MAXIT:-400} --out $L.json > $L.log 2>&1
  r=$?; [ $r = 0 ] || rc=$r
  grep -v Warning $L.log | tail -30
done
echo "exit $rc after $SECONDS s"
exit $rc
