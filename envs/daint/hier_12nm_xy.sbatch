#!/bin/bash
# qtx_ms.hier, 12 nm (714 240 orbitals; level 1 = 43 x 8 tiles), merge shapes (user, 2026-12-23): one N x M merge (--up 4x4:CUT, deepest level
# solved exactly by --bottom bt) against the production y,x reference at merge cuts 1e-7 (job 5458089: N 248938 / 243358 / 118024,
# its 25..26 / 28..29 / 49..51 at Ec + 0.15 / 0.30 / 0.50). Same options as 5458089: Beyn OBC, Sigma hier_sigma_stop, level-1 cut 1e-5,
# 80 RHS columns, tol 1e-10; level-1 bases from the shared cache (cache_daint/12nm/hier), new merge bases written there too.
# Question: does the 6 nm gain carry over to 12 nm (6 nm, notes 2026-11-27: 4x4 32..37 its at +0.50 vs y,x 72..80, at a smaller N).
#   UP="4x4:1e-7 4x4:1e-5" CODE=$PWD/dist_dev33 sbatch envs/daint/hier_12nm_xy.sbatch      # several runs, one after the other
#   VARIANTS="base=;rc=--recycle 20,200 --profile" ...: per merge shape, one run per TAG=OPTIONS (';' separated; added to EXTRA; log name _TAG)
# Log: results_ms/daint/hier_xy_<UP>_12nm_<job>.{log,json,mon}; the table at the end compares with 5458089.
#SBATCH --job-name=hier-12nm-xy
#SBATCH --account=c33
#SBATCH --partition=debug
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --uenv=prgenv-gnu/24.11:v1
#SBATCH --output=.tools/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
R=$PWD; CODE=${CODE:?CODE=code snapshot with NxM merges}; export R
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MPICH_MAX_THREAD_SAFETY=${MPICH_MAX_THREAD_SAFETY:-multiple}   # multiple: hier --pipeline
source envs/daint/activate.sh
source envs/daint/mn_env.sh
PY=$R/.venv-daint/bin/python; O=$R/results_ms/daint; C=$R/cache_daint/12nm; J=$SLURM_JOB_ID
export QTX_NCCL=/user-environment/env/default/lib/libnccl.so.2
: "${UP:?UP=4x4:1e-7 | 4x4:1e-7 4x4:1e-5 (space separated)}"
rc=0
IFS=';' read -ra VS <<< "${VARIANTS:-=}"
for U in $UP; do
for V in "${VS[@]}"; do
TAG=${V%%=*}; VX=${V#*=}
L=$O/hier_xy_$(echo $U | tr ':,' '_-')${TAG:+_$TAG}_12nm_$J; cd $CODE
echo "$(hostname) job $J, $SLURM_NNODES nodes, merges $U, variant '$TAG' ($VX), code $CODE"
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' '; done ) > $L.mon 2>/dev/null & MON=$!
( while sleep 1; do echo "$(date +%s) $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | paste -sd' ')"; done ) > $L.util 2>/dev/null & UTIL=$!
QTX_RANK_LOG=$L.rank srun -n $SLURM_NTASKS -N $SLURM_NNODES --ntasks-per-node=4 --kill-on-bad-exit=1 --mpi=cray_shasta --cpu-bind=none --gpu-bind=none $R/envs/daint/rank.sh $PY -u -m qtx_ms.hier.run \
  --inputs $C/prep --dev-store $C/store --sigma-cache $C/hier_sigma_stop --cache $C/hier --cap 16,2,2 --cap-split 8,1 --cut 1e-5 --up $U \
  --bottom bt --chunk 10 --maxit ${MAXIT:-200} --obc beyn --rhs-cols 80 --fgmres-log 25 --gpu --dist nccl --dE ${DE:-0.15,0.30,0.50} --out $L.json $EXTRA $VX > $L.log 2>&1
r=$?; [ $r = 0 ] || rc=$r
kill $MON $UTIL
echo "exit $r after $SECONDS s; GPU MiB peak of this node $(tr ' ' '\n' < $L.mon | sort -n | tail -1)"
grep -E "^ *level|^setup|^Ec|recycle: max|Error|done" $L.log | cut -c1-380
[ -f $L.json ] && $PY - $L.json $O/hier_l3_12nm_5458089.json <<'PY'
import json, sys
a, c = (json.load(open(f)) for f in sys.argv[1:])
print("N this", a["N"], "| y,x 1e-7 (5458089)", c["N"])
for k in sorted(a["E"]):
    v = a["E"][k]; r = c["E"].get(k)
    s = f"{k}: T {v['T']:.10f}, its {min(v['its'])}..{max(v['its'])}, {v['t_energy']:.1f} s (solve {v['t']['solve']:.1f}, bottom LU {v['t'].get('bottom LU', 0.0):.1f}), conv {v['converged']}"
    if r: s += f"; y,x: rel dT {abs(v['T'] / r['T'] - 1):.1e}, its {min(r['its'])}..{max(r['its'])}, {r['t_energy']:.1f} s"
    print(s)
PY
done
done
exit $rc
