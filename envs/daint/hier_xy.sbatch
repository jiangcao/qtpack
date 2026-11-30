#!/bin/bash
# qtx_ms.hier, 6 nm, 4 GPUs: 2 x 2 merges (--up xy:CUT, user 2026-11-27) against y then x merges. Deepest level solved exactly (--bottom bt),
# cuts 1e-5 as the 6 nm reference (job 5456734: y:1e-5,x:1e-5, N 124468 / 96281 / 46754), 8 energies, Sigma and store cached.
#   UP=xy:1e-5             CODE=$PWD/dist_dev31 sbatch envs/daint/hier_xy.sbatch    # level 2 = 2 x 2 blocks of level 1, exact
#   UP=xy:1e-5,xy:1e-5     CODE=$PWD/dist_dev31 sbatch envs/daint/hier_xy.sbatch    # 3 levels, level 3 exact
#   UP=y:1e-5,x:1e-5,y:1e-5,x:1e-5 CODE=$PWD/dist_dev31 sbatch envs/daint/hier_xy.sbatch   # control: the same blocks as xy,xy with the y levels
#   UP="y:1e-12,x:1e-5 4x4:1e-5" CODE=$PWD/dist_dev32 sbatch -p debug envs/daint/hier_xy.sbatch   # several runs, one after the other
#     (y:1e-12 keeps all of level 1: basis ~ xy:1e-5 with the extra y level; 4x4: one merge to the blocks of xy,xy)
# Log: results_ms/daint/hier_xy_<UP>_6nm_<job>.{log,json,mon}; the table at the end compares with 5456734 (level 3) and 5455515 (7 levels).
#SBATCH --job-name=hier-xy
#SBATCH --account=c33
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=00:45:00
#SBATCH --output=.tools/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
R=$PWD; O=$R/results_ms/daint; J=$SLURM_JOB_ID; CODE=${CODE:-$R/dist_dev31}; C=$R/cache_daint
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
source envs/daint/activate.sh
: "${UP:?UP=xy:1e-5 | xy:1e-5,xy:1e-5 | 4x4:1e-5 | y:1e-5,x:1e-5 ... (several: space separated)}"
rc=0
for U in $UP; do
L=$O/hier_xy_$(echo $U | tr ':,' '_-')_6nm_$J; cd $CODE
echo "$(hostname) job $J, merges $U, code $CODE"
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' '; done ) > $L.mon 2>&1 & MON=$!
QTX_RANK_LOG=$L.rank $R/.venv-daint/bin/mpiexec -launcher fork -n 4 $R/envs/daint/rank.sh python -u -m qtx_ms.hier.run \
  --inputs $R/inputs/mos2_hfo2_6nm --dev-store $C/6nm_store/store --sigma-cache $C/6nm_dist/sigma --cache $C/6nm_xy/hier \
  --cap 16,2,2 --cap-split 4,1 --cut 1e-5 --up $U --bottom bt --chunk 20 --maxit ${MAXIT:-200} --fgmres-log 25 --gpu --dist nccl \
  --dE ${DE:-0.15,0.05,0.30,0.20,0.10,0.25,0.40,0.50} --out $L.json > $L.log 2>&1
r=$?; [ $r = 0 ] || rc=$r
kill $MON
echo "exit $rc after $SECONDS s; GPU MiB peak $(tr ' ' '\n' < $L.mon | sort -n | tail -1)"
grep -E "^ *level|^setup|^Ec|Error|done" $L.log | cut -c1-380
$R/.venv-daint/bin/python - $L.json $O/hier_l3_6nm_5456734.json $O/hier_6nm_5455515.json <<'PY'
import json, os, sys
a, c, b = (json.load(open(f)) if os.path.exists(f) else None for f in sys.argv[1:])
for n, r in (("this", a), ("level 3 (y,x)", c), ("7 levels", b)):
    print(n, "N", r and r["N"])
for k in sorted(a["E"]):
    v = a["E"][k]
    print(k, f"T {v['T']:.10f}, its {min(v['its'])}..{max(v['its'])}, {v['t_energy']:.1f} s, solve {v['t']['solve']:.1f}, bottom LU {v['t']['bottom LU']:.1f}, conv {v['converged']}; "
          + "; ".join(f"{n}: rel dT {abs(v['T'] / r['E'][k]['T'] - 1):.1e}, its {min(r['E'][k]['its'])}..{max(r['E'][k]['its'])}, {r['E'][k]['t_energy']:.1f} s"
                      for n, r in (("level 3 (y,x)", c), ("7 levels", b)) if r and k in r["E"]))
PY
done
exit $rc
