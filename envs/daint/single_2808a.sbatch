#!/bin/bash
# qtx_ms.hier.single (self-contained single-GPU hierarchy, 2026-11-26) on ONE GH200, 2808a, against qtx_ms.hier.run on one rank
# (same settings, --bottom btrep) and the exact T (results_ms/exact/mos2_hfo2.json). Settings of job 5455514 (4 GPUs).
#   CODE=$PWD/dist_dev29 sbatch envs/daint/single_2808a.sbatch        (repo root)
#  DE: energies relative to Ec; REF=0: skip the hier.run reference
#SBATCH --job-name=single-2808a
#SBATCH --account=c33
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=.tools/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
R=$PWD; O=$R/results_ms/daint; J=$SLURM_JOB_ID; CODE=${CODE:-$R/dist_dev29}; C=$R/cache_daint/single_$J
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
source envs/daint/activate.sh
mkdir -p $O $C; cd $CODE
DE=${DE:-0.00,0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50}
X="--inputs $R/inputs/mos2_hfo2 --cap 16,2,2 --cap-split 2,1 --up y:1e-5,x:1e-5 --mu=-0.15,0.6 --maxit 60 --gpu --dE $DE"
L=$O/single_2808a_$J
echo "$(hostname) job $J, code $CODE, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' '; done ) > $L.mon 2>&1 & MON=$!
python -u -m qtx_ms.hier.single $X --cache $C/single --out $L.json > $L.log 2>&1
echo "single exit $? after $SECONDS s"
if [ "${REF:-1}" = 1 ]; then
  python -u -m qtx_ms.hier.run $X --bottom btrep --sigma-cache $C/hier_sigma --cache $C/hier --out $L.hier.json > $L.hier.log 2>&1
  echo "hier.run exit $? after $SECONDS s"
fi
kill $MON
echo "GPU MiB peak $(tr ' ' '\n' < $L.mon | sort -n | tail -1)"
grep -vE "^ *$" $L.log | cut -c1-300
python - $L.json $L.hier.json $R/results_ms/exact/mos2_hfo2.json <<'PY'
import json, os, sys
a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2])) if os.path.exists(sys.argv[2]) else None
ex = json.load(open(sys.argv[3]))["E"]
print("N single", a["N"], " hier.run", b and b["N"])
print(f"{'dE':>6} {'T single':>14} {'rel dT exact':>12} {'its':>7} {'t [s]':>6} | {'T hier.run':>14} {'rel dT':>8} {'its':>7} {'t [s]':>6}")
for k in sorted(a["E"]):
    v, e = a["E"][k], ex.get(k, {}).get("T_exact")
    w = b["E"].get(k) if b else None
    d = lambda T: f"{abs(T / e - 1):.1e}" if e else "-"
    s = f"{k:>6} {v['T']:14.10f} {d(v['T']):>12} {min(v['its'] or [0]):>3}..{max(v['its'] or [0]):<3} {v.get('t_energy', 0):6.1f}"
    if w:
        s += f" | {w['T']:14.10f} {abs(w['T'] / v['T'] - 1) if v['T'] else 0:8.1e} {min(w['its'] or [0]):>3}..{max(w['its'] or [0]):<3} {w.get('t_energy', 0):6.1f}"
    print(s)
PY
