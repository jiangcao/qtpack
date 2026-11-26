#!/bin/bash
# Test of the qtxmg release (sdist unpacked in release/qtxmg-0.1.0 on daint) on ONE GH200, 2808a, with its own scripts:
#  PART=run (default): scripts/daint/setup.sh (venv of the release), then scripts/daint/run.sbatch with OBC=beyn and OBC=folded
#  PART=ref: qtx_ms.hier.run --obc beyn on one rank (repo .venv-daint, CODE), and the table: qtxmg beyn vs hier.run beyn (same
#            lead model), qtxmg folded vs the exact T of results_ms/exact/mos2_hfo2.json (folded lead)
#   A=$(sbatch --parsable envs/daint/qtxmg_release_test.sbatch); PART=ref sbatch --dependency=afterany:$A envs/daint/qtxmg_release_test.sbatch
#SBATCH --job-name=qtxmg-test
#SBATCH --account=c33
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=.tools/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
R=$PWD; O=$R/results_ms/daint; REL=$R/release/qtxmg-0.1.0; C=$R/cache_daint/qtxmg_test; CODE=${CODE:-$R/dist_dev29}
DE=${DE:-0.00,0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50}
mkdir -p $O $C
if [ "${PART:-run}" = run ]; then
  cd $REL
  [ -x .venv-daint/bin/python ] || bash scripts/daint/setup.sh || exit 1
  echo "setup done after $SECONDS s"
  for obc in beyn folded; do
    SLURM_SUBMIT_DIR=$REL INPUTS=$R/inputs/mos2_hfo2 SPLIT=2,1 DE=$DE MAXIT=60 OBC=$obc OUT=$O/qtxmg_${obc}_2808a CACHE=$C/$obc \
      bash scripts/daint/run.sbatch > /dev/null
    echo "qtxmg $obc exit $? after $SECONDS s"; grep -E "^obc|^setup|^Ec|GPU|done|Error" $O/qtxmg_${obc}_2808a.log | cut -c1-250
  done
  exit 0
fi
source envs/daint/activate.sh
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
L=$O/qtxmg_ref_hier_beyn_2808a
(cd $CODE && python -u -m qtx_ms.hier.run --inputs $R/inputs/mos2_hfo2 --cap 16,2,2 --cap-split 2,1 --up y:1e-5,x:1e-5 --mu=-0.15,0.6 \
  --maxit 60 --gpu --dE $DE --obc beyn --bottom btrep --sigma-cache $C/hier_sigma --cache $C/hier --out $L.json > $L.log 2>&1)
echo "hier.run beyn exit $? after $SECONDS s"
python - $O/qtxmg_beyn_2808a.json $L.json $O/qtxmg_folded_2808a.json $R/results_ms/exact/mos2_hfo2.json <<'PY'
import json, sys
b, h, f = (json.load(open(p)) for p in sys.argv[1:4])
ex = json.load(open(sys.argv[4]))["E"]
print("N qtxmg beyn", b["N"], " hier.run beyn", h["N"], " qtxmg folded", f["N"])
its = lambda v: f"{min(v['its'] or [0]):>3}..{max(v['its'] or [0]):<3}"
print(f"{'dE':>6} | {'T qtxmg beyn':>14} {'its':>7} {'t':>5} | {'rel dT hier':>11} {'its':>7} | {'T qtxmg folded':>14} {'its':>7} {'t':>5} {'rel dT exact':>12} | {'beyn/folded-1':>13}")
for k in sorted(b["E"]):
    vb, vh, vf, e = b["E"][k], h["E"].get(k), f["E"].get(k), ex.get(k, {}).get("T_exact")
    rel = lambda x, y: abs(x / y - 1) if y else 0.0
    print(f"{k:>6} | {vb['T']:14.10f} {its(vb)} {vb.get('t_energy', 0):5.1f} | {rel(vb['T'], vh['T']) if vh else float('nan'):11.1e} {its(vh) if vh else '':>7} | "
          f"{vf['T']:14.10f} {its(vf)} {vf.get('t_energy', 0):5.1f} {rel(vf['T'], e) if e else float('nan'):12.1e} | {rel(vb['T'], vf['T']):13.1e}")
print("setup [s]: qtxmg beyn", {k: round(v, 1) for k, v in b["t_setup"].items()}, " folded", {k: round(v, 1) for k, v in f["t_setup"].items()})
PY
