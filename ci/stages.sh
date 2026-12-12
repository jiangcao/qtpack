#!/bin/bash
# CI stages, run on the target inside a code snapshot (ci/ci.sh writes the snapshot and starts this script; on daint
# through ci/daint.sbatch). Everything is imported from the snapshot (PYTHONPATH), only the venv and the inputs come from
# the target's checkout CI_ROOT.
#   bash ci/stages.sh STAGE,STAGE,...       stages: unit release mpi regress
# Environment: CI_ROOT, CI_PY (python of the venv), CI_CACHE (regression caches), CI_GPUS (ranks of the regression; > 1:
# mpiexec + NCCL, daint), CI_ID (run name).
# Output: <snapshot>/ci-out/<stage>.log, summary.tsv (stage, PASS / FAIL, seconds), done (the overall result).
set -u
SNAP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=$SNAP/ci-out
mkdir -p "$OUT"
cd "$SNAP"
: "${CI_ROOT:?}" "${CI_PY:?}" "${CI_CACHE:?}"
GPUS=${CI_GPUS:-1}; ID=${CI_ID:-$(basename "$SNAP")}
PY=$CI_PY
MPIEXEC=$(dirname "$PY")/mpiexec
export PYTHONPATH=$SNAP:$SNAP/release/qtx_modespace/src
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-${OMP_NUM_THREADS:-16}}
export PYTHONDONTWRITEBYTECODE=1
[ -d "$CI_ROOT/.tools" ] && export CUPY_CACHE_DIR=${CUPY_CACHE_DIR:-$CI_ROOT/.tools/cupy_cache}
C=$CI_CACHE/$ID
REF=release/qtxmg/tests/regression/ref/2808a.json
INPUTS=$CI_ROOT/inputs/mos2_hfo2
PYTEST="$PY -m pytest -q -rs -p no:cacheprovider"

{ echo "ci $ID on $(hostname) at $(date '+%F %T')"; echo "commit $(cat "$SNAP/ci-out/commit" 2>/dev/null)"
  command -v nvidia-smi >/dev/null && nvidia-smi -L; $PY -c "import sys, numpy, scipy; print(sys.version.split()[0], numpy.__version__, scipy.__version__)"; } > "$OUT/env.log" 2>&1

ranks() {   # ranks() N CMD...: N MPI ranks, one GPU each (envs/daint/rank.sh pins GPU, cores and NUMA)
  local n=$1; shift
  "$MPIEXEC" -launcher fork -n "$n" "$SNAP/envs/daint/rank.sh" "$@"
}

st_unit() { $PYTEST tests; }

st_release() {
  local rc=0
  $PYTEST release/qtx_modespace/tests || rc=1
  PYTHONPATH=$SNAP/release/qtxmg/src:$PYTHONPATH $PYTEST release/qtxmg/tests || rc=1
  return $rc
}

st_mpi() {   # distributed hierarchy vs serial on the synthetic strip, cpu / mpi / nccl halo transport
  [ -x "$MPIEXEC" ] || { echo "no mpiexec in the venv"; return 1; }
  local rc=0 k
  for k in cpu mpi nccl; do
    echo "=== dist_mpi $k, $GPUS ranks"
    QTX_TEST_SIGMA=$C/dist_sigma_$k timeout 900 "$MPIEXEC" -launcher fork -n "$GPUS" "$SNAP/envs/daint/rank.sh" \
      $PY -u tests/dist_mpi.py $k 2>&1 | tail -5
    [ "${PIPESTATUS[0]}" = 0 ] || rc=1
  done
  return $rc
}

st_regress() {   # MoS2/HfO2 2808a, options and T / N / its of release/qtxmg/tests/regression/ref/2808a.json, fresh caches
  [ -d "$INPUTS" ] || { echo "no inputs $INPUTS"; return 1; }
  local args rc=0
  args=$($PY - "$REF" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); a = r["args"]
x = ["--dE", ",".join(r["E"]), "--Ec", repr(r["Ec"]), "--obc", r["obc"], "--up", a["up"], "--cap", a["cap"], "--mu=" + a["mu"],
     "--cut", str(a["cut"]), "--npts", str(a["npts"]), "--eta", str(a["eta"]), "--cap-spacing", str(a["cap_spacing"]),
     "--cap-tov", str(a["cap_tov"]), "--halo", str(a["halo"]), "--tol", str(a["tol"]), "--maxit", str(a["maxit"])]
if a.get("cap_split"): x += ["--cap-split", a["cap_split"]]
if a.get("chunk"): x += ["--chunk", str(a["chunk"])]
print(" ".join(x))
PY
) || return 1
  mkdir -p "$C"
  local cmd="-u -m qtx_ms.hier.run --inputs $INPUTS $args --gpu --cache $C/bases --sigma-cache $C/sigma --out $OUT/regress_2808a.json"
  echo "hier.run $cmd"
  if [ "$GPUS" -gt 1 ]; then
    ranks "$GPUS" $PY $cmd --dist nccl > "$OUT/regress_2808a.run.log" 2>&1 || rc=$?
  else
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $PY $cmd > "$OUT/regress_2808a.run.log" 2>&1 || rc=$?
  fi
  echo "hier.run exit $rc"
  grep -E "^setup|^ *level|Error|Traceback" "$OUT/regress_2808a.run.log" | cut -c1-200
  [ -f "$OUT/regress_2808a.json" ] || return 1
  $PY release/qtxmg/tests/regression/compare.py "$REF" "$OUT/regress_2808a.json" || rc=1
  return $rc
}

: > "$OUT/summary.tsv"
fail=0
for s in ${1//,/ }; do
  t0=$SECONDS
  if declare -f "st_$s" >/dev/null; then "st_$s" > "$OUT/$s.log" 2>&1; r=$?; else echo "unknown stage $s" > "$OUT/$s.log"; r=1; fi
  [ $r = 0 ] && v=PASS || { v=FAIL; fail=1; }
  printf '%s\t%s\t%d\n' "$s" "$v" $(( SECONDS - t0 )) | tee -a "$OUT/summary.tsv"
done
[ $fail = 0 ] && [ -d "$C" ] && rm -rf "$C"          # caches kept for a look when something failed
[ $fail = 0 ] && echo PASS > "$OUT/done" || echo FAIL > "$OUT/done"
exit $fail
