#!/bin/bash
# 12 nm prepared inputs (qtx_modespace prep format, cache_daint/12nm/prep: the H, S of the qtx_ms.hier references) -> a qtxmg
# Not needed any more: qtxmg reads the prep folder itself (read_inputs, prep.json); the converted copy was deleted (user, 2026-11-26).
# input set (qtxmg.prep.inputs) in cache_daint/12nm/qtxmg_inputs, for tests/regression of the qtxmg release.
#   sbatch envs/daint/qtxmg_inputs_12nm.sbatch        (repo root on daint)
#SBATCH --job-name=qtxmg-inputs-12nm
#SBATCH --account=c33
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:40:00
#SBATCH --output=.tools/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
C=$PWD/cache_daint/12nm
# python of the qtxmg 0.2.0 release (qtxmg.prep.inputs) + the qtx_modespace release (reader of the prep format); not the repo venv, whose
# editable qtx_ms install shadows PYTHONPATH
PYTHONPATH=$PWD/release/qtx_modespace/src release/qtxmg-0.2.0/.venv-daint/bin/python -u - $C/prep $C/qtxmg_inputs <<'PY'
import sys, time
from qtx_modespace.quatrex import load_inputs as read_any
from qtxmg.prep.inputs import write_inputs, read_inputs
t = time.time()
inp = read_any(sys.argv[1])
print("read", round(time.time() - t), "s", inp["H"].shape, inp["H"].nnz, flush=True)
write_inputs(sys.argv[2], inp["labels"], inp["xyz"], inp["norb"], inp["blocks"], inp["H"], inp["S"], inp["lead"], inp["meta"],
             lead_right=inp.get("lead_right"), perm=inp.get("perm"))
print("written", round(time.time() - t), "s", flush=True)
r = read_inputs(sys.argv[2])
assert (r["H"] != inp["H"]).nnz == 0 and (r["S"] != inp["S"]).nnz == 0
print("checked", round(time.time() - t), "s", flush=True)
PY
du -sh $C/qtxmg_inputs
