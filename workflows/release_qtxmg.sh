#!/bin/sh
# Refresh the code of the qtxmg release (release/qtxmg/src/qtxmg) from the development modules in qtx_ms (qtx_ms stays the
# superset; edit there, then run this). Hand-written release files (pyproject.toml, README.md, __init__.py, __main__.py,
# prep/__init__.py, scripts/daint/*) are not touched.
#   sh workflows/release_qtxmg.sh            (repo root)
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
D=$R/release/qtxmg/src/qtxmg
mkdir -p $D/prep
# single: imports of the release layout first (from . import gpu, .obc_beyn, .prep); Beyn is the obc_beyn module hier uses too
sed 's/^    from \.beyn import BeynLead$/    from .obc_beyn import BeynLead/; s|qtxmg/{single, beyn, gpu, prep}|qtxmg/{single, obc_beyn, gpu, prep}|' \
  $R/qtx_ms/hier/single.py > $D/single.py
grep -q "^    from \.obc_beyn import BeynLead$" $D/single.py || { echo "single.py: Beyn import changed: update workflows/release_qtxmg.sh"; exit 1; }
rm -f $D/beyn.py
# multi-GPU solver: qtx_ms.hier and every qtx_ms module it imports, copied as they are (only qtx_ms -> qtxmg); the closure is
# that of python -m qtx_ms.hier.run plus the modules of its tests (mlsolve, abtb). devstore.read_any: prep.json folders through
# qtxmg.prep.inputs.read_prepared (no qtx_modespace).
mkdir -p $D/hier
for m in hier/__init__ hier/fine hier/levels hier/obc hier/plan hier/run hier/slow abtb devstore dist lead_rms mldrive mlevel \
         mlsolve msbasis obc_beyn plot_psi plot_residual run_l2_clean schwarz twolevel vcycle; do
  sed 's/qtx_ms/qtxmg/g' $R/qtx_ms/$m.py > $D/$m.py
done
python3 - "$D/devstore.py" <<'PY'
import sys
f = sys.argv[1]
s = open(f).read()
a = """        from qtx_modespace.quatrex import load_inputs              # needs release/qtx_modespace/src on PYTHONPATH
        return load_inputs(folder, log=log)"""
assert s.count(a) == 1, "devstore.read_any changed: update workflows/release_qtxmg.sh"
s = s.replace(a, """        from qtxmg.prep.inputs import read_prepared                # qtx_modespace.prep folder (format 1)
        return read_prepared(folder)""")
open(f, "w").write(s)
PY
# tests of the repo for these modules (only qtx_ms -> qtxmg; test_hier and test_dist adapted by workflows/release_tests.py)
PYX=${PYX:-$R/.venv/bin/python}                                       # python >= 3.8 (ast end_lineno)
T=$R/release/qtxmg/tests
mkdir -p $T
rm -f $T/dist_mpi.py $T/test_comm.py $T/test_solver.py $T/mpi_check.py
for t in conftest test_hier test_dist nccl_probe; do
  sed 's/qtx_ms/qtxmg/g' $R/tests/$t.py > $T/$t.py
done
"$PYX" $R/workflows/release_tests.py $T
sed '1s|.*|# gpu helpers of qtxmg (copy of the qtx_ms development module)|' $R/qtx_ms/gpu.py > $D/gpu.py
python3 - "$R/qtx_ms/prep" "$D/prep" <<'PY'
import sys
src, dst = sys.argv[1:]
s = open(f"{src}/inputs.py").read()
s = s.replace(" The files are readable by\nqtx_ms.abtb as well (read_xyz, parse_norb with norb.txt, read_sparse with the .npz files).", "")
assert "qtx_ms" not in s, "prep/inputs.py: another qtx_ms reference"
open(f"{dst}/inputs.py", "w").write(s)
s = open(f"{src}/quatrex.py").read()
s = s.replace("from .mos2 import lead_bands\n", '''import scipy.linalg as sla


def lead_bands(H00, H01, S00, S01, nk=41):
    """Bands of the lead cell at nk points of k in [0, pi] (generalized eigenproblem with S)."""
    ks = np.linspace(0, np.pi, nk)
    H0, H1, S0, S1 = (M.toarray() for M in (H00, H01, S00, S01))
    return ks, np.array([sla.eigvalsh(H0 + H1 * np.exp(1j * k) + H1.T * np.exp(-1j * k),
                                      S0 + S1 * np.exp(1j * k) + S1.T * np.exp(-1j * k)) for k in ks])
''')
s = s.replace("qtx_ms", "qtxmg")
open(f"{dst}/quatrex.py", "w").write(s)
PY
# dead code: what the solvers (single, hier.run), the devstore and prep tools and the tests never reach
"$PYX" $R/workflows/prune_release.py $D $T qtxmg.single qtxmg.hier.run qtxmg.devstore qtxmg.prep.quatrex qtxmg.__main__
find $D -name __pycache__ -prune -exec rm -rf {} +
grep -n "qtx_ms" $D/*.py $D/hier/*.py $D/prep/*.py | grep -v "development layout\|from \.\.\(obc_beyn\|prep\| import gpu\)\|qtx_ms/qtxmg" || true
echo "release/qtxmg/src/qtxmg refreshed from qtx_ms"
# build (sh workflows/release_qtxmg.sh build): from a copy outside the git repo (hatch puts the repo .gitignore into the sdist),
# SEPP git wrapper off the PATH; sdist + wheel to release/qtxmg/dist
if [ "${1:-}" = build ]; then
  T=$(mktemp -d)
  cp -r $R/release/qtxmg/pyproject.toml $R/release/qtxmg/README.md $R/release/qtxmg/src $R/release/qtxmg/scripts $R/release/qtxmg/tests $T/
  find $T -name __pycache__ -prune -exec rm -rf {} +
  rm -rf $R/release/qtxmg/dist
  (cd $T && PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/usr/sepp/bin$' | paste -sd:) uv build -o $R/release/qtxmg/dist)
  rm -rf $T
  tar tzf $R/release/qtxmg/dist/qtxmg-*.tar.gz
fi
