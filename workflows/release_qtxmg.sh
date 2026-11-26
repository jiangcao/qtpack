#!/bin/sh
# Refresh the code of the qtxmg release (release/qtxmg/src/qtxmg) from the development modules in qtx_ms (qtx_ms stays the
# superset; edit there, then run this). Hand-written release files (pyproject.toml, README.md, __init__.py, __main__.py,
# prep/__init__.py, scripts/daint/*) are not touched.
#   sh workflows/release_qtxmg.sh            (repo root)
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
D=$R/release/qtxmg/src/qtxmg
mkdir -p $D/prep
cp $R/qtx_ms/hier/single.py $D/single.py                     # imports: release layout first (from . import gpu, .beyn, .prep)
cp $R/qtx_ms/obc_beyn.py $D/beyn.py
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
grep -n "qtx_ms" $D/*.py $D/prep/*.py | grep -v "development layout\|from \.\.\(obc_beyn\|prep\| import gpu\)" || true
echo "release/qtxmg/src/qtxmg refreshed from qtx_ms"
# build (sh workflows/release_qtxmg.sh build): from a copy outside the git repo (hatch puts the repo .gitignore into the sdist),
# SEPP git wrapper off the PATH; sdist + wheel to release/qtxmg/dist
if [ "${1:-}" = build ]; then
  T=$(mktemp -d)
  cp -r $R/release/qtxmg/pyproject.toml $R/release/qtxmg/README.md $R/release/qtxmg/src $R/release/qtxmg/scripts $T/
  find $T -name __pycache__ -prune -exec rm -rf {} +
  rm -rf $R/release/qtxmg/dist
  (cd $T && PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/usr/sepp/bin$' | paste -sd:) uv build -o $R/release/qtxmg/dist)
  rm -rf $T
  tar tzf $R/release/qtxmg/dist/qtxmg-*.tar.gz
fi
