"""Tests of the qtxmg release from the repo tests (used by workflows/release_qtxmg.sh; the copies already have qtx_ms -> qtxmg):
  - test_hier: the reference is the serial hier run checked against the dense T (the repo compares with qtx_ms.mlsolve, which
    is not in the release);
  - test_dist: only the tests of the parts hier uses (the others test qtx_ms.mlevel).
    python workflows/release_tests.py TESTS_DIR"""
import ast
import sys

T = sys.argv[1]

f = f"{T}/test_hier.py"
s = open(f).read()
old_ref = (
    '    ref = mlsolve.solve(mlsolve.parse(["--inputs", str(d / "dev"), "--sigma-cache", str(d / "sigma"), "--l1", "dmc:1e-3",\n'
    '                                       "--halo-smooth", "same"] + ARGS))\n')
new_ref = (
    '    ref = run.run(run.parse(["--inputs", str(d / "dev"), "--cut", "1e-3"] + ARGS), dist.Comm())   # the serial hier run\n'
    '    for v in ref["E"].values():                                       # = the dense T (up to the injection cut, 1e-4 eV)\n'
    '        T = dense_T(inp, v["E"])[0]\n'
    '        assert v["converged"] and abs(v["T"] - T) < 1e-5 * max(T, 1)\n'
    '        v["N"] = ref["N"]                                             # same() compares N per energy (as mlsolve gives it)\n')
for a, b in [('"""qtxmg.hier: against the dense solution and qtxmg.mlsolve;', '"""qtxmg.hier: against the dense solution;'),
             ("from conftest import strip\n", "from conftest import dense_T, strip\n"),
             ("from qtxmg import devstore, dist, gpu, mlsolve\n", "from qtxmg import devstore, dist, gpu\n"),
             (old_ref, new_ref)]:
    assert s.count(a) == 1, f"test_hier changed: update workflows/release_tests.py ({a[:60]!r})"
    s = s.replace(a, b)
open(f, "w").write(s)

f = f"{T}/test_dist.py"
src = open(f).read()
t, L = ast.parse(src), src.split("\n")
keep = {"test_lu_host_view", "test_chunks_and_halo", "test_share_points_is_balanced", "test_domains"}
fs = [n for n in t.body if isinstance(n, ast.FunctionDef) and n.name in keep]
assert len(fs) == len(keep), "test_dist changed: update workflows/release_tests.py"
used = {x.id for n in fs for x in ast.walk(n) if isinstance(x, ast.Name)}
out = ['"""qtxmg.dist and qtxmg.gpu: ownership chunks, halos, slab domains, sharing of the contour points, LU host views."""']
for n in t.body:
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        ns = [a for a in n.names if (a.asname or a.name).split(".")[0] in used]
        if ns:
            out.append(("from " + n.module + " import " if isinstance(n, ast.ImportFrom) else "import ")
                       + ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in ns))
for n in fs:
    a = (n.decorator_list[0].lineno if n.decorator_list else n.lineno) - 1
    out += ["", ""] + L[a:n.end_lineno]
open(f, "w").write("\n".join(out) + "\n")
