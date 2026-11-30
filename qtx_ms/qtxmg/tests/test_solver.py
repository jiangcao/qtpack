"""qtxmg on the synthetic strip (CPU): the multi-GPU solver (qtxmg.run) on one rank against the dense T and the single-GPU
solver; on 2, 3, 4 thread ranks against one rank; Galerkin blocks, the distributed bottom LU, Sigma points computed once,
cached bases, Beyn against the folded lead."""
import collections
import time

import numpy as np
import pytest

from conftest import dense_T
from qtxmg import obc, run, single
from qtxmg.device import to_orbitals
from qtxmg.comm import Comm, ThreadComm

ARGS = ["--cap", "12,1,2", "--cap-spacing", "4", "--cap-split", "2", "--cap-tov", "1.5", "--up", "y:1e-3,x:1e-3,x:1e-3",
        "--mu=-0.25,0.5", "--npts", "8", "--cut", "1e-3", "--dE=-0.02,0.05", "--maxit", "60"]


def go(d, comm=None, *more, obc_model="folded"):
    a = run.parse(["--inputs", str(d)] + ARGS + ["--obc", obc_model] + list(more))
    return run._main(a, comm or Comm(), time.time())


def same(r, ref, tol=1e-9, its=1):
    assert r["N"] == ref["N"]
    for k, v in ref["E"].items():
        w = r["E"][k]
        assert w["converged"] and abs(w["T"] - v["T"]) < tol, (k, w["T"], v["T"])
        assert abs(max(w["its"]) - max(v["its"])) <= its


@pytest.fixture(scope="module")
def one(device_dir, tmp_path_factory):
    return go(device_dir[0], None, "--cache", str(tmp_path_factory.mktemp("one")))


def test_dense_T(device_dir, one, tmp_path):
    """T = the dense Caroli T when every channel is injected (--inj-tol 1e-12); the default drops channels with Gamma_L
    eigenvalues below 1e-4 eV (here up to 6e-7 of T)."""
    res, _ = go(device_dir[0], None, "--cache", str(tmp_path), "--inj-tol", "1e-12")
    for k, v in res["E"].items():
        ref = dense_T(device_dir[1], v["E"])
        assert v["converged"] and abs(v["T"] / ref - 1) < 1e-10
        assert abs(one[0]["E"][k]["T"] / ref - 1) < 1e-6


def test_single_equals_run(device_dir, one, tmp_path):
    res, _ = one
    ref, _ = single.main(["--inputs", str(device_dir[0])] + ARGS + ["--obc", "folded", "--cache", str(tmp_path)])
    same(res, ref, 1e-10)


def test_galerkin(one):
    """S_k, H_k blocks = P^T (S, H) P with P = P_1 ... P_k (dense)."""
    _, h = one
    P = np.eye(h.dev.n)
    for k in range(1, h.K + 1):
        Uk = np.zeros((P.shape[1], h.N[k]))
        for b in range(h.levels[k].n):
            rows = h.cores[b] if k == 1 else h.entries(k - 1, h.levels[k].kids[b])
            Uk[np.ix_(rows, h.entries(k, [b]))] = h.U[k][b]
        P = P @ Uk
        for q, M in enumerate((h.dev.S, h.dev.H)):
            D = P.T @ (M @ P)
            for (i, j) in h.levels[k].pairs():
                assert abs(h.SH[k][i, j][q] - D[np.ix_(h.entries(k, [i]), h.entries(k, [j]))]).max() < 1e-10


@pytest.mark.parametrize("size", [2, 3, 4])
def test_ranks(device_dir, one, tmp_path, size, monkeypatch):
    """Every rank: the same N, T and iterations as one rank; every Sigma point computed once over the ranks."""
    calls = collections.Counter()
    compute = obc.OBC.compute

    def counted(self, z, real):
        calls[complex(z)] += 1
        return compute(self, z, real)
    monkeypatch.setattr(obc.OBC, "compute", counted)
    rs = ThreadComm.run(size, lambda c: go(device_dir[0], c, "--cache", str(tmp_path)))
    assert len(calls) == 8 + 2 and set(calls.values()) == {1}        # 8 contour + 2 real points
    for res, h in rs:
        same(res, one[0])
    pairs = [{p for p in h.SH[1].keys()} for _, h in rs]              # Galerkin blocks: on every rank, the same
    assert all(p == pairs[0] for p in pairs)


@pytest.mark.parametrize("size", [3, 4])
def test_bottom_domains(device_dir, one, tmp_path, size):
    """The distributed LU of A_K (domains + separators on one rank) solves A_K; T as on one rank."""
    def f(c):
        res, h = go(device_dir[0], c, "--cache", str(tmp_path), "--up", "y:1e-3,x:1e-3")
        bt, k = h.bottom, h.K
        part = h.part[k]
        r = np.random.default_rng(1).standard_normal((h.N[k], 2)) + 0j
        x = part.gather(bt(r[part.idx]).astype(complex))
        sg = [Y.T @ (S @ Y) for S, (Y, _, _) in zip(h.Sig, h.Y[k])]   # A_K at the last energy, dense from the slab blocks
        ns = len(bt.slabs)
        A = np.block([[bt.block(a, b, h.E, sg) for b in range(ns)] for a in range(ns)])
        perm = np.concatenate([h.entries(k, s) for s in bt.slabs])
        return res, len(bt.sep), np.linalg.norm(A @ x[perm] - r[perm]) / np.linalg.norm(r)
    ref = go(device_dir[0], None, "--cache", str(tmp_path / "ref"), "--up", "y:1e-3,x:1e-3")[0]
    for res, nsep, err in ThreadComm.run(size, f):
        assert nsep >= 1 and err < 1e-5                               # complex64 in and out
        same(res, ref)


def test_cached_bases(device_dir, one, tmp_path, monkeypatch):
    """A second run reads the bases and every Sigma from the cache: nothing is computed, the same results."""
    go(device_dir[0], None, "--cache", str(tmp_path))
    calls = []
    monkeypatch.setattr(obc.OBC, "compute", lambda self, z, real: calls.append(z))
    res, h = go(device_dir[0], None, "--cache", str(tmp_path))
    assert not calls and h.have_bases()
    same(res, one[0], 1e-12, 0)


def test_beyn_equals_folded(device_dir, tmp_path):
    """The strip lead is exactly periodic: Beyn on its primitive cell (real points at E itself, incoming propagating modes) =
    the folded cell at E + 1e-9 i with every channel injected."""
    res, _ = go(device_dir[0], None, "--cache", str(tmp_path / "b"), obc_model="beyn")
    ref, _ = go(device_dir[0], None, "--cache", str(tmp_path / "f"), "--eta", "1e-9", "--inj-tol", "1e-12")
    for k, v in ref["E"].items():
        assert res["E"][k]["converged"] and abs(res["E"][k]["T"] / v["T"] - 1) < 1e-8


def potentials(inp, delta=0.0):
    """Per-atom dV of the strip: a gate bump in the middle (0 near the leads) and, with delta, a drain step -delta reaching the
    right lead (smooth, inside the device)."""
    x = inp["xyz"][:, 0]
    t = np.clip((x - (x.min() + 0.45 * np.ptp(x))) / (0.2 * np.ptp(x)), 0.0, 1.0)
    return 0.08 * np.clip(1.0 - np.abs(x - x.mean()) / (0.25 * np.ptp(x)), 0.0, 1.0) - delta * t * t * (3 - 2 * t)


@pytest.mark.parametrize("solver", ["run", "single"])
@pytest.mark.parametrize("delta", [0.0, 0.03])
def test_dV(device_dir, tmp_path, solver, delta):
    """--dV on the cached bases of the inputs: T = the dense T of H + (dV S + S dV) / 2 (and, with a drain step, the right lead
    shifted: Sigma_R at z + delta); no basis file is rewritten; refused without the bases; --dV-bases build agrees."""
    d, inp = device_dir
    dV = potentials(inp, delta)
    np.save(tmp_path / "dV.npy", dV)
    np.save(tmp_path / "zero.npy", np.zeros_like(dV))
    more = ["--inj-tol", "1e-12"]

    def solve(*x):
        if solver == "run":
            return go(d, None, *more, *x)
        return single.main(["--inputs", str(d)] + ARGS + ["--obc", "folded"] + more + list(x))
    with pytest.raises(SystemExit):                                   # no bases of the inputs yet
        solve("--cache", str(tmp_path / "c"), "--dV", str(tmp_path / "dV.npy"))
    r0, _ = solve("--cache", str(tmp_path / "c"))
    files = {f: f.stat().st_mtime_ns for f in (tmp_path / "c").rglob("U*.npz")}
    r, h = solve("--cache", str(tmp_path / "c"), "--dV", f"{tmp_path / 'dV.npy'},{tmp_path / 'zero.npy'}")
    assert {f: f.stat().st_mtime_ns for f in (tmp_path / "c").rglob("U*.npz")} == files and r["N"] == r0["N"]
    v = to_orbitals(dV, inp["norb"])
    for k, w in r["E"].items():
        T = dense_T(inp, w["E"], v=v)
        assert w["converged"] and abs(w["T"] / T - 1) < 1e-9 and abs(T - r0["E"][k]["T"]) > 1e-4, (k, w["T"], T)
    with pytest.raises(SystemExit):                                   # build: not into the folder of the inputs' bases
        solve("--cache", str(tmp_path / "c"), "--dV", str(tmp_path / "dV.npy"), "--dV-bases", "build")
    rb, _ = solve("--cache", str(tmp_path / "b"), "--dV", str(tmp_path / "dV.npy"), "--dV-bases", "build")
    for k, w in rb["E"].items():
        assert w["converged"] and abs(w["T"] / r["E"][k]["T"] - 1) < 1e-9


def test_dV_ranks(device_dir, tmp_path):
    """--dV with a drain step on 3 thread ranks = one rank."""
    d, inp = device_dir
    np.save(tmp_path / "dV.npy", potentials(inp, 0.03))
    go(d, None, "--cache", str(tmp_path))
    one, _ = go(d, None, "--cache", str(tmp_path), "--dV", str(tmp_path / "dV.npy"))
    for res, _ in ThreadComm.run(3, lambda c: go(d, c, "--cache", str(tmp_path), "--dV", str(tmp_path / "dV.npy"))):
        same(res, one)


def test_to_orbitals():
    """A per-atom / per-orbital potential of the source atom order -> orbitals of the input set (atoms reordered by perm)."""
    norb_src = np.array([2, 1, 3, 2])
    order = np.array([2, 0, 3, 1])                                    # input atom i = source atom order[i]
    off = np.concatenate([[0], np.cumsum(norb_src)])
    perm = np.concatenate([np.arange(off[i], off[i + 1]) for i in order])
    Va = np.array([1.0, 2.0, 3.0, 4.0])
    want = np.repeat(Va[order], norb_src[order])
    assert np.array_equal(to_orbitals(Va, norb_src[order], perm), want)
    assert np.array_equal(to_orbitals(np.repeat(Va, norb_src), norb_src[order], perm), want)


def test_prepared_format(device_dir, one, tmp_path):
    """A prepared folder of qtx_modespace.prep (prep.json, arrays.npz, upper-triangle H / S, lead.npz) reads as the input set and
    gives the same results."""
    import json
    import scipy.sparse as sp
    from qtxmg.prep.inputs import read_inputs
    d, inp = device_dir
    p = tmp_path / "prep"
    p.mkdir()
    perm = np.arange(inp["H"].shape[0])
    np.savez(p / "arrays.npz", labels=inp["labels"].astype(str), xyz=inp["xyz"], norb=inp["norb"], blocks=inp["blocks"], perm=perm)
    for nm in ("H", "S"):
        sp.save_npz(p / f"{nm}.npz", sp.triu(inp[nm], format="csr"), compressed=False)
    np.savez(p / "lead.npz", **{f"lead_{k}_{q}": v for k, M in inp["lead"].items()
                                for q, v in zip(("data", "indices", "indptr", "shape"), (M.data, M.indices, M.indptr, np.array(M.shape)))})
    (p / "prep.json").write_text(json.dumps(dict(format=1, options={}, source=None, source_files={}, meta=inp["meta"])))
    a, b = read_inputs(p), read_inputs(d)
    assert abs(a["H"] - b["H"]).max() == 0 and abs(a["S"] - b["S"]).max() == 0 and a["lead_right"] is None
    assert all(abs(a["lead"][k] - b["lead"][k]).max() == 0 for k in b["lead"]) and np.array_equal(a["blocks"], b["blocks"])
    res, _ = go(p, None, "--cache", str(tmp_path / "c"))
    same(res, one[0], 1e-12, 0)
