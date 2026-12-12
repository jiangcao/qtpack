"""Chebyshev + Woodbury preconditioned GMRES (qtx_ms.chebprec) on a generic TB / ab initio input set, vs a sparse LU.

  python -m qtx_ms.run_cheb_tb --inputs inputs/si3x5_sp3d5s --dE 0.1,0.3 --eta 0.3,1.0 --sigma-cache /scratch/jiacao/...

Device, lead Sigma (folded lead, at E + i --eta-lead) and injection as in the hierarchy drivers (msbasis.Device);
contact orbitals = the face orbitals bL, bR that couple to the leads.
"""
import argparse, json, os, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from qtx_ms import msbasis as mb, devstore
from qtx_ms.chebprec import ChebWoodbury, gmres_right, spectrum_bounds

p = argparse.ArgumentParser()
p.add_argument("--inputs", required=True)
p.add_argument("--Ec", type=float, help="default Ec_lead of the inputs")
p.add_argument("--dE", default="0.1,0.3", help="energies - Ec (eV)")
p.add_argument("--eta-lead", type=float, default=1e-6)
p.add_argument("--sigma-cache", required=True, help="directory on /scratch")
p.add_argument("--eta", default="0.3,1.0", help="complex shifts of the preconditioner (eV)")
p.add_argument("--forms", default="free,exact", help="free | exact (LU of the shifted A0) | nowb | none")
p.add_argument("--shift", default="auto", choices=["auto", "S", "I"],
               help="S: polynomial in S^-1 H (S solves); I: in H - E S (no S solve); auto: I when S != I")
p.add_argument("--deg", type=int, default=None); p.add_argument("--ptol", type=float, default=0.1)
p.add_argument("--rank-tol", type=float, default=0.0, help="relative SVD cut of Sigma in the Woodbury update")
p.add_argument("--ncol", type=int, default=4, help="injection columns solved (strongest; 0 = all)")
p.add_argument("--tol", type=float, default=1e-8); p.add_argument("--maxit", type=int, default=400)
p.add_argument("--restart", type=int, default=None)
p.add_argument("--threads", type=int, default=16)
p.add_argument("--no-ref", action="store_true")
p.add_argument("--gpu", action="store_true", help="cupy: products, Woodbury and GMRES on the GPU (form free, shift I or S = I)")
p.add_argument("--T-ref", help="json of qtx_ms.mlexact / exact_T (T_exact per dE): reference T with --no-ref and all columns")
p.add_argument("--out", default=None)
a = p.parse_args()

xp = np
if a.gpu:
    import cupy as xp, cupyx.scipy.sparse as csp
    from qtx_ms import gpu
    gpu.enable()
    print("backend:", gpu.describe(), flush=True)
sync = (lambda: xp.cuda.Stream.null.synchronize()) if a.gpu else (lambda: None)
host = lambda v: v.get() if hasattr(v, "get") else v
Tex = json.load(open(a.T_ref))["E"] if a.T_ref else {}
inp = devstore.read_any(a.inputs)
dev = mb.Device(inp, obc="folded")
dev.sigma_cache = a.sigma_cache
Ec = inp["meta"]["edges"]["Ec_lead"] if a.Ec is None else a.Ec
n = dev.n
H = dev.H.tocsr()
orth = abs(dev.S - sp.identity(n)).max() == 0
S = None if orth else dev.S.tocsr()
if np.iscomplexobj(H) and abs(H.imag).max() == 0:
    H = H.real.tocsr()
idx = np.r_[dev.bL, dev.bR]
shift = a.shift if a.shift != "auto" else ("S" if orth else "I")
t0 = time.time()
bounds = spectrum_bounds(H, S) if shift == "S" else (np.nan, np.nan)      # shift I: per energy, of H - E S
print(f"device: {n} orbitals, nnz(H)/n {H.nnz / n:.0f}, S {'= I' if orth else f'nnz/n {S.nnz / n:.0f}'}, contact orbitals "
      f"{len(dev.bL)} + {len(dev.bR)}, Ec {Ec:.4f} eV, spectrum [{bounds[0]:.2f}, {bounds[1]:.2f}] eV ({time.time() - t0:.0f} s)",
      flush=True)
rows = []
for dE in [float(v) for v in a.dE.split(",")]:
    E = Ec + dE
    t0 = time.time()
    SL, SR = dev.sigma(E + 1j * a.eta_lead)
    B0 = dev.inject(SL)
    nch = B0.shape[1]
    ncol = min(a.ncol, nch) if a.ncol else nch
    B = np.zeros((n, ncol), complex); B[dev.bL] = B0[:, nch - ncol:]
    Sb = np.zeros((len(idx), len(idx)), complex)
    Sb[:len(dev.bL), :len(dev.bL)] = SL; Sb[len(dev.bL):, len(dev.bL):] = SR
    sv = np.linalg.svd(Sb, compute_uv=False)
    A = dev.A(E, SL, SR)
    GR = 1j * (SR - SR.conj().T)
    Tof = lambda X: float(np.real(np.einsum("ic,ij,jc->", X[dev.bR].conj(), GR, X[dev.bR])))
    ts = time.time() - t0
    Tref = Tex.get(f"{dE:.4f}", {}).get("T_exact", np.nan) if ncol == nch else np.nan
    if not a.no_ref:
        t0 = time.time()
        Xref = spla.splu(A.tocsc()).solve(B)
        Tref = Tof(Xref)
        tr = time.time() - t0
    print(f"E - Ec = {dE:+.3f} eV: {nch} channels ({ncol} solved), Sigma {ts:.0f} s, rank(Sigma) "
          + " / ".join(f"{int(np.sum(sv > c * sv[0]))} at {c:.0e}" for c in (1e-12, 1e-6, 1e-3))
          + (f", T_LU = {Tref:.8f} ({tr:.0f} s)" if not a.no_ref else ""), flush=True)
    if a.gpu:
        Ag, B = csp.csr_matrix(A.astype(complex)), xp.asarray(B)
        mv = lambda x: Ag @ x
    else:
        mv = lambda x: A @ x
    if shift == "I":
        bounds = spectrum_bounds((H - E * S).tocsr() if S is not None else H - E * sp.identity(n, format="csr"))
        print(f"  shift i eta I: spectrum of H - E S [{bounds[0]:.2f}, {bounds[1]:.2f}] eV", flush=True)
    for form in a.forms.split(","):
        for eta in ([0.0] if form == "none" else [float(v) for v in a.eta.split(",")]):
            t0 = time.time()
            if form == "none":
                prec, deg, r, setup = (lambda v: v), 0, 0, 0
            else:
                M = ChebWoodbury(H, S, E, eta, idx, Sb, woodbury=form != "nowb", rank_tol=a.rank_tol,
                                 form="free" if form == "nowb" else form, deg=a.deg, tol=a.ptol, bounds=bounds,
                                 threads=a.threads, shift=shift, gpu=a.gpu)
                prec, deg, r, setup = M.apply, M.G.deg, M.r, M.nmv_setup
            sync()
            ts = time.time() - t0
            t0 = time.time()
            X, its = [], []
            for c in range(ncol):
                x, h = gmres_right(mv, prec, B[:, c], tol=a.tol, maxit=a.maxit, restart=a.restart)
                X.append(host(x)); its.append(len(h) - 1)
            sync()
            tsol = time.time() - t0
            X = np.array(X).T
            T = Tof(X)
            res = np.linalg.norm(A @ X - host(B)) / float(xp.linalg.norm(B))
            err = (np.linalg.norm(X - Xref) / np.linalg.norm(Xref)) if not a.no_ref else np.nan
            per_it = deg + 1 if form in ("free", "nowb") else 1
            row = dict(dE=dE, form=form, eta=eta, deg=deg, rank=r, its=its, T=T, Tref=Tref, res=res, psi_err=err,
                       mv_per_rhs=per_it * float(np.mean(its)), mv_setup=setup, t_setup=ts, t_solve=tsol)
            rows.append(row)
            print(f"  {form:6s} eta {eta:4.2f} deg {deg:4d} rank {r:4d} | its {min(its):3d}..{max(its):3d} "
                  f"H-mv/rhs {row['mv_per_rhs']:7.0f} setup mv {setup:8d} | res {res:.1e} psi err {err:.1e} "
                  f"T err {abs(T - Tref) / max(abs(Tref), 1e-300):.1e} | {ts:.1f} + {row["t_solve"]:.1f} s", flush=True)
            if a.out:
                json.dump(rows, open(a.out, "w"), default=float, indent=1)
