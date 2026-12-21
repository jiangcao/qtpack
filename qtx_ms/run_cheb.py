"""Chebyshev + Woodbury preconditioned GMRES on the effective-mass rough Si sheet (qtx_ms.device), vs RGF.

  python -m qtx_ms.run_cheb --dE 0.1,0.3 --eta 0.1,0.3,1.0 --forms free,exact,none
  python -m qtx_ms.run_cheb --L 5 --forms free,matrix --deg 20      # explicit p(H): small devices / low degree
"""
import argparse, json, time
import numpy as np
import scipy.sparse.linalg as spla
from qtx_ms.device import Device, rgf_column
from qtx_ms.chebprec import ChebWoodbury, gmres_right, spectrum_bounds

p = argparse.ArgumentParser()
p.add_argument("--L", type=float, default=10.0); p.add_argument("--W", type=float, default=2.0)
p.add_argument("--T", type=float, default=2.0); p.add_argument("--a", type=float, default=0.25)
p.add_argument("--rms", type=float, default=0.2)
p.add_argument("--dE", default="0.1,0.3", help="energies above the lead band bottom (eV)")
p.add_argument("--eta", default="0.1,0.3,1.0", help="complex shifts of the preconditioner (eV)")
p.add_argument("--forms", default="free,exact,nowb,none",
               help="free | matrix | exact (LU of the shifted A0) | nowb (free, no Woodbury) | none")
p.add_argument("--deg", type=int, default=None, help="polynomial degree (default: from --ptol)")
p.add_argument("--ptol", type=float, default=1e-2, help="Chebyshev truncation |w|^d")
p.add_argument("--drop", type=float, default=0.0, help="relative drop tolerance of the explicit p(H)")
p.add_argument("--rank-tol", type=float, default=0.0, help="relative SVD cut of Sigma in the Woodbury update")
p.add_argument("--tol", type=float, default=1e-8); p.add_argument("--maxit", type=int, default=400)
p.add_argument("--restart", type=int, default=None)
p.add_argument("--out", default=None)
a = p.parse_args()

dev = Device(L=a.L, W=a.W, T=a.T, a=a.a, rms=a.rms)
H = dev.full_H()
n, ns = dev.n, dev.ns
idx = np.r_[0:ns, n - ns:n]
Ec = dev.lead_modes()[0].min()
bounds = spectrum_bounds(H)
print(f"device: {dev.S} slabs x {ns} = {n}, lead band bottom {Ec:.4f} eV, spectrum [{bounds[0]:.2f}, {bounds[1]:.2f}] eV")
Hb = [dev.slab_H(i) for i in range(dev.S)]
rows = []
for dE in [float(v) for v in a.dE.split(",")]:
    E = Ec + dE
    B, Sig = dev.gamma_inj(E)
    Sb = np.zeros((2 * ns, 2 * ns), complex); Sb[:ns, :ns] = Sig; Sb[ns:, ns:] = Sig
    Gam = 1j * (Sig - Sig.conj().T)
    Tref = rgf_column(dev, E, Hb)[1]

    def mv(x):
        y = E * x - H @ x
        y[idx] -= Sb @ x[idx]
        return y

    print(f"E - Ec = {dE:+.3f} eV, {B.shape[1]} channels, T_RGF = {Tref:.6f}")
    for form in a.forms.split(","):
        for eta in ([0.0] if form == "none" else [float(v) for v in a.eta.split(",")]):
            t0 = time.time()
            if form == "none":
                prec, deg, r, nnz, setup = (lambda v: v), 0, 0, 0, 0
            else:
                M = ChebWoodbury(H, None, E, eta, idx, Sb, woodbury=form != "nowb", rank_tol=a.rank_tol,
                                 form="free" if form == "nowb" else form, deg=a.deg, tol=a.ptol, bounds=bounds,
                                 drop=a.drop)
                prec, deg, r, setup = M.apply, M.G.deg, M.r, M.nmv_setup
                nnz = getattr(M.G, "nnz", 0)
            ts = time.time() - t0
            t0 = time.time()
            X, its = [], []
            for c in range(B.shape[1]):
                x, h = gmres_right(mv, prec, B[:, c], tol=a.tol, maxit=a.maxit, restart=a.restart)
                X.append(x); its.append(len(h) - 1)
            X = np.array(X).T
            T = np.real(np.trace(X[-ns:].conj().T @ Gam @ X[-ns:]))
            res = np.linalg.norm(mv(X) - B) / np.linalg.norm(B)
            # products with H per right-hand side: (deg + 1) per iteration for 'free', 2 for 'matrix'
            per_it = {"free": deg + 1, "nowb": deg + 1, "matrix": 1, "exact": 1, "none": 1}[form]
            row = dict(dE=dE, form=form, eta=eta, deg=deg, rank=r, its=its, T=T, Tref=Tref, res=res,
                       mv_per_rhs=per_it * float(np.mean(its)), mv_setup=setup, nnz=nnz, t_setup=ts,
                       t_solve=time.time() - t0)
            rows.append(row)
            print(f"  {form:6s} eta {eta:4.2f} deg {deg:4d} rank {r:3d} | its {min(its):3d}..{max(its):3d} "
                  f"H-mv/rhs {row['mv_per_rhs']:7.0f} setup mv {setup:6d}"
                  + (f" nnz/n {nnz / n:6.0f}" if nnz else "")
                  + f" | res {res:.1e} T err {abs(T - Tref) / Tref:.1e} | {ts:.1f} + {row['t_solve']:.1f} s", flush=True)
if a.out:
    json.dump(rows, open(a.out, "w"), default=float, indent=1)
