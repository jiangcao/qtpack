"""Chebyshev polynomial fine smoother for the hierarchy (hier.run --cheb ETA,TOL[,DEG], --cheb-mode).

The polynomial of qtx_ms.chebprec, distributed over the own rows of hier.Fine, without the S solve (shift i eta I):

    C ~ (A0 + i eta)^-1,   A0 = E S - H (real symmetric, the closed device at E; spectrum [lo, hi] by Lanczos per energy)
    x = c + h t:  1 / (x + i eta) = -(1 / h) / (zeta - t),  zeta = -(c + i eta) / h;  coefficients chebprec.cheb_coef(zeta, d),
    error |w|^d (degree from TOL when DEG is not given).

Leads (woodbury=True): Sigma_s = X_s s_s Y_s^H per side (singular values > rank_tol s_max), U = [P X_L, P X_R], V = [P Y_L, P Y_R]:
    C_A = C + F K V^H C,   F = C U (rank x d products, once per energy),  K = (I - V^H F)^-1   ->  C_A ~ (A + i eta)^-1.

As a smoother it damps the error components of A0 with |x| >> eta (far from E: the valence band, high states), which the
coarse level does not hold; the components with |x| < eta are left to the coarse level. The cost per application is d fine
products (column products counted in nmv).

ShiftedDirect: the same smoother without the polynomial error, (A + i eta)^-1 by a sparse direct solver (cuDSS on the GPU,
qtx_ms.cudss; SuperLU on the CPU), one rank: the limit of ChebSmoother(woodbury=True) as TOL -> 0."""
import time
import numpy as np
import scipy.sparse as sp

from .. import gpu
from ..chebprec import cheb_coef
from .fine import _xp


class ChebSmoother:
    def __init__(self, fine, E, Sig, comm, eta, tol=0.3, deg=0, woodbury=False, rank_tol=1e-6, nlanczos=40, pad=0.01, log=None):
        xp, t0 = _xp(), time.time()
        self.f, self.comm, self.eta = fine, comm, eta
        self.nmv = 0
        lo, hi, info = self.bounds(nlanczos, pad)
        self.c, self.h = 0.5 * (hi + lo), 0.5 * (hi - lo)
        zeta = -(self.c + 1j * eta) / self.h
        w = cheb_coef(zeta, 1)[1]
        self.deg = int(deg) if deg else max(1, int(np.ceil(np.log(tol) / np.log(w))))
        self.w = float(w)
        self.coef = [complex(v) for v in -cheb_coef(zeta, self.deg)[0] / self.h]
        nl = self.nmv
        self.r, self.F = 0, None
        if woodbury:
            us, ys = [], []
            for side, (S, (ii, rl, b)) in enumerate(zip(Sig, fine.lead)):
                if S is None:
                    continue
                X, s, Yh = np.linalg.svd(np.asarray(S))
                k = int(np.sum(s > max(rank_tol, 1e-14) * s[0]))
                us.append((side, X[:, :k] * s[:k]))
                ys.append((side, Yh[:k]))
            self.r = sum(u.shape[1] for _, u in us)
            U = xp.zeros((fine.part.nloc, self.r), complex)
            a = 0
            for side, X in us:
                ii, rl, b = fine.lead[side]
                if len(ii):
                    U[rl, a:a + X.shape[1]] = xp.asarray(X[ii])
                a += X.shape[1]
            self.F = self.poly(U)
            del U
            self.V = [(side, xp.asarray(Y)) for side, Y in ys]
            self.K = xp.linalg.inv(xp.eye(self.r) - self.vh(self.F))
        self.info = dict(lo=lo, hi=hi, deg=self.deg, w=self.w, rank=self.r, nmv_lanczos=nl, nmv_setup=self.nmv, t_setup=time.time() - t0, **info)
        self.nmv = 0
        if log:
            log(f"  cheb smoother: A0 spectrum [{lo:.1f}, {hi:.1f}] eV (Lanczos {nl}), eta {eta:g}, |w| {self.w:.5f}, degree {self.deg} "
                f"(|w|^d {self.w ** self.deg:.2f})" + (f", Woodbury rank {self.r}" if woodbury else ", no Woodbury")
                + f"; setup {self.info['nmv_setup']} column products, {self.info['t_setup']:.1f} s")

    # distributed vectors: own rows of fine.part
    def dot(self, x, y):
        return complex(self.comm.sum(_xp().vdot(x, y)))

    def a0(self, x):
        self.nmv += x.shape[1]
        return self.f.a0(x)

    def bounds(self, m, pad):
        """[lo, hi] around the spectrum of A0: Lanczos (full reorthogonalization), widened by the Ritz residuals and pad * width."""
        xp, nl = _xp(), self.f.part.nloc
        rng = np.random.default_rng(12345 + self.comm.rank)
        v = xp.asarray(rng.standard_normal((nl, 1))).astype(complex)
        v /= np.sqrt(self.dot(v, v).real)
        V, al, be = [v], [], []
        for j in range(m):
            w = self.a0(V[-1])
            al.append(self.dot(V[-1], w).real)
            for _ in range(2):
                for q in V:
                    w = w - q * self.dot(q, w)
            b = np.sqrt(self.dot(w, w).real)
            be.append(b)
            if b < 1e-12:
                break
            V.append(w / b)
        T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
        th, s = np.linalg.eigh(T)
        res = np.abs(be[len(al) - 1] * s[-1])
        wd = th[-1] - th[0]
        return th[0] - res[0] - pad * wd, th[-1] + res[-1] + pad * wd, dict(ritz=[float(th[0]), float(th[-1])], ritz_res=[float(res[0]), float(res[-1])])

    def _hh(self, x):
        return (self.a0(x) - self.c * x) / self.h

    def poly(self, r):
        """C r = sum_k c_k T_k((A0 - c) / h) r."""
        T0 = r.astype(complex)
        T1 = self._hh(T0)
        y = self.coef[0] * T0 + self.coef[1] * T1
        for k in range(2, self.deg + 1):
            T2 = 2 * self._hh(T1) - T0
            T0, T1 = T1, T2
            y += self.coef[k] * T1
        return y

    def vh(self, y):
        """V^H y: rows of the lead faces of y (all ranks), (rank x columns)."""
        xp, out = _xp(), []
        for side, Yh in self.V:
            ii, rl, b = self.f.lead[side]
            g = xp.zeros((len(b), y.shape[1]), complex)
            if len(ii):
                g[xp.asarray(ii)] = y[rl]
            out.append(Yh @ self.comm.sum(g))
        return xp.concatenate(out)

    def __call__(self, r):
        y = self.poly(r)
        if self.r:
            y = y + self.F @ (self.K @ self.vh(y))
        return y


class ShiftedDirect:
    """(A + i eta)^-1 = (E S - H - Sigma + i eta)^-1, one factorization per energy (the pattern is kept: refactor at the next energy)."""
    def __init__(self, fine, E, Sig, comm, eta, keep=None, log=None, single=False):
        assert comm.size == 1, "--cheb ETA,exact: one rank (the whole device on one GPU)"
        t0, f, n = time.time(), fine, fine.n
        nl = f.part.nloc
        ip, ix = f.ip_h[:nl + 1], gpu.asnumpy(f.ix[:f.nnz_own])
        a = gpu.asnumpy(f.a).astype(complex)               # E S - H of the own rows (global columns): Fine.set_energy(E) came first
        A = sp.csr_matrix((a, ix, ip), shape=(n, n)) + 1j * eta * sp.identity(n, format="csr")
        for S, (ii, rl, b) in zip(Sig, f.lead):
            if S is not None:
                b = gpu.asnumpy(b)
                A = A - sp.csr_matrix((np.asarray(S).ravel(), (np.repeat(b, len(b)), np.tile(b, len(b)))), shape=(n, n))
        A = A.tocsr()
        A.sum_duplicates()
        A.sort_indices()
        self.eta, self.nmv = eta, 0
        from .. import cudss
        if gpu.on and cudss.available():
            if keep is not None and isinstance(keep.lu, cudss.SparseLU) and keep.nnz == A.nnz:
                self.lu = keep.lu
                self.lu.refactor(A.data)
                how = "cuDSS refactorization"
            else:
                del a, ix, ip
                gpu.free()
                self.lu = cudss.SparseLU(A, "symmetric", hybrid="auto", log=log, single=single)
                m = self.lu.mem
                how = (f"cuDSS analysis + factorization{', hybrid memory (factors on the host)' if self.lu.hybrid else ''}; estimates [GB]: "
                       f"device {m['device_permanent']:.1f} / peak {m['device_peak']:.1f}, host {m['host_permanent']:.1f} / peak {m['host_peak']:.1f}")
            self.kind, fill = "cudss", self.lu.lu_nnz
            self.solve = lambda r: self.lu.solve(r).astype(complex)
        else:
            import scipy.sparse.linalg as spla
            self.lu = spla.splu(A.tocsc())
            self.kind, fill, how = "splu", int(self.lu.L.nnz + self.lu.U.nnz), "SuperLU"
            self.solve = lambda r: self.lu.solve(np.asarray(r, complex))
        self.nnz, self.F = A.nnz, None
        self.info = dict(eta=eta, solver=self.kind, nnz=int(A.nnz), lu_nnz=int(fill), t_setup=time.time() - t0, deg=0, nmv_setup=0)
        if log:
            log(f"  shifted direct smoother (A + i {eta:g})^-1{' in single precision' if single else ''}: {how}, nnz {A.nnz}, factor nnz {fill} ({fill / A.nnz:.1f}x), "
                f"{self.info['t_setup']:.1f} s")

    def __call__(self, r):
        self.nmv += r.shape[1]
        return self.solve(r)
