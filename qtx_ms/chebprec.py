"""Chebyshev matrix-polynomial right preconditioner for the QTBM system, lead self-energies by Woodbury.

System (per energy E):  A psi = b,  A = E S - H - P Sig P^T,
  P = selector of the contact orbitals `idx` (first + last slab), Sig = blockdiag(Sigma_L, Sigma_R) (m x m).

A0 = E S - H is real symmetric and indefinite for E inside the bands (eigenvalues at / near 0), so no polynomial
approximates A0^-1.  The polynomial therefore targets the complex-shifted closed-device Green's function
(shifted-Laplacian idea):

  G0(z) = (z S - H)^-1,  z = E + i eta,     G0 ~ Gt = p_d(S^-1 H) S^-1

  1 / (zh - x) = sum_n c_n T_n(x),  x in [-1, 1],  c_n = (2 - delta_n0) w^n / sqrt(zh^2 - 1),
  w = zh - sqrt(zh^2 - 1), |w| < 1;   x = (lambda - c) / h, zh = (z - c) / h, [c - h, c + h] = spectrum of S^-1 H.
  Truncation error ~ |w|^d: d ~ ln(1 / tol) * sqrt(1 - Re(zh)^2) * h / eta inside the band.

The contacts are a rank-m update of A0, added exactly on top of Gt (Woodbury, Sig = X Y^H from an SVD, rank r <= m):

  M^-1 = Gt + F K^-1 Y^H P^T Gt,   F = Gt P X (n x r, once per energy),   K = I_r - Y^H P^T F   (r x r LU)

With Gt = G0 exactly, M^-1 = (A + i eta S)^-1.  One application = one application of Gt + O(n r).

S != I without S solves (ChebWoodbury shift='I'): shift by i eta I instead of i eta S, G0 = (E S - H + i eta)^-1 =
(i eta - (H - E S))^-1 is a function of the Hermitian matrix H - E S (ordinary, real spectrum, per energy):
the same expansion with H -> H - E S, S -> I, z -> i eta; M^-1 = (A + i eta)^-1.

Forms of Gt:
  'free'   : three-term recurrence, d products with H per application (and d + 1 solves with S if S != I)
  'matrix' : p_d as an explicit sparse matrix (S = I only; fill = d x the coupling range of H), 1 product per application
  'exact'  : sparse LU of z S - H (reference: separates the shift from the polynomial error); cuDSS with gpu=True

GPU (gpu=True, cupy): form 'free' without S solves (S = I, or shift='I'): H as a complex CSR matrix on the device,
vectors, F, K and the Krylov basis of gmres_right as cupy arrays; only the small Hessenberg problem is on the host.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def cheb_coef(zh, d):
    """c_0..c_d of 1 / (zh - x) = sum_n c_n T_n(x) on [-1, 1]; returns (c, |w|)."""
    s = np.sqrt(zh * zh - 1 + 0j)
    w = zh - s
    if abs(w) > 1:
        s = -s
        w = zh - s
    c = 2 * w ** np.arange(d + 1) / s
    c[0] /= 2
    return c, abs(w)


def spectrum_bounds(H, S=None, pad=0.02):
    """[lo, hi] enclosing the spectrum of S^-1 H (Lanczos Ritz values lie inside: widened by pad * width)."""
    kw = dict(k=1, tol=1e-4, return_eigenvectors=False)
    hi = spla.eigsh(H, M=S, which="LA", **kw)[0]
    lo = spla.eigsh(H, M=S, which="SA", **kw)[0]
    w = hi - lo
    return lo - pad * w, hi + pad * w


def _to_host(a):
    return a.get() if hasattr(a, "get") else a


class ChebGreen:
    """Gt ~ (z S - H)^-1 as a Chebyshev polynomial of S^-1 H."""

    def __init__(self, H, S, z, deg=None, tol=1e-2, bounds=None, form="free", drop=0.0, maxdeg=5000, threads=1,
                 gpu=False):
        self.H = H.tocsr()
        self.gpu, self.xp = gpu, np
        self.threads = threads                         # block products: column chunks over threads
        self.n = H.shape[0]
        self.orth = S is None or (abs(S - sp.identity(self.n)).max() == 0)
        self.S = None if self.orth else S.tocsc()
        self.z, self.form = z, form
        self.nmv = 0                                   # products with H (vectors)
        if form == "exact":
            Sm = sp.identity(self.n, format="csc") if self.orth else self.S
            self.deg, self.w = 0, 0.0
            if gpu:                                    # cuDSS (qtx_ms.cudss) on the GPU
                from . import cudss, gpu as G
                if not G.on:
                    G.enable(True)
                import cupy
                self.xp = cupy
                self.lu = cudss.SparseLU((z * Sm - self.H).tocsr(), "symmetric")
                return
            self.lu = spla.splu((z * Sm - self.H).tocsc())
            return
        lo, hi = bounds if bounds is not None else spectrum_bounds(self.H, self.S)
        self.c0, self.h = 0.5 * (hi + lo), 0.5 * (hi - lo)
        zh = (z - self.c0) / self.h
        _, w = cheb_coef(zh, 1)
        if deg is None:                                # truncation |w|^d <= tol
            deg = min(maxdeg, max(1, int(np.ceil(np.log(tol) / np.log(w)))))
        self.deg, self.w = deg, w
        self.coef = cheb_coef(zh, deg)[0] / self.h     # 1 / (z - lambda) = (1 / h) / (zh - x)
        if not self.orth:
            lu = spla.splu(self.S)
            real = not np.iscomplexobj(self.S)         # real LU: solve the real and imaginary parts
            self._ssolve = (lambda Y: lu.solve(Y.real) + 1j * lu.solve(Y.imag)) if real else lu.solve
        if form == "matrix":
            if not self.orth:
                raise NotImplementedError("explicit p(S^-1 H) is dense for S != I: use form='free'")
            self.Pm = self._matrix(drop)
        if gpu:
            if form != "free" or not self.orth:
                raise NotImplementedError("GPU: form='free' without S solves (S = I or ChebWoodbury shift='I')")
            import cupy, cupyx.scipy.sparse as csp
            self.xp = cupy
            self.H = csp.csr_matrix(self.H.astype(complex))        # one complex SpMM per product
            self.coef = cupy.asarray(self.coef)

    # scaled operator Hh = (S^-1 H - c) / h
    def _hh(self, X):
        self.nmv += 1 if X.ndim == 1 else X.shape[1]
        Y = self._hmul(X)
        if not self.orth:
            Y = self._ssolve(Y)
        return (Y - self.c0 * X) / self.h

    def _hmul(self, X):
        """H X; real H on complex X as a real product on the (re, im) view; blocks in column chunks over threads."""
        if self.gpu:
            return self.H @ X

        def mul(X):
            if X.ndim == 2 and np.iscomplexobj(X) and not np.iscomplexobj(self.H):
                X = np.ascontiguousarray(X)
                return (self.H @ X.view(float)).view(complex)
            return self.H @ X
        if X.ndim == 1 or self.threads < 2 or X.shape[1] < 2 * self.threads:
            return mul(X)
        from concurrent.futures import ThreadPoolExecutor
        cuts = np.linspace(0, X.shape[1], self.threads + 1).astype(int)
        Y = np.empty(X.shape, complex)

        def job(k):
            Y[:, cuts[k]:cuts[k + 1]] = mul(X[:, cuts[k]:cuts[k + 1]])
        with ThreadPoolExecutor(self.threads) as ex:
            list(ex.map(job, range(self.threads)))
        return Y

    def _matrix(self, drop):
        I = sp.identity(self.n, format="csr", dtype=float)
        Hh = ((self.H - self.c0 * I) / self.h).tocsr()
        T0, T1 = I, Hh
        Pm = self.coef[0] * I + self.coef[1] * Hh
        for k in range(2, self.deg + 1):
            T0, T1 = T1, (2 * (Hh @ T1) - T0).tocsr()
            Pm = Pm + self.coef[k] * T1
        Pm = Pm.tocsr()
        if drop > 0:                                   # preconditioner only: H and S are never cut
            Pm.data[np.abs(Pm.data) < drop * np.abs(Pm.data).max()] = 0
            Pm.eliminate_zeros()
        self.nnz = Pm.nnz
        return Pm

    def apply(self, R):
        """Gt R, R = vector or n x k block."""
        if self.form == "exact":
            return self.lu.solve(R if self.gpu else np.asarray(R, complex))
        if self.form == "matrix":
            return self.Pm @ R
        R = self.xp.asarray(R, dtype=complex)
        T0 = R if self.orth else self._ssolve(R)
        T1 = self._hh(T0)
        Y = self.coef[0] * T0 + self.coef[1] * T1
        for k in range(2, self.deg + 1):
            T2 = self._hh(T1)
            T2 *= 2
            T2 -= T0
            T0, T1 = T1, T2
            Y += self.coef[k] * T1
        return Y


class ChebWoodbury:
    """M^-1 ~ (A + i eta S)^-1 = Gt + F K^-1 Y^H P^T Gt (module docstring)."""

    def __init__(self, H, S, E, eta, idx, Sig, woodbury=True, rank_tol=0.0, shift="S", **kw):
        """shift 'S': Gt ~ ((E + i eta) S - H)^-1, polynomial in S^-1 H (S solves; needs S positive definite and a
        narrow spectrum of S^-1 H).  shift 'I': Gt ~ (E S - H + i eta)^-1, polynomial in the Hermitian matrix
        H - E S itself: no S solve, S may be ill conditioned or indefinite; bounds = spectrum of H - E S."""
        if shift == "I" and S is not None:
            self.G = ChebGreen((H - E * S).tocsr(), None, 1j * eta, **kw)
        else:
            self.G = ChebGreen(H, S, E + 1j * eta, **kw)
        xp = self.G.xp
        self.idx = xp.asarray(np.asarray(idx))
        self.r = 0
        if woodbury:
            X, s, Yh = np.linalg.svd(_to_host(Sig))                 # small (contact orbitals): on the host
            r = int(np.sum(s > max(rank_tol, 1e-14) * s[0]))
            self.Yh = xp.asarray(Yh[:r])
            PX = xp.zeros((H.shape[0], r), complex)
            PX[self.idx] = xp.asarray(X[:, :r] * s[:r])
            self.F = self.G.apply(PX)
            del PX
            self.K = xp.linalg.inv(xp.eye(r) - self.Yh @ self.F[self.idx])
            self.r = r
        self.nmv_setup = self.G.nmv
        self.G.nmv = 0

    def apply(self, r):
        y = self.G.apply(r)
        if self.r:
            y = y + self.F @ (self.K @ (self.Yh @ y[self.idx]))
        return y


def gmres_right(mv, prec, b, tol=1e-8, maxit=500, restart=None):
    """Right-preconditioned GMRES(restart) on A M^-1 u = b, x = M^-1 u, x0 = 0.
    Returns x, relative residual history (Arnoldi estimate; true residual at restarts and at the end).
    b numpy or cupy (mv, prec on the same backend); the Hessenberg least squares is solved on the host."""
    xp = np
    if type(b).__module__.split(".")[0] == "cupy":
        import cupy as xp
    n, bn = len(b), float(xp.linalg.norm(b))
    m = restart or maxit
    x = xp.zeros(n, complex)
    r = b.astype(complex)
    hist = [1.0]
    it = 0
    while it < maxit and hist[-1] > tol:
        beta = float(xp.linalg.norm(r))
        V = xp.zeros((n, m + 1), complex); Hh = np.zeros((m + 1, m), complex)
        V[:, 0] = r / beta
        for j in range(min(m, maxit - it)):
            w = mv(prec(V[:, j]))
            for _ in range(2):
                h = V[:, :j + 1].conj().T @ w
                Hh[:j + 1, j] += _to_host(h)
                w = w - V[:, :j + 1] @ h
            Hh[j + 1, j] = float(xp.linalg.norm(w))
            V[:, j + 1] = w / Hh[j + 1, j]
            e1 = np.zeros(j + 2, complex); e1[0] = beta
            y = np.linalg.lstsq(Hh[:j + 2, :j + 1], e1, rcond=None)[0]
            hist.append(np.linalg.norm(Hh[:j + 2, :j + 1] @ y - e1) / bn)
            it += 1
            if hist[-1] <= tol:
                break
        x = x + prec(V[:, :j + 1] @ xp.asarray(y))
        r = b - mv(x)
        hist[-1] = float(xp.linalg.norm(r)) / bn
    return x, hist
