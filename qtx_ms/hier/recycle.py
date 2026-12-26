"""Krylov recycling over the chunks of right-hand sides at one energy (GCRO-DR style deflation, user 2026-12-25).

All columns of one energy share A and the preconditioner M, so every FGMRES column meets the same badly preconditioned modes
(the plateau at high energy). After a chunk, harmonic Ritz vectors of A M^-1 are taken from the Arnoldi relation of its slowest
column, A Z = V Hbar (no extra products): Hbar^H Hbar g = theta H^H g, U = Z G, C = A U = V Hbar G. U, C are kept with C^H C = I
and A U = C. Later chunks run FGMRES with the deflated preconditioner
    M_d^-1 r = U C^H r + M^-1 (I - C C^H) r,
so A M_d^-1 = C C^H + A M^-1 (I - C C^H): eigenvalue 1 on range(C). The space is rebuilt at every energy (reset).
Vectors are the own rows of every rank (Fine.part)."""
import numpy as np
import scipy.linalg as sla

from .. import gpu
from .fine import _xp


class Recycle:
    def __init__(self, comm, k, kmax, sel="small", log=None):
        """k: vectors taken per chunk; kmax: at most this many in all; sel: harmonic Ritz values of smallest |theta| (small) or
        farthest from 1 (far)."""
        assert sel in ("small", "far")
        self.comm, self.k, self.kmax, self.sel, self.log = comm, k, kmax, sel, log
        self.U = self.C = None
        self.info = []

    def reset(self):
        self.U = self.C = None
        self.info = []

    @property
    def N(self):
        return 0 if self.C is None else int(self.C.shape[1])

    def dot(self, X, Y):
        xp = _xp()
        out = [X[:, a:a + 128].conj().T @ Y for a in range(0, X.shape[1], 128)]
        return gpu.asnumpy(self.comm.sum(xp.ascontiguousarray(xp.concatenate(out))))

    def wrap(self, prec):
        """The deflated preconditioner M_d^-1 (M^-1 itself while the space is empty)."""
        def P(r):
            if self.C is None:
                return prec(r)
            xp = _xp()
            c = xp.asarray(self.dot(self.C, r))
            return self.U @ c + prec(r - self.C @ c)
        return P

    def harvest(self, V, Z, H, its):
        """After a chunk: V (nc, m + 1, n), Z (nc, m, n), H (nc, m + 1, m) of fgmres_block; its per column."""
        if self.N >= self.kmax:
            return
        j = int(np.argmax(its))
        i = int(its[j])
        k = min(self.k, i - 1, self.kmax - self.N)
        if k < 1:
            return
        xp = _xp()
        Hb = H[j, :i + 1, :i]
        th, G = sla.eig(Hb.conj().T @ Hb, Hb[:i].conj().T)
        ok = np.isfinite(th)
        th, G = th[ok], G[:, ok]
        o = np.argsort(np.abs(th) if self.sel == "small" else -np.abs(th - 1))[:k]
        th, G = th[o], G[:, o]
        U = Z[j, :i].T @ xp.asarray(G)
        C = V[j, :i + 1].T @ xp.asarray(Hb @ G)
        for _ in range(2):                                             # against the space so far, then C^H C = I (SVD of the Gram matrix)
            if self.C is not None:
                c = xp.asarray(self.dot(self.C, C))
                C, U = C - self.C @ c, U - self.U @ c
            s, W = np.linalg.eigh(self.dot(C, C))
            keep = s > 1e-12 * s.max()
            T = xp.asarray(W[:, keep] / np.sqrt(s[keep]))
            C, U = C @ T, U @ T
        self.U = U if self.U is None else xp.hstack([self.U, U])
        self.C = C if self.C is None else xp.hstack([self.C, C])
        d = dict(col_its=i, added=int(C.shape[1]), N=self.N, theta=[[float(t.real), float(t.imag)] for t in th])
        self.info.append(d)
        if self.log:
            a = np.abs(th)
            self.log(f"    recycle: +{d['added']} from a column of {i} its (|theta| {a.min():.2e}..{a.max():.2e}, "
                     f"|1 - theta| max {np.abs(th - 1).max():.2f}) -> N {d['N']}")
