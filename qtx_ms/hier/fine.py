"""Fine level: the rows of S, H of the own cores and of the own windows (one CSR pattern, two real value arrays) on the device;
dense blocks of them, the fine operator and the CAP-Schwarz smoother S_0."""
import os, time
import numpy as np
import scipy.sparse as sp

from .. import dist, gpu
from .spmm import spmm


def _xp():
    return gpu.cp if gpu.on else np


def r2(x):
    """Real view of a C-ordered complex block (n x c -> n x 2c, re / im interleaved) and back (c2): real matrix @ complex block."""
    x = _xp().ascontiguousarray(x)
    return x.view(x.real.dtype)


def c2(y):
    y = _xp().ascontiguousarray(y)
    return y.view({4: np.complex64, 8: np.complex128}[y.dtype.itemsize])


def stamp(tm, key, t):
    """tm[key] += seconds since t (GPU synchronised), calls + 1; returns now. tm None: nothing (no sync)."""
    if tm is None:
        return t
    gpu.sync()
    now = time.time()
    if key:
        s, n = tm.get(key, (0.0, 0))
        tm[key] = (s + now - t, n + 1)
    return now


def _pt(prof, key, t):
    """prof[key] += seconds since t (GPU synchronised); returns now. prof None: nothing."""
    if prof is None:
        return t
    gpu.sync()
    now = time.time()
    a, n = prof.get(key, (0.0, 0))
    prof[key] = (a + now - t, n + 1)
    return now


def inverse_rows(A, wr, tm=None, tag="", t0=0.0, sym=False):
    """(A^-1)[wr, :] of a dense A (F-ordered, overwritten). tm: setup timers (assembly since t0, LU, rows) when profiling.
    sym (A complex symmetric, A^T = A): by the Schur complement of the other rows e: W = A_ee^-1 A_ep, S = A_pp - A_ep^T W,
    rows = S^-1 [-W^T, I] (p = wr); LUs of A_ee and S only, about 35 % fewer flops than the LU of A and len(wr) solves."""
    xp = _xp()
    t = stamp(tm, f"{tag} assemble", t0)
    if sym:
        n, wr_h = A.shape[0], gpu.asnumpy(wr)
        e = np.setdiff1d(np.arange(n), wr_h)
        if len(e) == 0:
            R = xp.linalg.inv(A)
        else:
            ei, pi = xp.asarray(e), xp.asarray(wr_h)
            Aee = xp.asfortranarray(A[ei[:, None], ei])
            Aep = xp.asfortranarray(A[ei[:, None], pi])
            App = A[pi[:, None], pi]
            lu = gpu.lu_factor(Aee)
            del Aee
            W = gpu.lu_solve(lu, Aep)
            t = stamp(tm, f"{tag} Schur: LU of the rest (n {len(e)}) + W", t)
            del lu
            Sc = xp.asfortranarray(App - Aep.T @ W)
            del Aep, App
            B = xp.zeros((len(wr_h), n), A.dtype, order="F")
            B[:, ei] = -W.T
            B[xp.arange(len(wr_h)), pi] = 1
            del W
            R = xp.ascontiguousarray(gpu.lu_solve(gpu.lu_factor(Sc), B))
            del B, Sc
        stamp(tm, f"{tag} Schur: rows (n {n}, {len(wr_h)} rows)", t)
        return R
    lu = gpu.lu_factor(A)
    t = stamp(tm, f"{tag} LU (n {A.shape[0]})", t)
    E = xp.zeros((A.shape[0], len(wr)), A.dtype, order="F")
    E[wr, xp.arange(len(wr))] = 1
    R = xp.ascontiguousarray(gpu.lu_solve(lu, E, trans=2).conj().T)
    stamp(tm, f"{tag} rows", t)
    return R


SCHUR = False                                                  # window rows by the Schur complement (run.py --schur-rows)


class Fine:
    single = False                                                     # --prec-a32: a float32 copy of E S - H for the preconditioner
    kernel = True                                                      # row-major CSR kernel (hier.spmm) instead of cuSPARSE (GPU)
    kernel_err = None                                                  # its check against cuSPARSE at the first energy
    A32 = None

    def __init__(self, dev, sw, owner, comm, v=None):
        """sw: CapSchwarz geometry (idx, core, ramp per window); owner of the windows = cores. v: potential change per device
        orbital [eV] added to the rows read: H += (v S + S v) / 2 (another gate voltage on the same device, leads unchanged)."""
        xp = _xp()
        self.dev, self.sw, self.comm, self.n = dev, sw, comm, dev.n
        self.cores = [i[c] for i, c in zip(sw.idx, sw.core)]
        self.own = [int(k) for k in np.where(np.asarray(owner) == comm.rank)[0]]
        self.part = dist.Part(comm, self.cores, owner, dev.n)
        self.lab, self.posin = np.empty(dev.n, int), np.empty(dev.n, int)
        for k, c in enumerate(self.cores):
            self.lab[c], self.posin[c] = k, np.arange(len(c))
        wr = np.unique(np.concatenate([sw.idx[k] for k in self.own]))
        rows = np.concatenate([self.part.idx, np.setdiff1d(wr, self.part.idx)])    # own rows first
        if hasattr(dev.S, "hold"):
            dev.hold(rows)
        S, H = dev.S[rows].tocsr(), dev.H[rows].tocsr()
        assert not np.iscomplexobj(S.data) and not np.iscomplexobj(H.data), "qtx_ms.hier: real H, S"
        M = (S + 1j * H).tocsr()                                       # one pattern for both
        del S, H
        if v is not None:
            ri = np.repeat(rows, np.diff(M.indptr))
            M.data += 0.5j * (v[ri] + v[M.indices]) * M.data.real
            del ri
        if hasattr(dev.S, "hold"):
            dev.drop()
        M.sort_indices()
        nl = self.part.nloc
        # core coupling graph (own rows, summed over the ranks; the lead Sigma couples its whole face)
        G = np.zeros((len(self.cores),) * 2, np.int32)
        rl = self.lab[rows[:nl]]
        for k in self.own:
            for i in np.where(rl == k)[0]:
                G[k, self.lab[M.indices[M.indptr[i]:M.indptr[i + 1]]]] = 1
        G = np.asarray(comm.sum(G)) > 0
        for b in (dev.bL, dev.bR):
            u = np.unique(self.lab[b])
            G[np.ix_(u, u)] = True
        self.G = G | G.T
        self.row_of = np.full(dev.n, -1, np.int64)
        self.row_of[rows] = np.arange(len(rows))
        self.ip_h = M.indptr.astype(np.int64)
        self.ip, self.ix = xp.asarray(self.ip_h), xp.asarray(M.indices.astype(np.int32))
        self.s, self.h = xp.asarray(M.data.real.copy()), xp.asarray(M.data.imag.copy())
        self.nnz_own = int(self.ip_h[nl])
        need = np.zeros(dev.n, bool)
        need[M.indices[:self.nnz_own]] = True
        self.lead = []                                                 # per side: own rows of the face, all its columns
        for b in (dev.bL, dev.bR):
            ii = np.where(self.part.gown[b] == comm.rank)[0]
            if len(ii):
                need[b] = True
            self.lead.append((ii, xp.asarray(self.part.gloc[b[ii]]), xp.asarray(b)))
        del M
        self.ex = dist.Exch(self.part, np.where(need)[0])              # halo of the operator
        g = np.full(self.part.nloc + self.ex.ng, -1, np.int64)
        j = np.where(self.ex.pos >= 0)[0]
        g[self.ex.pos[j]] = j
        self.gidx = xp.asarray(g)
        # the operator on the halo vector ex(x) itself: columns = positions in it, sorted per row (perm: data order)
        ixl = self.ex.pos[gpu.asnumpy(self.ix[:self.nnz_own])]
        assert (ixl >= 0).all()
        rid = np.repeat(np.arange(nl), np.diff(self.ip_h[:nl + 1]))
        o = np.lexsort((ixl, rid))
        self.perm_l, self.ixl = xp.asarray(o), xp.asarray(ixl[o].astype(np.int32))
        self.nh = nl + self.ex.ng
        self.lead_pos = [xp.asarray(self.ex.pos[b]) if len(ii) else None for (ii, _, _), b in zip(self.lead, (dev.bL, dev.bR))]
        del ixl, rid, o
        self.exw = dist.Exch(self.part, wr)                            # halo of the windows

    @property
    def gb(self):
        return sum(a.nbytes for a in (self.ip, self.ix, self.s, self.h)) / 2 ** 30

    def dense(self, rows, cols):
        """Dense (2, rows, cols): S and H."""
        xp = _xp()
        r = self.row_of[rows]
        assert (r >= 0).all(), "rows of another rank"
        st, cnt = self.ip_h[r], self.ip_h[r + 1] - self.ip_h[r]
        o = np.concatenate([[0], np.cumsum(cnt)])
        og, st = xp.asarray(o), xp.asarray(st)
        q = xp.arange(int(o[-1]))
        rid = xp.searchsorted(og, q, side="right") - 1
        q += st[rid] - og[rid]                                         # nonzeros of the rows
        cp_ = xp.full(self.n, -1, np.int64)
        cp_[xp.asarray(cols)] = xp.arange(len(cols))
        c = cp_[self.ix[q]]
        m = c >= 0
        f, q = rid[m] * len(cols) + c[m], q[m]
        D = xp.zeros((2, len(rows) * len(cols)))
        D[0, f], D[1, f] = self.s[q], self.h[q]
        return D.reshape(2, len(rows), len(cols))

    # ---- fine operator at one energy
    def set_energy(self, E, Sig):
        """E S - H - Sigma of the own rows; Sig = (Sigma_L, Sigma_R) numpy (None: no lead)."""
        xp = _xp()
        self.A = None                                                  # the operator of the previous energy first (memory)
        a, nl = E * self.s[:self.nnz_own], self.part.nloc
        a -= self.h[:self.nnz_own]
        self.a = a                                                     # data in the order of self.ix (global columns; hier.cheb)
        ip = self.ip[:nl + 1]
        if gpu.on:
            import cupyx.scipy.sparse as csp
            self.A = csp.csr_matrix((a[self.perm_l], self.ixl, ip.astype(np.int32)), shape=(nl, self.nh), copy=False)
        else:
            self.A = sp.csr_matrix((a[self.perm_l], self.ixl, ip), shape=(nl, self.nh))
        self.sig = [(r, bl, xp.asarray(S[ii], complex)) for S, (ii, r, b), bl in zip(Sig, self.lead, self.lead_pos)
                    if len(ii) and S is not None]
        self.A32 = self.A.data.astype(np.float32) if gpu.on and self.single else None
        self.sig8 = [(r, bl, S.astype(np.complex64)) for r, bl, S in self.sig] if self.A32 is not None else None
        if gpu.on and self.kernel and self.kernel_err is None:         # the kernel against cuSPARSE once
            rng = np.random.default_rng(1)
            x = xp.asarray(rng.standard_normal((self.nh, 4)))
            y0, y1 = self.A @ x, spmm(self.A.indptr, self.A.indices, self.A.data, x)
            self.kernel_err = float(xp.abs(y1 - y0).max() / max(float(xp.abs(y0).max()), 1e-300)) if self.A.shape[0] else 0.0
            self.kernel_err = max(self.part.comm.allgather(self.kernel_err))
            if not self.kernel_err < 1e-12:
                self.kernel = False

    def _spmm(self, g, single):
        A = self.A
        if gpu.on and self.kernel:
            return c2(spmm(A.indptr, A.indices, self.A32 if single else A.data, r2(g)))
        return c2(A @ r2(g))

    def apply(self, x, single=False):
        """(E S - H - Sigma) x of the own rows. single (--prec-a32, inside the preconditioner): complex64 halo, float32
        matrix, complex64 result."""
        single = single and self.A32 is not None
        prof = getattr(self, "prof", None)
        t = time.time() if prof is not None else 0.0
        g = self.ex(x)                                                 # own + halo rows: the operator's columns
        t = _pt(prof, "    fine halo", t)
        g = g.astype(np.complex64 if single else complex, copy=False)
        y = self._spmm(g, single)
        t = _pt(prof, "    fine SpMM" + (" (single)" if single else ""), t)
        for r, b, S in (self.sig8 if single else self.sig):
            y[r] -= S @ g[b]
        _pt(prof, "    fine Sigma", t)
        return y

    def __matmul__(self, x):
        return self.apply(x)

    def a0(self, x):
        """(E S - H) x of the own rows: the closed device, no Sigma (polynomial smoother, hier.cheb)."""
        return self._spmm(self.ex(x).astype(complex, copy=False), False)

    # ---- fine windows
    def window(self, k, perm=None):
        """S_w, H_w, i s P S P of window k (device), and its lead part [(side, window positions, positions on the face)]."""
        xp, sw, idx = _xp(), self.sw, self.sw.idx[k]
        ramp = sw.ramp(k)
        if perm is not None:
            idx, ramp = idx[perm], ramp[perm]
        D = self.dense(idx, idx)
        p = xp.asarray(np.sqrt(ramp))
        lead = []
        for side, b in enumerate((self.dev.bL, self.dev.bR)):
            w = np.where(np.isin(idx, b))[0]
            if len(w):
                lead.append((side, xp.asarray(w), np.searchsorted(b, idx[w])))
        return D[0], D[1], sw.s * (p[:, None] * D[0] * p[None, :]), lead

    def smoother(self, E, Sig, dt=np.complex64):
        """S_0: CAP-Schwarz (RAS) with the window inverses' rows on the cores."""
        xp, ops, tm = _xp(), [], getattr(self, "tm", None)
        for k in self.own:
            t0 = stamp(tm, "", 0.0) if tm is not None else 0.0
            S, H, C, lead = self.window(k)
            A = xp.asfortranarray((E * S - H).astype(dt) + 1j * C.astype(dt))
            del S, H, C
            for side, w, j in lead if Sig[0] is not None else []:
                A[w[:, None], w] -= xp.asarray(Sig[side][np.ix_(j, j)], dt)
            R = inverse_rows(A, xp.asarray(np.where(self.sw.core[k])[0]), tm, "  S0 setup:", t0, sym=SCHUR)
            del A
            ops.append((xp.asarray(self.exw.pos[self.sw.idx[k]]), xp.asarray(self.part.gloc[self.cores[k]]), R))

        def S0(r):
            prof = getattr(self, "prof", None)                         # dict: halo and window products timed (GPU synchronised)
            if prof is not None:
                gpu.sync()
                t = time.time()
            x = self.exw(r).astype(dt)
            if prof is not None:
                gpu.sync()
                t1 = time.time()
                a, n = prof.get("  S0 halo exchange", (0.0, 0))
                prof["  S0 halo exchange"] = (a + t1 - t, n + 1)
            z = xp.zeros(r.shape, r.dtype)
            for rw, out, R in ops:
                z[out] = R @ x[rw]
            if prof is not None:
                gpu.sync()
                a, n = prof.get("  S0 window products", (0.0, 0))
                prof["  S0 window products"] = (a + time.time() - t1, n + 1)
            return z
        S0.gb = sum(R.nbytes for _, _, R in ops) / 2 ** 30
        return S0
