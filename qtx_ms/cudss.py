"""Minimal cuDSS binding (ctypes, like dist.Nccl): sparse direct LU / LDL^T of one CSR matrix on the GPU of this rank.

    f = SparseLU(A)            # A: scipy or cupyx CSR (n x n), complex128 / float64; analysis + factorization
    X = f.solve(B)             # B: cupy or numpy, n or n x k; returns a cupy array
    f.refactor(values)         # same pattern, new values (energy sweep): numerical factorization only

Library: $QTX_CUDSS, else nvidia-cudss-cu13 / -cu12 wheels (site-packages/nvidia/cu1x/lib/libcudss.so.1), else the loader path.
mtype "symmetric" (complex symmetric A = A^T: E S - H - Sigma with real H, S; LDL^T, half the factor) or "general" (LU).
hybrid=True: factors in host memory (CUDSS_CONFIG_HYBRID_MEMORY_MODE), for matrices whose factors exceed the GPU memory;
hybrid="auto": device memory unless the analysis estimates a peak above 90 % of the free GPU memory (then the analysis is redone
in hybrid mode). f.mem: the estimates [GB] (device / host, permanent / peak).
"""
import ctypes
import glob
import os

import numpy as np

from . import gpu

# cudss_data_types.h / library_types.h (cuDSS 0.x / 1.0)
PH_ANALYSIS, PH_FACTOR, PH_REFACTOR, PH_SOLVE = 3, 4, 8, 1008
MTYPE = dict(general=0, symmetric=1, hermitian=2, spd=3, hpd=4)
MVIEW_FULL, BASE_ZERO, COL_MAJOR = 0, 0, 0
CFG_HYBRID_MEMORY_MODE = 11                    # position in cudssConfigParam_t (cuDSS 1.0; read from the header at load when there)
DATA_INFO, DATA_LU_NNZ, DATA_MEMORY_ESTIMATES = 0, 1, 13
R_32F, R_64F, C_32F, C_64F, R_32I = 0, 1, 4, 5, 10
_lib = None


def _cfg_index(name):
    """Position of a cudssConfigParam_t entry from the header of the wheel (None if the header is not there)."""
    for h in _headers():
        txt = open(h).read()
        a = txt.index("typedef enum cudssConfigParam_t")
        body = txt[txt.index("{", a) + 1:txt.index("}", a)]
        names = [ln.split(",")[0].split("=")[0].strip() for ln in body.splitlines()]
        names = [n for n in names if n.startswith("CUDSS_CONFIG_")]
        return names.index(name)
    return None


_CFG_1_0 = dict(CUDSS_CONFIG_HYBRID_MEMORY_MODE=11, CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT=12, CUDSS_CONFIG_USE_CUDA_REGISTER_MEMORY=13)


def _cfg(name):
    k = _cfg_index(name)
    return _CFG_1_0[name] if k is None else k


def _headers():
    out = []
    try:
        import nvidia
        for p in nvidia.__path__:
            out += glob.glob(os.path.join(p, "cu1*", "include", "cudss_data_types.h"))
    except ImportError:
        pass
    return out


def load():
    global _lib, CFG_HYBRID_MEMORY_MODE
    if _lib is not None:
        return _lib
    cand = [os.environ.get("QTX_CUDSS")]
    try:
        import nvidia
        for p in nvidia.__path__:
            cand += sorted(glob.glob(os.path.join(p, "cu1*", "lib", "libcudss.so.*")), reverse=True)
            cand += glob.glob(os.path.join(p, "cudss", "lib", "libcudss.so.*"))
    except ImportError:
        pass
    for c in [x for x in cand if x and os.path.exists(x)] + ["libcudss.so.0", "libcudss.so.1"]:
        try:
            lib = ctypes.CDLL(c, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("libcudss not found (pip install nvidia-cudss-cu13 / -cu12, or $QTX_CUDSS)")
    v, i, i64, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_size_t
    P = ctypes.POINTER(v)
    sig = dict(cudssCreate=[P], cudssDestroy=[v], cudssSetStream=[v, v], cudssConfigCreate=[P], cudssConfigDestroy=[v],
               cudssConfigSet=[v, i, v, sz], cudssDataCreate=[v, P], cudssDataDestroy=[v, v], cudssDataGet=[v, v, i, v, sz, ctypes.POINTER(sz)],
               cudssMatrixCreateCsr=[P, i64, i64, i64, v, v, v, v, i, i, i, i, i, i], cudssMatrixCreateDn=[P, i64, i64, i64, v, i, i],
               cudssMatrixDestroy=[v], cudssMatrixSetValues=[v, v], cudssExecute=[v, i, v, v, v, v, v])
    for name, args in sig.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, i
    k = _cfg_index("CUDSS_CONFIG_HYBRID_MEMORY_MODE")
    if k is not None:
        CFG_HYBRID_MEMORY_MODE = k
    _lib = lib
    return lib


def _ck(rc, what):
    if rc != 0:
        raise RuntimeError(f"cuDSS {what}: status {rc}")


def available():
    if not gpu.on:
        return False
    try:
        load()
        return True
    except RuntimeError:
        return False


class SparseLU:
    def __init__(self, A, mtype="symmetric", hybrid=False, log=None, single=False, device_limit=None, register=True):
        """single: factor in complex64 / float32 (half the memory; a preconditioner, the outer Krylov in double); device_limit [GB]:
        device memory of the hybrid mode; register=False: no cudaHostRegister of the host factors."""
        cp = gpu.cp
        self.lib = lib = load()
        self.log = log
        c = ctypes.c_void_p
        if not hasattr(A, "get"):                      # scipy: sorted host CSR, one copy of each array on the device
            A = A.tocsr()
            if not A.has_sorted_indices:
                A = A.sorted_indices()
        else:
            A.sort_indices()
        cplx = np.iscomplexobj(A.data)
        self.dt = (np.complex64 if cplx else np.float32) if single else (np.complex128 if cplx else np.float64)
        self.vt = {np.complex128: C_64F, np.float64: R_64F, np.complex64: C_32F, np.float32: R_32F}[self.dt]
        self.n = n = A.shape[0]
        nnz = int(A.nnz)
        self.ip, self.ix = cp.asarray(A.indptr, cp.int32), cp.asarray(A.indices, cp.int32)
        self.val = cp.asarray(A.data, self.dt)
        del A
        self.h, self.cfg, self.data, self.A = c(), c(), c(), c()
        _ck(lib.cudssCreate(ctypes.byref(self.h)), "create")
        _ck(lib.cudssSetStream(self.h, c(cp.cuda.get_current_stream().ptr)), "stream")
        _ck(lib.cudssConfigCreate(ctypes.byref(self.cfg)), "config")
        if hybrid is True:
            self._set_hybrid()
        if device_limit is not None:
            v = ctypes.c_int64(int(device_limit * 2 ** 30))
            _ck(lib.cudssConfigSet(self.cfg, _cfg("CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT"), ctypes.byref(v), 8), "hybrid device limit")
        if not register:
            v = ctypes.c_int(0)
            _ck(lib.cudssConfigSet(self.cfg, _cfg("CUDSS_CONFIG_USE_CUDA_REGISTER_MEMORY"), ctypes.byref(v), 4), "register memory")
        _ck(lib.cudssMatrixCreateCsr(ctypes.byref(self.A), n, n, nnz, c(self.ip.data.ptr), None, c(self.ix.data.ptr),
                                     c(self.val.data.ptr), R_32I, R_32I, self.vt, MTYPE[mtype], MVIEW_FULL, BASE_ZERO), "csr")
        x = cp.zeros((n, 1), self.dt, order="F")
        X, B = self._dn(x), self._dn(x)
        self.hybrid = hybrid is True
        try:
            self._analysis(X, B)
            if hybrid == "auto" and self.mem["device_peak"] * 2 ** 30 > 0.9 * cp.cuda.runtime.memGetInfo()[0]:
                lib.cudssDataDestroy(self.h, self.data)
                self.data = c()
                self._set_hybrid()
                self._analysis(X, B)
            _ck(lib.cudssExecute(self.h, PH_FACTOR, self.cfg, self.data, self.A, X, B), "factorization")
        except Exception:
            self._destroy()                            # free the device memory of cuDSS now, not when the traceback goes
            raise
        finally:
            lib.cudssMatrixDestroy(X), lib.cudssMatrixDestroy(B)
        self._info("factorization")

    def _set_hybrid(self):
        one = ctypes.c_int(1)
        _ck(self.lib.cudssConfigSet(self.cfg, CFG_HYBRID_MEMORY_MODE, ctypes.byref(one), 4), "hybrid memory mode")
        self.hybrid = True

    def _analysis(self, X, B):
        _ck(self.lib.cudssDataCreate(self.h, ctypes.byref(self.data)), "data")
        _ck(self.lib.cudssExecute(self.h, PH_ANALYSIS, self.cfg, self.data, self.A, X, B), "analysis")
        e = (ctypes.c_int64 * 16)()
        w = ctypes.c_size_t()
        _ck(self.lib.cudssDataGet(self.h, self.data, DATA_MEMORY_ESTIMATES, e, ctypes.sizeof(e), ctypes.byref(w)), "memory estimates")
        g = [v / 2 ** 30 for v in e]
        self.mem = dict(device_permanent=g[0], device_peak=g[1], host_permanent=g[2], host_peak=g[3], hybrid_device_min=g[4], hybrid_host_max=g[5])
        if self.log:
            self.log(f"  cuDSS analysis{' (hybrid memory)' if self.hybrid else ''}: n {self.n}, estimates [GB] "
                     + ", ".join(f"{k} {v:.1f}" for k, v in self.mem.items()) + f", LU nnz {self.lu_nnz}")

    def _dn(self, x):
        m = ctypes.c_void_p()
        _ck(self.lib.cudssMatrixCreateDn(ctypes.byref(m), x.shape[0], x.shape[1], x.shape[0], ctypes.c_void_p(x.data.ptr), self.vt, COL_MAJOR), "dense")
        return m

    def _get(self, param, ctype):
        v, w = ctype(), ctypes.c_size_t()
        _ck(self.lib.cudssDataGet(self.h, self.data, param, ctypes.byref(v), ctypes.sizeof(v), ctypes.byref(w)), "data get")
        return v.value

    def _info(self, what):
        gpu.sync()
        info = self._get(DATA_INFO, ctypes.c_int)
        if info != 0:
            raise RuntimeError(f"cuDSS {what}: info {info} (singular / zero pivot)")

    @property
    def lu_nnz(self):
        return int(self._get(DATA_LU_NNZ, ctypes.c_int64))

    def refactor(self, values):
        """New values of the same pattern (CSR order of the matrix given to __init__)."""
        cp = gpu.cp
        if hasattr(values, "get"):
            self.val[...] = values.astype(self.dt, copy=False)
        else:                                          # cast on the host: no device temporary of the input precision
            self.val.set(np.ascontiguousarray(values, dtype=self.dt))
        x = cp.zeros((self.n, 1), self.dt, order="F")
        X, B = self._dn(x), self._dn(x)
        try:
            _ck(self.lib.cudssExecute(self.h, PH_REFACTOR, self.cfg, self.data, self.A, X, B), "refactorization")
        finally:
            self.lib.cudssMatrixDestroy(X), self.lib.cudssMatrixDestroy(B)
        self._info("refactorization")

    def solve(self, b):
        cp = gpu.cp
        one = b.ndim == 1
        B = cp.asfortranarray(cp.asarray(b, self.dt).reshape(self.n, -1))
        X = cp.zeros(B.shape, self.dt, order="F")
        mx, mb = self._dn(X), self._dn(B)
        try:
            _ck(self.lib.cudssExecute(self.h, PH_SOLVE, self.cfg, self.data, self.A, mx, mb), "solve")
        finally:
            self.lib.cudssMatrixDestroy(mx), self.lib.cudssMatrixDestroy(mb)
        return X[:, 0] if one else X

    def _destroy(self):
        lib = getattr(self, "lib", None)
        if lib is None:
            return
        if getattr(self, "A", None):
            lib.cudssMatrixDestroy(self.A)
        if getattr(self, "data", None):
            lib.cudssDataDestroy(self.h, self.data)
        if getattr(self, "cfg", None):
            lib.cudssConfigDestroy(self.cfg)
        if getattr(self, "h", None):
            lib.cudssDestroy(self.h)
        self.lib = None
        self.ip = self.ix = self.val = None

    def __del__(self):
        self._destroy()
