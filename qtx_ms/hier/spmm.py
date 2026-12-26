"""Row-major CSR x dense product on the GPU (the fine operator on a block of columns).

cupy's csr @ dense goes to cuSPARSE SpMM on a column-major block: about one SpMV per column, so the matrix is read once
per column. Here one warp owns a row: the lanes run over the columns of the C-ordered block (re / im interleaved real
view), the matrix entries of the row are loaded 32 at a time and broadcast by shuffles, so the matrix is read once per 32
columns and the gathered rows of x are contiguous."""
import numpy as np


_SRC = r'''
template<typename T>
__device__ __forceinline__ void spmm_rm(const int* __restrict__ ip, const int* __restrict__ ix, const T* __restrict__ a,
                                        const T* __restrict__ x, T* __restrict__ y, const int n, const int k)
{
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= n) return;                                       // whole warps leave together
    const int s = ip[w], e = ip[w + 1];
    for (int c0 = 0; c0 < k; c0 += 32) {
        const int c = c0 + lane;
        const bool on = c < k;
        const T* xc = x + (on ? c : 0);
        T acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (int q0 = s; q0 < e; q0 += 32) {
            const int q = q0 + lane;
            T av = 0; int jv = 0;
            if (q < e) { av = __ldg(a + q); jv = __ldg(ix + q); }
            const int cnt = min(32, e - q0);
            int t = 0;
            for (; t + 4 <= cnt; t += 4) {                    // four independent gathers in flight
                const T a0 = __shfl_sync(0xffffffffu, av, t), a1 = __shfl_sync(0xffffffffu, av, t + 1);
                const T a2 = __shfl_sync(0xffffffffu, av, t + 2), a3 = __shfl_sync(0xffffffffu, av, t + 3);
                const int j0 = __shfl_sync(0xffffffffu, jv, t), j1 = __shfl_sync(0xffffffffu, jv, t + 1);
                const int j2 = __shfl_sync(0xffffffffu, jv, t + 2), j3 = __shfl_sync(0xffffffffu, jv, t + 3);
                acc0 += a0 * __ldg(xc + (long long)j0 * k);
                acc1 += a1 * __ldg(xc + (long long)j1 * k);
                acc2 += a2 * __ldg(xc + (long long)j2 * k);
                acc3 += a3 * __ldg(xc + (long long)j3 * k);
            }
            for (; t < cnt; ++t) {
                const T at = __shfl_sync(0xffffffffu, av, t);
                const int jt = __shfl_sync(0xffffffffu, jv, t);
                acc0 += at * __ldg(xc + (long long)jt * k);
            }
        }
        if (on) y[(long long)w * k + c] = (acc0 + acc1) + (acc2 + acc3);
    }
}
extern "C" __global__ void spmm_d(const int* ip, const int* ix, const double* a, const double* x, double* y, int n, int k)
{ spmm_rm<double>(ip, ix, a, x, y, n, k); }
extern "C" __global__ void spmm_f(const int* ip, const int* ix, const float* a, const float* x, float* y, int n, int k)
{ spmm_rm<float>(ip, ix, a, x, y, n, k); }
'''
_K = {}


def _kernel(ch):
    if not _K:
        import cupy as cp
        m = cp.RawModule(code=_SRC, options=("-std=c++14",))
        _K["d"], _K["f"] = m.get_function("spmm_d"), m.get_function("spmm_f")
    return _K[ch]


def spmm(ip, ix, a, x):
    """y = A x: A CSR (int32 indptr ip, int32 indices ix, real data a of float64 / float32), x real C-ordered (cols, k) of
    the same dtype. Returns y (rows, k)."""
    import cupy as cp
    assert a.dtype == x.dtype and a.dtype in (np.float64, np.float32), (a.dtype, x.dtype)
    x = cp.ascontiguousarray(x)
    n, k = len(ip) - 1, int(x.shape[1])
    y = cp.empty((n, k), a.dtype)
    if n == 0 or k == 0:
        return y
    th = 256
    _kernel(a.dtype.char)(((n * 32 + th - 1) // th,), (th,), (ip, ix, a, x, y, np.int32(n), np.int32(k)))
    return y
