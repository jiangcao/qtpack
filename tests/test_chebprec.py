"""Chebyshev + Woodbury preconditioner (qtx_ms.chebprec) on a small effective-mass sheet."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from qtx_ms.device import Device, rgf_column
from qtx_ms.chebprec import cheb_coef, ChebGreen, ChebWoodbury, gmres_right


def setup():
    dev = Device(L=2.5, W=1.5, T=1.0, a=0.25, rms=0.15)
    H = dev.full_H()
    ns, n = dev.ns, dev.n
    E = dev.lead_modes()[0].min() + 0.3
    B, Sig = dev.gamma_inj(E)
    Sb = np.zeros((2 * ns, 2 * ns), complex); Sb[:ns, :ns] = Sig; Sb[ns:, ns:] = Sig
    idx = np.r_[0:ns, n - ns:n]
    return dev, H, E, B, Sig, Sb, idx


def test_coefficients():
    x = np.linspace(-1, 1, 201)
    for zh in (0.3 + 0.2j, -0.95 + 0.05j, 0.1 - 0.3j, 1.4 + 0.01j):
        c, w = cheb_coef(zh, 400)
        assert w < 1
        assert np.abs(np.polynomial.chebyshev.chebval(x, c) - 1 / (zh - x)).max() < 1e-10


def test_green_forms():
    dev, H, E, B, Sig, Sb, idx = setup()
    z = E + 0.5j
    R = np.random.default_rng(0).standard_normal((dev.n, 3))
    ref = ChebGreen(H, None, z, form="exact").apply(R)
    free = ChebGreen(H, None, z, tol=1e-10).apply(R)
    mat = ChebGreen(H, None, z, tol=1e-10, form="matrix").apply(R)
    assert np.abs(free - ref).max() < 1e-8 * np.abs(ref).max()
    assert np.abs(mat - free).max() < 1e-10 * np.abs(ref).max()
    # non-orthogonal: polynomial in S^-1 H
    S = (sp.identity(dev.n) + 0.02 * H / abs(H).max()).tocsr()
    ref = spla.splu((z * S - H).tocsc()).solve(R.astype(complex))
    assert np.abs(ChebGreen(H, S, z, tol=1e-10).apply(R) - ref).max() < 1e-7 * np.abs(ref).max()


def test_woodbury_and_transmission():
    dev, H, E, B, Sig, Sb, idx = setup()
    n, ns = dev.n, dev.ns
    P = sp.csr_matrix((np.ones(2 * ns), (idx, np.arange(2 * ns))), shape=(n, 2 * ns))
    A = (E * sp.identity(n) - H - P @ sp.csr_matrix(Sb) @ P.T).tocsc()
    eta = 0.5
    r = np.random.default_rng(1).standard_normal(n) + 0j
    ref = spla.splu((A + 1j * eta * sp.identity(n)).tocsc()).solve(r)
    M = ChebWoodbury(H, None, E, eta, idx, Sb, form="exact")
    assert np.abs(M.apply(r) - ref).max() < 1e-10 * np.abs(ref).max()   # Woodbury identity
    Tref = rgf_column(dev, E, [dev.slab_H(i) for i in range(dev.S)])[1]
    Gam = 1j * (Sig - Sig.conj().T)
    for form in ("free", "matrix"):
        M = ChebWoodbury(H, None, E, eta, idx, Sb, form=form, tol=0.1)
        X = np.array([gmres_right(lambda x: A @ x, M.apply, B[:, c], tol=1e-9)[0] for c in range(B.shape[1])]).T
        T = np.real(np.trace(X[-ns:].conj().T @ Gam @ X[-ns:]))
        assert abs(T - Tref) < 1e-6 * Tref


def test_shift_identity_nonorthogonal():
    """No S solve: polynomial in H - E S equals (E S - H + i eta)^-1; the Woodbury form equals (A + i eta)^-1."""
    dev, H, E, B, Sig, Sb, idx = setup()
    n, ns = dev.n, dev.ns
    S = (sp.identity(n) + 0.02 * H / abs(H).max()).tocsr()
    P = sp.csr_matrix((np.ones(2 * ns), (idx, np.arange(2 * ns))), shape=(n, 2 * ns))
    A = (E * S - H - P @ sp.csr_matrix(Sb) @ P.T).tocsc()
    r = np.random.default_rng(2).standard_normal(n) + 0j
    ref = spla.splu((A + 0.5j * sp.identity(n)).tocsc()).solve(r)
    M = ChebWoodbury(H, S, E, 0.5, idx, Sb, shift="I", tol=1e-10)
    assert np.abs(M.apply(r) - ref).max() < 1e-7 * np.abs(ref).max()


def test_exact_cudss():
    """form 'exact' with gpu=True: cuDSS, the same as SuperLU."""
    from qtx_ms import cudss, gpu
    try:
        gpu.enable()
    except RuntimeError:
        import pytest
        pytest.skip("no GPU")
    try:
        if not cudss.available():
            import pytest
            pytest.skip("no cuDSS")
        dev, H, E, B, Sig, Sb, idx = setup()
        R = np.random.default_rng(0).standard_normal((dev.n, 3))
        ref = ChebGreen(H, None, E + 0.3j, form="exact").apply(R)
        got = gpu.asnumpy(ChebGreen(H, None, E + 0.3j, form="exact", gpu=True).apply(gpu.cp.asarray(R, complex)))
        assert np.abs(got - ref).max() < 1e-10 * np.abs(ref).max()
        Mc = ChebWoodbury(H, None, E, 0.3, idx, Sb, form="exact", gpu=True)
        Mh = ChebWoodbury(H, None, E, 0.3, idx, Sb, form="exact")
        assert np.abs(gpu.asnumpy(Mc.apply(gpu.cp.asarray(R[:, 0], complex))) - Mh.apply(R[:, 0])).max() < 1e-10
    finally:
        gpu.enable(False)
