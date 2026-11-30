"""Cross check of the two lead OBC models of qtx_ms.hier.obc on the same lead: Beyn on the periodized lead (obc_beyn) against the
folded-face decimation (Sancho-Rubio on the faces, msbasis.FoldedLead).

Sigma of both sides at contour points and on the real axis, and the injection. The injection columns are not the same objects:
folded B = eigenvectors of Gamma_L above 1e-4 eV, scaled by sqrt(lambda) (orthogonal columns); Beyn B = incoming Bloch modes
(B B^H = Gamma_L, columns not orthogonal), and the two counts may differ (folded: lambda > tol at E + i eta; Beyn: modes selected by
the group velocity). What enters the solver is only B B^H (T = tr(G^H Gamma_R G B B^H)), so the comparison is:
  * B B^H of both = Gamma_L of both;
  * the dominant part: the eigenpairs of B B^H (= squared singular values and left singular vectors of B) above a relative threshold,
    same count, same values, same subspace (projector, bounded by Davis-Kahan: ||dP|| <= ||dGamma|| / gap);
  * the columns one model has and the other lacks carry only weight below the threshold."""
import numpy as np
import pytest

from conftest import strip
from qtx_ms import devstore, dist
from qtx_ms import msbasis as mb
from qtx_ms.hier import obc
from qtx_ms.prep.inputs import write_inputs

REAL = [-2.65, -1.5, -0.5, 0.0, 0.42, 1.0, 2.0, 3.0]                  # E [eV]: 2 to 11 channels of the strip lead
CPLX = [0.35 + 0.1j, 0.5 + 0.05j, -1.0 + 0.3j]
# just past band edges (found by bisection on the folded count): the folded lead keeps one more column than Beyn, a channel of
# lambda 1e-4..3e-4 eV (above its tol 1e-4 at E + 1e-6 i) that Beyn does not select; folded 12 / 12 / 8, Beyn 11 / 11 / 7
EDGE = [1.085592912, 1.424398702, 3.373726558]


@pytest.fixture(scope="module")
def leads(tmp_path_factory):
    """Both OBC models of the strip device (lead cell = 3 x-planes: Beyn periodizes 3 primitive cells), prepared at CPLX and REAL."""
    d = tmp_path_factory.mktemp("obc_cross")
    inp = strip(nd=8, ny=4, nz=2, no=2)
    inp["meta"]["periodic"] = [dict(axis=1, length=8.0)]
    write_inputs(d / "dev", inp["labels"], inp["xyz"], inp["norb"], inp["blocks"], inp["H"], inp["S"], inp["lead"], inp["meta"])
    dev = mb.Device(devstore.read_any(str(d / "dev")), obc="folded")
    q = {m: obc.OBC(dev, dist.Comm(), log=lambda *x: None, model=m) for m in ("folded", "beyn")}
    reals = [E + 1e-6j for E in REAL + EDGE]
    for o in q.values():
        o.prepare(CPLX, reals)
    return q, reals


def gamma(S):
    return 1j * (S - S.conj().T)


def dominant(B, rel):
    """Eigenpairs of B B^H above rel * the largest, descending: (values, orthonormal vectors, all values)."""
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    lam = s ** 2
    k = int((lam > rel * lam[0]).sum()) if len(lam) else 0
    return lam[:k], U[:, :k], lam


@pytest.mark.parametrize("side", [0, 1])
def test_sigma_contour(leads, side):
    """Away from the real axis both are the same retarded Sigma (no eta, no mode selection)."""
    q, _ = leads
    for z in CPLX:
        A, B = q["beyn"].sigma(z, side), q["folded"].sigma(z, side)
        assert A.shape == B.shape and np.abs(A - B).max() < 1e-6 * np.abs(B).max(), (z, side)


@pytest.mark.parametrize("side", [0, 1])
def test_sigma_real(leads, side):
    """Real axis: Beyn at E, folded at E + 1e-6 i; Sigma and Gamma agree to the eta of the folded lead; Gamma >= 0 in both."""
    q, reals = leads
    for z in reals:
        A, B = q["beyn"].sigma(z, side), q["folded"].sigma(z, side)
        assert np.abs(A - B).max() < 1e-4 * np.abs(B).max(), (z, side)
        GA, GB = gamma(A), gamma(B)
        assert np.abs(GA - GB).max() < 1e-4 * np.abs(GB).max(), (z, side)
        for G in (GA, GB):
            assert np.linalg.eigvalsh(0.5 * (G + G.conj().T)).min() > -1e-4 * np.abs(G).max()


def test_injection_gamma(leads):
    """Each model's columns reproduce its own Gamma_L (B B^H = Gamma), and the two B B^H agree: the solver sees the same injection."""
    q, reals = leads
    for z in reals:
        for m, o in q.items():
            B, G = o.inject(z), gamma(o.sigma(z, 0))
            assert B.shape[1] > 0 and np.abs(B @ B.conj().T - G).max() < 1e-5 * np.abs(G).max(), (m, z)
        BB, BF = q["beyn"].inject(z), q["folded"].inject(z)
        assert np.abs(BB @ BB.conj().T - BF @ BF.conj().T).max() < 1e-4 * np.abs(BF @ BF.conj().T).max(), z


@pytest.mark.parametrize("rel", [1e-2, 1e-1])
def test_injection_dominant(leads, rel):
    """Dominant injection: the eigenpairs of B B^H above rel * the largest agree in count, value (1e-4 relative) and subspace
    (projector difference below the Davis-Kahan bound with the gap to the next value, and below 1e-3)."""
    q, reals = leads
    for z in reals:
        BB, BF = q["beyn"].inject(z), q["folded"].inject(z)
        lb, Ub, allb = dominant(BB, rel)
        lf, Uf, allf = dominant(BF, rel)
        assert len(lb) == len(lf) > 0, (z, len(lb), len(lf))
        assert np.abs(lb - lf).max() < 1e-4 * lf[0], z
        k = len(lf)
        nxt = max(allf[k] if k < len(allf) else 0.0, allb[k] if k < len(allb) else 0.0)
        gap = lf[-1] - nxt
        dG = np.linalg.norm(BB @ BB.conj().T - BF @ BF.conj().T, 2)
        dP = np.linalg.norm(Ub @ Ub.conj().T - Uf @ Uf.conj().T, 2)
        assert dP <= 2 * dG / gap + 1e-12 and dP < 1e-3, (z, dP, dG, gap)
        # each dominant Beyn vector lies in the span of the folded injection, and the other way round
        Qf, Qb = np.linalg.qr(BF)[0], np.linalg.qr(BB)[0]
        assert np.linalg.norm(Ub - Qf @ (Qf.conj().T @ Ub), 2) < 1e-3, z
        assert np.linalg.norm(Uf - Qb @ (Qb.conj().T @ Uf), 2) < 1e-3, z


def test_injection_extra_columns_are_weak(leads):
    """Counts equal away from the band edges; at EDGE folded has one more. Where the counts differ, the columns of the larger set beyond the common count carry only weak injection: their eigenvalues of
    B B^H are below 1e-2 of the largest (the folded tol 1e-4 eV keeps evanescent leakage at E + i eta that Beyn drops)."""
    q, reals = leads
    for z in reals:
        nb, nf = q["beyn"].inject(z).shape[1], q["folded"].inject(z).shape[1]
        if z.real not in EDGE:
            assert nb == nf, (z, nb, nf)
            continue
        assert nf == nb + 1, (z, nb, nf)
        big = q["beyn"] if nb > nf else q["folded"]
        lam = dominant(big.inject(z), 0.0)[2]
        assert lam[min(nb, nf):].max() < 1e-2 * lam[0], (z, nb, nf)
