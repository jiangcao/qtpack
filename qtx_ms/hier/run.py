"""T(E) by FGMRES with the hierarchy:
    python -m qtx_ms.hier.run --inputs DIR --dE 0.15,0.30 --cap-split 4,1 --up y:1e-5,x:1e-5,y:1e-5,x:1e-5,x:1e-5,x:1e-5 \\
        --mu=-0.15,0.8 --sigma-cache DIR --cache DIR --gpu [--dev-store DIR --dist nccl] --out FILE.json"""
import argparse, json, os, time
import numpy as np

from .. import devstore, dist, gpu
from .. import msbasis as mb
from .fine import _xp
from .levels import Hier
from .obc import OBC, contours, slices


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", required=True)
    p.add_argument("--dev-store", default="", help="sliced device (python -m qtx_ms.devstore)")
    p.add_argument("--dE", required=True, help="energies relative to Ec (comma list)")
    p.add_argument("--Ec", type=float, default=None)
    p.add_argument("--eta", type=float, default=1e-6)
    p.add_argument("--cap", default="16,2,2", help="fine windows: width [A], CAP [eV], ramp [A]")
    p.add_argument("--cap-spacing", type=float, default=8.0)
    p.add_argument("--cap-split", default="", help="strips per periodic transverse axis, e.g. 4,1")
    p.add_argument("--cap-tov", type=float, default=6.0)
    p.add_argument("--cut", type=float, default=1e-5, help="cut of the level 1 rho eigenvalues")
    p.add_argument("--up", default="", help="merges AXIS:CUT,... AXIS x, y, xy (2 x 2 blocks) or NxM (e.g. 4x4) (not with --schwarz)")
    p.add_argument("--obc", default="folded", choices=["folded", "beyn", "beyn-real", "closed"], help="lead Sigma: folded lead at E + i eta, Beyn on the "
                   "periodized lead at every z, Beyn at the real energies only (contour folded: the same bases), or closed: no Sigma at "
                   "any z, right-hand sides = identity on the left contact face (columns of G_c = (E S - H)^-1; no T)")
    p.add_argument("--rhs-cols", type=int, default=0, help="closed: only this many, evenly spaced columns of the identity (0: all)")
    p.add_argument("--bottom", default="bt", choices=["bt", "btrep", "dense"], help="exact solve of the deepest level: "
                   "block-tridiagonal LU over the x positions, distributed over domains of slabs with a separator system on one rank (bt, "
                   "default), the same LU replicated on every rank (btrep), or dense LU")
    p.add_argument("--bottom-c64", action="store_true", help="--bottom bt: factors formed in double precision, kept and applied in single "
                   "precision (half the memory and bytes per solve)")
    p.add_argument("--level-smoother", default="on", choices=["on", "off"], help="off: no RAS smoother on the levels between the fine and the "
                   "deepest one (no window factors there; the V-cycle is S_0, coarse correction, S_0)")
    p.add_argument("--schwarz", action="store_true", help="no coarse level: the preconditioner is one application of S_0")
    p.add_argument("--slow", default="", help="M,Q,ROUNDS: two-level, no bases: the coarse level = slow modes of the fine smoother S_0 (M vectors, "
                   "Q subspace steps; more rounds: slow modes of the cycle), dense exact solve, built at every energy (hier.slow)")
    p.add_argument("--cheb", default="", help="ETA,TOL[,DEG]: Chebyshev polynomial of (E S - H + i ETA)^-1 in the fine smoother (hier.cheb), "
                   "degree from |w|^d <= TOL unless DEG; ETA,exact: (E S - H - Sigma + i ETA)^-1 by a sparse direct solver instead "
                   "(cuDSS with --gpu, SuperLU on the CPU; one rank); ETA,exact32: cuDSS factors in single precision")
    p.add_argument("--cheb-mode", default="ras+cheb", choices=["ras+cheb", "cheb+ras", "cheb"], help="with --cheb: one RAS step then one "
                   "polynomial step (multiplicative), the reverse, or the polynomial alone (no window LUs)")
    p.add_argument("--cheb-woodbury", action="store_true", help="with --cheb: leads in the polynomial smoother by Woodbury (setup rank x d products)")
    p.add_argument("--cheb-rank-tol", type=float, default=1e-6, help="relative singular value cut of Sigma for --cheb-woodbury")
    p.add_argument("--halo", default="1", help="x halo of the level windows per merge (comma list, the rest: all coupled blocks)")
    p.add_argument("--mu", default="-0.15,0.8", help="contour window relative to Ec, or several: M1,M2[,NPTS[,WEIGHT]]:... "
                   "(rho = weighted sum)")
    p.add_argument("--npts", type=int, default=24)
    p.add_argument("--sigma-cache", default="")
    p.add_argument("--cache", default="", help="folder of the bases")
    p.add_argument("--dV", default="", help="NEW.npy[,REF.npy]: potential change per atom [eV] (NEW - REF) added to H as (dV S + S dV) / 2; the bases "
                   "of the inputs are reused (they must be in --cache) and the Galerkin blocks project the change into them. Zero on the left lead "
                   "face (Sigma_L, injection reused); constant c on the right face: another drain bias, Sigma_R(z) = Sigma_R of the inputs at z - c "
                   "(--obc beyn; c = 0: the right Sigma reused too)")
    p.add_argument("--dV-bases", default="reuse", choices=["reuse", "build"], help="with --dV: reuse the bases of the inputs (must be in "
                   "--cache), or build new ones of H + dV (reference; --cache must not hold bases yet: its files carry the tag of the inputs)")
    p.add_argument("--recycle", default="", help="K[,KMAX[,SEL]]: Krylov recycling over the chunks of one energy (hier.recycle): K harmonic Ritz "
                   "vectors of A M^-1 from the slowest column of every chunk deflate the preconditioner of the next chunks, at most KMAX "
                   "(default 10 K); SEL small (smallest |theta|, default) or far (farthest from 1)")
    p.add_argument("--pipeline", action="store_true", help="factor energy n + 1 (set_energy: S0, level smoothers, bottom LU) on a second "
                   "thread, device stream and communicator while energy n is solved (MPI: needs MPI_THREAD_MULTIPLE)")
    p.add_argument("--schur-rows", action="store_true", help="window inverse rows (S0, level smoothers) by the Schur complement of the "
                   "other rows (windows complex symmetric): ~35 %% fewer flops than LU + row solves, less accurate (hier.fine.inverse_rows)")
    p.add_argument("--tol", type=float, default=1e-10)
    p.add_argument("--maxit", type=int, default=100)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--prec-a32", action="store_true", help="the fine products inside the preconditioner in single precision (float32 "
                   "copy of E S - H, complex64 halo); the FGMRES product stays double")
    p.add_argument("--spmm", choices=("kernel", "cusparse"), default="kernel", help="GPU fine product: row-major CSR kernel (hier.spmm, "
                   "checked against cuSPARSE at the first energy) or cupy / cuSPARSE")
    p.add_argument("--bottom-check", choices=("first", "all", "none"), default="first", help="residual of a random bottom solve: at the first "
                   "energy only (default), at every energy, never")
    p.add_argument("--win-balance", type=int, default=1, help="1: level smoother windows move off the most loaded ranks by cost (orbitals^3, "
                   "fewest moves; hier.plan.balance), 0: on the owner of their parents")
    p.add_argument("--reuse", type=float, default=0.0, help="dE [eV]: keep the smoothers (S_0, level smoothers) of the energy they were "
                   "built at for every later energy within dE of it (the V-cycle is only a preconditioner: FGMRES stays exact); 0: off")
    p.add_argument("--reuse-bottom", action="store_true", help="with --reuse: keep the bottom LU too (A_K of the build energy)")
    p.add_argument("--prefetch", type=int, default=1, help="1: load Sigma and the injection of energy n + 1 on a CPU thread while n is solved")
    p.add_argument("--block", action="store_true", help="block FGMRES: one Krylov space shared by all columns of a chunk (schwarz.fgmres_bl)")
    p.add_argument("--fgmres-log", type=int, default=0, help="log the residual estimate every k iterations")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--dist", default="", choices=["", "mpi", "nccl", "auto"])
    p.add_argument("--profile", action="store_true", help="time the parts of the solve (FGMRES matvec / prec / orth, the V-cycle parts, "
                   "a replay of the FGMRES least-squares solves); synchronises the GPU at every timer")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    if a.slow:
        if a.up or a.schwarz:
            p.error("--slow is a coarse level of its own: not with --up or --schwarz")
        a.schwarz = True
    if not (a.schwarz or a.up):
        p.error("--up, --schwarz or --slow")
    return a


def perm_of(folder):
    """Source orbital of every orbital of a prepared folder (release prep: arrays.npz, qtx_ms inputs: perm.npy), or None."""
    for f, k in (("arrays.npz", "perm"), ("perm.npy", None)):
        p = os.path.join(folder, f)
        if os.path.exists(p):
            z = np.load(p)
            if k is None or k in z:
                return np.asarray(z if k is None else z[k])
    return None


def to_orbitals(V, norb, perm=None):
    """A potential per atom or per orbital in the source order (QuaTrEx inputs/potential.npy) -> per orbital of the prepared
    inputs, whose atoms are reordered: perm maps orbital -> source orbital, whole atoms move together."""
    V, norb = np.asarray(V, float), np.asarray(norb)
    if perm is None:
        perm = np.arange(int(norb.sum()))
    if len(V) == len(norb):                                            # per atom: source atom order from the first orbitals
        first = perm[np.concatenate([[0], np.cumsum(norb)[:-1]])]
        order = np.argsort(np.argsort(first))                          # prep atom i = source atom order[i]
        nq = np.empty_like(norb)
        nq[order] = norb
        V = np.repeat(V, nq)
    assert len(V) == len(perm), f"potential: {len(V)} entries for {len(norb)} atoms / {len(perm)} orbitals (trimmed inputs: give it per orbital)"
    return V[perm]


def run(a, comm):
    from ..schwarz import CapSchwarz, fgmres_block, fgmres_bl
    log, t00, xp = mb.log, time.time(), _xp()
    if a.dev_store:
        inp, dev = devstore.load(a.dev_store, source=a.inputs)
    else:
        inp = devstore.read_any(a.inputs)
        dev = mb.Device(inp, obc="folded")
    name = os.path.basename(os.path.normpath(a.inputs))
    Ec = inp["meta"]["edges"]["Ec_lead"] if a.Ec is None else a.Ec
    dEs, sl = [float(v) for v in a.dE.split(",")], slices(a.mu, a.npts, Ec)
    if not a.schwarz:
        log("contours: " + ", ".join(f"Ec {m1 - Ec:+.2f}..{m2 - Ec:+.2f} ({n} points, weight {w:g})" for m1, m2, n, w in sl))
    log(f"{name}: {dev.n} orbitals, Ec {Ec:.4f} eV, {comm.size} ranks, {gpu.describe()}")
    from . import fine as finemod
    finemod.SCHUR = a.schur_rows
    from . import plan as planmod
    planmod.BALANCE = bool(a.win_balance)
    sw = CapSchwarz(dev, inp, *(float(v) for v in a.cap.split(",")), spacing=a.cap_spacing, tov=a.cap_tov,
                    split=[int(v) for v in a.cap_split.split(",")] if a.cap_split else None)
    dV, shift = None, 0.0
    if a.dV:
        fs = a.dV.split(",")
        dV = to_orbitals(np.load(fs[0]) - (np.load(fs[1]) if len(fs) > 1 else 0.0), inp["norb"], perm_of(a.inputs))
        shift = -float(dV[dev.dev[dev.bR[0]]])                         # drain: the right lead shifted with it
        log(f"dV {a.dV}: {dV.min():+.3f}..{dV.max():+.3f} eV, right lead {-shift:+.3f} eV, "
            + ("bases of the inputs reused" if a.dV_bases == "reuse" else "new bases of H + dV"))
    obc = OBC(dev, comm, a.sigma_cache or None, log=log, model=a.obc, basis_dir=a.cache or None, shift_R=shift)
    reals = [Ec + e + 1j * a.eta for e in dEs]
    ups = [(v.split(":")[0], float(v.split(":")[1])) for v in a.up.split(",") if v and not a.schwarz]
    hs = [None if v == "all" else int(v) for v in a.halo.split(",") if v]
    hs += [None] * (len(ups) - len(hs))
    h = Hier(dev, inp, sw, comm, obc, [(ax, c, hl) for (ax, c), hl in zip(ups, hs)], a.cut, sl, a.cache or None, name, log, dV=dV)
    if dV is not None and not a.schwarz and h.have_bases() != (a.dV_bases == "reuse"):
        raise SystemExit("--dV: the bases of the inputs are not in --cache (run without --dV first)" if a.dV_bases == "reuse" else
                         "--dV-bases build: --cache already holds bases (of the inputs?): give an empty folder")
    h.bottom_kind, h.bottom_c64, h.level_smoother = a.bottom, a.bottom_c64, a.level_smoother == "on"
    h.prec32 = h.fine.single = a.prec_a32
    h.fine.kernel = a.spmm == "kernel"
    h.bottom_check = a.bottom_check
    if a.cheb:
        w = a.cheb.split(",")
        exact = w[1] if len(w) > 1 and w[1].startswith("exact") else None
        v = [float(x) for x in w if not x.startswith("exact")]
        h.cheb = dict(mode=a.cheb_mode, eta=v[0], tol=exact or (v[1] if len(v) > 1 else 0.3), deg=int(v[2]) if len(v) > 2 else 0,
                      woodbury=a.cheb_woodbury, rank_tol=a.cheb_rank_tol)
    h.slow_par = tuple(int(v) for v in a.slow.split(",")) if a.slow else None
    rho = not (a.schwarz or h.have_bases())                            # density matrices to build: only then the contour Sigma
    obc.prepare(contours(sl)[0] if rho else [], reals)
    if not a.schwarz:
        h.setup()
    rc = None
    if a.recycle:
        from .recycle import Recycle
        w = a.recycle.split(",")
        rc = Recycle(comm, int(w[0]), int(w[1]) if len(w) > 1 else 10 * int(w[0]), w[2] if len(w) > 2 else "small", log=log)
    if a.block and a.recycle:
        log("--block: recycling is not used (one Krylov space per chunk already)")
        rc = None
    peak = lambda: comm.allgather(round(gpu.cp.get_default_memory_pool().total_bytes() / 2 ** 30, 1) if gpu.on else 0.0)
    log("setup " + ", ".join(f"{k} {v:.1f}" for k, v in h.t.items()) + f" s; total {time.time() - t00:.0f} s; GPU held per rank {peak()} GB")
    f, res = h.fine, dict(Ec=Ec, args=vars(a), N=[h.N[k] for k in sorted(h.N)], t_setup=dict(h.t), E={})
    part = f.part
    iL, iR = (np.where(part.gown[b] == comm.rank)[0] for b in (dev.bL, dev.bR))
    pipe = bool(a.pipeline) and not a.schwarz and len(dEs) > 1
    if pipe:                                                           # the factors of the next energy while this one is solved
        comm2 = comm.dup()
        stream = gpu.cp.cuda.Stream(non_blocking=True) if gpu.on else None
        dev_id = gpu.cp.cuda.runtime.getDevice() if gpu.on else None
        log("pipeline: the factors of energy n + 1 on a second thread, stream and communicator while energy n is solved")
    nxt = None
    h.reuse_dE, h.reuse_bottom = a.reuse, a.reuse_bottom
    if a.reuse and (pipe or a.schwarz):
        log("--reuse: not with --pipeline / --schwarz, off")
        h.reuse_dE = 0.0
    loadf = lambda z: ([obc.sigma(z, 0), obc.sigma(z, 1)], None if a.obc == "closed" else obc.inject(z))
    pre = None
    if a.prefetch and not pipe and len(reals) > 1:
        import concurrent.futures as cf
        pool = cf.ThreadPoolExecutor(1)
        pre = pool.submit(loadf, reals[0])
    for n_, (e, z) in enumerate(zip(dEs, reals)):
        t0 = time.time()
        fresh = nxt is None
        loaded = None
        if pre is not None:
            loaded = pre.result()
            pre = pool.submit(loadf, reals[n_ + 1]) if n_ + 1 < len(reals) else None
        if fresh:
            hc = h
            hc.t = {}
            Sig = loaded[0] if loaded is not None else [obc.sigma(z, 0), obc.sigma(z, 1)]
        else:
            hc, Sig = nxt.result()
            nxt = None
            hc.t["wait for the factors"] = time.time() - t0
        closed, nL = a.obc == "closed", len(dev.bL)
        if closed:                                                     # unit vectors of the left contact face: entry J[c] of column c
            J = np.arange(nL) if not 0 < a.rhs_cols < nL else np.linspace(0, nL - 1, a.rhs_cols).round().astype(int)
            nb = len(J)
        else:
            B = loaded[1] if loaded is not None and fresh else obc.inject(z)
            nb = B.shape[1]
            if nb == 0:                                                # no incoming channel (below the lead band edge): T = 0
                log(f"Ec {e:+.3f}: T 0, no incoming channel")
                res["E"][f"{e:.4f}"] = dict(E=z.real, T=0.0, closed={}, its=[], slow=None, res=[], converged=True, hist=[], t={},
                                           t_energy=time.time() - t0)
                continue
        if fresh:
            hc.tick("load", t0)
            hc.tm = hc.fine.tm = {} if a.profile else None               # setup timers of the factors (GPU synchronised)
            hc.set_energy(z.real, Sig, a.schwarz)
            if n_ == 0 and gpu.on:
                ke = "-" if hc.fine.kernel_err is None else f"{hc.fine.kernel_err:.0e}"
                log(f"fine product: {'row-major CSR kernel' if hc.fine.kernel else 'cuSPARSE'} (kernel vs cuSPARSE {ke})"
                    + (", single precision inside the preconditioner" if hc.fine.A32 is not None else ""))
        if pipe and n_ + 1 < len(reals):
            nxt = _Bg(_factor, h, comm2, stream, dev_id, reals[n_ + 1], obc, a)
        prof, clock = ({}, {}) if a.profile else (None, None)
        hc.prof = hc.fine.prof = prof
        t, ys, yl, its, rs, ch = time.time(), [], [], [], [], a.chunk or nb
        if rc is not None:
            rc.reset()
        prec = hc.prec if rc is None else rc.wrap(hc.prec)
        hist = []
        starts = list(range(0, nb, ch))
        if a.block and len(starts) > 1 and nb - starts[-1] < ch // 2:   # a small last block converges slowly: into the one before
            starts.pop()
        for k, k1 in zip(starts, starts[1:] + [nb]):
            hist.append([])

            def cb(i, est, k=k):
                hist[-1].append(float(est.max()))
                if a.fgmres_log and (i + 1) % a.fgmres_log == 0:
                    log(f"    columns {k}..: it {i + 1}: residual est max {est.max():.1e}, median {np.median(est):.1e}")
            if closed:
                Bk = np.zeros((nL, len(J[k:k1])), complex)
                Bk[J[k:k1], np.arange(Bk.shape[1])] = 1
            else:
                Bk = B[:, k:k1]
            bk = xp.zeros((part.nloc, Bk.shape[1]), complex)
            bk[xp.asarray(part.gloc[dev.bL[iL]])] = xp.asarray(Bk[iL])
            Af, x0 = _Synced(hc.fine) if a.profile else hc.fine, hc.slow(bk) if hc.slow is not None else xp.zeros_like(bk)
            if a.block:
                ck = {} if clock is None else clock
                x, i, r = fgmres_bl(Af, bk, x0, prec, a.tol, a.maxit, cb=cb, comm=comm, clock=ck)
                if ck.pop("restarts", 0):
                    log(f"  block FGMRES: restarted from x (true residual above tol), {int(i[0])} its in all")
            else:
                x, i, r = fgmres_block(Af, bk, x0, prec, a.tol, a.maxit, cb=cb, comm=comm,
                                       clock=clock, harvest=rc.harvest if rc is not None and k1 < nb else None)
            its.append(i), rs.append(r)
            for out, face, ii in [(ys, dev.bR, iR)] + ([(yl, dev.bL, iL)] if closed else []):
                y = xp.zeros((len(face), x.shape[1]), complex)
                y[xp.asarray(ii)] = x[xp.asarray(part.gloc[face[ii]])]
                out.append(y)
            del x
        hc.tick("solve", t)
        pf = _profile(hc, comm, clock, prof, its, log, e) if a.profile else None
        its, rs, T, info = np.concatenate(its), np.concatenate(rs), None, {}
        y = comm.sum(xp.concatenate(ys, axis=1))
        if closed:                                                     # A is real symmetric: so is G_c (the sampled block of it)
            G = comm.sum(xp.concatenate(yl, axis=1))[xp.asarray(J)]
            q = lambda M: float(xp.linalg.norm(M))
            info = dict(G_LL=q(G), G_RL=q(y), asym=q(G - G.T) / q(G), imag=q(G.imag) / q(G))
            if a.out and comm.rank == 0:
                np.savez(f"{a.out}.G_{e:+.4f}.npz", J=J, G_LL=gpu.asnumpy(G), G_RL=gpu.asnumpy(y))
            what = f"closed, |G_LL| {info['G_LL']:.6e}, |G_RL| {info['G_RL']:.6e}, G_LL - G_LL^T {info['asym']:.0e}, Im {info['imag']:.0e}"
        else:
            SR = xp.asarray(Sig[1])
            T = float(xp.real(xp.sum(y.conj() * (1j * ((SR - SR.conj().T) @ y)))))
            what = f"T {T:.10f}"
        ok = bool(rs.max() < 10 * a.tol)
        log(f"Ec {e:+.3f}: {what}, {nb} columns, its {its.min()}..{its.max()}, res {rs.max():.0e}" + ("" if ok else " ** NOT CONVERGED **")
            + f"; energy {time.time() - t0:.1f} s: " + ", ".join(f"{k} {v:.1f}" for k, v in hc.t.items())
            + (f"; bottom {len(hc.bottom_n)} slabs of {max(hc.bottom_n)} at most, residual {hc.bottom_res:.0e}" if hc.bottom_res is not None and getattr(hc, "bottom_res_now", True) else "")
            + (f" ({hc.bottom_dom}, factors {hc.bottom_gb:.1f} GB on the largest rank)" if hc.bottom_gb is not None else "")
            + f"; smoothers {hc.S0.gb:.1f} + {sum(hc.gb.values()):.1f} GB, GPU held per rank {peak()} GB"
            + (f"; smoothers{' and bottom' if hc.reused_bottom else ''} of Ec {e + hc.reused - z.real:+.3f} reused"
               if getattr(hc, "reused", None) is not None else ""))
        if rc is not None:
            log(f"  recycle: max its per chunk {[int(np.max(v)) for v in np.split(its, range(ch, nb, ch))]}, N {rc.N}")
        cheb = dict(hc.C.info, nmv_solve=hc.C.nmv, nmv_per_it=hc.C.nmv / max(1, int(its.sum()))) if hc.C is not None else None
        if cheb:
            log(f"  cheb: {hc.C.nmv} column products in the solve ({cheb['nmv_per_it']:.0f} per column and iteration), setup {hc.C.info['nmv_setup']}")
        res["E"][f"{e:.4f}"] = dict(E=z.real, T=T, closed=info, its=its.tolist(), cheb=cheb, slow=hc.slow.info if hc.slow is not None else None,
                                   recycle=rc.info if rc is not None else None, res=rs.tolist(), converged=ok, hist=hist, t=dict(hc.t), t_energy=time.time() - t0, profile=pf)
        if a.out and comm.rank == 0:
            json.dump(res, open(a.out, "w"), indent=1)
    log(f"done, {time.time() - t00:.0f} s")
    res["h"] = h
    return res


class _Bg:
    """f(*x) on a thread of its own with a 256 MB stack (the threaded LU of OpenBLAS overflows the default one); result() joins."""
    def __init__(self, f, *x):
        import threading
        self.out = self.err = None
        old = threading.stack_size(256 << 20)
        try:
            self.th = threading.Thread(target=self._run, args=(f,) + x, daemon=True)
            self.th.start()
        finally:
            threading.stack_size(old)

    def _run(self, f, *x):
        try:
            self.out = f(*x)
        except BaseException as e:                                     # noqa: BLE001
            self.err = e

    def result(self):
        self.th.join()
        if self.err is not None:
            raise self.err
        return self.out


def _factor(h, comm2, stream, dev_id, z, obc, a):
    """set_energy of a clone of h at z on this (second) thread: own device stream, collectives on comm2; timers marked."""
    import contextlib
    if gpu.on:
        gpu.cp.cuda.Device(dev_id).use()
    hc, t0 = h.clone(comm2), time.time()
    with stream if stream is not None else contextlib.nullcontext():
        Sig = [obc.sigma(z, 0), obc.sigma(z, 1)]
        hc.tick("load", t0)
        hc.tm = hc.fine.tm = {} if a.profile else None
        hc.set_energy(z.real, Sig, a.schwarz)
        if stream is not None:
            stream.synchronize()
    hc.t = {f"{k} (overlapped)": v for k, v in hc.t.items()}
    return hc, Sig


class _Synced:
    """The fine operator with the GPU synchronised after every product (FGMRES matvec timer when profiling)."""
    def __init__(self, f):
        self.f = f

    def __matmul__(self, x):
        y = self.f @ x
        gpu.sync()
        return y


def _profile(h, comm, clock, prof, its, log, e):
    """Log the parts of the solve: max and mean over the ranks; the least-squares solves of FGMRES replayed with their sizes."""
    h.prof = h.fine.prof = None
    mine = {f"FGMRES {k}": (v, 0) for k, v in clock.items()}
    mine.update({f"setup{k}": v for k, v in (h.tm or {}).items()})
    mine.update(prof)
    allr = comm.allgather(mine)
    keys = list(mine)
    rows = []
    for k in keys:
        ts = [d.get(k, (0.0, 0))[0] for d in allr]
        rows.append((k, max(ts), float(np.mean(ts)), min(ts), mine[k][1]))
    log(f"  profile Ec {e:+.3f} [s] (max / mean / min over {comm.size} ranks, calls on rank 0):")
    for k, mx, mn, mi, n in rows:
        log(f"    {k:42s} {mx:8.2f} {mn:8.2f} {mi:8.2f}" + (f"  {n}" if n else ""))
    return {k: dict(max=mx, mean=mn, min=mi, calls=n) for k, mx, mn, mi, n in rows}


def main(argv=None):
    from ..mlevel import start
    a = parse(argv)
    run(a, start(a.dist, a.gpu))


if __name__ == "__main__":
    from ..mlevel import guarded
    guarded(main)
