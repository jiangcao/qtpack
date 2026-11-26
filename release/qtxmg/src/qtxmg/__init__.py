"""qtxmg: open-boundary Schroedinger (QTBM) transport with a density-matrix mode-space hierarchy as the coarse levels of a
multigrid preconditioner in flexible GMRES, on one GPU.

    single      the solver (python -m qtxmg, or the qtxmg command)
    beyn        lead self-energy and injection from the Bloch modes of the periodized lead (Beyn)
    gpu         numpy / cupy helpers used by beyn
    prep        input sets: prep.inputs (read / write), prep.quatrex (QuaTrEx device folder -> input set)
"""
__version__ = "0.1.0"
