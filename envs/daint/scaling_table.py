"""Strong-scaling table of the qtxmg runs in a folder (envs/daint/qtxmg_scaling.sbatch: <DEV>_g<GPUs>_<job>.{json,log}).
    python envs/daint/scaling_table.py results_ms/daint/qtxmg_scaling
Per device and GPU count: setup total (log line "setup ... total X s", includes Sigma / OBC) and its parts, sum of the per-energy
times, max iterations, speedup and parallel efficiency of setup, solve and total relative to the smallest GPU count."""
import glob
import json
import os
import re
import sys


def main(folder):
    runs = {}
    for f in glob.glob(os.path.join(folder, "*_g*_*.json")):
        m = re.match(r"(.+)_g(\d+)_(\d+)\.json$", os.path.basename(f))
        dev, g, job = m.group(1), int(m.group(2)), m.group(3)
        d = json.load(open(f))
        log = f[:-5] + ".log"
        tot = None
        if os.path.exists(log):
            for line in open(log):
                t = re.search(r"^setup .*total ([\d.]+) s", line)
                tot = float(t.group(1)) if t else tot
        E = d["E"]
        runs.setdefault(dev, []).append((g, job, tot, d.get("t_setup", {}), E))
    for dev, raw in sorted(runs.items()):
        common = set.intersection(*(set(r[4]) for r in raw))  # runs still going have fewer energies: compare the common ones
        rs = []
        for g, job, tot, ts, E in raw:
            ec = [E[k] for k in common]
            rs.append((g, job, tot, ts, sum(v.get("t_energy", 0) for v in ec),
                       max(max(v["its"] or [0]) for v in ec), all(v.get("converged", True) for v in ec), len(common)))
        rs.sort()
        g0, _, s0, _, v0, _, _, _ = rs[0]
        print(f"\n{dev}: {rs[0][7]} energies; speedup / efficiency vs {g0} GPU(s)")
        print(f"{'GPUs':>4} {'job':>8} {'setup':>7} {'bases':>6} {'solve':>7} {'total':>7} {'its':>4}  "
              f"{'S setup':>7} {'S solve':>7} {'S total':>7} {'eff tot':>7}")
        for g, job, tot, ts, solve, its, conv, _ in rs:
            s = tot or sum(ts.values())
            ss, sv, st = (s0 or 0) / s if s else 0, v0 / solve, ((s0 or 0) + v0) / (s + solve)
            print(f"{g:4d} {job:>8} {s:7.0f} {ts.get('bases', 0):6.0f} {solve:7.0f} {s + solve:7.0f} {its:4d}  "
                  f"{ss:7.2f} {sv:7.2f} {st:7.2f} {st * g0 / g:7.0%}" + ("" if conv else "  NOT CONVERGED"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_ms/daint/qtxmg_scaling")
