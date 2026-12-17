"""
04_summarize_scan.py -- turn scan_n{n}.npz into the two tables used in the text.

Table 1  closest S-to-polymethine distance reachable within a strain budget
         (2.1, 4.2, 6.3, 8.4 kJ/mol = 0.5, 1, 1.5, 2 kcal/mol), with the dE and
         torsion string of the conformer that achieves it.
Table 2  "strain to reach": the smallest dE that gets S within 5.0 / 5.5 / 6.0 A.
Also: the unstrained (dE = 0) conformer for each n.

Usage (after 03_systematic_scan.py, in the same folder):
    python 04_summarize_scan.py
"""
import numpy as np
from common import torsion_label

CUTOFFS_KJ = [2.092, 4.184, 6.276, 8.368]
REACH_A = [5.0, 5.5, 6.0]
NS = range(2, 9)
S = {n: np.load(f"scan_n{n}.npz") for n in NS}


def label(tors):
    # skip the ring-N-C1-C2 torsion; list N-C1-C2-C3 ... C(n-1)-Cn-S
    return " ".join(torsion_label(x) for x in tors[1:])


print("Unstrained (dE = 0) lattice-compatible conformer:")
for n in NS:
    s = S[n]
    i = np.where(s["ok"] & (s["dE_kJ"] == 0))[0][0]
    print(f"  S{n}: S-star {s['dS'][i]:.2f} A, ring-N-C1-C2 {s['tors'][i][0]:.0f} deg, [{label(s['tors'][i])}]")

print("\nTable 1. Closest S-star distance (A) within strain budget; (dE kJ/mol) [torsions]")
for e in CUTOFFS_KJ:
    print(f" <= {e:.1f} kJ/mol")
    for n in NS:
        s = S[n]
        idx = np.where(s["ok"] & (s["dE_kJ"] <= e + 1e-9))[0]
        j = idx[np.argmin(s["dS"][idx])]
        print(f"    S{n}: {s['dS'][j]:5.2f}  ({s['dE_kJ'][j]:4.1f})  [{label(s['tors'][j])}]")

print("\nTable 2. Minimum strain (kJ/mol) to bring S within d of the dye-4 polymethine")
print("  d (A) " + "".join(f"   S{n} " for n in NS))
for d in REACH_A:
    row = []
    for n in NS:
        s = S[n]
        m = s["ok"] & (s["dS"] <= d)
        row.append(f"{s['dE_kJ'][m].min():5.1f}" if m.any() else "    -")
    print(f"  {d:4.1f}  " + "  ".join(row))
