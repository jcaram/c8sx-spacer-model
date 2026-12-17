"""
01_asu_geometry.py -- read the C8S3 inner-wall model and report the numbers the
spacer analysis is built on.

  1. helical symmetry check: which residues form the asymmetric unit (ASU), and
     do neighbouring ASU blocks reproduce the deposited symmetry
     (EMD-27820: C5, rise 9.9 A, twist 33.6 deg)?
  2. tube radius and chromophore orientation relative to the tube axis
  3. sulfonate -> polymethine "interlock" distances for every S in the ASU
  4. sulfopropyl torsions across all 780 dyes (is the cryo-EM spacer all-trans?)

Usage:
    python 01_asu_geometry.py "path/to/C8S3 LHN IW.pdb"

Output: printed tables only (about 5 s).
"""
import sys
import numpy as np
from common import (read_pdb, heavy, residue, polymethine_centre, dihedral, kabsch,
                    tube_frame, ASU, DYE, RING)

res = read_pdb(sys.argv[1])
keys = list(res)
print(f"{len(keys)} residues, {len(next(iter(res.values())))} atoms each")

# ------------------------------------------------------------------ 1. symmetry
# Residues are numbered consecutively, 1..780. Superpose the 6-residue block
# 373-378 on every other 6-residue block. A block that superposes with small
# rmsd is a symmetry copy; the screw angle and translation along the screw axis
# are the helical twist and rise relating them.
names = sorted(heavy(res[keys[0]]))
def block(first):
    return np.array([res[(" ", i)][n] for i in range(first, first + 6) for n in names])

X = block(ASU[0])
print("\nSymmetry copies of residues 373-378 (rmsd < 0.5 A):")
print(" first res   rmsd   rotation(deg)   shift along axis(A)")
for first in range(1, len(keys) - 4, 6):
    if first == ASU[0]:
        continue
    R, t, rmsd = kabsch(X, block(first))
    if rmsd > 0.5:
        continue
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    rot = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    shift = t @ w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-6 else 0.0
    if abs(shift) < 12:          # only nearest neighbours, to keep the list short
        print(f"   {first:4d}    {rmsd:5.2f}     {rot:6.1f}          {shift:6.2f}")
# Expected: blocks 367/379 at 72 deg, ~0 A (the C5 operator) and blocks
# 343/763 at ~33.6 deg, ~10 A (the helical step). Rise sign depends on the
# arbitrary direction of the fitted screw axis.

# ------------------------------------------------------------------ 2. radius, orientation
axis, mid, cent = tube_frame(res)
rvec = cent - mid
rvec -= np.outer(rvec @ axis, axis)
rad = np.linalg.norm(rvec, axis=1)
print(f"\nDye-centroid radius: {rad.mean():.2f} +/- {rad.std():.2f} A (all 780 dyes)")

print("\nChromophore orientation (ASU):")
print(" dye  |n.axis|  |n.radial|  long-axis angle to tube axis (deg)")
for r in ASU:
    rr = residue(res, r)
    P = np.array([rr[n] for n in RING])
    _, _, v = np.linalg.svd(P - P.mean(0))
    long_ax, normal = v[0], v[2]            # largest / smallest variance directions
    radial = P.mean(0) - mid
    radial -= (radial @ axis) * axis
    radial /= np.linalg.norm(radial)
    ang = np.degrees(np.arccos(abs(long_ax @ axis)))
    print(f"  {DYE[r]}    {abs(normal @ axis):.2f}      {abs(normal @ radial):.2f}       {ang:5.1f}")
# |n.radial| ~ 0 means the pi-plane contains the radial direction, i.e. the dyes
# stand edge-on to the wall (octyls out, sulfonates in).

# ------------------------------------------------------------------ 3. interlocks
pm = {k: polymethine_centre(r) for k, r in res.items()}
print("\nSulfonate S -> nearest polymethine centre of another dye:")
for r in ASU:
    for S in ("S1", "S2"):
        sp = res[(" ", r)][S]
        d, k = min((np.linalg.norm(sp - pm[k]), k) for k in keys if k[1] != r)
        tag = f"dye {DYE[k[1]]}" if k[1] in DYE else f"res {k[1]}"
        print(f"  dye {DYE[r]} {S} -> {tag:7s}  {d:.2f} A")

# ------------------------------------------------------------------ 4. spacer torsions
tors = {
    "C7-N2-C16-C17":  ("C7", "N2", "C16", "C17"),
    "N2-C16-C17-C18": ("N2", "C16", "C17", "C18"),
    "C16-C17-C18-S1": ("C16", "C17", "C18", "S1"),
    "C22-N3-C37-C38": ("C22", "N3", "C37", "C38"),
    "N3-C37-C38-C39": ("N3", "C37", "C38", "C39"),
    "C37-C38-C39-S2": ("C37", "C38", "C39", "S2"),
}
print("\nSulfopropyl torsions over all 780 dyes:")
print("  torsion            median   min    max   (deg)")
for label, atoms in tors.items():
    vals = np.array([dihedral(*[res[k][a] for a in atoms]) for k in keys])
    print(f"  {label:16s}  {np.median(vals):6.0f} {vals.min():6.0f} {vals.max():6.0f}")
