"""
02_alltrans_extension.py -- zero-relaxation reference: lengthen or shorten the
cryo-EM sulfopropyl of dye 2 (S1, which sits on dye 4's polymethine) as an
ideal all-trans chain, and report how far the S lands from dye 4's polymethine.

Construction (no force field):
  * keep the real cryo-EM atoms N2, C16, C17, C18 of dye 2
  * n = 2: chain N2-C16-C17, S on C17
    n = 3: the real cryo-EM chain, real S1
    n > 3: add CH2 groups one at a time with NeRF: C-C 1.53 A, C-C-C 112 deg,
           torsion 180 deg
  * S placed on the last carbon: C-S 1.80 A, C-C-S 113 deg, torsion 180 deg
  (bond lengths and angles are standard sp3 values, cf. MMFF94 equilibrium values)

Usage:
    python 02_alltrans_extension.py "path/to/C8S3 LHN IW.pdb"
Output: alltrans.json (chain coordinates for each n) + printed table (instant).
"""
import sys, json
import numpy as np
from common import read_pdb, residue, polymethine_centre, nerf_place, DONOR, ACCEPTOR

CC, CCC = 1.53, 112.0      # C-C bond (A), C-C-C angle (deg)
CS, CCS = 1.80, 113.0      # C-S bond (A), C-C-S angle (deg)


def alltrans_chain(D, n):
    """Return [N, C1..Cn, S] coordinates for an all-trans (CH2)n-S spacer on dye D."""
    model = [D["N2"], D["C16"], D["C17"], D["C18"]]
    C = list(model[1:1 + n]) if n <= 3 else list(model[1:4])
    while len(C) < n:                                   # grow beyond C3
        a, b, c = ([D["N2"]] + C)[-3:]
        C.append(nerf_place(a, b, c, CC, CCC, 180.0))
    seq = [D["N2"]] + C
    S = D["S1"] if n == 3 else nerf_place(seq[-3], seq[-2], seq[-1], CS, CCS, 180.0)
    return np.array(seq + [S])


if __name__ == "__main__":
    res = read_pdb(sys.argv[1])
    D, A = residue(res, DONOR), residue(res, ACCEPTOR)
    tgt = polymethine_centre(A)
    out = {}
    print(" n   S-star (A)   angle(C-S bond, S->star) (deg)")
    for n in range(2, 9):
        ch = alltrans_chain(D, n)
        S = ch[-1]
        v1, v2 = S - ch[-2], tgt - S
        ang = np.degrees(np.arccos(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2)))
        print(f" {n}    {np.linalg.norm(S - tgt):6.2f}        {ang:5.0f}")
        out[n] = ch.tolist()
    json.dump({"chains": out, "target": tgt.tolist()}, open("alltrans.json", "w"))
    # The angle column shows the parity effect directly: in an all-trans chain
    # the terminal C-S bond alternates between two orientations as n changes
    # by one, so the S position walks in a zig-zag along the chain direction.
