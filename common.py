"""
common.py -- shared constants and geometry helpers for the C8SX spacer model.

Everything else in this folder imports from here. Nothing in this file does any
work on its own.

Atom names refer to the C8S3 inner-wall model "C8S3 LHN IW.pdb"
(PHENIX real-space refined against EMD-27820; Deshmukh et al. Nat. Chem. 2024).
Each dye is one residue "LIG" with 108 atoms:

    benzimidazole A : N1, N2, C1-C6, C7 (C2 of the imidazole), CL3/CL4 on the benzo ring
    benzimidazole B : N3, N4, C22 (imidazole C2), C23-C28, CL1/CL2
    polymethine     : C7 - C19 - C20 - C21 - C22   (C20 is the meso carbon)
    octyl chains    : C8-C15 (on N1) and C29-C36 (on N4)
    sulfopropyl 1   : N2 - C16 - C17 - C18 - S1(O1,O2,O3)
    sulfopropyl 2   : N3 - C37 - C38 - C39 - S2(O4,O5,O6)

Residues 373-378 form one helical asymmetric unit (ASU); we call them dyes 1-6.
"""
import numpy as np

# ---------------------------------------------------------------- constants
ASU = [373, 374, 375, 376, 377, 378]            # residue numbers of the ASU
DYE = {r: i + 1 for i, r in enumerate(ASU)}      # residue -> dye label 1..6
DONOR, ACCEPTOR = 374, 376                       # dye 2 (S1 donor) -> dye 4 (polymethine)

OCTYL = {f"C{i}" for i in list(range(8, 16)) + list(range(29, 37))}
SULFO1 = ["N2", "C16", "C17", "C18", "S1"]       # spacer that we lengthen
SULFO_ATOMS = {"C16", "C17", "C18", "S1", "O1", "O2", "O3",
               "C37", "C38", "C39", "S2", "O4", "O5", "O6"}
# conjugated chromophore (both heterocycles + polymethine), used for plane fits
RING = ["N1", "N2", "N3", "N4", "C7", "C19", "C20", "C21", "C22",
        "C1", "C2", "C3", "C4", "C5", "C6",
        "C23", "C24", "C25", "C26", "C27", "C28"]
POLYMETHINE_CENTRE = ["C19", "C20", "C21"]       # centroid = the "star" target

KJ_PER_KCAL = 4.184
COULOMB_KJ = 1389.35   # e^2/(4 pi eps0) in kJ mol^-1 Angstrom  (332.06 kcal mol^-1 A)
RT_298_KJ = 8.314462618e-3 * 298.15              # 2.479 kJ/mol


# ---------------------------------------------------------------- I/O
def read_pdb(path):
    """Return {(chain, resnum): {atomname: xyz ndarray}} from ATOM/HETATM records.
    Uses fixed PDB columns, so it works on the PHENIX output without any library."""
    res = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                key = (line[21], int(line[22:26]))
                name = line[12:16].strip()
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                res.setdefault(key, {})[name] = xyz
    return res


def residue(res, resnum, chain=" "):
    return res[(chain, resnum)]


def heavy(r):
    """atom dict without hydrogens"""
    return {n: p for n, p in r.items() if not n.startswith("H")}


def polymethine_centre(r):
    return np.mean([r[n] for n in POLYMETHINE_CENTRE], axis=0)


# ---------------------------------------------------------------- geometry
def dihedral(p0, p1, p2, p3):
    """signed torsion p0-p1-p2-p3 in degrees (IUPAC sign convention)"""
    b0 = p0 - p1
    b1 = (p2 - p1) / np.linalg.norm(p2 - p1)
    b2 = p3 - p2
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    return np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w))


def nerf_place(a, b, c, bond, angle, torsion):
    """Natural-extension reference frame (NeRF; Parsons et al. J. Comput. Chem. 2005).
    Place atom d given a, b, c so that |cd| = bond, angle(b,c,d) = angle (deg) and
    torsion(a,b,c,d) = torsion (deg)."""
    ang, tor = np.radians(angle), np.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d_local = np.array([-bond * np.cos(ang),
                        bond * np.sin(ang) * np.cos(tor),
                        bond * np.sin(ang) * np.sin(tor)])
    return c + d_local[0] * bc + d_local[1] * m + d_local[2] * n


def kabsch(X, Y):
    """Rotation R and translation t minimising |R X + t - Y| (Kabsch, Acta Cryst A 1976).
    X, Y: (N,3). Returns R (3x3), t (3,), rmsd."""
    cx, cy = X.mean(0), Y.mean(0)
    H = (X - cx).T @ (Y - cy)
    U, s, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))          # guard against reflection
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = cy - R @ cx
    rmsd = np.sqrt(((X @ R.T + t - Y) ** 2).sum(1).mean())
    return R, t, rmsd


def tube_frame(res):
    """Tube axis = first principal axis of all dye centroids (the 780-dye model is a
    long cylinder, so the largest-variance direction is the axis). Returns (axis, midpoint)."""
    cent = np.array([np.mean(list(heavy(r).values()), axis=0) for r in res.values()])
    mid = cent.mean(0)
    _, _, vt = np.linalg.svd(cent - mid)
    return vt[0], mid, cent


def torsion_label(deg):
    """t / g+ / g- classification used throughout (|tau| > 120 deg -> trans)"""
    if abs(deg) > 120:
        return "t"
    return "g+" if deg > 0 else "g-"
