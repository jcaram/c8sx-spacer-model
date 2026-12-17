"""
03_systematic_scan.py -- systematic torsion scan of a (CH2)n-SO3- spacer grown
from dye 2's benzimidazolium, in the fixed C8S3 lattice.

What is modelled
  Fragment: 5,6-dichloro-1,2-dimethylbenzimidazolium-N3-(CH2)n-SO3-
    (N-methyl stands in for the octyl, C2-methyl for the first polymethine carbon)
  Its heterocycle + N-methyl + C2-methyl + first spacer carbon are placed exactly
  on the cryo-EM coordinates of dye 2 (residue 374) and held there.
  Everything else in the tube is a rigid steric environment.

Procedure for each n = 2..8
  1. Embed the fragment with RDKit ETKDG, the core mapped onto the cryo-EM atoms
     (coordMap), then Kabsch-superpose the core exactly.
  2. Enumerate torsions: ring-N-C1-C2 in {65, -65, 110, -110, 180} (the cryo-EM
     value is ~+65) x every chain torsion N-C1-C2-C3 ... C(n-1)-Cn-S in
     {180 (t), +60 (g+), -60 (g-)}.  5 * 3^(n-1) starting geometries.
  3. Minimise each with MMFF94 (RDKit) with the electrostatic term switched OFF,
     core atoms restrained (flat-bottom 0.05 A, 100 kcal/mol/A^2) to the cryo-EM
     positions. MMFF94 then contains bond, angle, stretch-bend, out-of-plane,
     torsion and van der Waals terms of the fragment only.
     -> the energy is intramolecular strain of the spacer, nothing else.
  4. Lattice filter: a conformer is "lattice-compatible" if every heavy atom of
     the spacer (C1..Cn, S, O) is >= 3.0 A from every heavy atom of the
     environment = all other dyes' chromophores and octyls within 22 A, with all
     sulfoalkyl chains removed (their positions would change with n) and dye 2's
     own core removed.
  5. dE = E - E(min over lattice-compatible conformers); stored in kJ/mol.
     dS = distance from S to the centroid of C19/C20/C21 of dye 4 (residue 376).

Why electrostatics are off: MMFF charges on an isolated zwitterion in vacuum
would pull the sulfonate onto its own benzimidazolium (an intramolecular ion
pair ~ hundreds of kJ/mol in vacuum), which is an artefact of having no
solvent and no neighbours. The scan therefore only asks: how much internal
strain does it cost a given spacer to put its S at a given place?

Usage:
    python 03_systematic_scan.py "path/to/C8S3 LHN IW.pdb"            # n = 2..8
    python 03_systematic_scan.py "path/to/C8S3 LHN IW.pdb" 3 5        # n = 3..5 only
Output: scan_n{n}.npz for each n. Run time on a laptop core: n<=5 < 1 min,
n=6 ~1 min, n=7 ~2.5 min, n=8 ~7 min (10,935 minimisations).
Requires: rdkit (tested 2026.09), numpy.
"""
import sys, time, itertools
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from rdkit.Chem import rdForceFieldHelpers as FFH
from rdkit.Chem import rdMolTransforms as T
from common import (read_pdb, residue, polymethine_centre, kabsch, DONOR, ACCEPTOR,
                    SULFO_ATOMS, KJ_PER_KCAL)

T0_SET = [65, -65, 110, -110, 180]      # ring-N-C1-C2 starting values (deg)
T_SET = [180, 60, -60]                  # t, g+, g-
CLASH = 3.0                             # A, heavy-atom lattice clash cutoff
ENV_RADIUS = 22.0                       # A, environment kept around dye 2's N2

pdb = sys.argv[1]
n_lo, n_hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (2, 8)
res = read_pdb(pdb)
D, A = residue(res, DONOR), residue(res, ACCEPTOR)
tgt = polymethine_centre(A)

# ---------------------------------------------------------------- environment
# cryo-EM atom names of dye 2's core that the fragment replaces
CORE = {"N1", "N2", "C7", "C1", "C2", "C3", "C4", "C5", "C6", "CL3", "CL4", "C8", "C19"}
env = np.array([p for k, r in res.items() for nm, p in r.items()
                if not nm.startswith("H") and nm not in SULFO_ATOMS
                and not (k == (" ", DONOR) and nm in CORE)
                and np.linalg.norm(p - D["N2"]) < ENV_RADIUS])

# ---------------------------------------------------------------- core template
# Build a heavy-atom graph of dye 2's core from the cryo-EM coordinates so that a
# SMARTS match gives a one-to-one map between fragment atoms and cryo-EM atoms.
core_names = ["C19", "C7", "N1", "C8", "C3", "C4", "C5", "CL4", "C6", "CL3",
              "C1", "C2", "N2", "C16"]
P = [D[n] for n in core_names]
rw = Chem.RWMol()
for nm in core_names:
    rw.AddAtom(Chem.Atom(17 if nm.startswith("CL") else 7 if nm.startswith("N") else 6))
for i in range(len(P)):
    for j in range(i + 1, len(P)):
        cut = 1.9 if "CL" in (core_names[i][:2], core_names[j][:2]) else 1.65
        if np.linalg.norm(P[i] - P[j]) < cut:
            rw.AddBond(i, j, Chem.BondType.SINGLE)
template = rw.GetMol()
# C2-methyl ~ imidazole C2 ~ N(-CH3) ~ benzo ring with two Cl ~ N ~ first CH2
CORE_SMARTS = Chem.MolFromSmarts(
    "[#6]~[#6]1~[#7](~[#6])~[#6]2~[#6]~[#6](~[Cl])~[#6](~[Cl])~[#6]~[#6]2~[#7]~1~[#6]")
tmatch = template.GetSubstructMatch(CORE_SMARTS)
assert tmatch, "core SMARTS did not match the cryo-EM template"

for n in range(n_lo, n_hi + 1):
    t_start = time.time()
    smi = "Cc1n(C)c2cc(Cl)c(Cl)cc2[n+]1" + "C" * n + "S(=O)(=O)[O-]"
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    fmatch = mol.GetSubstructMatch(CORE_SMARTS)
    assert fmatch

    # 1. embed with the core on the cryo-EM coordinates, then superpose exactly
    cmap = {fa: Point3D(*P[ta]) for fa, ta in zip(fmatch, tmatch)}
    assert AllChem.EmbedMolecule(mol, coordMap=cmap, randomSeed=11, useRandomCoords=True) == 0
    conf = mol.GetConformer()
    Xall = conf.GetPositions()
    R, t, _ = kabsch(Xall[list(fmatch)], np.array([P[ta] for ta in tmatch]))
    for i, p in enumerate(Xall @ R.T + t):
        conf.SetAtomPosition(i, Point3D(*p))
    base = Chem.Conformer(conf)

    # torsion atom sequence: imidazole C2, N, C1 ... Cn, S
    chain = mol.GetSubstructMatch(Chem.MolFromSmarts("[#7+]" + "-[CH2]" * n + "-[#16]"))
    assert chain[0] == fmatch[-2] and chain[1] == fmatch[-1]
    seq = [fmatch[1]] + list(chain)
    S_idx = chain[-1]
    spacer_heavy = [a.GetIdx() for a in mol.GetAtoms()
                    if a.GetAtomicNum() > 1 and a.GetIdx() not in set(fmatch[:-1])]

    props = FFH.MMFFGetMoleculeProperties(mol)
    props.SetMMFFEleTerm(False)                      # strain only, no electrostatics

    E, dS, dmin, tors, coords = [], [], [], [], []
    for combo in itertools.product(T0_SET, *([T_SET] * (n - 1))):
        mol.RemoveAllConformers()
        cid = mol.AddConformer(Chem.Conformer(base), assignId=True)
        cc = mol.GetConformer(cid)
        # 2. set the starting torsions
        for k, ang in enumerate(combo):
            T.SetDihedralDeg(cc, *seq[k:k + 4], float(ang))
        # 3. restrained MMFF94 minimisation
        ff = FFH.MMFFGetMoleculeForceField(mol, props, confId=cid)
        for i in fmatch:
            ff.MMFFAddPositionConstraint(i, 0.05, 100.0)
        ff.Minimize(maxIts=3000)
        Y = cc.GetPositions()
        # 4./5. lattice clash and S-target distance
        E.append(ff.CalcEnergy() * KJ_PER_KCAL)
        dmin.append(np.min(np.linalg.norm(Y[spacer_heavy][:, None] - env[None], axis=2)))
        dS.append(np.linalg.norm(Y[S_idx] - tgt))
        tors.append([T.GetDihedralDeg(cc, *seq[k:k + 4]) for k in range(len(seq) - 3)])
        coords.append(Y.astype(np.float32))

    E, dS, dmin = map(np.array, (E, dS, dmin))
    ok = dmin >= CLASH
    dE = E - E[ok].min()                           # kJ/mol relative to best allowed
    np.savez_compressed(
        f"scan_n{n}.npz", dE_kJ=dE, dS=dS, dmin=dmin, ok=ok, tors=np.array(tors),
        coords=np.array(coords), seq=np.array(seq), S=S_idx,
        O=np.array([a.GetIdx() for a in mol.GetAtomWithIdx(S_idx).GetNeighbors()
                    if a.GetSymbol() == "O"]),
        symbols=np.array([a.GetSymbol() for a in mol.GetAtoms()]),
        bonds=np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]),
        target=tgt)
    print(f"n={n}: {len(E)} starts, {ok.sum()} lattice-compatible, "
          f"{time.time() - t_start:.0f} s", flush=True)
