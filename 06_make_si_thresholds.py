"""
06_make_si_thresholds.py -- SI figure: relaxed spacers at each strain threshold.
Rows: closest-reaching lattice-compatible conformer within 2.1 / 4.2 / 6.3 / 8.4 kJ/mol
of the best conformer; columns: C8S2..C8S8. Same view and drawing as panel b of
spacer_relaxed_S2toS8_final_v3 (05_make_figure_v3.py); readouts (S-star distance,
dE, torsions N->S) kept under each structure. Cryo-EM C8S3 spacer (dotted, open circle)
drawn in the C8S3 column only.

Usage (after 02 and 03, same folder):
    python 06_make_si_thresholds.py "path/to/C8S3 LHN IW.pdb"
Output: spacer_relaxed_thresholds_SI_v2.png (300 dpi) and .pdf (v2 2026-12-06: kcal/mol, Nimbus Sans, compound labels)
Requires: numpy, matplotlib.   (JRC request 2026-12-06)
"""
import sys, importlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import (read_pdb, residue, heavy, polymethine_centre, torsion_label,
                    DONOR, ACCEPTOR, OCTYL, RING)
alltrans_chain = importlib.import_module("02_alltrans_extension").alltrans_chain

res = read_pdb(sys.argv[1])
D, A = residue(res, DONOR), residue(res, ACCEPTOR)
tgt = polymethine_centre(A)
NS = np.arange(2, 9)
SC = {n: np.load(f"scan_n{n}.npz") for n in NS}
EK = [2.092, 4.184, 6.276, 8.368]

INK, G2, MAG = "#0b0b0b", "#7d7b74", "#c2185b"
COL = {2: "#e87ba4", 3: "#2a78d6", 4: "#eb6834", 5: "#1baf7a",
       6: "#eda100", 7: "#6250d6", 8: "#e34948"}
DCHAIN = {"C16", "C17", "C18", "S1", "O1", "O2", "O3"}


def bonds(rr, skip=()):
    ns = [n for n in heavy(rr) if n not in OCTYL and n not in skip]
    out = []
    for i, a in enumerate(ns):
        for b in ns[i + 1:]:
            cut = 1.9 if ("CL" in (a[:2], b[:2]) or a[0] == "S" or b[0] == "S") else 1.65
            if np.linalg.norm(rr[a] - rr[b]) < cut:
                out.append((a, b))
    return out


def best_within(s, e_kj):
    idx = np.where(s["ok"] & (s["dE_kJ"] <= e_kj + 1e-9))[0]
    return idx[np.argmin(s["dS"][idx])]


S3p, S4p = alltrans_chain(D, 3)[-1], alltrans_chain(D, 4)[-1]
e1 = (S3p - tgt) / np.linalg.norm(S3p - tgt)
w = S4p - tgt; e2 = w - (w @ e1) * e1; e2 /= np.linalg.norm(e2)
B = np.array([e1, e2]); pr = lambda p: (np.asarray(p) - tgt) @ B.T

_all = ([pr(D[x]) for x in heavy(D) if x not in OCTYL and x not in DCHAIN] +
        [pr(A[x]) for x in heavy(A) if x not in OCTYL] + [pr(tgt)])
for n in NS:
    for e in EK:
        s = SC[n]; j = best_within(s, e); _all += list(pr(s["coords"][j][s["seq"][1:]]))
_all = np.array(_all); C0 = (_all.min(0) + _all.max(0)) / 2
HALF = (_all.max(0) - _all.min(0)).max() / 2 + 1.0

plt.rcParams.update({"font.family": "Nimbus Sans", "font.size": 11, "mathtext.fontset": "custom",
                     "mathtext.rm": "Nimbus Sans", "mathtext.bf": "Nimbus Sans:bold"})
CMPD = {2: "2a", 3: "2b", 4: "2c", 5: "2d", 6: "2e", 7: "2f", 8: "2g"}
fig, axs = plt.subplots(len(EK), len(NS), figsize=(14.0, 9.6),
                        gridspec_kw=dict(left=0.06, right=0.995, top=0.95, bottom=0.04,
                                         wspace=0.02, hspace=0.30))
for r, e in enumerate(EK):
    for c, n in enumerate(NS):
        ax = axs[r, c]
        for rr, col, skip in ((A, G2, ()), (D, INK, DCHAIN)):
            for a, b in bonds(rr, skip):
                q = pr(np.array([rr[a], rr[b]])); ax.plot(q[:, 0], q[:, 1], color=col, lw=1.0, zorder=1)
        if n == 3:
            q = pr(np.array([D[x] for x in ("N2", "C16", "C17", "C18", "S1")]))
            ax.plot(q[:, 0], q[:, 1], color=INK, lw=1.0, ls=(0, (1.5, 1.2)), zorder=2)
            ax.scatter(*q[-1], s=14, facecolor="white", edgecolor=INK, lw=0.8, zorder=3)
        s = SC[n]; j = best_within(s, e); X = s["coords"][j]; seq = s["seq"]
        for o in s["O"]:
            qo = pr(X[[int(s["S"]), o]]); ax.plot(qo[:, 0], qo[:, 1], color=COL[n], lw=1.4, zorder=4)
        q = pr(X[seq[1:]]); ax.plot(q[:, 0], q[:, 1], color=COL[n], lw=2.4, zorder=4, solid_capstyle="round")
        ax.scatter(*q[-1], s=36, color=COL[n], edgecolor="white", lw=1.0, zorder=5)
        tq = pr(tgt)
        ax.scatter(*tq, marker="*", s=90, color=MAG, edgecolor="white", lw=0.5, zorder=6)
        ax.plot([q[-1][0], tq[0]], [q[-1][1], tq[1]], color=COL[n], lw=0.9, ls=(0, (2, 2)), zorder=3)
        lb = " ".join(torsion_label(x).replace("-", "−") for x in s["tors"][j][1:])
        ax.text(0.5, -0.01, f"{s['dS'][j]:.1f} Å, ΔE {s['dE_kJ'][j]/4.184:.2f} kcal/mol\n{lb}",
                transform=ax.transAxes, fontsize=9, color=INK, ha="center", va="top")
        ax.set_xlim(C0[0] - HALF, C0[0] + HALF); ax.set_ylim(C0[1] - HALF, C0[1] + HALF)
        ax.set_aspect("equal"); ax.axis("off")
        if r == 0:
            ax.text(0.5, 1.04, f"C8S{n} ($\\mathbf{{{CMPD[n]}}}$)", transform=ax.transAxes, fontsize=13,
                    color=INK, ha="center", va="bottom")
        if c == 0:
            ax.text(-0.08, 0.5, f"≤{e/4.184:g} kcal/mol", transform=ax.transAxes, fontsize=12,
                    color=INK, ha="right", va="center", rotation=90)
fig.savefig("spacer_relaxed_thresholds_SI_v2.png", dpi=300, facecolor="white",
            bbox_inches="tight", pad_inches=0.05)
fig.savefig("spacer_relaxed_thresholds_SI_v2.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
print("wrote spacer_relaxed_thresholds_SI_v2.png/.pdf")
