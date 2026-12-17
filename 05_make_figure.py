"""
05_make_figure_v3.py -- spacer_relaxed_S2toS8_final_v3 (3 panels). v3 (2026-12-06, JRC):
  panel a: legend text removed, title shortened, dyes 1/3/5 labelled, tube cartoon
  (brick-layer lattice) with the ASU marked and an arrow to the ASU drawing added. Panels b, c unchanged.

  a  the C8S3 ASU seen from outside the tube; dyes 2/4/6 dark, 1/3/5 light;
     the measured pair (dye-2 S1 -> dye-4 polymethine centre) in magenta
  b  for S2..S8, the lattice-compatible conformer that brings S closest to the
     dye-4 polymethine within 4.2 kJ/mol (1 kcal/mol) of the best conformer
  c  closest approach vs spacer length: all-trans (no relaxation) and strain
     budgets 2.1 / 4.2 / 6.3 / 8.4 kJ/mol; cryo-EM C8S3 value as a reference line

Usage (after 02 and 03, same folder):
    python 05_make_figure.py "path/to/C8S3 LHN IW.pdb"
Output: spacer_relaxed_S2toS8_final_v2.png (300 dpi) and .pdf
Requires: numpy, matplotlib.
"""
import sys, importlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse, Arc, Rectangle, Polygon, FancyArrowPatch
from common import (nerf_place, read_pdb, residue, heavy, polymethine_centre, tube_frame, torsion_label,
                    ASU, DONOR, ACCEPTOR, OCTYL, RING)
alltrans_chain = importlib.import_module("02_alltrans_extension").alltrans_chain

res = read_pdb(sys.argv[1])
D, A = residue(res, DONOR), residue(res, ACCEPTOR)
tgt = polymethine_centre(A)
NS = np.arange(2, 9)
SC = {n: np.load(f"scan_n{n}.npz") for n in NS}

INK, INK2, G2, G1 = "#0b0b0b", "#52514e", "#7d7b74", "#d6d4cd"
MAG = "#c2185b"
COL = {2: "#e87ba4", 3: "#2a78d6", 4: "#eb6834", 5: "#1baf7a",
       6: "#eda100", 7: "#6250d6", 8: "#e34948"}
DCHAIN = {"C16", "C17", "C18", "S1", "O1", "O2", "O3"}


def bonds(rr, skip=()):
    """distance-based bond list for drawing (octyls and hydrogens omitted)"""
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


# v3: match the manuscript figures (Helvetica-type sans, boxed axes, inward ticks)
plt.rcParams.update({"font.family": "Nimbus Sans", "font.size": 12,
                     "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
                     "mathtext.bf": "Nimbus Sans:bold",
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.0})
CMPD = {2: "2a", 3: "2b", 4: "2c", 5: "2d", 6: "2e", 7: "2f", 8: "2g"}
LET = dict(fontsize=18, color=INK, va="top", ha="left")
fig = plt.figure(figsize=(12.0, 5.0))
gs = GridSpec(2, 5, figure=fig, width_ratios=[1.9, 1, 1, 1, 1],
              left=0.05, right=0.995, top=0.86, bottom=0.08, wspace=0.0, hspace=0.12)

# ---------------------------------------------------------------- panel a
# projection frame: radial direction (viewing from outside), mean chromophore
# long axis projected into the wall, and their cross product
axis, mid, cent = tube_frame(res)
ac = np.mean([np.mean(list(heavy(residue(res, i)).values()), axis=0) for i in ASU], axis=0)
rad = ac - mid
rad -= (rad @ axis) * axis
rad /= np.linalg.norm(rad)
Ls = []
for i in ASU:
    P = np.array([residue(res, i)[n] for n in RING])
    l = np.linalg.svd(P - P.mean(0))[2][0]
    Ls.append(l if not Ls or l @ Ls[0] > 0 else -l)
L = np.mean(Ls, axis=0); L -= (L @ rad) * rad; L /= np.linalg.norm(L)
B0 = np.array([L, np.cross(rad, L)])
pr0 = lambda p: (np.asarray(p) - ac) @ B0.T

a0 = fig.add_subplot(gs[0, 0])
STY = {374: INK, 376: G2, 378: "#a9a79f"}
for i in ASU:
    rr = residue(res, i)
    col, z = (STY[i], 2) if i in STY else (G1, 1)
    for a, b in bonds(rr):
        q = pr0(np.array([rr[a], rr[b]]))
        a0.plot(q[:, 0], q[:, 1], color=col, lw=1.8 if i in STY else 1.1, zorder=z,
                solid_capstyle="round")
    if i in STY:
        for Sn in ("S1", "S2"):
            a0.scatter(*pr0(rr[Sn]), s=26, color="#eda100", edgecolor=INK, lw=0.5, zorder=5)
        a0.scatter(*pr0(polymethine_centre(rr)), marker="*", s=80, color=STY[i],
                   edgecolor=INK, lw=0.5, zorder=6)
s_, t_ = pr0(D["S1"]), pr0(tgt)
a0.plot([s_[0], t_[0]], [s_[1], t_[1]], color=MAG, lw=2, ls=(0, (2, 1.2)), zorder=7)
a0.scatter(*s_, s=70, color=MAG, edgecolor="white", lw=1.2, zorder=8)
a0.scatter(*t_, marker="*", s=200, color=MAG, edgecolor="white", lw=0.8, zorder=8)
for i, name in ((374, "2"), (376, "4"), (378, "6")):
    P2 = np.array([pr0(residue(res, i)[n]) for n in RING])
    a0.annotate(name, P2[np.argmin(P2[:, 0])], xytext=(-10, 0), textcoords="offset points",
                ha="right", va="center", fontsize=12, fontweight="bold", color=STY[i])
LT = "#a9a79f"                                    # label colour for light dyes
for i, name in ((373, "1"), (375, "3"), (377, "5")):
    P2 = np.array([pr0(residue(res, i)[n]) for n in RING])
    a0.annotate(name, P2[np.argmax(P2[:, 0])], xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=12, fontweight="bold", color=LT)

# tube cartoon (schematic, not to scale) left of the ASU, with the ASU patch marked
allp = np.vstack([pr0(np.array(list(heavy(residue(res, i)).values()))) for i in ASU])
xmin, ymin = allp.min(0); xmax, ymax = allp.max(0)
H = (ymax - ymin) * 0.95; W = H * 0.42; cx = xmin - 9 - W / 2; cy = (ymin + ymax) / 2
y0, y1, ry = cy - H / 2, cy + H / 2, W * 0.16
a0.add_patch(Rectangle((cx - W / 2, y0), W, H, facecolor="#eeede8", edgecolor="none", zorder=0))
a0.plot([cx - W / 2] * 2, [y0, y1], color=INK2, lw=1.1, zorder=1)
a0.plot([cx + W / 2] * 2, [y0, y1], color=INK2, lw=1.1, zorder=1)
a0.add_patch(Arc((cx, y0), W, 2 * ry, theta1=180, theta2=360, edgecolor=INK2, lw=1.1, zorder=1))
a0.add_patch(Ellipse((cx, y1), W, 2 * ry, facecolor="#e2e0d9", edgecolor=INK2, lw=1.1, zorder=1))
# brick-layer lattice of dyes on the front face, foreshortened toward the edges,
# alternate rows offset by half a brick, slight helical tilt; ASU = 6 bricks in magenta
NROW, NCOL, TILT = 13, 7, 0.10 * H                # rows, bricks across the front, rise per half-turn
rh = H / NROW
ASU_CELLS = {(r, c) for r in (5, 6, 7) for c in (2, 3)}
asu_pts = []
_t = np.linspace(-np.pi / 2, np.pi / 2, 60)          # visible front face: between the front
_fx = cx + (W / 2) * np.sin(_t)                      # arcs of the top and bottom ellipses
face = Polygon(np.vstack([np.c_[_fx, y0 - ry * np.cos(_t)],
                          np.c_[_fx[::-1], y1 - ry * np.cos(_t[::-1])]]),
               closed=True, facecolor="none", edgecolor="none", transform=a0.transData)
a0.add_patch(face)
for r in range(-2, NROW + 2):
    off = 0.5 if r % 2 else 0.0
    for c in range(-1, NCOL + 1):
        u0, u1 = (c + off) / NCOL, (c + off + 0.88) / NCOL       # 0..1 across the front
        if u1 <= 0 or u0 >= 1: continue
        u0, u1 = max(u0, 0.0), min(u1, 1.0)
        us = np.linspace(u0, u1, 6)
        xs = cx + (W / 2) * np.sin(np.pi * (us - 0.5))
        yb = y0 + r * rh + TILT * us - ry * np.cos(np.pi * (us - 0.5)) * 0.9
        yt = yb + rh * 0.78
        if yt.max() < y0 - ry or yb.min() > y1: continue
        hit = (r, c) in ASU_CELLS
        poly = np.vstack([np.c_[xs, yb], np.c_[xs[::-1], yt[::-1]]])
        bp = Polygon(poly, closed=True, facecolor=MAG if hit else "#d9d7cf",
                     alpha=0.75 if hit else 1.0, edgecolor="white", lw=0.4,
                     zorder=3 if hit else 1)
        a0.add_patch(bp); bp.set_clip_path(face)
        if hit: asu_pts.append(poly)
asu_pts = np.vstack(asu_pts)
ax_r = asu_pts[:, 0].max(); ay_c = asu_pts[:, 1].mean()
a0.add_patch(FancyArrowPatch((ax_r + 0.6, ay_c), (xmin - 2.5, cy),
                             arrowstyle="-|>", mutation_scale=12, color=MAG, lw=1.4,
                             connectionstyle="arc3,rad=-0.15", zorder=4))
a0.set_xlim(cx - W / 2 - 0.8, xmax + 3.5); a0.set_ylim(min(ymin, y0 - ry) - 1.5, max(ymax, y1 + ry) + 1.5)
a0.set_aspect("equal"); a0.axis("off")

# ---------------------------------------------------------------- panel c
bx = fig.add_subplot(gs[1, 0])
def ideal_alltrans_S(D, n):
    """v3: fully ideal all-trans spacer. Keeps native N2, C16, C17 (ring attachment);
    every spacer torsion from N2-C16-C17-X on is 180 deg; C-C 1.53 A, 112 deg; C-S 1.80 A, 113 deg."""
    p = [D["N2"], D["C16"], D["C17"]]
    for _ in range(n - 2):
        p.append(nerf_place(p[-3], p[-2], p[-1], 1.53, 112.0, 180.0))
    return nerf_place(p[-3], p[-2], p[-1], 1.80, 113.0, 180.0)
yat = [np.linalg.norm(ideal_alltrans_S(D, n) - tgt) for n in NS]
print("ideal all-trans S-star (A):", dict(zip(NS.tolist(), np.round(yat, 2))))
bx.plot(NS, yat, color="#9a9890", lw=1.6, ls=(0, (3, 2)), marker="o", ms=5,
        markerfacecolor="white", markeredgecolor="#9a9890", label="all-trans (no relaxation)")
for e, col, m in [(4.184, "#2a78d6", "o")]:           # v3: other thresholds -> SI (06)
    y = [SC[n]["dS"][best_within(SC[n], e)] for n in NS]
    bx.plot(NS, y, color=col, lw=2.6 if e == 4.184 else 1.6, marker=m, ms=5.5,
            markeredgecolor="white", label="≤1 kcal/mol (b)")
d_exp = np.linalg.norm(D["S1"] - tgt)                 # v3: experimental point, not a line
bx.scatter([3], [d_exp], marker="D", s=95, facecolor="none", edgecolor=INK, lw=1.6, zorder=6,
           label=f"cryo-EM C8S3 ({d_exp:.2f} Å)")
bx.legend(frameon=True, fancybox=False, edgecolor=INK, framealpha=1, fontsize=10, loc="upper left")
bx.set_xticks(NS); bx.set_xticklabels([f"{n}\n$\\mathbf{{{CMPD[n]}}}$" for n in NS]); bx.set_xlim(1.5, 8.5)
bx.set_ylabel("S–polymethine distance (Å)"); bx.set_xlabel("X (C8SX)")
bx.set_title("Closest approach", fontsize=14, color=INK)

# ---------------------------------------------------------------- panel b
# view plane spanned by (all-trans S3 - target) and (all-trans S4 - target)
S3p, S4p = alltrans_chain(D, 3)[-1], alltrans_chain(D, 4)[-1]
e1 = (S3p - tgt) / np.linalg.norm(S3p - tgt)
w = S4p - tgt; e2 = w - (w @ e1) * e1; e2 /= np.linalg.norm(e2)
B = np.array([e1, e2]); pr = lambda p: (np.asarray(p) - tgt) @ B.T
# v3: one shared view window for all sub-panels (dyes fixed, only the tail moves)
_all = ([pr(D[x]) for x in heavy(D) if x not in OCTYL and x not in DCHAIN] +
        [pr(A[x]) for x in heavy(A) if x not in OCTYL] + [pr(tgt)])
for n in NS:
    _s = SC[n]; _j = best_within(_s, 4.184); _all += list(pr(_s["coords"][_j][_s["seq"][1:]]))
_all = np.array(_all); C0 = (_all.min(0) + _all.max(0)) / 2
HALF = (_all.max(0) - _all.min(0)).max() / 2 + 0.25
for k, n in enumerate(NS):
    ax = fig.add_subplot(gs[divmod(k, 4)[0], divmod(k, 4)[1] + 1])
    for rr, col, skip in ((A, G2, ()), (D, INK, DCHAIN)):
        for a, b in bonds(rr, skip):
            q = pr(np.array([rr[a], rr[b]])); ax.plot(q[:, 0], q[:, 1], color=col, lw=1.3, zorder=1)
    if n == 3:                                    # cryo-EM spacer, C8S3 only (v3)
        q = pr(np.array([D[x] for x in ("N2", "C16", "C17", "C18", "S1")]))
        ax.plot(q[:, 0], q[:, 1], color=INK, lw=1.3, ls=(0, (1.5, 1.2)), zorder=2)
        ax.scatter(*q[-1], s=24, facecolor="white", edgecolor=INK, lw=1, zorder=3)
    s = SC[n]; j = best_within(s, 4.184); X = s["coords"][j]; seq = s["seq"]
    for o in s["O"]:
        qo = pr(X[[int(s["S"]), o]]); ax.plot(qo[:, 0], qo[:, 1], color=COL[n], lw=1.8, zorder=4)
    q = pr(X[seq[1:]]); ax.plot(q[:, 0], q[:, 1], color=COL[n], lw=3, zorder=4, solid_capstyle="round")
    ax.scatter(*q[-1], s=60, color=COL[n], edgecolor="white", lw=1.4, zorder=5)
    tq = pr(tgt)
    ax.scatter(*tq, marker="*", s=150, color=MAG, edgecolor="white", lw=0.6, zorder=6)
    ax.plot([q[-1][0], tq[0]], [q[-1][1], tq[1]], color=COL[n], lw=1, ls=(0, (2, 2)), zorder=3)
    Pd = np.array([pr(D[x]) for x in RING]); Pa = np.array([pr(A[x]) for x in RING])
    if n == 2: ax.annotate("2", Pd[np.argmin(Pd[:, 1])], xytext=(10, 0), textcoords="offset points",
                ha="left", va="center", fontsize=11, fontweight="bold", color=INK)
    if n == 2: ax.annotate("4", Pa[np.argmin(Pa[:, 0])], xytext=(-8, 0), textcoords="offset points",
                ha="right", va="center", fontsize=11, fontweight="bold", color=G2)
    ax.set_xlim(C0[0] - HALF, C0[0] + HALF); ax.set_ylim(C0[1] - HALF, C0[1] + HALF)
    ax.set_aspect("equal"); ax.axis("off")
    for _c in ax.get_children():                  # v3: nothing clipped at the tight window
        _c.set_clip_on(False)
    ax.text(0.0, 1.0, f"C8S{n} ($\\mathbf{{{CMPD[n]}}}$)", transform=ax.transAxes, fontsize=13,
            color=INK, ha="left", va="bottom", zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))
    BAX = globals().get("BAX", []) + [ax]
    if n == 2:
        AXB = ax
    AXL = ax if n == 5 else globals().get("AXL")

# v3: centre the 3 bottom sub-panels under the 4 top ones (shift half a column)
_p1, _p2 = BAX[0].get_position(), BAX[1].get_position()
_half = (_p2.x0 - _p1.x0) / 2
for _ax in BAX[4:]:
    _p = _ax.get_position(); _ax.set_position([_p.x0 + _half, _p.y0, _p.width, _p.height])
fig.text((AXB.get_position().x0 + AXL.get_position().x1) / 2, 0.985,
         "Relaxed spacers within 1 kcal/mol", fontsize=14, color=INK, va="top", ha="center")
_pa = a0.get_position()
fig.text(_pa.x0 + _pa.width / 2, 0.985, "C8S3 asymmetric unit", fontsize=14, color=INK, va="top", ha="center")
fig.text(0.0, 0.995, "a", **LET)
fig.text(AXB.get_position().x0 - 0.01, 0.995, "b", **LET)
_pc = bx.get_position()
fig.text(0.0, _pc.y1 + 0.06, "c", **LET)
fig.savefig("spacer_relaxed_S2toS8_final_v3.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.05)
fig.savefig("spacer_relaxed_S2toS8_final_v3.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
print("wrote spacer_relaxed_S2toS8_final_v3.png/.pdf")
