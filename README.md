# c8sx-spacer-model

Code and data for the spacer-length model in

> Bailey, Williams, Kuang, Liu, Deshmukh, Sletten, Caram. *Electrostatic Interactions Control Extended Morphology of Cyanine J-aggregate Nanotubes*. Submitted to *Chemistry – A European Journal* (2026).

The model asks whether the sulfonate–polymethine "interlock" seen in the cryo-EM structure of C8S3 light-harvesting nanotubes could still form when the sulfoalkyl spacer is shortened or lengthened (C8S2–C8S8), and at what cost in conformational strain. It is described in SI Section 5 of the paper and produces main-text Figure 6, SI Figure S3 and SI Table S1.

**What it is:** a systematic trans/gauche torsion scan of one spacer (dye 2 → dye 4) with MMFF94, inside the C8S3 lattice held fixed at its cryo-EM geometry.
**What it is not:** a free-energy calculation, a solvent model, or a prediction of the lattice each dye actually forms. See "Limitations" below.

## Input structure (not included here)

The C8S3 inner-wall model (PDB format, refined with PHENIX against EMDB map EMD-27820) is published as **Supplementary Data 1** of

> Deshmukh, A. P.; Zheng, W.; Chuang, C.; Bailey, A. D.; Williams, J. A.; Sletten, E. M.; Egelman, E. H.; Caram, J. R. Near-Atomic-Resolution Structure of J-Aggregated Helical Light-Harvesting Nanotubes. *Nat. Chem.* **2024**, 16, 800–808. https://doi.org/10.1038/s41557-023-01432-6

Download it from the article page and pass its path to the scripts below. The map itself is EMD-27820 at the EMDB.

## Install

Python ≥ 3.10.

```
pip install -r requirements.txt
```

RDKit is needed only for the torsion scan (`03`). The figure scripts use the Nimbus Sans font if it is installed and fall back to the Matplotlib default otherwise.

## Reproduce

Run from this folder. Outputs are written here.

```
PDB="path/to/C8S3_inner_wall.pdb"

python 00_coulomb_estimates.py            # energy scale of one interlock (point-charge table)
python 01_asu_geometry.py "$PDB"          # asymmetric unit, symmetry check, interlock distances, native torsions
python 02_alltrans_extension.py "$PDB"    # spacer rebuilt from cryo-EM geometry, writes alltrans.json
python 03_systematic_scan.py "$PDB"       # torsion scan, writes scan_n2.npz ... scan_n8.npz (~7 min)
python 04_summarize_scan.py               # closest approach per strain threshold (SI Table S1)
python 05_make_figure.py "$PDB"           # main-text Figure 6  -> spacer_relaxed_S2toS8_final_v3.png/.pdf
python 06_make_si_thresholds.py "$PDB"    # SI Figure S3        -> spacer_relaxed_thresholds_SI_v2.png/.pdf
```

The scan outputs from the run used in the paper (`scan_n2.npz` … `scan_n8.npz`, `scan_log.txt`) are included, so `04`–`06` can be run without repeating `03`. The figures as submitted are in `figures/`.

## Files

| file | what it does |
|---|---|
| `common.py` | PDB reader, atom-name conventions, ASU = residues 373–378 (dyes 1–6), donor 374 (dye 2) → acceptor 376 (dye 4), NeRF placement, Kabsch fit, trans/gauche labels |
| `00_coulomb_estimates.py` | point-charge energy of one sulfonate–polymethine contact vs dielectric constant and effective charge; Bjerrum and Debye lengths |
| `01_asu_geometry.py` | confirms residues 373–378 are the helical asymmetric unit; tube radius, chromophore orientation, the 12 S→polymethine distances, spacer torsions over all 780 dyes |
| `02_alltrans_extension.py` | spacer of n = 2–8 extended from the cryo-EM C8S3 spacer |
| `03_systematic_scan.py` | 5·3^(n−1) torsion starts → restrained MMFF94 minimization (electrostatics off) → lattice clash filter (3.0 Å) |
| `04_summarize_scan.py` | closest approach within 0.5 / 1 / 1.5 / 2 kcal/mol; minimum strain to reach a given distance |
| `05_make_figure.py` | main-text Figure 6 (ASU, relaxed spacers within 1 kcal/mol, closest approach with ideal all-trans reference and cryo-EM point) |
| `06_make_si_thresholds.py` | SI Figure S3 (relaxed spacers at each threshold) |
| `scan_n*.npz`, `scan_log.txt`, `alltrans.json` | outputs of the scan run used in the paper |

## Method in brief

- Fragment: 5,6-dichloro-1,2-dimethylbenzimidazolium–N3–(CH₂)ₙ–SO₃⁻, n = 2–8, placed on dye 2 by ETKDG embedding with 14 cryo-EM core coordinates, then Kabsch superposition.
- Starts: every trans/gauche combination of the spacer torsions × 5 ring–N–C1–C2 orientations.
- Minimization: MMFF94 (RDKit), up to 3000 steps, core restrained to cryo-EM positions (0.05 Å flat-bottom, 100 kcal mol⁻¹ Å⁻²), **electrostatic term off**.
- Filter: every spacer heavy atom ≥ 3.0 Å from the chromophores and octyl chains of all other dyes within 22 Å (other sulfoalkyl chains removed).
- Reported: strain ΔE relative to the lowest-energy lattice-compatible conformer, and the S → dye-4 polymethine-center distance.

## Limitations

- The lattice is held at the C8S3 geometry, so the scan asks whether C8S3 packing *could* accommodate each spacer's interlock, not which lattice each dye forms.
- No solvent, counter-ions or electrostatics; ΔE is intramolecular strain only.
- Only one sulfonate moves; all others are removed.
- Discrete torsion grid with local minimization; minimum-strain conformers, not populations.
- The relaxed search does not reproduce the native C8S3 contact (5.71 vs 4.89 Å); treat absolute distances as ±0.5 Å and compare spacers at a fixed threshold.

## Determinism

ETKDG uses `randomSeed=11`; the torsion grid and minimizer are deterministic, so a rerun reproduces the tables to within numerical noise. The included scan was run with RDKit 2026.09.2 and NumPy 2.5.3; the figures were made with NumPy 2.2.6 and Matplotlib 3.10.9.

## Citation

See `CITATION.cff`. Please cite the article above and, once archived, the Zenodo DOI of this repository.

## License

MIT (see `LICENSE`).
