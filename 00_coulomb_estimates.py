"""
00_coulomb_estimates.py -- order-of-magnitude energy of the sulfonate /
polymethine contact, compared with the H-dimer free energy.

Model: two point charges in a uniform dielectric,
    E(r) = 1389.35 * q1 * q2 / (eps * r)        kJ/mol, r in Angstrom
q1 = -1 (sulfonate, charge spread over three O but treated as one point)
q2 = effective positive charge on the polymethine segment the S sits on.
     The +1 of a cyanine is delocalised over both heterocycles and the chain,
     so the share near C19-C21 is a fraction of +1; we scan 0.25-1.
eps: 2-4 (organic / hydrocarbon interior), 10-40 (interfacial or confined
     water), 78 (bulk water at 25 C).
Screening by added salt is ignored here (Debye length ~10 A at 0.1 M, i.e.
larger than r = 5 A, so a ~exp(-r/lambda_D) ~ 0.6 correction at most).

Usage:
    python 00_coulomb_estimates.py
"""
import numpy as np
from common import COULOMB_KJ, RT_298_KJ

r = 5.0
eps_list = [4, 10, 20, 40, 78]
q_list = [1.0, 0.5, 0.25]
print(f"|E| at r = {r} A, kJ/mol   (RT at 298 K = {RT_298_KJ:.2f} kJ/mol)")
print("  q_eff \\ eps " + "".join(f"{e:>8d}" for e in eps_list))
for q in q_list:
    print(f"    {q:4.2f}     " + "".join(f"{COULOMB_KJ * q / (e * r):8.1f}" for e in eps_list))

# what combination gives ~1 kcal/mol (4.2 kJ/mol)?
target = 4.184
print(f"\nq_eff/eps needed for {target} kJ/mol at {r} A: {target * r / COULOMB_KJ:.4f}")
for q in q_list:
    print(f"   q_eff = {q:4.2f}  ->  eps = {COULOMB_KJ * q / (target * r):5.1f}")

# Bjerrum length: distance at which two unit charges interact with kT
for e in (78.4, 40, 20):
    print(f"Bjerrum length, eps = {e:5.1f}: {COULOMB_KJ / (e * RT_298_KJ):5.1f} A")

# Debye length for a 1:1 salt in water at 298 K: 3.04 A / sqrt(I [M])
for I in (0.01, 0.1, 0.5):
    print(f"Debye length, I = {I:4.2f} M: {3.04 / np.sqrt(I):5.1f} A")

# comparison: H-dimer free energies (Deshmukh et al. JPCL 2020)
dG1 = {"Cy3-Et (fit, Deshmukh 2020)": -24.8, "THIATS (Takahashi 2005, cited there)": -25.9}
print("\nMonomer -> H-dimer standard free energy, per dimer:")
for k, v in dG1.items():
    print(f"   {k:40s} {v:6.1f} kJ/mol   ratio to 4.2 kJ/mol: {abs(v) / target:4.1f}")
