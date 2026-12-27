"""What does a black hole of 10^10 kg emit? The spectrum with and without rotation. Runs in about a minute, most of it for compiling at the first start."""
import numpy as np

import BH_evaporation as bh
from BH_evaporation.physical import temperature

M = 1e10                                                   # kg
print(f"A hole of {M:.0e} kg without rotation has the temperature kT = {temperature(M):.3f} GeV.\n")

print("One wave: a photon with ell = 1 and energy r_s E/(hbar c) = 0.4")
print(f"  hole at rest:              {bh.transmission(1, 0.4):.6f} of the wave passes the barrier")
print(f"  a_* = 0.9, with the hole:  {bh.transmission(1, 0.4, spin_a=0.9, m=1):.6f}  (negative: the wave comes back stronger)")
print(f"  a_* = 0.9, against it:     {bh.transmission(1, 0.4, spin_a=0.9, m=-1):.6f}\n")

E = np.geomspace(0.2, 20, 60)                              # GeV
names, turns = ("photon", "graviton", "electron", "Higgs"), (0, 0.9)
rates = {(name, a): bh.spectrum(name, M, E, a) for name in names for a in turns}
print("Particles per second and per GeV at 5 GeV")
print("             a_* = 0      a_* = 0.9")
for name in names:
    print(f"  {name:9s}" + "".join(f"{np.interp(5, E, rates[name, a]):12.3e}" for a in turns))
print("  (no Higgs: its mass of 125 GeV is more than 100 times the temperature)")

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("\nInstall matplotlib to see the picture as well.")
else:
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for name, colour in zip(names[:3], ("#2a78d6", "#eb6834", "#1baf7a")):
        for a, style in zip(turns, ("-", "--")):
            ax.loglog(E, rates[name, a], color=colour, ls=style, lw=2, label=f"{name}, $a_*$ = {a}")
    ax.set(xlabel="energy (GeV)", ylabel="particles per second and GeV", title=f"Hawking radiation of a hole of {M:.0e} kg", ylim=(1e15, None))
    ax.legend(frameon=False)
    fig.savefig("first_example.png", dpi=150)
    print("\nSaved the picture first_example.png")
    plt.show()
