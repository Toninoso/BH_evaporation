# BH_evaporation

Black holes emit particles (Hawking radiation). This Python package calculates how much: for holes with and without rotation, and for particles
of spin 0, ½, 1, 3/2 and 2, with their mass and, for spin 0 to 1, their electric charge. It solves the wave equation for every wave instead of reading a table.

You get

- the **transmission** Γ (greybody factor) of a single wave,
- the **spectrum**: particles per second and GeV that leave a hole of given mass and rotation,
- the total power, the loss of rotation and the **lifetime** of a hole.

## Installation

You need Python 3.11 or newer. The same commands work in Windows, in Linux (also inside Windows with WSL2) and on a Mac.

```
python -m pip install https://github.com/Toninoso/BH_evaporation/archive/refs/heads/main.zip
```

On Windows, `py` may be the right word instead of `python`. In Ubuntu or WSL2, make a virtual environment first:

```
python3 -m venv bh && source bh/bin/activate
```

A C++ compiler is not needed. If `g++` is there, sums over many waves run faster.

The first call of every solver takes some seconds up to a minute, because it is compiled for your computer. After that it is fast.

## First example

```python
import BH_evaporation as bh

bh.transmission(1, 0.4)                              # photon, energy r_s E/(hbar c) = 0.4, lowest wave: 0.1300
bh.transmission(1, 0.4, spin_a=0.9, m=1)             # rotating hole: -0.0077, the wave comes back stronger than it went in
bh.transmission(0.5, 0.5, mu=0.3)                    # spin 1/2 with mass: 0.6808
bh.spectrum("electron", 1e10, [1, 5, 10])            # electrons and positrons per second and GeV, hole of 1e10 kg, at 1, 5 and 10 GeV
bh.spectrum("Z", 1e8, 200, spin_a=0.5)               # Z particles at 200 GeV from a rotating hole of 1e8 kg

from BH_evaporation import evaporation, kerr_life
M, seconds = evaporation.lifetimes(evaporation.alpha_realistic, 1e10)    # lifetimes for all masses up to 1e10 kg
mass, turn, seconds = kerr_life.life(1e10, 0.9)                          # follow a rotating hole to its end
```

[examples/first_example.py](examples/first_example.py) prints a small table and draws the spectra of three particles.

## The two main functions

**`transmission(spin, x, mu=0, spin_a=0, ell=None, m=None, wave=None, q=0)`**

| | |
|---|---|
| `spin` | 0, 0.5, 1, 1.5 or 2 |
| `x` | energy: r_s E/(ħc), where r_s = 2GM/c² is the Schwarzschild radius. An array is allowed |
| `mu` | mass of the particle: r_s m c/ħ, smaller than `x` |
| `spin_a` | rotation of the hole a_*, from 0 to just below 1 |
| `ell`, `m` | angular momentum of the wave and its part along the axis |
| `wave` | which one, where the mass gives several waves: `"+"`/`"-"` for spin ½, `"odd"`/`"even"`/`"long"` for spin 1, a number for spin 3/2 and 2 |
| `q` | charge of the particle × charge of the hole / 137.036 |

Γ is negative when the hole amplifies the wave (superradiance).

**`spectrum(particle, M, E, spin_a=0)`** uses kilograms and GeV. `particle` is a name from `bh.particles()` or your own
`(spin, number of states, rest energy in GeV)`. All spin states, colours and antiparticles are added up.

`help(bh.transmission)` shows all details. The [manual](docs/manual.md) describes the modules behind these functions, among them solvers with any number of digits and photons from decays.

## How far can you trust it?

Every fast solver was compared with a second one that uses 18 to 40 digits, by another route wherever possible:

| | largest relative error of Γ found |
|---|---|
| hole at rest, spin 0, ½, 1, 2 | 4e-10 |
| rotating hole, no mass, up to a_* = 0.9999 | 2e-9 |
| spin 0 and ½ with mass, rotating | 2e-12 |
| spin 1 with mass (W, Z), rotating | 4e-14 (*) |
| spin 3/2 with mass, rotating | 4e-12 (*) |
| spin 2 with mass, rotating | 2e-10 (*) |
| charged spin 0 and ½ | 4e-13 |

(*) Both solvers use the same separation numbers there. Those were tested by the limits without rotation and without mass.

Against published results:

- Page 1976: power of a hole at rest, 2.011e-4 ħc⁶/(GM)² for neutrinos, photons and gravitons
- arXiv:2607.18395: largest amplification of spin 1 with mass, six values, to all printed digits
- arXiv:2611.16120: emission of spin 3/2 with mass at a_* = 0, 0.6 and 0.9, within 0.04%
- arXiv:1304.6725: equations for spin 2 with mass at rest, derived in a different way, 2e-6 or better
- arXiv:2407.09724: typical charge of a hole, 3.44 and 2.42

`python -m BH_evaporation.selftest` repeats the numerical tests on your computer in a few minutes.
**[What is left out, and what is uncertain](docs/limits.md)** is worth reading before you use the numbers for anything serious.

## Where the equations come from

[docs/equations.md](docs/equations.md) lists the equations with the numbers used in the comments of the code. The main sources:

- Regge and Wheeler 1957, Teukolsky 1973, Teukolsky and Press 1974: massless waves around holes at rest and rotating holes
- Page 1976 and 1977: emission rates, loss of mass and rotation, charge
- Chandrasekhar 1976, Page 1976: spin ½ with mass around rotating holes
- Frolov, Krtouš, Kubizňák and Santos 2018: spin 1 with mass
- arXiv:2611.16120 (spin 3/2 with mass) and arXiv:2610.40780 (spin 2 with mass)
- Herdeiro, Sampaio and Wang, arXiv:1212.2197: spin 1 with mass and charge
- Kuno and Okada 2001, Knipp and Uhlenbeck 1936: photons from muons and from created charges
- [PYTHIA 8](https://pythia.org): photons from quarks and gluons (`data/pythia_photons.npz` was made with it)

Some modes repeat the approximations of [BlackHawk](https://blackhawk.hepforge.org) (Arbey and Auffinger) for comparison. This package contains no code and no files from BlackHawk.

## How it was made

The project was directed by its author, who ran and checked every step in notebooks. The code, the derivations marked "my own" in the list of equations, and
the texts were written by Claude, an AI model by Anthropic. It has not been reviewed by a physicist or published in a journal. Please report mistakes as an issue.

## Licence

[MIT](LICENSE): use it, change it and pass it on, without any warranty.
