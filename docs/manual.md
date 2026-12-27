# Manual

The [README](../README.md) shows the two functions that are enough for most work. This page is about the modules behind them.
Numbers in brackets such as (5838) are equations in [equations.md](equations.md).

## The basic solvers, for holes at rest

```python
from BH_evaporation import fast, precise
from BH_evaporation.physical import emission_rate, totals

fast.transmission(0, 0.5, 0.49, 1).Gamma                 # one wave: spin, x, mu, ell
fast.transmission(0.5, [0.2, 0.4], 0.1, 0.5, 1).Gamma    # many waves: any argument except the spin may be an array
precise.transmission(0.5, "0.3", "0.2", 0.5, 1).Gamma    # 40 digits
totals(0.5, 2e11, 0.000511)                              # particles/s and GeV/s for one spin state
```

- `x` = r_s E/(hbar c), `mu` = r_s m c^2/(hbar c), with r_s the Schwarzschild radius.
- `ell` is l for spins 0, 1, 2 and j = 1/2, 3/2, ... for spin 1/2.
- `sign` is +1 or -1 for spin 1/2, where the two waves differ if mu > 0; otherwise leave it at 1.
- Give the precise solver text such as "0.3". The number 0.3 is only accurate to 16 digits.

## Which solver

| | fast | precise |
|---|---|---|
| arithmetic | double precision, compiled | any number of digits |
| worst relative error measured | 3.6e-10 (2,800 random waves) | 5.1e-45 (324 scalar waves) |
| time per wave | about 0.01 ms in bulk, 0.1 ms alone | about 0.02 s to 1 s |

The fast solver estimates its own error and hands a wave to the precise solver when the estimate
exceeds `limit` (1e-8). The estimate is not a bound: it was too small for 16 of 2,800 waves, by up to 21 times.

## C++

`native.transmission(...)` is the C++ solver with the arguments of `fast.transmission(...)`; there `spin` may be an
array too. It compiles itself on first use, and the compiled file goes to your cache folder. Without a compiler the call uses `fast` instead. Pass many waves in one call: one wave per call is no faster than `fast`.

In a C++17 program, `greybody.hpp` and `emission.hpp` in the folder `src/BH_evaporation/cpp` need no other library:

```cpp
#include "emission.hpp"
auto r = greybody::transmission(0.5, 0.3, 0.2, 0.5, +1);   // r.Gamma, r.Reflection, r.error
auto e = greybody::emission(0.5, 2e11, 0.000511);          // e.number, e.power, e.error
```

There is no fallback in C++: do not trust `r.Gamma` unless `r.error < 1e-8`.

```
cd src/BH_evaporation
g++ -std=c++17 -O3 -march=native -fcx-limited-range cpp/test_greybody.cpp -o test_greybody && ./test_greybody data
g++ -std=c++17 -O3 -march=native -fcx-limited-range cpp/emission.cpp -o emission && ./emission 2e11
```

`-march=native` ties the program to the processor it was compiled on. Leave it out for a portable one.

## Total emission and lifetime

```python
from BH_evaporation.evaporation import alpha, alpha_realistic, lifetimes, state_power

alpha(1e10)                        # total power is alpha hbar c^6/(G M)^2, all known particles
alpha_realistic(5e11)              # below kT = 0.2 GeV: pions instead of quarks and gluons
M, tau = lifetimes(alpha, 1e12)    # masses in kg and lifetimes in seconds
state_power(0.5, 2.0)              # one spin state with m c^2/kT = 2
```

The second argument of `alpha` is the rule for the mass. The default `"all"` solves every particle with its mass, the gluon with 16 states (6010).
The others use a shortcut (massless waves, cut off at E = m c^2) and are there for comparisons: `"full"` for the gluon only (at most 0.3% of
the gluons above kT = 0.2 GeV), `"exact"` for W and Z too, `"v3"` and `"v1"` for all particles, as in BlackHawk 3.0 and 1.0.

`lifetimes` splits its integral at kT = 0.2 GeV, where `alpha_realistic` changes the list of particles. For an alpha that jumps elsewhere give `jumps=(kT, ...)` in GeV.

The first call takes longest. With a C++ compiler it needs seconds, without one up to a few minutes.

## Rotating holes

```python
from BH_evaporation import kerr, kerr_precise

kerr.transmission(2, 1.2, 0.9, 2, 2)              # spin, x, a_*, ell, m; negative if the rotation amplifies the wave
kerr.wave_sum(1, [0.3, 0.5], 0.9)                 # (Q, J): sums over all waves for emission and angular momentum
kerr.losses(1, 0.9)                               # Page's f and g for one spin state
kerr.temperature(0.9), kerr.rotation(0.9)         # kT r_s/(hbar c) and the angular velocity in c/r_s
kerr_precise.transmission(2, "1.2", "0.9", 2, 2)  # many digits, by another route
```

Massless particles; for mass see the next part. Tested up to a_* = 0.9999: worst error 1.9e-9 (84 random waves), sums about 2e-9.
`data/kerr_losses.csv` holds f and g at 14 rotations.

## Mass and rotation together

```python
from BH_evaporation import kerr_life, kerr_mass, kerr_precise

kerr_mass.scalar(0.5, 0.3, 0.9, 1, 1)                  # spin 0: x, mu, a_*, ell, m
kerr_mass.spinor(0.5, 0.3, 0.9, 0.5, -0.5, 1)          # spin 1/2: x, mu, a_*, j, m, sign of lambda
kerr_mass.losses(0.5, 0.3, 0.9)                        # f and g of one spin state; "cut" as 4th argument: BlackHawk 3.0's shortcut
kerr_precise.transmission(0, "0.5", "0.9", 1, 1, mu="0.3")
kerr_precise.spinor("0.5", "0.3", "0.9", 0.5, -0.5, 1)

kerr_life.total_losses(1e10, 0.9)                      # f and g of all particles, for a hole of 1e10 kg
mass, turn, seconds = kerr_life.life(5e11, 0.9)        # follow a hole to the end of its life
```

Single waves: worst error 1.5e-12 (82 random waves up to a_* = 0.9999). Losses: about 3e-9, or 1e-5 with `quick=True`.
`kerr_life` interpolates in `data/kerr_mass_losses.csv` (21 masses, 9 rotations, 0.001 <= a_* <= 0.99). Its totals are good to about
0.03% at the three points tested. Losses of one heavy particle alone can be off by several percent there: use `kerr_mass.losses` for those.

## W and Z: spin 1 with mass

```python
from BH_evaporation import kerr_life, kerr_proca, kerr_proca_precise, proca

proca.transmission(2, 0.5, 0.3, 1)                     # hole at rest. kind (0 odd, 1 even, 2 longitudinal), x, mu, ell
proca.powers(0.3)                                      # f of the three kinds, each divided by 3; their sum is one spin state
kerr_proca.transmission(1, 0.5, 0.3, 0.9, 1, 1)        # rotating hole: kind, x, mu, a_*, ell, m
kerr_proca.losses(0.3, 0.9)                            # f and g of one spin state
kerr_proca_precise.transmission(1, 0.5, 0.3, 0.9, 1, 1)

kerr_life.total_losses(1e7, 0.9)                       # f and g of all particles, with W and Z solved
```

Single waves against the precise solver: worst error 4e-13 at rest (120 waves) and 4e-14 with rotation (48 waves up to a_* = 0.9999). With
rotation both solvers use the same separation number nu. That number is tested only by the limits without rotation (1.3e-10) and
without mass (2.8e-11), and by published amplifications.

**Weak spot.** With fast rotation, nu can be wrong for x > 1.1 and small ell (up to 8 for heavy particles). The hole hardly emits these waves.
The sums take Gamma = 1 if such a wave gives no result and its thermal factor is below e^-10. They warn if this could matter.

In the table, W or Z alone is good to about 1%, and the totals to about 0.02% at the four points tested.

## Photons that reach us

```python
import numpy as np
from BH_evaporation import decays, hadrons
from BH_evaporation.physical import temperature

M = temperature(1.0)/0.05                              # mass in kg of a hole with kT = 0.05 GeV
decays.cool_photons(M, np.array([0.01, 0.0675]))       # kT < 0.2 GeV: photons per second per GeV for each source, energies in GeV
parts, error = hadrons.hot_photons(temperature(1.0)/3) # quarks and gluons: the same at the energies hadrons.MIDDLE
hadrons.jet_photons(M, high=5.0)                       # only photons from quarks and gluons with less than 5 GeV
decays.two_photons(E, spectrum, m, highest)            # any particle that decays into two photons, (5926)
decays.sudden_charge(0.5, 0.3, 0.1, decays.MUON)       # radiation of a suddenly created charge, (5933)
```

- **Below kT = 0.2 GeV** use `cool_photons`: direct photons, pions, muons and created charges.
- **Above kT = 2 GeV** use `hot_photons`: PYTHIA's table is used where it is tested, except for less than 10% of the photons.
- **Between 0.2 and 2 GeV nobody knows.** Quarks and pions differ by a factor of about 10 at kT = 0.3 GeV. Calculate both.

`data/pythia_photons.npz` holds 10,000 pairs for each of 11 particles at up to 16 energies from 1 to 1000 GeV. Below 1 GeV the shape is a guess.
Particles above 1000 GeV are left out. They carry 0.0005% of the power in quarks at kT = 50 GeV, 1.7% at 100 GeV, 43% at 200 GeV and 99.8% at 1057 GeV
(a hole of 1e7 kg). So `hot_photons` is not for holes hotter than about 75 GeV, and it gives a warning there. Holes at rest only.
The formula for created charges ignores curved space. A calculation of 2024 for cooler holes found errors up to 11% for soft photons.

## Spin 3/2, spin 2 with mass, the gluon and electric charge

```python
from BH_evaporation import charge, gluon, gravitino, kerr, kerr_gravitino, kerr_life, kerr_massive_graviton

kerr.transmission(1.5, 0.5, 0.9, 1.5, 0.5)             # spin 3/2 without mass: like every other spin
gravitino.transmission(3, 0.5, 0.3, 1.5, 1)            # spin 3/2 with mass, hole at rest: kind (1 or 3), x, mu, j, sign
Gamma, u, nu = kerr_gravitino.transmission(0.5, 0.3, 0.9, 0.5, 6)         # rotating: x, mu, a_*, m, the first 6 waves
Gamma, U, nu = kerr_massive_graviton.transmission(0.5, 0.3, 0.9, 1, 6)    # spin 2 with mass, also for a_* = 0
kerr_gravitino.losses(0.3, 0.5)                        # f and g of one of the four spin states (mean); the same for spin 2 (five states)

charge.spinor(0.5, 0.3, 0.9, 0.5, -0.5, 1, 0.02)       # like kerr_mass.spinor, with q = alpha c Z as last argument; charge.scalar for spin 0
Z, chance, change = charge.balance([(0.5, 2, 0.3, 3)]) # charge of a hole that emits electrons and positrons with mu = 0.3, and what it changes

gluon.power(0.5)                                       # f of all gluons for mc^2/kT = 0.5
```

Each solver has a `_precise` partner. Worst errors measured, up to a_* = 0.9999: spin 3/2 5e-11, with mass 4e-12, spin 2 with mass 2e-10, charge 4e-13.
With rotation and mass both solvers use the same numbers u and nu. These are tested by the equations of the papers and by the limits.

- Use masses mu >= 0.0125 for spin 3/2 and mu >= 0.025 for spin 2. For smaller ones digits are lost. The limit without mass is a sum:
  spin 3/2 becomes 2 states of spin 3/2 and 2 of spin 1/2; spin 2 becomes 2 of spin 2, 2 of spin 1 and 1 of spin 0.
- `balance` uses the mean charge before and after the emission. `own=1` is Page's choice of 1977, which gives a larger effect.
- For mu < 0.876 a hole at rest is not stable if a spin 2 particle with mass exists.

## The W with its electric charge

```python
from BH_evaporation import charge, charged_w

charged_w.transmission(0, 0.5, 0.3, 1, 0.02)           # hole at rest, odd wave: part, x, mu, ell, q = alpha c Z
charged_w.transmission(1, 0.5, 0.3, 1, 0.02)           # the two even waves together (up to 2)
charged_w.light(0.5, 0.9, 1, 1, 0.02)                  # without mass, rotating: x, a_*, ell, m, q
number, energy, turn = charged_w.emission(0.3, 0.5, 0.02)          # mean of the three spin states of W+: mu, a_*, q
Z, chance, change = charge.balance([(0.5, 2, 1e-4, 3), (1, 3, 0.3, 3)])  # a hole that emits electrons and W
```

- At rest: worst error measured 1e-12 against the precise solver.
- Rotating with mass: the rule (6029), exact for q = 0 and for a_* = 0. Without mass it misses 3% of the effect of the charge at a_* = 0.5
  and up to 24% at a_* = 0.9. With mass the error is not known.
- The W is a particle with g = 2, as in the Standard Model.

## Limits of the solvers

See [limits.md](limits.md) for the physics that is left out.

- Waves within a millionth of the threshold (x - mu < 1e-6 x) may give nan.
- Tested for x up to about 20. Other regions need new tests.

## Test and tables

`python -m BH_evaporation.selftest` compares every solver with the stored values. From a copy of the repository, `python -m pytest` runs a
quicker selection, and `python tools/make_tables.py` makes the stored tables again.

## Files

| | |
|---|---|
| `api.py` | `transmission`, `spectrum`, `particles` |
| `equations.py`, `precise.py`, `fast.py`, `native.py` | holes at rest: one equation for all spins, and three solvers for it |
| `sums.py`, `physical.py`, `evaporation.py` | sums over waves; kilograms and GeV; total power and lifetime |
| `kerr.py`, `kerr_mass.py`, `kerr_life.py` | rotating holes: no mass; spin 0 and 1/2 with mass; their lives |
| `proca.py`, `kerr_proca.py`, `gluon.py` | spin 1 with mass |
| `gravitino.py`, `kerr_gravitino.py`, `kerr_massive_graviton.py` | spin 3/2 and 2 with mass |
| `charge.py`, `charged_w.py` | electric charge |
| `decays.py`, `hadrons.py` | photons from decays, and from quarks and gluons (tables made with PYTHIA 8) |
| `*_precise.py` | the partners with many digits, by another route |
| `selftest.py`, `data/` | tests, tables and stored values |
