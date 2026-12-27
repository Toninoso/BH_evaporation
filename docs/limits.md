# What is left out, and what is uncertain

## Physics

- **Rotating holes, W with charge.** With mass, charge and rotation together the equations do not separate, as far as I know. `charged_w.turning` uses a
  rule (6029). Without mass it misses 3% of the effect of the charge at a_* = 0.5 and up to 24% at 0.9. With mass its error is not known.
- **Charge in the totals.** `spectrum`, `alpha` and `kerr_life` ignore the electric charge. It changes the whole emission by less than 1%.
- **Quarks and gluons between kT = 0.2 and 2 GeV.** Nobody knows how they turn into pions there. The simple change of the particle list at 0.2 GeV
  (5852) is a convention. For photons, the two possible descriptions differ by a factor of about 10 at kT = 0.3 GeV.
- **The mass of the gluon** (0.2 GeV) is a model, not a measured mass.
- **Photons that come from decays** (`decays.py`, `hadrons.py`) are for holes at rest only. The PYTHIA tables start at 1 GeV, below that the shape is a guess, and end
  at 1000 GeV, so holes hotter than about kT = 75 GeV get too few photons (with a warning). The gluon in `hadrons.py` still uses massless waves, cut off at its mass. Radiation of suddenly created charges ignores curved space.
- **Heavy spin 3/2 and spin 2 particles** are hypothetical and not part of any total. With such a spin 2 particle, a hole at rest is unstable for mu < 0.876.
- The hole itself follows classical gravity. Nothing here is valid near the Planck mass.

## What the software does not do

- **C++ covers holes at rest only**, for spin 0 and ½ with mass and spin 1 and 2 without. Everything else (rotation, W and Z, spin 3/2, heavy spin 2, charge) exists
  in Python only, where numba compiles the main loops. There is no physical reason for this, it was just written first.
- **`spectrum` gives only what the hole itself emits.** Photons from decays have their own functions in `decays.py` and `hadrons.py`.
- **`transmission` refuses a charged W around a rotating hole**, because only an approximation exists: `charged_w.turning`.
- There are no functions for limits on the number of black holes in the universe, and no detailed comparison with BlackHawk.
- The package is not on PyPI. It is installed from GitHub.

## Numbers

- **Spin 1 with mass, fast rotation:** for x > 1.1 and small ell (up to 8 for heavy particles) the separation number can be wrong. The hole hardly emits these waves,
  and the sums warn if it could matter. A single call of `transmission` does not warn.
- **Very small masses:** spin 3/2 needs mu >= 0.0125, spin 2 needs mu >= 0.025. The limit without mass is described in the [manual](manual.md).
- **Very close to the threshold** (x - mu < 1e-6 x) a wave may give `nan`.
- **Large energies:** tested up to x of about 20 at rest and 5 with rotation.
- **Rotation:** single waves are tested up to a_* = 0.9999, the lives of holes run from 0.001 to 0.99.
- **`kerr_life`** interpolates in tables. Its totals are good to about 0.03%, W or Z alone to about 1%.

## Checks against papers that are still open

- The values from arXiv:2611.16120 (spin 3/2 with mass), arXiv:2407.09724 and arXiv:2608.04346 (charge of the hole) that we compared with were read from web extracts of
  the papers, not from the papers themselves. The same is true for the equations taken from arXiv:2611.16120, arXiv:2610.40780 and arXiv:1212.2197.
  The equations were tested independently (see the [README](../README.md)), the printed numbers were not looked up again.
- For spin 3/2 without mass, Carr and others (arXiv:0912.5297, eq. 3.5) give f = 0.020 in their units and we get 0.0214. Their other spins agree with ours,
  and a second, independent equation confirms our value. The reason is not known.
- For massless charged particles we find a typical charge of the hole of 3.44, as arXiv:2407.09724 does. The abstract of Page's paper of 1977 gives about 6. Not explained.
- No published emission rate was found for spin 2 with mass.
