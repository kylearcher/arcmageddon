# arcmageddon

A fitter for astrometric arcs: stars whose paths across the sky curve, but whose companion's orbit is longer than
the data. Built for Gaia DR4 epoch astrometry, where 5.5 years of measurements often cover only part of an orbit.
The name is a nod to [epochalypse](https://github.com/dyahalomi/epochalypse), whose tools do the searching that
comes before this.

## What it does

Ordinary orbit fitters look for a period and explore around it. An arc has no period to find. arcmageddon asks a
different question: given the arc, which orbits are allowed, and what do they have in common?

- It draws about 200,000 trial orbit shapes (period, eccentricity, phase).
- For each shape, everything else (the star's position, parallax and proper motion, and the orbit's size and
  orientation) is a linear problem, solved exactly and integrated exactly. There is no optimiser and no chain.
- Each trial orbit is re-weighted to random orientations and to a prior on mass and period. Two priors are always
  run: a flat one, and a rough census of real companions.
- Other measurements can be folded in: Hipparcos-Gaia proper motions, radial velocities, and the fact that Gaia does
  not list a second star.

Output per star: ranges for the companion's mass, period, separation, eccentricity and inclination; the probability
that it is of planetary mass, a brown dwarf or a star; and where it should be on the sky now.

## What it can and cannot tell you

Tested on stars and synthetic companions with known answers:

- **It does not measure the period** when the orbit is longer than about 1.5 times the data. Orbits with periods a
  factor of ten apart can fit the same arc.
- **It does measure the mass that goes with each period**, to within a factor of two for 86% of synthetic companions.
- **The probability of planetary mass is reliable above 90% and below 10%**, and carries no information in between.
- A fit carried by fewer than 300 effective trial orbits is unstable; do not quote it.
- One companion only, assumed dark. A second source of acceleration (a wide companion star, another planet) is the
  main way it goes wrong.

## Try it

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python scripts/run_bundle.py example 2 --limit 2      # two stars, about a minute
    .venv/bin/python scripts/run_bundle.py example                  # all ten, one process per core

The example bundle (`shared/remote/example/`) holds the Gaia DR4 per-visit measurements of ten nearby red dwarfs
with planetary-mass candidates. Results land in `shared/results/arcmageddon_example.csv`. The first star, StKM 1-253,
should come out at about 3 Jupiter masses under both priors.

To fit your own stars, make a folder like `shared/remote/example/`: `ids.txt` (Gaia ids), `stars.csv` (name, G,
parallax in mas, stellar mass in solar masses), `epochs.parquet` (one row per visit with `source_id`,
`obs_time_tcb`, `scan_pos_angle`, `parallax_factor_al`, `centroid_pos_al`, `centroid_pos_error_al`) and
`hgca.parquet` (may be empty).

## Results table

`results/arcs_table.csv` is the per-star table that accompanies the paper: one row for each of the 210 red dwarfs
within 150 light-years whose arc has a clear, stable fit and whose most probable companion is below stellar mass.
The 25 planetary-mass candidates are marked (`planetary_mass_candidate`), as are the ten that pass the tests against
noise (`one_of_the_ten`); the table is sorted with those first.

- **Star:** `gaia_dr4_id`, `name`, `G_mag`, `distance_ly`.
- **Fit:** `search_class` (long orbit or acceleration), the likeliest class, the median mass and the probability of
  planetary mass under each prior, and the range of mass and period over the periods that fit. Masses are in Jupiter
  masses and assume a dark companion; the mass range is capped at 2 solar masses (2,095 Jupiter masses), the heaviest
  companion the fit allows. Stars with no common name are listed by their Gaia DR4 number.
- **Signs of a companion star:** a catalogued companion within 300 au, excess brightness for the star's colour (in
  G and Ks), a close neighbour without a parallax.
- **Other lists:** whether the star is on Gaia DR4's acceleration list, and its companion probability in the pilot
  DR4 table of the Hipparcos-Gaia survey team where it appears there.
- **Tests:** the curvature score, the strongest of 2,000 noise-only copies, the weakest subset, the swing in the
  acceleration's direction, and whether the star passes each form of the tests.
- **Candidates only:** image-quality numbers from Gaia DR3; whether an equal-mass twin is the only companion star
  that fits, with the twin's expected separation and velocity semi-amplitude; and, for the ten, the share of the fit
  that a twin takes under the census prior and with twins four times commoner.

## Files

- `scripts/arcmageddon.py`: the fitter.
- `scripts/dr4_epochs.py`: reads Gaia DR4 epoch astrometry and reduces it to one measurement per visit.
- `scripts/run_bundle.py`: runs the fitter on a folder of stars, in parallel.
- `results/arcs_table.csv`: the per-star results (above).

## Status

Research code, as used for the paper it accompanies. `run_bundle.py` is the supported way to run it and reproduces the
paper's fits for the ten example stars; the other columns of the results table (the tests against noise, the checks on
image quality and on twin stars) come from analysis code that is not in this repository. It is not yet a packaged
library: the fitter's own command line expects local tables that are not included. Needs only numpy, pandas and pyarrow.

MIT licence (see `LICENSE`).

## Data and credit

The example measurements are Gaia DR4 epoch astrometry, reduced to one measurement per visit following Yahalomi et al.
(the epochalypse papers), with two small corrections described in the paper. `hgca.parquet` holds one row of the
Hipparcos-Gaia Catalog of Accelerations (Brandt 2021, ApJS 254, 42).

This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia),
processed by the Gaia Data Processing and Analysis Consortium (DPAC,
https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions,
in particular the institutions participating in the Gaia Multilateral Agreement.

If you use this code or the table, please cite the accompanying paper (reference to be added on release).
