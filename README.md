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
    .venv/bin/python scripts/run_bundle.py example 2 --limit 2      # two stars, about 3 minutes
    .venv/bin/python scripts/run_bundle.py example                  # all nine, one process per core

The example bundle (`shared/remote/example/`) holds the Gaia DR4 per-visit measurements of nine nearby red dwarfs
with planetary-mass candidates. Results land in `shared/results/arcmageddon_example.csv`. The first star, StKM 1-253,
should come out at about 3 Jupiter masses under both priors.

To fit your own stars, make a folder like `shared/remote/example/`: `ids.txt` (Gaia ids), `stars.csv` (name, G,
parallax in mas, stellar mass in solar masses), `epochs.parquet` (one row per visit with `source_id`,
`obs_time_tcb`, `scan_pos_angle`, `parallax_factor_al`, `centroid_pos_al`, `centroid_pos_error_al`) and
`hgca.parquet` (may be empty).

## Files

- `scripts/arcmageddon.py`: the fitter.
- `scripts/dr4_epochs.py`: reads Gaia DR4 epoch astrometry and reduces it to one measurement per visit.
- `scripts/run_bundle.py`: runs the fitter on a folder of stars, in parallel.

## Status

Research code, as used for the paper it accompanies. It runs and reproduces the paper's numbers; it is not yet a
packaged library. Needs only numpy, pandas and pyarrow.

MIT licence (see `LICENSE`).

This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data Processing and Analysis
Consortium.
