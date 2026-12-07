"""Run arcmageddon on a bundle of stars, one process per core.

    python scripts/run_bundle.py example            every star in shared/remote/example, all cores
    python scripts/run_bundle.py example 4 --limit 2

A bundle is a folder under shared/remote/ with ids.txt (Gaia ids), stars.csv (name, G, parallax, star mass),
epochs.parquet (Gaia DR4 per-visit measurements, one row a visit, with source_id) and hgca.parquet (Hipparcos-Gaia
rows, may be empty). This script unpacks it to where the fitter looks (data/, never overwriting), fits each star
under both priors and writes shared/results/arcmageddon_<bundle>.csv. Resumable. Under a minute a star on a recent machine.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
COLS = ["sid", "label", "g", "parallax_mas", "mstar_msun"]


def prepare(tag):
    """Put the packed files where the fitter reads them. Existing files are left alone."""
    src = REPO / "shared/remote" / tag
    ep_dir = REPO / "data/dr4/epochs"; ep_dir.mkdir(parents=True, exist_ok=True); (REPO / "data/cache").mkdir(parents=True, exist_ok=True)
    for sid, g in pd.read_parquet(src / "epochs.parquet").groupby("source_id"):
        f = ep_dir / f"{sid}.parquet"
        if not f.exists():
            g.drop(columns="source_id").reset_index(drop=True).to_parquet(f, index=False)
    rk = REPO / "data/dr4/ranked.csv"
    if not rk.exists():                                               # the fitter only needs it to exist; the stars come from stars.csv
        pd.DataFrame(columns=COLS).to_csv(rk, index=False)
    hg = REPO / "data/cache/hgca_full.parquet"
    if not hg.exists():
        pd.read_parquet(src / "hgca.parquet").to_parquet(hg, index=False)


def worker(tag, k, n, limit):
    import warnings; warnings.simplefilter("ignore")
    import arcmageddon as A
    st = pd.read_csv(REPO / "shared/remote" / tag / "stars.csv", dtype={"sid": str})
    _find = A.find

    def find(name):
        x = _find(name)
        if x is not None:
            return x
        hit = st[st.sid == str(name)]
        return hit.iloc[0] if len(hit) else None
    A.find = find
    A.simbad_rv = lambda sids: {}                                     # no catalogue lookups here; motions.csv has Gaia's line-of-sight speeds
    ids = [x.strip() for x in (REPO / "shared/remote" / tag / "ids.txt").read_text().splitlines() if x.strip()][:limit][k::n]
    part = REPO / "data/remote" / tag; part.mkdir(parents=True, exist_ok=True)
    A.batch(ids, out=(part / f"part_{k}.csv").resolve())


def run(tag, n, limit):
    prepare(tag)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    logs = REPO / "data/remote" / tag; logs.mkdir(parents=True, exist_ok=True)
    procs = [subprocess.Popen([sys.executable, __file__, "worker", tag, str(k), str(n), str(limit or 0)], env=env, stdout=open(logs / f"part_{k}.log", "a"), stderr=subprocess.STDOUT) for k in range(n)]
    print(f"{n} processes started; logs in {logs.relative_to(REPO)}/part_*.log", flush=True)
    codes = [p.wait() for p in procs]
    d = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in sorted(logs.glob("part_*.csv"))], ignore_index=True)
    want = [x.strip() for x in (REPO / "shared/remote" / tag / "ids.txt").read_text().splitlines() if x.strip()][:limit or None]
    out = REPO / "shared/results" / f"arcmageddon_{tag}.csv"; d.to_csv(out, index=False)
    print(f"{len(d)} of {len(want)} stars fitted -> {out.relative_to(REPO)}; exit codes {codes}; not fitted: {[i for i in want if i not in set(d.sid)][:10]}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "worker":
        worker(a[1], int(a[2]), int(a[3]), int(a[4]) or None)
    else:
        lim = int(a[a.index("--limit") + 1]) if "--limit" in a else None
        nums = [x for i, x in enumerate(a[1:], 1) if x.isdigit() and a[i - 1] != "--limit"]
        (REPO / "shared/results").mkdir(parents=True, exist_ok=True)
        run(a[0], int(nums[0]) if nums else (os.cpu_count() or 4), lim)
