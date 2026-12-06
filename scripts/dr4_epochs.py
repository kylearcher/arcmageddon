"""Real Gaia DR4 epoch astrometry for one named star, reshaped into the epochalypse
epoch-table format so everything written for the simulation runs on it unchanged.

Gaia reports one along-scan position per CCD (up to nine per pass). Following
Yahalomi et al. (the Gaia-4 paper, Sec. II.2) we
  1. keep only measurements Gaia's own solution used (`used_by_agis_al`), which also
     drops the sky-mapper window;
  2. clip CCDs more than 5 sigma from their pass's median;
  3. combine each pass into one epoch by inverse-variance weighting.

Sources today: the 12-star DR4 prerelease file shipped in Dan's repo. From 2026-12-02,
`fetch_archive` pulls any named source from the Gaia Archive (UNTESTED until release).

    .venv312/bin/python scripts/dr4_epochs.py                       # list the prerelease stars
    .venv312/bin/python scripts/dr4_epochs.py 1457486023639239296   # Gaia-4: epochs + a one-companion fit
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PRERELEASE = REPO / "epochalypse" / "analysis" / "data" / "dr4_prerelease" / "GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml"
TIME_ORIGIN_JD = 2455197.5          # the VOTable's TIMESYS origin (TCB); obs_time_tcb is ns since then
NS_PER_DAY = 86400e9
EPOCH_COLUMNS = ["obs_time_tcb", "scan_pos_angle", "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al"]
GAIA4 = 1457486023639239296
sys.path.insert(0, str(REPO / "epochalypse" / "src"))


def read_votable(path=PRERELEASE):
    """The raw table: one row per field-of-view pass, per-CCD quantities as arrays."""
    from astropy.io.votable import parse_single_table
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_single_table(str(path)).to_table()


def _per_ccd(row, name, n):
    value = np.ma.filled(np.ma.asarray(row[name], dtype=float), np.nan).ravel()
    return np.full(n, value[0]) if value.size == 1 else value


def per_epoch(raw, source_id, clip_sigma=5.0):
    """One row per pass, in the epochalypse epoch-table columns and units
    (JD TCB days, radians, mas). Also returns how many CCDs went into each epoch."""
    rows = []
    for row in raw[np.asarray(raw["source_id"]) == int(source_id)]:
        pos = np.ma.filled(np.ma.asarray(row["centroid_pos_al"], dtype=float), np.nan).ravel()
        n = pos.size
        err = _per_ccd(row, "centroid_pos_error_al", n)
        used = np.ma.filled(np.ma.asarray(row["used_by_agis_al"]), False).ravel().astype(bool)
        good = used & np.isfinite(pos) & np.isfinite(err) & (err > 0)
        if good.sum() == 0:
            continue
        med = np.median(pos[good])
        scatter = max(1.4826 * np.median(np.abs(pos[good] - med)), np.median(err[good]))
        good &= np.abs(pos - med) <= clip_sigma * scatter
        w = 1.0 / err[good] ** 2
        avg = lambda name: float(np.sum(w * _per_ccd(row, name, n)[good]) / w.sum())  # noqa: E731
        rows.append({
            "transit_id": int(row["transit_id"]),
            "obs_time_tcb": TIME_ORIGIN_JD + avg("obs_time_tcb") / NS_PER_DAY,
            "scan_pos_angle": np.radians(avg("scan_pos_angle")),
            "parallax_factor_al": avg("parallax_factor_al"),
            "centroid_pos_al": float(np.sum(w * pos[good]) / w.sum()),
            "centroid_pos_error_al": float(w.sum() ** -0.5),
            "n_ccd": int(good.sum()),
            # how far a 1-unit error in the star's assumed colour shifts this pass along the scan (ESA fits this as a
            # sixth number, the "pseudocolour"; it differs between the two views and matters for red stars)
            "colour_factor_al": avg("colour_factor_al") if "colour_factor_al" in raw.colnames else np.nan,
        })
    if not rows:
        return pd.DataFrame(columns=["transit_id", *EPOCH_COLUMNS, "n_ccd", "colour_factor_al"])
    return pd.DataFrame(rows).sort_values("obs_time_tcb").reset_index(drop=True)


def fetch_archive(source_id, release="Gaia DR4", save_to=None):
    """Pull one source's epoch astrometry from the Gaia Archive DataLink service.

    Works against the live DR4 service as of 2026-12-02 (it rejects DATA_STRUCTURE=RAW with a 500). The service and
    parameter names follow the DR3 DataLink pattern; check the DR4 archive help page if this 4xx's.
    save_to: keep the raw bytes there (and read from there next time instead of downloading).
    """
    import gzip
    import io
    import zipfile
    import requests
    from astropy.io.votable import parse_single_table
    if save_to is not None and Path(save_to).exists():
        body = Path(save_to).read_bytes()
    else:
        r = requests.get("https://gea.esac.esa.int/data-server/data", timeout=300, headers={"User-Agent": "python-requests"},
                         params={"ID": f"{release} {int(source_id)}", "RETRIEVAL_TYPE": "EPOCH_ASTROMETRY",
                                 "DATA_STRUCTURE": "DATAMODEL_GAIA", "FORMAT": "votable"})
        r.raise_for_status()
        body = r.content
        if "html" in r.headers.get("content-type", "") or body.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
            # the archive answers 200 with a holding page while it is being redeployed
            raise ArchiveDown("Gaia Archive returned a web page, not data (maintenance or holding page)")
        if save_to is not None:
            Path(save_to).parent.mkdir(parents=True, exist_ok=True)
            Path(save_to).write_bytes(body)
    if body[:2] == b"PK":       # DR3 DataLink wraps multi-file answers in a zip; take the first table
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            body = z.read(z.namelist()[0])
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_single_table(io.BytesIO(body)).to_table()


class ArchiveDown(RuntimeError):
    """The archive is answering, but with a holding page: stop the run rather than log 1,600 failures."""


# Where a star's epochs can live. Downloading is pull_epochs.py / release_day.py's job, never done here.
DR4_DIR = REPO / "data" / "dr4"                        # raw/<id>.vot as downloaded, epochs/<id>.parquet per pass (this machine only)
PACKED_DIR = REPO / "shared" / "epochs"                # part-NNNN.parquet: per-pass epochs for pulled stars, travels by git
_prerelease = _packed = None


def read_packed():
    """{source_id: per-pass epochs} for everything in shared/epochs/."""
    parts = sorted(PACKED_DIR.glob("part-*.parquet"))
    if not parts:
        return {}
    allp = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    return {int(k): g.drop(columns="source_id").reset_index(drop=True) for k, g in allp.groupby("source_id")}


_motions = None


def perspective_correct(epochs, source_id):
    """Remove perspective acceleration: a nearby star moving toward or away from us appears to speed up or
    slow down across the sky, purely from geometry. A straight-line fit that ignores it sees a curved path
    (0.4 mas for Proxima, 3.7 mas for Kapteyn's star over DR4) and the search turns that into a long "orbit".
    Uses the star's proper motion, parallax and radial velocity from shared/targets/motions.csv; nothing is
    fitted. Stars with no radial velocity are left as they are. Adds two columns: centroid_pos_al_raw (as
    measured) and persp_mas (what was subtracted). Safe to call twice."""
    global _motions
    if epochs is None or "persp_mas" in epochs.columns or not len(epochs):
        return epochs
    if _motions is None:
        f = REPO / "shared" / "targets" / "motions.csv"
        _motions = pd.read_csv(f, dtype={"source_id": str}).drop_duplicates("source_id").set_index("source_id") if f.exists() else pd.DataFrame()
    ep = epochs.copy()
    ep["centroid_pos_al_raw"] = ep["centroid_pos_al"]
    ep["persp_mas"] = 0.0
    sid = str(int(source_id))
    if sid in _motions.index and np.isfinite(_motions.loc[sid, ["pmra", "pmdec", "rv_kms", "parallax"]].to_numpy(float)).all():
        x = _motions.loc[sid]
        t = (ep["obs_time_tcb"] - ep["obs_time_tcb"].mean()) / 365.25
        mur = x.rv_kms / 4.74047 * (x.parallax / 1000 / 206264.806)   # fractional change in distance per year
        ep["persp_mas"] = (-mur * t**2 * (x.pmra * np.sin(ep["scan_pos_angle"]) + x.pmdec * np.cos(ep["scan_pos_angle"]))
                           - mur * t * x.parallax * ep["parallax_factor_al"])
        ep["centroid_pos_al"] = ep["centroid_pos_al_raw"] - ep["persp_mas"]
    return ep


COLOUR_FIX = __import__("os").environ.get("GAIA_COLOUR_FIX", "1") == "1"   # on since the 3 Dec 2026 rescore; GAIA_COLOUR_FIX=0 turns it off


COLOUR_SPLIT_JD = 2455197.5 + 8.5 * 365.25     # mid-2018: see colour_term


def colour_term(epochs, max_gap_days=0.2, min_pairs=8, when=None):
    """How wrong the star's assumed colour is (ESA's "pseudocolour" offset), and its 1-sigma error, or (nan, nan).
    Gaia's two views shift a star along the scan by different amounts depending on its colour; each pass carries
    that sensitivity as colour_factor_al. The two views see the star about two hours apart, far too soon for any
    orbit to have moved it, so the gap between such a pair of passes, set against the gap in their colour factors,
    measures the colour error without touching a real companion's signal. (A plain six-number fit gets a slightly
    lower chi-squared on quiet stars but is thrown off by orbits: HD 114762, Gaia BH3.)
    when: "early" or "late" uses only pairs before or after mid-2018. For red stars the error measured this way is
    three to four times larger after mid-2018 than before (776 quiet stars, 3 Dec 2026: scripts/oneoff/view_offset.py),
    so one number for the whole mission leaves about half the late disagreement between the views in place."""
    if epochs is None or "colour_factor_al" not in epochs.columns or len(epochs) < 20 or not np.isfinite(epochs["colour_factor_al"]).all():
        return float("nan"), float("nan")
    y = epochs["centroid_pos_al"].to_numpy(float)
    t = epochs["obs_time_tcb"].to_numpy(float); psi = epochs["scan_pos_angle"].to_numpy(float); e = epochs["centroid_pos_error_al"].to_numpy(float)
    c = epochs["colour_factor_al"].to_numpy(float); ty = (t - t.mean()) / 365.25
    A = np.c_[np.sin(psi), np.cos(psi), epochs["parallax_factor_al"].to_numpy(float), ty * np.sin(psi), ty * np.cos(psi)]
    res = y - A @ np.linalg.lstsq(A / e[:, None], y / e, rcond=None)[0]     # takes out the star's own motion between the two passes
    view = (epochs["transit_id"].to_numpy(np.int64) >> 15) & 3
    o = np.argsort(t); a, b = o[:-1], o[1:]
    m = (t[b] - t[a] < max_gap_days) & (view[a] != view[b])
    if when is not None:
        m &= (t[a] >= COLOUR_SPLIT_JD) if when == "late" else (t[a] < COLOUR_SPLIT_JD)
    if m.sum() < min_pairs:
        return float("nan"), float("nan")
    dy, dc, w = (res[b] - res[a])[m], (c[b] - c[a])[m], 1 / (e[a] ** 2 + e[b] ** 2)[m]
    return float(np.sum(w * dy * dc) / np.sum(w * dc * dc)), float(np.sum(w * dc * dc) ** -0.5)


def view_gap(epochs, when=None, max_gap_days=0.2, min_pairs=8, min_sigma=2.5):
    """Mean gap in along-scan position between Gaia's two views (view 1 minus view 0) in mas, from pairs of passes
    about two hours apart in opposite views. Returns nan when there are too few pairs, and 0.0 when the gap is not
    clearly there (under min_sigma times its own scatter-based error).
    An orbit barely moves the star in two hours, so this does not absorb a companion's signal. It is not exactly
    zero though: a loud, short orbit (G 203-47: 9.7 mas every 14.9 d, 0.3 mas in two hours) adds scatter to the
    pairs (cloud session's note, shared/results/COLOUR_FIX_NOTE.md). The error used here therefore comes from the
    pairs' actual scatter, not the quoted errors, so such a star fails the min_sigma test and is left alone.
    when: "early" / "late" = pairs before / after mid-2018 only."""
    if epochs is None or len(epochs) < 20 or "transit_id" not in epochs.columns:
        return float("nan")
    y = epochs["centroid_pos_al"].to_numpy(float)
    t = epochs["obs_time_tcb"].to_numpy(float); psi = epochs["scan_pos_angle"].to_numpy(float); e = epochs["centroid_pos_error_al"].to_numpy(float)
    ty = (t - t.mean()) / 365.25
    A = np.c_[np.sin(psi), np.cos(psi), epochs["parallax_factor_al"].to_numpy(float), ty * np.sin(psi), ty * np.cos(psi)]
    res = y - A @ np.linalg.lstsq(A / e[:, None], y / e, rcond=None)[0]     # takes out the star's own motion between the two passes
    view = (epochs["transit_id"].to_numpy(np.int64) >> 15) & 3
    o = np.argsort(t); a, b = o[:-1], o[1:]
    m = (t[b] - t[a] < max_gap_days) & (view[a] != view[b])
    if when is not None:
        m &= (t[a] >= COLOUR_SPLIT_JD) if when == "late" else (t[a] < COLOUR_SPLIT_JD)
    if m.sum() < min_pairs:
        return float("nan")
    w = 1 / (e[a] ** 2 + e[b] ** 2)[m]
    d = (np.where(view[b] == 1, 1.0, -1.0) * (res[b] - res[a]))[m]
    g = float(np.sum(w * d) / w.sum())
    sem = float(np.sqrt(np.sum(w * (d - g) ** 2) / w.sum() / (m.sum() - 1)))
    return g if abs(g) > min_sigma * sem else 0.0


def colour_correct(epochs):
    """Remove the disagreement between Gaia's two views: red stars land in slightly different places in the two
    views, by about 0.05 mas before mid-2018 and 0.2 mas after (776 quiet stars, 3 Dec 2026). Each view is moved
    half the measured gap (view_gap), separately before and after mid-2018 where each side has enough pairs.
    Adds colour_mas (what was subtracted). Safe to call twice; leaves the star alone when the gap cannot be measured.

    Why not ESA's colour factor: subtracting (colour error x colour_factor_al), with the error measured from the
    same pairs (colour_term), lowers the noise almost as much but plants false signals: on 364 quiet red stars the
    number scoring over 20 went from 21 to 103, 24 of them at one year and 14 at 35 to 80 days (the scan pattern's
    rhythms). The plain per-view shift gives lower noise (median factor 4.61 -> 3.18, against 3.31) and 2 at one year.
    The effect is chromatic (red stars only), but it is not proportional to the shipped colour factor."""
    if epochs is None or "colour_mas" in epochs.columns or not len(epochs):
        return epochs
    ep = epochs.copy()
    g = view_gap(epochs)
    if g != g:
        ep["colour_mas"] = 0.0
        return ep
    late = ep["obs_time_tcb"].to_numpy(float) >= COLOUR_SPLIT_JD
    g_early, g_late = view_gap(epochs, "early"), view_gap(epochs, "late")
    gap = np.where(late, g_late if g_late == g_late else g, g_early if g_early == g_early else g)
    view = (ep["transit_id"].to_numpy(np.int64) >> 15) & 3
    ep["colour_mas"] = np.where(view == 1, gap / 2, -gap / 2)
    ep["centroid_pos_al"] = ep["centroid_pos_al"] - ep["colour_mas"]
    return ep


def load_epochs(source_id):
    """Per-pass epochs for one star, perspective acceleration removed (see perspective_correct), or None.
    With COLOUR_FIX on, the colour term is removed as well (re-reducing from the raw download if the saved
    per-pass file predates the colour column)."""
    ep = _load_epochs(source_id)
    if COLOUR_FIX and ep is not None:
        raw = DR4_DIR / "raw" / f"{int(source_id)}.vot"
        if "colour_factor_al" not in ep.columns and raw.exists():      # (kept so every star carries the same columns)
            table = fetch_archive(int(source_id), save_to=raw)
            ids = np.unique(np.asarray(table["source_id"]))
            ep = per_epoch(table, int(source_id) if int(source_id) in ids else int(ids[0]))
        elif "colour_factor_al" not in ep.columns:      # cloud: an unpacked file from before the column existed
            global _packed
            if _packed is None:
                _packed = read_packed()
            newer = _packed.get(int(source_id))
            if newer is not None and "colour_factor_al" in newer.columns:
                ep = newer.dropna(subset=["obs_time_tcb"]).reset_index(drop=True)
        return colour_correct(perspective_correct(ep, source_id))
    return perspective_correct(ep, source_id)


def _load_epochs(source_id):
    """Per-pass epochs for one star, or None if we do not have it. Looks on this machine first
    (data/dr4/epochs, then the raw download), then the packed parts from git, then the prerelease file."""
    global _prerelease, _packed
    sid = int(source_id)
    reduced, raw = DR4_DIR / "epochs" / f"{sid}.parquet", DR4_DIR / "raw" / f"{sid}.vot"
    if reduced.exists():
        return pd.read_parquet(reduced)
    if raw.exists():
        table = fetch_archive(sid, save_to=raw)
        ids = np.unique(np.asarray(table["source_id"]))
        return per_epoch(table, sid if sid in ids else int(ids[0]))   # a DR4 id can differ from the DR3 one
    if _packed is None:
        _packed = read_packed()
    if sid in _packed:
        return _packed[sid]
    if _prerelease is None and PRERELEASE.exists():
        _prerelease = read_votable()
    if _prerelease is not None and sid in set(np.asarray(_prerelease["source_id"]).tolist()):
        return per_epoch(_prerelease, sid)
    return None


def available_ids():
    """Every star load_epochs can serve, apart from the prerelease file."""
    ids = {int(f.stem) for f in (DR4_DIR / "raw").glob("*.vot")} | {int(f.stem) for f in (DR4_DIR / "epochs").glob("*.parquet")}
    return sorted(ids | set(read_packed()))


def one_companion_fit(epochs, mstar, parallax_mas=None, full=False):
    """Five-parameter fit, circular periodogram, then one eccentric Keplerian (kepmodel).
    The same search the catalog uses; no priors, no truth.
    full=True adds three things for plotting: "_periodogram" (trial periods in days, score at each),
    "_leftover_5par" (each pass after removing a lone star's path) and "_orbit_part" (what the fitted
    orbit adds at each pass, in that same leftover space: leftover before minus leftover after)."""
    from epochalypse import constants as K
    from epochalypse.periodogram.fitting import astrometric_design_matrix, epoch_arrays
    from epochalypse.periodogram.grid import frequency_segments
    from epochalypse.periodogram.periodogram import build_model

    t, psi, pf, y, yerr = epoch_arrays(*[epochs[c].to_numpy(float) for c in EPOCH_COLUMNS])
    X = astrometric_design_matrix(t, psi, pf)
    w = 1 / yerr**2
    beta = np.linalg.pinv(X.T @ (w[:, None] * X)) @ (X.T @ (w * y))
    chi2_5 = float(np.sum(w * (y - X @ beta) ** 2))
    model = build_model(t, psi, pf, y, yerr)
    nus, zs = zip(*[model.periodogram(nu0, dnu, n) for nu0, dnu, n in frequency_segments()])
    nu, z = np.concatenate(nus), np.concatenate(zs)
    p0 = float(2 * np.pi / nu[np.argmax(z)])
    model.add_keplerian_from_period(p0)
    model.fit()
    extras = {}
    if full:
        r5 = y - X @ beta
        extras = {"_periodogram": (2 * np.pi / nu * K.DAYS_PER_YEAR, z * chi2_5), "_leftover_5par": r5,
                  "_orbit_part": r5 - np.asarray(model.residuals(), float), "_t_yr": t, "_scan_deg": np.degrees(psi) % 360, "_err": yerr}
    kep = next(iter(model.keplerian.values()))
    kep.set_param(["P", "M0", "e", "as", "i", "w", "bigw"])
    P, M0, e, a0, inc, w, bigw = (float(v) for v in kep.get_value())
    from epochalypse.periodogram.fitting import acceleration_delta_chi2
    accel = float(acceleration_delta_chi2(t, psi, pf, y, yerr))
    # The five-parameter parallax is biased when a large orbit is present, so prefer an outside value.
    parallax, mp = float(parallax_mas if parallax_mas else beta[4]), 0.0
    if parallax > 0 and a0 > 0:
        for _ in range(50):   # a0 = parallax * a * Mp / (M* + Mp), a^3 = (M* + Mp) P^2
            mp = a0 / parallax * (mstar + mp) ** (2 / 3) / P ** (2 / 3)
    else:   # no usable distance (a quasar, or a fit gone wrong): a mass means nothing, and the loop goes complex
        mp = float("nan")
    return {"n_epochs": len(t), "parallax_mas": parallax, "chi2_5par": chi2_5, "periodogram_P_days": p0 * K.DAYS_PER_YEAR,
            "delta_chi2_peak": float(z.max() * chi2_5), "P_days": P * K.DAYS_PER_YEAR, "e": e, "a0_mas": a0,
            "inc_deg": float(np.degrees(inc)), "mass_mjup": mp / K.MJUP_IN_MSUN, "chi2_1companion": float(model.chi2()),
            # full orbit of the star about the balance point (kepmodel's Campbell elements), angles in degrees, M0 at J2017.5
            "omega_star_deg": float(np.degrees(w) % 360), "Omega_deg": float(np.degrees(bigw) % 360), "M0_deg": float(np.degrees(M0) % 360),
            "sma_au": float(((mstar + mp) * P**2) ** (1 / 3)) if mp == mp else float("nan"), "mstar_msun": mstar, "accel_delta_chi2": accel,
            "span_yr": float(t.max() - t.min()),
            "median_err_mas": float(np.median(yerr)), **extras}


if __name__ == "__main__":
    raw = read_votable()
    if len(sys.argv) == 1:
        ids, counts = np.unique(np.asarray(raw["source_id"]), return_counts=True)
        for sid, n in zip(ids, counts):
            ep = per_epoch(raw, sid)
            gmag = float(np.nanmedian(np.ma.filled(np.ma.asarray(raw[np.asarray(raw["source_id"]) == sid]["g_mag"][0], dtype=float), np.nan)))
            print(f"{sid}  G={gmag:5.2f}  passes {n:3d} -> usable epochs {len(ep):3d}  median error {ep.centroid_pos_error_al.median():.3f} mas")
    else:
        sid = int(sys.argv[1])
        mstar = float(sys.argv[2]) if len(sys.argv) > 2 else 0.644   # Gaia-4's mass (Stefansson et al. 2025)
        ep = per_epoch(raw, sid)
        print(f"{sid}: {len(ep)} epochs, {ep.n_ccd.sum()} CCD measurements, median error {ep.centroid_pos_error_al.median():.4f} mas")
        for k, v in one_companion_fit(ep, mstar).items():
            print(f"  {k:22s} {v:.4f}" if isinstance(v, float) else f"  {k:22s} {v}")
