"""arcfit: what orbits could be behind a slow pull (a companion whose lap is longer than Gaia watched)?

harv and the release-day search look for a period. On a partial arc there is no period to find: a whole family of
orbits fits. arcfit maps that family instead of hunting for one answer.

How it works (the same trick as OFTI and The Joker, applied to Gaia's scan measurements):
  1. Draw a few hundred thousand trial orbits "shapes": period, stretch (eccentricity) and where on the lap the
     companion was in mid-2017.
  2. For each shape the rest of the problem is a straight-line fit (the star's own position, motion and distance,
     and the orbit's size and tilt as four Thiele-Innes numbers), so it is solved exactly and its uncertainty
     integrated out exactly. Nothing is searched; no chain has to settle.
  3. Each trial is weighted by how well it fits, then re-weighted from the fit's built-in (bad) assumption about
     sizes and tilts to a physical one: random orientation, and a stated prior on companion mass.
  4. Outside facts cut the family down: the Hipparcos-Gaia 25-year motion, ground velocities, and the fact that a
     companion bright enough and wide enough would be in Gaia's own source list.
The answer is a weighted cloud of orbits: mass and period ranges with honest probabilities, the chance it is
planet-mass, and where the companion should be on the sky now.

    .venv312/bin/python scripts/arcfit.py "Ross 917" 6061787515837800448      # labels or Gaia ids
    .venv312/bin/python scripts/arcfit.py --known                             # the stars with a published slow planet
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "epochalypse" / "src"))

MJUP = 1047.57                      # Jupiters in one Sun
JD2016 = 2457388.5
JD2017_5 = 2457936.875
DR3_WINDOW = (2014.5686, 2017.4014)
HIP_HALF_SPAN = 1.6                 # Hipparcos watched for about 3.3 years
AU_YR_MS = 4740.47                  # 1 au/yr in m/s
SIGNAL_WEAK, SIGNAL_CLEAR = 3.5, 6.0   # signal score: quiet stars and pure-noise reruns stay under about 3 (see ARCFIT.md)
YR = lambda jd: 2010 + (jd - 2455197.5) / 365.25  # noqa: E731
TWO_PI = 2 * np.pi


# ----------------------------------------------------------------------------------------------------------------
# Kepler
def kepler(M, e):
    """Eccentric anomaly for mean anomaly M (any shape) and eccentricity e (broadcastable), e < 1."""
    M = (M + np.pi) % TWO_PI - np.pi
    E = M + 0.85 * e * np.sign(M)
    for _ in range(7):                                   # Halley steps; converges to 1e-12 for e <= 0.98
        s, c = np.sin(E), np.cos(E)
        f, f1 = E - e * s - M, 1 - e * c
        E = E - f / (f1 - 0.5 * f * e * s / f1)
    return E


def xy(M, e):
    """Orbit position in its own plane, in units of the semi-major axis: X toward closest approach."""
    E = kepler(M, e)
    return np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)


# ----------------------------------------------------------------------------------------------------------------
# The data, prepared once per star
class Star:
    """Gaia passes (and, optionally, the Hipparcos-Gaia motion offsets) arranged so that any trial orbit shape
    costs one small matrix solve."""

    def __init__(self, ep, hg=None, inflate=None, use_gaia_pm_row=True, drift=False, gaia_row_inflate=2.0, persp=None):
        self.persp = persp                                           # dict(pmra, pmdec, plx, rv_offset, rv_sigma): see perspective_column
        self.drift = drift                                           # also allow a steady extra pull (a wide partner), size and direction free
        self.t = ep.obs_time_tcb.to_numpy(float); self.psi = ep.scan_pos_angle.to_numpy(float)
        self.y = ep.centroid_pos_al.to_numpy(float); self.err0 = ep.centroid_pos_error_al.to_numpy(float)
        self.pf = ep.parallax_factor_al.to_numpy(float); self.n = len(self.t); self.yr = YR(self.t)
        self.span_yr = float(np.ptp(self.t) / 365.25)
        self.s, self.c = np.sin(self.psi), np.cos(self.psi)
        ty = (self.t - JD2016) / 365.25
        self.A5 = np.c_[self.s, self.c, self.pf, ty * self.s, ty * self.c]
        self.hg = None
        if hg is not None and np.isfinite([hg.pmRA, hg.pmRAhg, hg.pmRAhip, hg.e_pmRAhip]).all():
            m3 = (self.yr >= DR3_WINDOW[0]) & (self.yr <= DR3_WINDOW[1])
            if m3.sum() >= 12:
                obs = np.array([hg.pmRA - hg.pmRAhg, hg.pmDE - hg.pmDEhg, hg.pmRAhip - hg.pmRAhg, hg.pmDEhip - hg.pmDEhg])
                oerr = np.array([np.hypot(hg.e_pmRA, hg.e_pmRAhg) * gaia_row_inflate, np.hypot(hg.e_pmDE, hg.e_pmDEhg) * gaia_row_inflate, np.hypot(hg.e_pmRAhip, hg.e_pmRAhg), np.hypot(hg.e_pmDEhip, hg.e_pmDEhg)])
                keep = np.array([use_gaia_pm_row, use_gaia_pm_row, True, True])
                self.hg = {"m3": m3, "obs": obs, "oerr": oerr, "keep": keep, "tg": (hg.EpochRAgaia, hg.EpochDEgaia), "th": (hg.EpochRAhip, hg.EpochDEhip)}
        ty = (self.t - JD2016) / 365.25
        self.base = np.c_[self.A5, ty**2 / 2 * self.s, ty**2 / 2 * self.c] if drift else self.A5
        if persp:                                                    # last column: what 1 km/s of line-of-sight speed does to the path
            self.base = np.c_[self.base, self.perspective_column()]
        self.set_inflate(self.nine_inflate() if inflate is None else inflate)

    def perspective_column(self):
        """A nearby star moving toward or away from us seems to speed up or slow down across the sky (perspective
        acceleration). The bend is proportional to its line-of-sight speed, so that speed is one more straight-line
        number: fitted and integrated out with the rest, held near its catalogue value by a prior row (rv_offset =
        catalogue speed minus whatever dr4_epochs already removed, rv_sigma = how far we trust it, km/s). A star with
        no measured speed gets a wide prior, so a bend along its own motion can no longer pass for a companion."""
        q = self.persp; ty = (self.t - self.t.mean()) / 365.25
        k = (1.0 / 4.74047) * (q["plx"] / 1000.0 / 206264.806)       # fractional change in distance per year, per km/s
        return -k * (ty**2 * (q["pmra"] * self.s + q["pmdec"] * self.c) + ty * q["plx"] * self.pf)

    def nine_inflate(self):
        """Error scale that makes a 9-number curved-path fit have reduced chi-squared 1 (never below 1)."""
        ty = (self.t - self.t.mean()) / 365.25
        A = np.c_[self.A5, ty**2 / 2 * self.s, ty**2 / 2 * self.c, ty**3 / 6 * self.s, ty**3 / 6 * self.c] / self.err0[:, None]
        r = self.y / self.err0 - A @ np.linalg.lstsq(A, self.y / self.err0, rcond=None)[0]
        return float(np.sqrt(max(1.0, r @ r / (self.n - 9))))

    def set_inflate(self, f):
        self.inflate = float(f); self.err = self.err0 * self.inflate
        Aw = self.base / self.err[:, None]; yw = self.y / self.err
        self.cw, self.sw = self.c / self.err, self.s / self.err
        if self.hg:
            h = self.hg; m3 = h["m3"]
            h["pin3"] = np.linalg.pinv(self.A5[m3] / self.err[m3][:, None])            # what a DR3-style 5-number fit would report
            rows = np.zeros((4, self.base.shape[1]))
            if self.drift:                                           # what a steady pull does to the four motion offsets
                Ld = h["pin3"] @ (Aw[m3][:, 5:7])                    # (5, 2)
                for row in (0, 1):
                    th, tg = h["th"][row], h["tg"][row]
                    pos = np.zeros(2); vel = np.zeros(2); pos[row] = 0.5 * (th - 2016.0) ** 2; vel[row] = th - 2016.0
                    mean = (Ld[row] + Ld[3 + row] * (tg - 2016.0) - pos) / (tg - th)
                    rows[row, 5:7] = (Ld[3 + row] - mean) / h["oerr"][row] * h["keep"][row]
                    rows[2 + row, 5:7] = (vel - mean) / h["oerr"][2 + row]
            Aw = np.r_[Aw, rows]; yw = np.r_[yw, (h["obs"] / h["oerr"]) * h["keep"]]
        if self.persp:                                               # the prior on the line-of-sight speed, as one more "measurement"
            prow = np.zeros((1, self.base.shape[1])); prow[0, -1] = 1.0 / self.persp["rv_sigma"]
            Aw = np.r_[Aw, prow]; yw = np.r_[yw, self.persp["rv_offset"] / self.persp["rv_sigma"]]
            self.rv_alone = float(np.linalg.lstsq(Aw, yw, rcond=None)[0][-1])   # extra speed a lone star would need to explain the bend
        self.U, R = np.linalg.qr(Aw)                                 # orthonormal basis of "a lone star's path" (plus the steady pull)
        self.yp = yw - self.U @ (self.U.T @ yw)                      # the data with any such path removed
        self.chi2_alone = float(self.yp @ self.yp)

    # -- one batch of trial shapes ---------------------------------------------------------------------------
    def solve(self, P_days, ecc, M0, rng=None, draws=1):
        """For each trial shape: chi-squared of the best orbit of that shape, the log of the evidence integrated over
        the nine straight-line numbers, the best Thiele-Innes numbers and (if rng) `draws` random sets of them
        consistent with the data. P_days, ecc, M0: 1-D arrays of the same length. M0 is the mean anomaly at J2017.5."""
        P = np.asarray(P_days, float)[:, None]; e = np.asarray(ecc, float)[:, None]; M0 = np.asarray(M0, float)[:, None]
        X, Y = xy(M0 + TWO_PI * (self.t[None, :] - JD2017_5) / P, e)
        O = np.stack([X * self.cw, X * self.sw, Y * self.cw, Y * self.sw], axis=2)          # (B, n, 4): A, B, F, G
        if self.hg:
            O = np.concatenate([O, self._hip_rows(O, P[:, 0], e[:, 0], M0[:, 0])], axis=1)   # four more "measurements"
        if self.persp:
            O = np.concatenate([O, np.zeros((O.shape[0], 1, 4))], axis=1)                      # the speed prior row: the orbit does not touch it
        UtO = np.einsum("nk,bnj->bkj", self.U, O)
        Op = O - np.einsum("nk,bkj->bnj", self.U, UtO)
        S = np.einsum("bnj,bnk->bjk", Op, Op); r = np.einsum("bnj,n->bj", Op, self.yp)
        chi0 = self.chi2_alone
        scale = np.sqrt(np.einsum("bjj->bj", S)) + 1e-300                                     # precondition: long periods make S tiny
        Sn = S / (scale[:, :, None] * scale[:, None, :]); rn = r / scale
        Sn = Sn + 1e-11 * np.eye(4)
        L = np.linalg.cholesky(Sn)
        z = np.linalg.solve(L, rn[:, :, None])[:, :, 0]
        chi2 = chi0 - np.sum(z * z, axis=1)
        logdet = 2 * np.sum(np.log(np.einsum("bjj->bj", L)), axis=1) + 2 * np.sum(np.log(scale), axis=1)
        best = np.linalg.solve(np.swapaxes(L, 1, 2), z[:, :, None])[:, :, 0] / scale
        out = {"chi2": chi2, "logZ": -0.5 * chi2 - 0.5 * logdet, "ti_best": best}
        if rng is not None:
            g = rng.standard_normal((len(P), draws, 4))
            dev = np.linalg.solve(np.swapaxes(L, 1, 2)[:, None, :, :], g[:, :, :, None])[:, :, :, 0]
            out["ti"] = best[:, None, :] + dev / scale[:, None, :]
        return out

    def _hip_rows(self, O, P, e, M0):
        """The four Hipparcos-Gaia constraints as rows acting on (A, B, F, G), divided by their errors.
        Rows: Gaia DR3 motion minus the 25-year motion (east, north), Hipparcos motion minus the 25-year motion
        (east, north). The Hipparcos position and motion are what a straight line through the orbit over
        Hipparcos's 3.3 years would give, so short laps are smeared as they were in the real catalogue."""
        h = self.hg; B = len(P)
        L = np.einsum("kn,bnj->bkj", h["pin3"], O[:, h["m3"], :])                             # (B, 5, 4)
        tau = np.linspace(-HIP_HALF_SPAN, HIP_HALF_SPAN, 9); wv = tau / np.sum(tau * tau)
        H = np.zeros((B, 4, 4))
        for row in (0, 1):                                                                    # 0 east, 1 north
            th, tg = h["th"][row], h["tg"][row]
            Mh = M0[:, None] + TWO_PI * ((th + tau[None, :] - 2017.5) * 365.25) / P[:, None]
            Xh, Yh = xy(Mh, e[:, None]); Xm, Ym, dX, dY = Xh.mean(1), Yh.mean(1), Xh @ wv, Yh @ wv
            pos = np.zeros((B, 4)); vel = np.zeros((B, 4))
            if row == 0:
                pos[:, 1], pos[:, 3], vel[:, 1], vel[:, 3] = Xm, Ym, dX, dY                   # east = B X + G Y
            else:
                pos[:, 0], pos[:, 2], vel[:, 0], vel[:, 2] = Xm, Ym, dX, dY                   # north = A X + F Y
            mean = (L[:, row, :] + L[:, 3 + row, :] * (tg - 2016.0) - pos) / (tg - th)        # the orbit's share of the 25-year motion
            H[:, row, :] = (L[:, 3 + row, :] - mean) / h["oerr"][row] * h["keep"][row]
            H[:, 2 + row, :] = (vel - mean) / h["oerr"][2 + row]
        return H


# ----------------------------------------------------------------------------------------------------------------
# Thiele-Innes numbers -> size and orientation
def campbell(ti):
    """(A, B, F, G) -> a (same unit), inclination, omega (of the star's orbit), Omega; arrays (..., 4) in."""
    A, B, F, G = ti[..., 0], ti[..., 1], ti[..., 2], ti[..., 3]
    u = (A * A + B * B + F * F + G * G) / 2; v = A * G - B * F
    a = np.sqrt(u + np.sqrt(np.maximum(u * u - v * v, 0.0)))
    cosi = np.clip(v / (a * a), -1, 1)
    wpO = np.arctan2(B - F, A + G); wmO = np.arctan2(-B - F, A - G)
    return a, np.arccos(cosi), ((wpO + wmO) / 2) % TWO_PI, ((wpO - wmO) / 2) % TWO_PI


def thiele_innes(a, inc, w, Om):
    ci = np.cos(inc)
    return np.stack([a * (np.cos(w) * np.cos(Om) - np.sin(w) * np.sin(Om) * ci), a * (np.cos(w) * np.sin(Om) + np.sin(w) * np.cos(Om) * ci),
                     a * (-np.sin(w) * np.cos(Om) - np.cos(w) * np.sin(Om) * ci), a * (-np.sin(w) * np.sin(Om) + np.cos(w) * np.cos(Om) * ci)], axis=-1)


def companion_mass(a_mas, P_yr, mstar, plx):
    """Mass (Suns) of a dark companion that moves the star by a_mas. Solves a/plx = m (M+m)^(-2/3) P^(2/3)."""
    k = a_mas / plx / P_yr ** (2 / 3); m = k * mstar ** (2 / 3)
    for _ in range(60):
        f = m - k * (mstar + m) ** (2 / 3); m = np.maximum(m - f / (1 - (2 / 3) * k * (mstar + m) ** (-1 / 3)), 1e-12)
    return m


# ----------------------------------------------------------------------------------------------------------------
# Priors
class Prior:
    """What we assume before looking. `flat`: every factor of ten in period and in mass equally likely, any
    eccentricity up to 0.95. `pop`: what surveys find around nearby stars (see ARCFIT.md): companions split into
    planets, brown dwarfs and stars with their own period and eccentricity habits."""

    def __init__(self, kind="flat", P_lo_yr=4.0, P_hi_yr=3000.0, m_lo=1e-5, m_hi=2.0, e_max=0.95, mstar=1.0):
        self.kind, self.P_lo, self.P_hi, self.m_lo, self.m_hi, self.e_max, self.mstar = kind, P_lo_yr, P_hi_yr, m_lo, m_hi, e_max, mstar

    def draw(self, n, rng):
        lnP = rng.uniform(np.log(self.P_lo), np.log(self.P_hi), n)
        e = rng.uniform(0, self.e_max, n)
        return lnP, e, rng.uniform(0, TWO_PI, n)

    def log_shape_density(self, lnP, e):
        """log density of draw() at (lnP, e); the phase is uniform. -inf outside the range."""
        ok = (lnP >= np.log(self.P_lo)) & (lnP <= np.log(self.P_hi)) & (e >= 0) & (e < self.e_max)
        return np.where(ok, -np.log(np.log(self.P_hi / self.P_lo)) - np.log(self.e_max) - np.log(TWO_PI), -np.inf)

    def log_weight(self, P_yr, e, m):
        """log of (target prior density in ln P, e, ln m) relative to the flat draw. Zero for `flat`."""
        inside = (m >= self.m_lo) & (m <= self.m_hi)
        if self.kind == "flat":
            return np.where(inside, 0.0, -np.inf)
        return np.where(inside, population_log_density(P_yr, e, m, self.mstar), -np.inf)


def _lognorm(x, mu, sig):
    return np.exp(-0.5 * ((x - mu) / sig) ** 2) / (sig * np.sqrt(TWO_PI))


def _beta(e, a, b):
    from math import gamma
    return gamma(a + b) / (gamma(a) * gamma(b)) * np.clip(e, 1e-4, 1 - 1e-4) ** (a - 1) * (1 - np.clip(e, 1e-4, 1 - 1e-4)) ** (b - 1)


def population_log_density(P_yr, e, m, mstar):
    """Rough census of what orbits nearby stars, per unit ln(period) x eccentricity x ln(mass). Three populations:
      stars  (m > 0.075 Suns): log-normal in separation (peak 50 au for Sun-like hosts, 20 au for red dwarfs:
              Raghavan 2010, Winters 2019), about 45% / 27% of stars have one; flat in mass ratio; eccentricity flat.
      brown dwarfs (13-75 Jupiters): the "desert": about 2% of stars within 100 au, flat in ln a; eccentricity flat
              (Bowler 2020).
      planets (< 13 Jupiters): about 0.10 giants per Sun-like star per factor-of-e in distance out to 10 au, thinning
              beyond (Fulton 2021), 0.4 of that for red dwarfs; mass function dN/dln m ~ m^-0.4; eccentricities low
              (Beta 0.87, 3.03: Kipping 2013).
    Only the ratios between these matter here."""
    a = ((mstar + m) * P_yr**2) ** (1 / 3); lna = np.log10(a); q = m / mstar
    mdwarf = mstar < 0.6
    f_star, mu, sig = (0.27, np.log10(20.0), 1.2) if mdwarf else (0.45, np.log10(50.0), 1.5)
    dlog_a = (2 / 3) / np.log(10)                                   # d log10 a / d ln P  (a ~ P^(2/3))
    stars = f_star * _lognorm(lna, mu, sig) * dlog_a * (q / max(1.0 - 0.075 / mstar, 0.1)) * (1 / 0.95)          # flat in q -> q per ln m
    bds = 0.02 / np.log(100.0 / 1.0) * (2 / 3) * (1 / np.log(75 / 13)) * (1 / 0.95)
    f_pl = 0.10 * (0.4 if mdwarf else 1.0)                          # giants per star per ln(a) inside 10 au (Fulton 2021: 14 per 100 stars at 2-8 au, 9 at 8-32)
    shape = np.where(a < 10, 1.0, (a / 10.0) ** -1.0)               # thinning out beyond about 10 au
    mj = m * MJUP; mnorm = (0.1 ** -0.4 - 13 ** -0.4) / 0.4
    planets = f_pl * (2 / 3) * shape * (mj ** -0.4 / mnorm) * _beta(e, 0.867, 3.03)
    stars = np.where(q <= 1.0, stars, stars * 0.02)                 # an ordinary star heavier than the primary would outshine it; what is left is white dwarfs and the like
    dens = np.where(m > 0.075, stars, np.where(mj > 13, bds, planets))
    return np.log(np.maximum(dens, 1e-300))


# ----------------------------------------------------------------------------------------------------------------
# Would Gaia have listed the companion as its own source?
MS_MG = np.array([[-1, 4.0], [1.0, 2.2], [2.5, 1.6], [4.0, 1.15], [4.8, 1.0], [5.9, 0.85], [7.2, 0.7], [8.5, 0.6], [9.6, 0.5], [10.6, 0.4], [11.6, 0.3], [12.9, 0.2], [14.6, 0.12], [16.0, 0.09], [18.0, 0.075]])


def ms_abs_g(m):
    """Absolute G of a main-sequence star of mass m (Suns); the same rough relation slow_pull.partner_mass uses."""
    return np.interp(-np.asarray(m), -MS_MG[:, 1], MS_MG[:, 0])


def gaia_would_resolve(sep_arcsec, dG, g_comp):
    """True where Gaia's source list would hold the companion separately: wide enough for its faintness
    (about 0.7 arcsec for equal stars, 1.5 at 4 mag fainter, 3 at 8, 8 at 12) and brighter than G 20.5."""
    need = np.interp(np.maximum(dG, 0), [0, 4, 8, 12], [0.7, 1.5, 3.0, 8.0])
    return (sep_arcsec > need) & (g_comp < 20.5)


# ----------------------------------------------------------------------------------------------------------------
# The sampler
def _ess(lw):
    w = np.exp(lw - lw.max()); return float(w.sum() ** 2 / np.sum(w * w))


def _resample_idx(lw, n, rng):
    w = np.exp(lw - np.max(lw)); return rng.choice(len(w), n, p=w / w.sum())


def _temper(lw, want=300):
    """Flatten the weights just enough that about `want` of them count: a wider net for the next round of draws."""
    lw = lw - np.max(lw)
    if _ess(lw) >= want:
        return lw
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _ess(mid * lw) >= want else (lo, mid)
    return lo * lw


def fit(star, mstar, plx, prior=None, n_prior=200_000, n_refine=100_000, rounds=6, target_ess=1500, batch=15_000, seed=1,
        g_star=None, has_neighbour_check=False, now_yr=2027.0, rv=None, draws=4, verbose=False, fix_inflate=False, mstar_sigma=0.08):
    """Posterior cloud of orbits for one star. Returns a dict of equal-length arrays plus `logw` (log weights) and
    a `meta` dict. Each element is one orbit: P_yr, e, M0, the Thiele-Innes numbers (mas), a_mas, inc, omega, Omega,
    m (Suns), a_au (separation scale), and where the companion is at `now_yr` relative to the star (east, north, arcsec)."""
    rng = np.random.default_rng(seed); mstar0 = mstar
    prior = prior or Prior("flat", P_lo_yr=max(0.75 * star.span_yr, 2.0), mstar=mstar)
    meta = {"n": star.n, "hip": bool(star.hg), "prior": prior.kind, "drift": star.drift}
    rvp = rv_prepare(rv) if rv is not None else None
    if rvp:
        meta["rv"] = rvp["info"]

    def evaluate(lnP, e, M0, logq):
        """Solve every shape, draw Thiele-Innes sets, and weight every resulting orbit with everything we know."""
        res = {k: [] for k in ("chi2", "logZ", "ti")}
        for i in range(0, len(lnP), batch):
            sl = slice(i, i + batch)
            o = star.solve(np.exp(lnP[sl]) * 365.25, e[sl], M0[sl], rng, draws)
            for k in res:
                res[k].append(o[k])
        chi2, logZ, ti3 = (np.concatenate(res[k]) for k in ("chi2", "logZ", "ti"))
        lw_shape = logZ + prior.log_shape_density(lnP, e) - logq
        rep = lambda v: np.repeat(v, draws)  # noqa: E731
        ti = ti3.reshape(-1, 4); P_yr = np.exp(rep(lnP)); ecc = rep(e); M0r = rep(M0)
        a_mas, inc, om, Om = campbell(ti)
        mstar = mstar0 * np.exp(mstar_sigma * rng.standard_normal(len(P_yr)))      # the star's own mass is a lookup, good to about 8%
        m = companion_mass(a_mas, P_yr, mstar, plx)
        # From the fit's built-in measure (flat in A, B, F, G = a^3 sin^2 i da dcos i) to: random orientation, flat in ln m.
        sin2 = np.maximum(np.sin(inc) ** 2, 1e-4)
        dlnm_dlna = 1.0 / (1.0 - (2 / 3) * m / (mstar + m))
        logw = rep(lw_shape) - 4 * np.log(a_mas) - np.log(sin2) + np.log(dlnm_dlna) + prior.log_weight(P_yr, ecc, m)
        a_rel = ((mstar + m) * P_yr**2) ** (1 / 3)
        # Where is the companion now, relative to the star?  (star about the balance point) x -(M+m)/m
        Xn, Yn = xy(M0r + TWO_PI * (now_yr - 2017.5) / P_yr, ecc)
        fac = -(mstar + m) / m / 1000.0
        east, north = fac * (ti[:, 1] * Xn + ti[:, 3] * Yn), fac * (ti[:, 0] * Xn + ti[:, 2] * Yn)
        out = {"P_yr": P_yr, "e": ecc, "M0": M0r, "ti": ti, "a_mas": a_mas, "inc": inc, "omega": om, "Omega": Om, "m": m, "a_au": a_rel,
               "east": east, "north": north, "sep": np.hypot(east, north), "chi2": rep(chi2)}
        # A companion that is a normal star, wide enough and bright enough, would be in Gaia's source list.
        if g_star is not None and has_neighbour_check:
            g_comp = ms_abs_g(m) - 5 * np.log10(plx / 100.0)
            seen = (m >= 0.075) & gaia_would_resolve(out["sep"], g_comp - g_star, g_comp)
            out["_seen"] = seen; out["_lw_before_seen"] = logw.copy()
            logw = np.where(seen, -np.inf, logw)
        if rvp:
            logw = logw + rv_log_like(out, rvp, plx)
        out["logw"] = logw
        if prior.kind == "flat":                                      # the same cloud re-weighted by the census of real companions
            out["logw_pop"] = logw + population_log_density(P_yr, ecc, m, mstar0)
        lws = logw.reshape(-1, draws); mx = np.max(lws, axis=1, keepdims=True); mx = np.where(np.isfinite(mx), mx, 0.0)
        out["_shape"] = {"lnP": lnP, "e": e, "M0": M0, "lw": (mx[:, 0] + np.log(np.mean(np.exp(lws - mx), axis=1) + 1e-300)), "chi2": chi2}
        return out

    # Rescale the errors once, from the best orbit in a small pilot draw (it may fit better or worse than the 9-number curve).
    lnP, e, M0 = prior.draw(30_000, rng)
    pilot = star.solve(np.exp(lnP) * 365.25, e, M0)
    dof = star.n + (int(star.hg["keep"].sum()) if star.hg else 0) + (1 if star.persp else 0) - 7 - star.base.shape[1]
    f2 = max(float(pilot["chi2"].min()) / dof, 1.0 / star.inflate**2)                 # never go below the quoted errors
    if abs(f2 - 1) > 0.02 and not fix_inflate:
        star.set_inflate(star.inflate * np.sqrt(f2))
    lnP, e, M0 = prior.draw(n_prior, rng)
    use = [evaluate(lnP, e, M0, prior.log_shape_density(lnP, e))]
    ess_hist = [_ess(use[0]["logw"])]
    for rd in range(rounds):                                          # thin cloud: draw again around what survived
        if sum(ess_hist[1:] if rd > 0 else ess_hist) >= target_ess:
            break
        sh = {k: np.concatenate([p["_shape"][k] for p in use]) for k in ("lnP", "e", "M0", "lw")}
        idx = _resample_idx(_temper(sh["lw"]), 400, rng)
        m_ang = np.arctan2(np.sin(sh["M0"][idx]).mean(), np.cos(sh["M0"][idx]).mean()); dM = (sh["M0"][idx] - m_ang + np.pi) % TWO_PI - np.pi
        C = np.c_[sh["lnP"][idx], sh["e"][idx], dM]; h = 0.5 * max(len(np.unique(idx)), 2) ** (-1 / 7)
        cov = np.cov(C.T) * h * h + np.diag(np.array([2e-4, 5e-4, 1e-3]) ** 2)      # kernel follows the cloud's own slant
        Lk = np.linalg.cholesky(cov); Li = np.linalg.inv(Lk); sd = np.sqrt(np.diag(cov))
        n_def = n_refine // 5                                         # a fifth from the prior, so a missed mode can still turn up
        pick = rng.integers(0, len(C), n_refine - n_def)
        new = C[pick] + rng.standard_normal((n_refine - n_def, 3)) @ Lk.T
        l0, e0, m0 = prior.draw(n_def, rng)
        lnP2 = np.r_[new[:, 0], l0]; e2 = np.r_[new[:, 1], e0]; M02 = np.r_[(new[:, 2] + m_ang) % TWO_PI, m0]
        ok = np.isfinite(prior.log_shape_density(lnP2, e2)); lnP2, e2, M02 = lnP2[ok], e2[ok], M02[ok]
        dMq = (M02 - m_ang + np.pi) % TWO_PI - np.pi
        Zq = np.c_[lnP2, e2, dMq] @ Li.T; Zc = C @ Li.T; wrap = np.array([0.0, 0.0, TWO_PI]) @ Li.T
        logk = np.empty(len(lnP2)); cc = np.sum(Zc * Zc, axis=1)
        for i in range(0, len(lnP2), 20_000):                         # mixture density, with the phase wrapped once each way
            k = 0.0
            for sgn in (-1.0, 0.0, 1.0):
                z = Zq[i:i + 20_000] + sgn * wrap
                k = k + np.exp(-0.5 * np.maximum(np.sum(z * z, axis=1)[:, None] - 2 * z @ Zc.T + cc[None, :], 0.0))
            logk[i:i + 20_000] = np.log(k.mean(1) + 1e-300) - np.sum(np.log(np.diag(Lk))) - 1.5 * np.log(TWO_PI)
        logq = np.logaddexp(np.log(0.8) + logk, np.log(0.2) + prior.log_shape_density(lnP2, e2))
        newp = evaluate(lnP2, e2, M02, logq)
        ess_hist.append(_ess(newp["logw"]))
        use = [newp] if rd == 0 else use + [newp]                     # after the first redraw, the prior-only round is dropped
        if verbose:
            print(f"   round {rd + 1}: {len(lnP2)} draws, effective {ess_hist[-1]:.0f}, widths {np.round(sd, 4)}")
    out = {k: np.concatenate([p[k] for p in use]) for k in use[0] if not k.startswith("_")}
    if "_seen" in use[0]:
        lb = np.concatenate([p["_lw_before_seen"] for p in use]); seen = np.concatenate([p["_seen"] for p in use]); wb = np.exp(lb - lb.max())
        meta["frac_removed_as_visible"] = float(wb[seen].sum() / wb.sum())
    lw = out["logw"]
    meta.update({"n_orbits": int(len(lw)), "ess_rounds": [round(x) for x in ess_hist], "inflate": star.inflate, "chi2_alone": star.chi2_alone,
                 "chi2_best": float(out["chi2"].min()), "ess": round(_ess(lw[np.isfinite(lw)])) if np.isfinite(lw).any() else 0})
    # Is there anything there? How much better the best orbit fits than a lone star, per number spent (7), in units of
    # the leftover scatter. Sky path only (velocities are not in it). Quiet stars and pure noise stay under about 3.
    meta["signal"] = round(float((meta["chi2_alone"] - meta["chi2_best"]) / 7.0 / max(meta["chi2_best"] / dof, 1e-9)), 2)
    meta["detected"] = "yes" if meta["signal"] >= SIGNAL_CLEAR else "weak" if meta["signal"] >= SIGNAL_WEAK else "no"
    if star.persp:
        meta.update({"rv_prior_kms": star.persp["rv_prior"], "rv_sigma_kms": star.persp["rv_sigma"], "rv_source": star.persp["source"],
                     "rv_alone_kms": round(star.persp["rv_applied"] + star.rv_alone, 1)})
    out["meta"] = meta
    return out


# ----------------------------------------------------------------------------------------------------------------
# Ground velocities
def star_rv(o, t_jd, plx, idx=None):
    """Line-of-sight velocity of the star (m/s) for each orbit at each time, up to an overall sign: Gaia's sky
    positions cannot tell which half of the orbit is nearer to us. Shape (n_orbits, n_times)."""
    sl = slice(None) if idx is None else idx
    P, e, M0, a, inc, w = o["P_yr"][sl, None], o["e"][sl, None], o["M0"][sl, None], o["a_mas"][sl, None], o["inc"][sl, None], o["omega"][sl, None]
    E = kepler(M0 + TWO_PI * ((t_jd[None, :] - JD2017_5) / 365.25) / P, e)
    Edot = (TWO_PI / P) / (1 - e * np.cos(E))
    dX, dY = -np.sin(E) * Edot, np.sqrt(1 - e * e) * np.cos(E) * Edot
    return (a / plx) * np.sin(inc) * (dX * np.sin(w) + dY * np.cos(w)) * AU_YR_MS


def rv_prepare(rv, bin_days=30.0, floor_ms=2.0):
    """Ground velocities boiled down for slow companions: an error floor from the scatter left after a smooth curve
    per instrument (inner planets and stellar noise are scatter to us), then 30-day averages per instrument."""
    ties = [t for t in rv.attrs.get("ties", []) if {t[0], t[1]} <= set(rv.instrument)]      # (instrument a, instrument b, sigma): b - a is 0 +- sigma
    tied = {t[0]: t[1] for t in ties} | {t[1]: t[0] for t in ties}
    rv = rv.dropna(subset=["bjd", "rv_ms"]).copy(); rv["err_ms"] = rv.err_ms.fillna(rv.err_ms.median()).fillna(5.0)
    parts = []; jits = {}
    groups = sorted(rv.groupby("instrument"), key=lambda kv: -len(kv[1]))                  # big groups first: a tied small one borrows its partner's jitter
    for inst, g in groups:
        if len(g) < 3 and not (inst in tied and tied[inst] in jits):
            continue                                                 # too few points to stand alone (a free offset would eat them)
        if len(g) >= 3:
            ty = (g.bjd - g.bjd.mean()) / 3652.5; deg = min(3, len(g) // 6)
            res = g.rv_ms - np.polyval(np.polyfit(ty, g.rv_ms, deg, w=1 / g.err_ms), ty)
            jit = np.sqrt(max(float(np.var(res)) * len(g) / max(len(g) - deg - 1, 1) - float(np.median(g.err_ms)) ** 2, floor_ms**2))
        else:
            jit = jits[tied[inst]]
        jits[inst] = jit
        g = g.assign(e2=g.err_ms**2 + jit**2, bin=np.floor(g.bjd / bin_days))
        for _, b in g.groupby("bin"):
            w = 1 / b.e2; parts.append((float(np.sum(w * b.bjd) / w.sum()), float(np.sum(w * b.rv_ms) / w.sum()), float(w.sum() ** -0.5), inst, jit))
    d = pd.DataFrame(parts, columns=["bjd", "rv_ms", "err_ms", "instrument", "jit"])
    t = d.bjd.to_numpy(float); err = d.err_ms.to_numpy(float)
    dm = pd.get_dummies(d.instrument); D = dm.to_numpy(float) / err[:, None]; vw = d.rv_ms.to_numpy(float) / err
    used = [t for t in ties if t[0] in dm.columns and t[1] in dm.columns]
    for a, b, sig in used:                                           # one more "measurement" per tie: offset(b) - offset(a) = 0 +- sig
        row = np.zeros(D.shape[1]); row[list(dm.columns).index(b)] = 1.0 / sig; row[list(dm.columns).index(a)] = -1.0 / sig
        D = np.vstack([D, row]); vw = np.r_[vw, 0.0]
    Q, _ = np.linalg.qr(D); vp = vw - Q @ (Q.T @ vw)
    return {"t": t, "err": err, "Q": Q, "vp": vp, "chi_flat": float(vp @ vp), "npad": len(used),
            "info": {"tied": [f"{a} to {b} within {s} m/s" for a, b, s in used], "n": int(len(rv)), "bins": int(len(d)), "years": round(float(np.ptp(t) / 365.25), 1), "from": round(float(YR(t.min())), 1), "to": round(float(YR(t.max())), 1),
                     "jitter_ms": {k: round(float(v), 1) for k, v in d.groupby("instrument").jit.first().items()}}}


def rv_log_like(o, rvp, plx, chunk=20_000):
    """log likelihood of the ground velocities for every orbit: an offset per instrument is solved exactly, and both
    signs of the line-of-sight direction are tried and averaged."""
    n = len(o["P_yr"]); ll = np.empty(n); Q, vp, chi_flat = rvp["Q"], rvp["vp"], rvp["chi_flat"]
    for i in range(0, n, chunk):
        sl = slice(i, min(i + chunk, n))
        mod = star_rv(o, rvp["t"], plx, sl) / rvp["err"][None, :]
        if rvp.get("npad"):
            mod = np.c_[mod, np.zeros((mod.shape[0], rvp["npad"]))]         # the orbit does not touch the tie rows
        mp = mod - (mod @ Q) @ Q.T
        cross, mm = mp @ vp, np.sum(mp * mp, axis=1)
        ll[sl] = np.logaddexp(-0.5 * (chi_flat - 2 * cross + mm), -0.5 * (chi_flat + 2 * cross + mm)) - np.log(2)
    return ll


# ----------------------------------------------------------------------------------------------------------------
# Summaries
def wquant(x, logw, q):
    ok = np.isfinite(logw) & np.isfinite(x); x, w = x[ok], np.exp(logw[ok] - logw[ok].max())
    o = np.argsort(x); cw = np.cumsum(w[o]); return np.interp(np.asarray(q) * cw[-1], cw, x[o])


def summarise(o, mstar=None, key="logw"):
    lw = o[key]; ok = np.isfinite(lw); w = np.exp(lw[ok] - lw[ok].max()); w /= w.sum()
    mj = o["m"][ok] * MJUP; s = dict(o["meta"]); s["ess"] = round(_ess(lw[ok]))
    s["prior"] = "pop" if key == "logw_pop" else s["prior"]
    for name, x in (("mass_mjup", o["m"] * MJUP), ("P_yr", o["P_yr"]), ("a_au", o["a_au"]), ("e", o["e"]), ("inc_deg", np.degrees(o["inc"])), ("sep_now_arcsec", o["sep"])):
        s[name] = [round(float(v), 3) for v in wquant(x, lw, [0.025, 0.16, 0.5, 0.84, 0.975])]
    s["p_planet"] = round(float(w[mj < 13].sum()), 3); s["p_brown_dwarf"] = round(float(w[(mj >= 13) & (mj < 78.5)].sum()), 3); s["p_star"] = round(float(w[mj >= 78.5].sum()), 3)
    pa = np.degrees(np.arctan2(o["east"][ok], o["north"][ok])); c, sn = np.sum(w * np.cos(np.radians(pa))), np.sum(w * np.sin(np.radians(pa)))
    s["pa_now_deg"] = round(float(np.degrees(np.arctan2(sn, c)) % 360), 1); s["pa_now_spread_deg"] = round(float(np.degrees(np.sqrt(max(-2 * np.log(np.hypot(c, sn)), 0)))), 1)
    return s


def describe(label, s):
    q = lambda k, f="{:.1f}": "{} ({} to {})".format(f.format(s[k][2]), f.format(s[k][1]), f.format(s[k][3]))  # noqa: E731
    flag = {"no": "NOTHING CLEAR THERE", "weak": "weak signal", "yes": "signal"}.get(s.get("detected"), "")
    head = f"[{flag}, score {s['signal']:.1f}; quiet stars stay under 3] " if flag else ""
    if s.get("detected") == "no":
        head += "(the ranges below are what a companion would have to be IF one is there) "
    return (f"{label}: {head}mass {q('mass_mjup')} Jupiters [95%: {s['mass_mjup'][0]:.1f} to {s['mass_mjup'][4]:.0f}], lap {q('P_yr')} yr, "
            f"distance from star {q('a_au')} au, e {q('e', '{:.2f}')}, tilt {q('inc_deg', '{:.0f}')} deg | planet {s['p_planet']:.0%}, brown dwarf {s['p_brown_dwarf']:.0%}, star {s['p_star']:.0%} | "
            f"now {q('sep_now_arcsec', '{:.2f}')} arcsec toward {s['pa_now_deg']:.0f} +- {s['pa_now_spread_deg']:.0f} deg | effective orbits {s['ess']}, rounds {s['ess_rounds']}, errors x{s['inflate']:.2f}"
            + (f", {s['frac_removed_as_visible']:.0%} of the cloud ruled out as 'Gaia would have listed it'" if s.get("frac_removed_as_visible") else ""))


# ----------------------------------------------------------------------------------------------------------------
# Running on our stars
_cache = {}


def tables():
    if not _cache:
        import dr4_epochs as D
        _cache["D"] = D
        _cache["ranked"] = pd.read_csv(REPO / "data/dr4/ranked.csv", dtype={"sid": str})
        hg = pd.read_parquet(REPO / "data/cache/hgca_full.parquet"); _cache["hgca"] = {str(k): v for k, v in zip(hg.Gaia, hg.itertuples())}
        nbf = REPO / "data/cache/slow_pull_neighbours.parquet"
        _cache["nb_targets"] = set(pd.read_parquet(nbf, columns=["target"]).target.astype(str)) if nbf.exists() else set()
        rvf = {}
        for f in (REPO / "data/dossiers").glob("*/identity.json"):
            try:
                gid = json.loads(f.read_text()).get("gaia_dr3")
            except Exception:  # noqa: BLE001
                continue
            if gid and (f.parent / "rv.csv").exists():
                rvf[str(gid)] = f.parent / "rv.csv"
        _cache["rv"] = rvf
        cf = REPO / "data/cache/harps_rvcat.parquet"                 # ESO's public HARPS catalogue, cleaned by scripts/harps_rvcat.py
        cats = [pd.read_parquet(f).reindex(columns=["sid", "bjd", "rv_ms", "err_ms", "instrument", "tie_sigma"]) for f in (cf, REPO / "data/cache/carmenes_dr1.parquet") if f.exists()]   # + CARMENES DR1 (scripts/carmenes_rvcache.py)
        _cache["rvcat"] = {k: g for k, g in pd.concat(cats, ignore_index=True).groupby("sid")} if cats else {}
        mf = REPO / "shared/targets/motions.csv"
        _cache["motions"] = pd.read_csv(mf, dtype={"source_id": str}).drop_duplicates("source_id").set_index("source_id") if mf.exists() else pd.DataFrame()
    return _cache


SIMBAD_RV = REPO / "data/cache/simbad_rv.csv"


def simbad_rv(sids):
    """Catalogued line-of-sight speeds from SIMBAD for Gaia DR3 ids, cached in data/cache/simbad_rv.csv (a row with
    an empty speed means SIMBAD was asked and has none). Returns {sid: (speed, error)}. Failures are swallowed."""
    import io, urllib.parse, urllib.request
    have = pd.read_csv(SIMBAD_RV, dtype={"sid": str}) if SIMBAD_RV.exists() else pd.DataFrame(columns=["sid", "rv", "err", "bib"])
    todo = [str(s) for s in sids if str(s) not in set(have.sid)]
    for i in range(0, len(todo), 60):
        chunk = todo[i:i + 60]; inl = ",".join(f"'Gaia DR3 {s}'" for s in chunk)
        q = f"SELECT i.id AS gid, b.rvz_radvel AS rv, b.rvz_err AS err, b.rvz_bibcode AS bib FROM basic AS b JOIN ident AS i ON i.oidref = b.oid WHERE i.id IN ({inl})"
        u = "https://simbad.harvard.edu/simbad/sim-tap/sync?" + urllib.parse.urlencode({"request": "doQuery", "lang": "adql", "format": "csv", "query": q})
        try:
            got = pd.read_csv(io.StringIO(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=120).read().decode()))
        except Exception:  # noqa: BLE001
            continue
        got["sid"] = got.gid.astype(str).str.replace("Gaia DR3 ", "").str.strip()
        got = pd.concat([got[["sid", "rv", "err", "bib"]], pd.DataFrame({"sid": [s for s in chunk if s not in set(got.sid)]})])
        have = pd.concat([have, got], ignore_index=True).drop_duplicates("sid"); SIMBAD_RV.parent.mkdir(parents=True, exist_ok=True); have.to_csv(SIMBAD_RV, index=False)
    have = have[have.rv.notna() & (have.rv.abs() < 400)]              # a few SIMBAD entries are junk too (one star is listed at 970 km/s)
    return {s: (float(r), float(e) if e == e else 5.0) for s, r, e in zip(have.sid, have.rv, have.err)}


def speed_prior(sid):
    """What we know of the star's line-of-sight speed, for Star(persp=...). SIMBAD first; else the value dr4_epochs
    used (Gaia's own), unless it is over 150 km/s and unconfirmed (Gaia's faint-star speeds are sometimes junk: L 788-34
    is listed at 308); else unknown, 0 +- 60 km/s, which covers nearly every star near the Sun."""
    T = tables(); sid = str(sid)
    if sid not in T["motions"].index:
        return None
    m = T["motions"].loc[sid]
    if not np.isfinite([m.pmra, m.pmdec, m.parallax]).all():
        return None
    applied = float(m.rv_kms) if np.isfinite(m.rv_kms) else 0.0
    sb = simbad_rv([sid]).get(sid)
    if sb:
        prior, sigma, src = sb[0], max(sb[1], 2.0), "SIMBAD"
    elif np.isfinite(m.rv_kms) and abs(m.rv_kms) < 150:
        prior, sigma, src = float(m.rv_kms), 15.0, "Gaia"
    else:
        prior, sigma, src = 0.0, 60.0, "unknown"
    return {"pmra": float(m.pmra), "pmdec": float(m.pmdec), "plx": float(m.parallax), "rv_applied": applied, "rv_prior": prior,
            "rv_offset": prior - applied, "rv_sigma": sigma, "source": src}


def find(name):
    r = tables()["ranked"]
    hit = r[(r.sid == str(name)) | (r.label.str.lower() == str(name).lower())]
    if not len(hit):
        hit = r[r.label.str.lower().str.contains(str(name).lower(), regex=False)]
    return hit.iloc[0] if len(hit) else None


def run_star(x, prior_kind="flat", use_hip=True, use_rv=True, use_visible=True, drift=False, use_gaia_pm_row=True, gaia_row_inflate=2.0, use_persp=True, use_ties=True, **kw):
    T = tables(); sid = str(x.sid); mstar, plx = float(x.mstar_msun) if x.mstar_msun == x.mstar_msun else 1.0, float(x.parallax_mas)
    ep = T["D"].load_epochs(int(sid))
    star = Star(ep, T["hgca"].get(sid) if use_hip else None, drift=drift, use_gaia_pm_row=use_gaia_pm_row, gaia_row_inflate=gaia_row_inflate,
                persp=speed_prior(sid) if use_persp else None)
    rv = None
    if use_rv:
        parts = []
        if sid in T["rv"]:
            parts.append(pd.read_csv(T["rv"][sid]).dropna(subset=["bjd", "rv_ms"])[["bjd", "rv_ms", "err_ms", "instrument"]])
        c = T["rvcat"].get(sid)
        if c is not None:                                             # catalogue HARPS points the dossier does not already cover
            if parts and parts[0].instrument.astype(str).str.contains("HARPS").any():
                c = c[c.bjd > parts[0][parts[0].instrument.astype(str).str.contains("HARPS")].bjd.max() + 1.0]
            parts.append(c[["bjd", "rv_ms", "err_ms", "instrument"]])
        d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["bjd"])
        if use_ties and c is not None and len(c) and {"HARPScat-pre", "HARPScat-post"} <= set(c.instrument) and np.isfinite(c.tie_sigma.iloc[0]):
            d.attrs["ties"] = [("HARPScat-pre", "HARPScat-post", float(c.tie_sigma.iloc[0]))]      # the 2015 step is known: see harps_rvcat.FIBRE_STEP
        if len(d) >= 8 and np.ptp(d.bjd) > 2 * 365.25:
            rv = d
    prior = Prior(prior_kind, P_lo_yr=max(0.75 * star.span_yr, 2.0), mstar=mstar)
    o = fit(star, mstar, plx, prior=prior, g_star=float(x.g), has_neighbour_check=use_visible and sid in T["nb_targets"], rv=rv, **kw)
    o["_star"] = star; o["meta"]["span_yr"] = star.span_yr
    return o, summarise(o, mstar)


BATCH_OUT = REPO / "shared/results/arcfit.csv"


def batch(sids, out=BATCH_OUT):
    """Every star in `sids` with everything we hold (Hipparcos, velocities, Gaia's source list); one row per star,
    both priors. Resumable: stars already in the file are skipped."""
    import time
    done = pd.read_csv(out, dtype={"sid": str}) if out.exists() else pd.DataFrame(columns=["sid"])
    rows = done.to_dict("records"); have = set(done.sid)
    simbad_rv([str(s) for s in sids])                                 # one batched lookup up front
    for k, sid in enumerate(sids, 1):
        if str(sid) in have:
            continue
        x = find(sid); t0 = time.time()
        try:
            o, s = run_star(x)
        except Exception as ex:  # noqa: BLE001
            print("failed", sid, str(ex)[:100], flush=True); continue
        sp = summarise(o, key="logw_pop")
        row = {"sid": str(x.sid), "label": x.label, "g": x.g, "mstar": x.mstar_msun, "dist_ly": round(3261.6 / x.parallax_mas, 1), "hip": s["hip"], "rv_bins": (s.get("rv") or {}).get("bins", 0),
               "rv_years": (s.get("rv") or {}).get("years", 0), "inflate": round(s["inflate"], 2), "ess": s["ess"], "ess_pop": sp["ess"], "visible_cut": round(s.get("frac_removed_as_visible", 0.0), 3),
               "signal": s["signal"], "detected": s["detected"], "rv_prior_kms": s.get("rv_prior_kms"), "rv_sigma_kms": s.get("rv_sigma_kms"), "rv_source": s.get("rv_source"), "rv_alone_kms": s.get("rv_alone_kms")}
        for tag, q in (("", s), ("_pop", sp)):
            for name in ("mass_mjup", "P_yr", "a_au", "e", "inc_deg", "sep_now_arcsec"):
                for j, lab in ((0, "lo95"), (1, "lo"), (2, "med"), (3, "hi"), (4, "hi95")):
                    row[f"{name}_{lab}{tag}"] = q[name][j]
            for name in ("p_planet", "p_brown_dwarf", "p_star", "pa_now_deg", "pa_now_spread_deg"):
                row[name + tag] = q[name]
        rows.append(row); pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[{k}/{len(sids)} {time.time() - t0:.0f}s] " + describe(x.label, s), flush=True)
        print("        census prior: " + describe(x.label, sp).split(": ", 1)[1].split(" | now")[0], flush=True)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--batch" in sys.argv:           # arcfit.py --batch [file with one Gaia id per line]; default: the atlas's unseen sub-stellar candidates
        if args:
            ids = [ln.split(",")[0].strip() for ln in Path(args[0]).read_text().splitlines() if ln.strip() and ln[0].isdigit()]
        else:
            at = pd.read_csv(REPO / "shared/results/slow_pull_atlas.csv", dtype={"sid": str})
            ids = list(at[at.verdict.isin(["unseen: could be planet-mass", "unseen: could be a brown dwarf"])].sort_values("acc_snr", ascending=False).sid)
        batch(ids); sys.exit(0)
    for name in args:
        x = find(name)
        if x is None:
            print("not found:", name); continue
        for label, kw in (("Gaia alone", dict(use_hip=False, use_rv=False)), ("+ Hipparcos", dict(use_rv=False)), ("+ velocities", dict())):
            o, s = run_star(x, verbose="--verbose" in sys.argv, **kw)
            if label == "+ Hipparcos" and not s["hip"]:
                continue
            if label == "+ velocities" and "rv" not in s:
                continue
            print(describe(f"{x.label} [{label}]", s))
            print("        census prior: " + describe(x.label, summarise(o, key="logw_pop")).split(": ", 1)[1].split(" | now")[0])
