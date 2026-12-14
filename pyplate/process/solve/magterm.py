"""The magnitude term of the astrometric solution: a shift of the measured
source positions that depends on the magnitude and varies linearly across
the plate (design/astrometry_magterm.md).

The residuals source minus reference star (pixels) of all solutions of a
plate are fitted with

    r = P_s(u, v) + sum_{k=1..3} (a_k + b_k u + c_k v) L_k(w)

where ``u``, ``v`` are the pixel coordinates scaled to [-1, 1] over the
image, ``w`` is ``mag_auto`` scaled to [-1, 1] over its 1--99 % range among
the matches (and clipped to it), ``L_k`` are Legendre polynomials, and
``P_s`` is a cubic in ``u``, ``v`` for each solution ``s``, the part that the
WCS of the solution takes up. The magnitude part is shared by all solutions.
The correction of a source is the magnitude part at its ``w`` minus the
magnitude part at the median magnitude of the matches.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from astropy.table import Table
from numpy.polynomial import legendre

# Least number of matched reference stars for fitting the term
MIN_MATCHES = 500

# The term is applied if it lowers the held-out cell score of the bright
# stars by at least MIN_GAIN_BRIGHT and raises the score of the faint stars
# by at most MAX_LOSS_FAINT (pixels)
MIN_GAIN_BRIGHT = 0.03
MAX_LOSS_FAINT = 0.02

# Bright stars of the cell score: Gaia G below this
GMAG_BRIGHT = 12.

# Cell score: grid of NUM_CELLS x NUM_CELLS cells, cells with at least
# MIN_CELL_STARS stars
NUM_CELLS = 6
MIN_CELL_STARS = 15

# Degree in magnitude
MAG_DEGREE = 3

# Linear position terms of the magnitude part, in this order
POS_TERMS = ('constant', 'u', 'v')


def scale(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Values scaled from [lo, hi] to [-1, 1] and clipped to it."""
    return np.clip(2. * (np.asarray(v, dtype=float) - lo) / (hi - lo) - 1.,
                   -1., 1.)


def position_columns(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The cubic in u, v: Legendre products of total degree up to 3."""
    vx, vy = legendre.legvander(u, 3), legendre.legvander(v, 3)
    return np.column_stack([vx[:, i] * vy[:, j]
                            for i in range(4) for j in range(4 - i)])


def magnitude_columns(u: np.ndarray, v: np.ndarray,
                      w: np.ndarray) -> np.ndarray:
    """The magnitude part: L_k(w) times (1, u, v), k = 1..MAG_DEGREE, in the
    order of the coefficients of :class:`MagnitudeTerm`."""
    lw = legendre.legvander(w, MAG_DEGREE)
    return np.column_stack([lw[:, k] * p for k in range(1, MAG_DEGREE + 1)
                            for p in (np.ones_like(u), u, v)])


@dataclass
class MagnitudeTerm:
    """The fitted magnitude part and what is needed to evaluate it.

    Attributes
    ----------
    coeff_x, coeff_y
        Coefficients (pixels), shape (MAG_DEGREE, 3): magnitude order k
        (1..MAG_DEGREE) by position term (constant, u, v).
    mag_min, mag_max
        The ``mag_auto`` range that is scaled to [-1, 1].
    mag_ref
        The ``mag_auto`` with zero correction.
    imwidth, imheight
        Image size, the range of the scaled coordinates.
    """

    coeff_x: np.ndarray
    coeff_y: np.ndarray
    mag_min: float
    mag_max: float
    mag_ref: float
    imwidth: int
    imheight: int

    def correction(self, x: np.ndarray, y: np.ndarray,
                   mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The shift of the given sources (pixels), to be subtracted from
        their positions; zero where the magnitude is not finite."""
        x, y, mag = (np.asarray(a, dtype=float) for a in (x, y, mag))
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(mag)
        dx, dy = np.zeros(len(x)), np.zeros(len(x))
        u = scale(x[ok], 0., self.imwidth)
        v = scale(y[ok], 0., self.imheight)
        w0 = scale(self.mag_ref, self.mag_min, self.mag_max)
        a = (magnitude_columns(u, v, scale(mag[ok], self.mag_min,
                                           self.mag_max))
             - magnitude_columns(u, v, np.full(ok.sum(), w0)))
        dx[ok] = a @ self.coeff_x.ravel()
        dy[ok] = a @ self.coeff_y.ravel()
        return dx, dy

    def table(self) -> Table:
        """The coefficients as the rows of the ``astrom_magterm`` table."""
        t = Table(names=('axis', 'pos_term', 'mag_order', 'coeff'),
                  dtype=(int, int, int, float))

        for axis, coeff in ((1, self.coeff_x), (2, self.coeff_y)):
            for k in range(MAG_DEGREE):
                for p in range(len(POS_TERMS)):
                    t.add_row((axis, p, k + 1, coeff[k, p]))

        return t


@dataclass
class MagtermFit:
    """Result of :func:`fit`: the term, the decision and the diagnostics
    (the ``magterm_*`` columns of ``solution_set``)."""

    term: MagnitudeTerm
    applied: bool
    num_matches: int
    score_bright_before: float
    score_bright_after: float
    score_faint_before: float
    score_faint_after: float
    center_x: float
    center_y: float
    center_xerr: float
    center_yerr: float


def design_matrix(u: np.ndarray, v: np.ndarray, w: np.ndarray,
                  sol_index: np.ndarray, num_solutions: int,
                  with_mag: bool = True) -> np.ndarray:
    """Columns of the fit: a cubic in u, v per solution, then the magnitude
    part shared by all solutions."""
    pos = position_columns(u, v)
    cols = [pos * (sol_index == s)[:, None] for s in range(num_solutions)]

    if with_mag:
        cols.append(magnitude_columns(u, v, w))

    return np.column_stack(cols)


def robust_fit(a: np.ndarray, rx: np.ndarray, ry: np.ndarray,
               nsigma: float = 3., niter: int = 5
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares fit of rx and ry with the columns a, clipping at
    nsigma times the robust scatter of the residual distance. Returns the
    coefficients of x and y and the mask of the rows kept."""
    keep = np.ones(len(rx), bool)

    for _ in range(niter):
        cx = np.linalg.lstsq(a[keep], rx[keep], rcond=None)[0]
        cy = np.linalg.lstsq(a[keep], ry[keep], rcond=None)[0]
        res = np.hypot(rx - a @ cx, ry - a @ cy)
        sigma = 1.4826 * np.median(res[keep])
        keep = res < nsigma * max(sigma, 0.1)

    return cx, cy, keep


def cell_score(x: np.ndarray, y: np.ndarray, rx: np.ndarray, ry: np.ndarray,
               imwidth: int, imheight: int) -> float:
    """Median over the cells of a NUM_CELLS x NUM_CELLS grid of the length
    of the median residual in the cell; cells with fewer than
    MIN_CELL_STARS stars are left out (NaN if all are)."""
    cx = np.clip((x / imwidth * NUM_CELLS).astype(int), 0, NUM_CELLS - 1)
    cy = np.clip((y / imheight * NUM_CELLS).astype(int), 0, NUM_CELLS - 1)
    cell = cx * NUM_CELLS + cy
    off = []

    for c in np.unique(cell):
        m = cell == c

        if m.sum() >= MIN_CELL_STARS:
            off.append(np.hypot(np.median(rx[m]), np.median(ry[m])))

    return float(np.median(off)) if off else np.nan


def radial_center(coeff_x: np.ndarray, coeff_y: np.ndarray, imwidth: int,
                  imheight: int) -> tuple[float, float]:
    """Centre (pixels) of the radial field that best matches the magnitude
    part: dx = A_k (x - x0), dy = A_k (y - y0) for each magnitude order."""
    hw, hh = imwidth / 2., imheight / 2.
    # b_k^x = A_k hw, c_k^y = A_k hh
    amp = ((coeff_x[:, 1] * hw + coeff_y[:, 2] * hh) / (hw ** 2 + hh ** 2))
    norm = np.sum(amp ** 2)

    if norm == 0:
        return np.nan, np.nan

    # a_k^x = A_k (hw - x0), a_k^y = A_k (hh - y0)
    x0 = hw - np.sum(coeff_x[:, 0] * amp) / norm
    y0 = hh - np.sum(coeff_y[:, 0] * amp) / norm
    return float(x0), float(y0)


def _covariance(a: np.ndarray, r: np.ndarray, coeff: np.ndarray) -> np.ndarray:
    """Covariance of least-squares coefficients."""
    res = r - a @ coeff
    s2 = np.sum(res ** 2) / max(len(r) - a.shape[1], 1)
    return s2 * np.linalg.pinv(a.T @ a)


def fit(x: np.ndarray, y: np.ndarray, mag: np.ndarray, gmag: np.ndarray,
        sol_index: np.ndarray, rx: np.ndarray, ry: np.ndarray,
        num_solutions: int, imwidth: int, imheight: int) -> MagtermFit | None:
    """
    Fit the magnitude term to matched sources and decide whether to apply
    it.

    The decision fits half of the matches (fixed random split) with and
    without the magnitude part and compares the cell scores of the other
    half, for bright (G < GMAG_BRIGHT) and faint stars. The term that is
    returned is fitted to all matches.

    Parameters
    ----------
    x, y
        Source positions (pixels).
    mag
        Instrumental magnitudes (``mag_auto``) of the sources.
    gmag
        Gaia G magnitudes of the matched stars.
    sol_index
        Index of the solution of each match (0 .. num_solutions-1).
    rx, ry
        Residuals: source minus reference star position (pixels).
    num_solutions, imwidth, imheight
        Number of solutions and image size.

    Returns
    -------
    MagtermFit or None
        None if there are fewer than MIN_MATCHES matches.

    """
    ok = (np.isfinite(x) & np.isfinite(y) & np.isfinite(mag)
          & np.isfinite(rx) & np.isfinite(ry))
    x, y, mag, gmag = x[ok], y[ok], mag[ok], gmag[ok]
    sol_index, rx, ry = sol_index[ok], rx[ok], ry[ok]
    n = len(x)

    if n < MIN_MATCHES:
        return None

    mag_min, mag_max = np.percentile(mag, [1, 99])
    u, v = scale(x, 0., imwidth), scale(y, 0., imheight)
    w = scale(mag, mag_min, mag_max)

    # Decision on held-out stars
    half = np.random.default_rng(0).random(n) < 0.5
    test = ~half
    bright = gmag < GMAG_BRIGHT
    scores = {}

    for with_mag in (False, True):
        a = design_matrix(u, v, w, sol_index, num_solutions, with_mag)
        cx, cy, _ = robust_fit(a[half], rx[half], ry[half])
        ex, ey = rx - a @ cx, ry - a @ cy

        for name, sel in (('bright', test & bright), ('faint', test & ~bright)):
            scores[name, with_mag] = cell_score(x[sel], y[sel], ex[sel],
                                                ey[sel], imwidth, imheight)

    gain = scores['bright', False] - scores['bright', True]
    loss = scores['faint', True] - scores['faint', False]
    applied = bool(gain >= MIN_GAIN_BRIGHT and loss <= MAX_LOSS_FAINT)

    # The term fitted to all matches
    a = design_matrix(u, v, w, sol_index, num_solutions)
    cx, cy, keep = robust_fit(a, rx, ry)
    nq = MAG_DEGREE * len(POS_TERMS)
    term = MagnitudeTerm(coeff_x=cx[-nq:].reshape(MAG_DEGREE, -1),
                         coeff_y=cy[-nq:].reshape(MAG_DEGREE, -1),
                         mag_min=float(mag_min), mag_max=float(mag_max),
                         mag_ref=float(np.median(mag[keep])),
                         imwidth=imwidth, imheight=imheight)

    # Radial centre, with errors from the covariance of the coefficients
    center_x, center_y = radial_center(term.coeff_x, term.coeff_y,
                                       imwidth, imheight)
    rng = np.random.default_rng(1)
    draws_x = rng.multivariate_normal(
        cx[-nq:], _covariance(a[keep], rx[keep], cx)[-nq:, -nq:], 200)
    draws_y = rng.multivariate_normal(
        cy[-nq:], _covariance(a[keep], ry[keep], cy)[-nq:, -nq:], 200)
    centers = np.array([radial_center(dx.reshape(MAG_DEGREE, -1),
                                      dy.reshape(MAG_DEGREE, -1),
                                      imwidth, imheight)
                        for dx, dy in zip(draws_x, draws_y)])

    return MagtermFit(term=term, applied=applied, num_matches=int(keep.sum()),
                      score_bright_before=scores['bright', False],
                      score_bright_after=scores['bright', True],
                      score_faint_before=scores['faint', False],
                      score_faint_after=scores['faint', True],
                      center_x=center_x, center_y=center_y,
                      center_xerr=float(np.nanstd(centers[:, 0])),
                      center_yerr=float(np.nanstd(centers[:, 1])))
