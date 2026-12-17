"""The magnitude term of the astrometric solution: a shift of the measured
source positions that depends on the magnitude and varies linearly across
the plate (design/astrometry_magterm.md).

The residuals source minus reference star (pixels) of all solutions of a
plate are fitted with

    r = P_s(u, v) + sum_{k=1..3} (a_k + b_k u + c_k v) L_k(w)

where ``u``, ``v`` are the pixel coordinates scaled to [-1, 1] over the
image, ``w`` is ``mag_iso`` (:data:`MAG_COLUMN`) scaled to [-1, 1] over
its range among the matches (MAG_RANGE, and clipped to it), ``L_k`` are Legendre polynomials, and
``P_s`` is a cubic in ``u``, ``v`` for each solution ``s``, the part that the
WCS of the solution takes up. The magnitude part is shared by all solutions.
The correction of a source is the magnitude part at its ``w`` minus the
magnitude part at the median magnitude of the matches.

Where the shift does not grow linearly towards the edge (coma of a
reflector), a radial part about the optical centre ``(x0, y0)`` is added,

    e_r rho F(q),  q = mag_iso + 5 log10(rho),

``rho`` the distance from ``(x0, y0)`` over the half-diagonal of the
image (held at ``rho_max``, the largest ``rho`` of the matches) and ``e_r``
the unit vector away from it. The isophotal centroid of a comatic image
shifts by how much of its tail lies above the detection threshold, and the
tail spreads over an area that grows as rho^2: ``q`` is the magnitude of
the image per that area. ``F`` is a linear spline in ``q`` with knots every
Q_STEP from ``mag_min + 5 log10(RHO_MIN)`` to ``mag_max``, held beyond them.
The correction of a source is ``rho (F(q) - F(q_ref))``, ``q_ref`` the ``q``
of the reference magnitude at the same ``rho``. The optical centre is
fitted; the radial part is used only if it improves the held-out cell
scores (:func:`fit`).

The matches are found from the inside out (:func:`fit_inside_out`): in
the inner zone at the scan centre within MATCH_RADIUS, then ring by ring
around the positions that the fit so far predicts, within MATCH_NSIGMA
times the scatter measured in the ring before (at least MATCH_RADIUS) and
within the magnitude tolerance of the plate's relation of mag_iso with G.
A star that is not matched so is matched with a source whose isophote
contains its predicted position: the centroid of a large (comatic) image
can lie farther from the star than the scatter of the ring allows.
The stars are weighted with the inverse of the scatter at their radius.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from astropy.table import Table
from numpy.polynomial import legendre
from scipy.optimize import minimize

try:
    from scipy.spatial import cKDTree as KDT
except ImportError:
    from scipy.spatial import KDTree as KDT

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

# Range of the magnitude part: these percentiles of mag_iso of the
# matches (all of them: the brightest stars have the largest shifts)
MAG_RANGE = (0, 100)

# Linear position terms of the magnitude part, in this order
POS_TERMS = ('constant', 'u', 'v')

# Knots of the radial part: every Q_STEP magnitudes in q = mag_iso +
# 5 log10(rho), from the brightest magnitude at RHO_MIN to the faintest at
# rho = 1 (the half-diagonal of the image)
Q_STEP = 1.
RHO_MIN = 0.1

# The radial part is used if it lowers the sum of the held-out cell scores
# of the bright and the faint stars by at least MIN_GAIN_RADIAL and raises
# neither by more than MAX_LOSS_RADIAL (pixels)
MIN_GAIN_RADIAL = 0.03
MAX_LOSS_RADIAL = 0.02

# Resamplings of the matches for the errors of the optical centre; the
# centre is reliable if both errors are at most MAX_CENTER_ERR_FRAC of the
# half-diagonal and it lies farther than EDGE_FRAC of the half-diagonal
# from the image edges (a centre at the edge is the bound of the fit, not a
# measurement); otherwise the radial part is not used
NUM_BOOTSTRAP = 20
MAX_CENTER_ERR_FRAC = 0.05
EDGE_FRAC = 0.01

# Plate magnitude of the term: mag_iso, measured over the same pixels above
# the detection threshold as the isophotal position x_source, and the plate
# magnitude of the photometry
MAG_COLUMN = 'mag_iso'

# Inside-out matching: inner zone and ring width as fractions of the
# half-diagonal of the image; match radius MATCH_NSIGMA times the scatter
# of the ring before, at least MATCH_RADIUS (pixels); magnitude tolerance
# MATCH_NSIGMA times the robust scatter of mag_iso about the relation
# with G, at least MIN_MAG_TOLERANCE; the position part is linear until
# the zone reaches CUBIC_FRAC of the half-diagonal (a cubic fitted on a
# small zone extrapolates badly)
INNER_FRAC = 0.15
RING_FRAC = 0.10
# the radial part predicts the next ring once this many rings are matched
RADIAL_MIN_RINGS = 2
MATCH_RADIUS = 3.
MATCH_NSIGMA = 3.
MIN_MAG_TOLERANCE = 0.5
CUBIC_FRAC = 0.7


def scale(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Values scaled from [lo, hi] to [-1, 1] and clipped to it."""
    return np.clip(2. * (np.asarray(v, dtype=float) - lo) / (hi - lo) - 1.,
                   -1., 1.)


def position_columns(u: np.ndarray, v: np.ndarray,
                     degree: int = 3) -> np.ndarray:
    """The polynomial in u, v: Legendre products of total degree up to
    ``degree``."""
    vx, vy = legendre.legvander(u, degree), legendre.legvander(v, degree)
    return np.column_stack([vx[:, i] * vy[:, j] for i in range(degree + 1)
                            for j in range(degree + 1 - i)])


def magnitude_columns(u: np.ndarray, v: np.ndarray,
                      w: np.ndarray) -> np.ndarray:
    """The magnitude part: L_k(w) times (1, u, v), k = 1..MAG_DEGREE, in the
    order of the coefficients of :class:`MagnitudeTerm`."""
    lw = legendre.legvander(w, MAG_DEGREE)
    return np.column_stack([lw[:, k] * p for k in range(1, MAG_DEGREE + 1)
                            for p in (np.ones_like(u), u, v)])


def radial_knots(mag_min: float, mag_max: float) -> np.ndarray:
    """Knots of F in q for the magnitude range of the matches."""
    q_lo = mag_min + 5. * np.log10(RHO_MIN)
    return np.arange(q_lo, mag_max, Q_STEP)


def radial_columns(x: np.ndarray, y: np.ndarray, mag: np.ndarray, x0: float,
                   y0: float, rnorm: float, rho_max: float,
                   knots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The x and y columns of the radial part e_r rho (q - q_i)_+, q =
    mag + 5 log10(rho) held within the knots q_i, in the order of
    ``MagnitudeTerm.coeff_radial``."""
    ex, ey = (x - x0) / rnorm, (y - y0) / rnorm
    rho = np.hypot(ex, ey)
    # The unit vector e_r (zero at the centre, where the part is zero)
    ux = np.divide(ex, rho, out=np.zeros_like(ex), where=rho > 0)
    uy = np.divide(ey, rho, out=np.zeros_like(ey), where=rho > 0)
    rho = np.minimum(rho, rho_max)
    q = mag + 5. * np.log10(np.maximum(rho, 1e-6))
    q = np.clip(q, knots[0], knots[-1] + Q_STEP)
    hinge = [rho * np.maximum(q - knot, 0.) for knot in knots]
    return (np.column_stack([ux * h for h in hinge]),
            np.column_stack([uy * h for h in hinge]))


@dataclass
class MagnitudeTerm:
    """The fitted magnitude part and what is needed to evaluate it.

    Attributes
    ----------
    coeff_x, coeff_y
        Coefficients (pixels), shape (MAG_DEGREE, 3): magnitude order k
        (1..MAG_DEGREE) by position term (constant, u, v).
    mag_min, mag_max
        The ``mag_iso`` range that is scaled to [-1, 1].
    mag_ref
        The ``mag_iso`` with zero correction.
    imwidth, imheight
        Image size, the range of the scaled coordinates.
    coeff_radial
        Coefficients of the radial part (pixels), one per knot of
        :func:`radial_knots`, or None without it.
    center_x, center_y
        The optical centre (pixels) of the radial part.
    rho_max
        The largest rho of the matches; the radial part is held beyond it.
    """

    coeff_x: np.ndarray
    coeff_y: np.ndarray
    mag_min: float
    mag_max: float
    mag_ref: float
    imwidth: int
    imheight: int
    coeff_radial: np.ndarray | None = None
    center_x: float = np.nan
    center_y: float = np.nan
    rho_max: float = np.nan

    @property
    def rnorm(self) -> float:
        """The unit of rho: the half-diagonal of the image."""
        return float(np.hypot(self.imwidth, self.imheight) / 2.)

    def correction(self, x: np.ndarray, y: np.ndarray,
                   mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The shift of the given sources (pixels), to be subtracted from
        their positions; zero where the magnitude is not finite."""
        x, y, mag = (np.asarray(a, dtype=float) for a in (x, y, mag))
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(mag)
        dx, dy = np.zeros(len(x)), np.zeros(len(x))
        u = scale(x[ok], 0., self.imwidth)
        v = scale(y[ok], 0., self.imheight)
        w = scale(mag[ok], self.mag_min, self.mag_max)
        w0 = np.full(ok.sum(), scale(self.mag_ref, self.mag_min,
                                     self.mag_max))
        a = magnitude_columns(u, v, w) - magnitude_columns(u, v, w0)
        dx[ok] = a @ self.coeff_x.ravel()
        dy[ok] = a @ self.coeff_y.ravel()

        if self.coeff_radial is not None:
            args = (self.center_x, self.center_y, self.rnorm, self.rho_max,
                    radial_knots(self.mag_min, self.mag_max))
            cx, cy = radial_columns(x[ok], y[ok], mag[ok], *args)
            cx0, cy0 = radial_columns(x[ok], y[ok],
                                      np.full(ok.sum(), self.mag_ref), *args)
            dx[ok] += (cx - cx0) @ self.coeff_radial.ravel()
            dy[ok] += (cy - cy0) @ self.coeff_radial.ravel()

        return dx, dy

    def table(self) -> Table:
        """The coefficients of the linear magnitude part as the rows of the
        ``astrom_magterm`` table (the radial part is not stored yet)."""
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
    # The radial part: whether it is used, why not (radial_note), the
    # held-out cell scores with it, and the optical centre with its errors
    # (NaN if the radial part is not used)
    radial_applied: bool = False
    radial_note: str = ''
    score_bright_radial: float = np.nan
    score_faint_radial: float = np.nan
    optical_center_x: float = np.nan
    optical_center_y: float = np.nan
    optical_center_xerr: float = np.nan
    optical_center_yerr: float = np.nan
    # Inside-out matching (fit_inside_out): one dict per ring
    rings: list = field(default_factory=list)


def design_matrix(u: np.ndarray, v: np.ndarray, w: np.ndarray,
                  sol_index: np.ndarray, num_solutions: int,
                  with_mag: bool = True, degree: int = 3) -> np.ndarray:
    """Columns of the fit: a polynomial in u, v of the given degree per
    solution, then the magnitude part shared by all solutions."""
    pos = position_columns(u, v, degree)
    cols = [pos * (sol_index == s)[:, None] for s in range(num_solutions)]

    if with_mag:
        cols.append(magnitude_columns(u, v, w))

    return np.column_stack(cols)


def robust_fit(a: np.ndarray, rx: np.ndarray, ry: np.ndarray,
               nsigma: float = 3., niter: int = 5,
               weights: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares fit of rx and ry with the columns a, clipping at
    nsigma times the robust scatter of the (weighted) residual distance.
    Returns the coefficients of x and y and the mask of the rows kept."""
    wt = np.ones(len(rx)) if weights is None else weights
    aw, rxw, ryw = a * wt[:, None], rx * wt, ry * wt
    keep = np.ones(len(rx), bool)

    for _ in range(niter):
        cx = np.linalg.lstsq(aw[keep], rxw[keep], rcond=None)[0]
        cy = np.linalg.lstsq(aw[keep], ryw[keep], rcond=None)[0]
        res = np.hypot(rx - a @ cx, ry - a @ cy) * wt
        sigma = 1.4826 * np.median(res[keep])
        keep = res < nsigma * max(sigma, 0.1 * np.median(wt))

    return cx, cy, keep


class RadialFit:
    """Fit of the position and magnitude parts (columns ``a``, the same
    for x and y) with the radial part about a fitted optical centre: x and
    y are fitted jointly, as the radial coefficients are shared. For a
    given centre the fit is linear; the centre, kept on the image,
    minimises the weighted squared residuals of the rows kept."""

    def __init__(self, a: np.ndarray, x: np.ndarray, y: np.ndarray,
                 mag: np.ndarray, rx: np.ndarray, ry: np.ndarray,
                 weights: np.ndarray, imwidth: int, imheight: int,
                 start: tuple[float, float], knots: np.ndarray):
        self.a, self.x, self.y, self.mag = a, x, y, mag
        self.knots = knots
        self.r = np.concatenate([rx, ry])
        self.wt = weights
        self.imwidth, self.imheight = imwidth, imheight
        self.rnorm = float(np.hypot(imwidth, imheight) / 2.)
        self.keep = np.ones(len(x), bool)
        x0 = float(np.clip(start[0], 0., imwidth))
        y0 = float(np.clip(start[1], 0., imheight))
        self._fit(x0, y0, clip=True)

        def cost(p):
            if not (0. <= p[0] <= imwidth and 0. <= p[1] <= imheight):
                return np.inf
            return self._fit(p[0], p[1], clip=False)

        c0 = cost([x0, y0])
        res = minimize(cost, [x0, y0], method='Nelder-Mead',
                       options={'xatol': 1., 'fatol': 1e-6 * c0,
                                'maxiter': 300})
        self._fit(res.x[0], res.x[1], clip=True)
        self.center = (float(res.x[0]), float(res.x[1]))
        self.rho_max = self._rho_max(*self.center)

    def _rho_max(self, x0: float, y0: float) -> float:
        """The largest rho of the rows about (x0, y0)."""
        return float(np.hypot(self.x - x0, self.y - y0).max() / self.rnorm)

    def _matrix(self, x0: float, y0: float) -> np.ndarray:
        cx, cy = radial_columns(self.x, self.y, self.mag, x0, y0, self.rnorm,
                                self._rho_max(x0, y0), self.knots)
        z = np.zeros_like(self.a)
        return np.block([[self.a, z, cx], [z, self.a, cy]])

    def _fit(self, x0: float, y0: float, clip: bool) -> float:
        m = self._matrix(x0, y0)
        n = len(self.x)
        ww = np.concatenate([self.wt, self.wt])

        for _ in range(5 if clip else 1):
            kk = np.concatenate([self.keep, self.keep])
            c = np.linalg.lstsq(m[kk] * ww[kk, None], self.r[kk] * ww[kk],
                                rcond=None)[0]
            e = self.r - m @ c
            d = np.hypot(e[:n], e[n:]) * self.wt

            if clip:
                sigma = 1.4826 * np.median(d[self.keep])
                self.keep = d < 3. * max(sigma, 0.1 * np.median(self.wt))

        self.coeff = c
        return float(np.sum(d[self.keep] ** 2))

    def coefficients(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coefficients of the columns ``a`` for x and y, and of the radial
        part."""
        na = self.a.shape[1]
        return (self.coeff[:na], self.coeff[na:2 * na],
                self.coeff[2 * na:])

    def predict(self, a: np.ndarray, x: np.ndarray, y: np.ndarray,
                mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The fitted residuals of other rows (columns ``a``)."""
        cax, cay, crad = self.coefficients()
        cx, cy = radial_columns(x, y, mag, *self.center, self.rnorm,
                                self.rho_max, self.knots)
        return a @ cax + cx @ crad, a @ cay + cy @ crad

    def residuals(self, a: np.ndarray, x: np.ndarray, y: np.ndarray,
                  mag: np.ndarray, rx: np.ndarray, ry: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Residuals of other rows (columns ``a``) after this fit."""
        px, py = self.predict(a, x, y, mag)
        return rx - px, ry - py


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


def cell_rms(x: np.ndarray, y: np.ndarray, rx: np.ndarray, ry: np.ndarray,
             imwidth: int, imheight: int) -> float:
    """Root mean square over the cells of a NUM_CELLS x NUM_CELLS grid of
    the length of the median residual in the cell (cells with at least
    MIN_CELL_STARS stars; NaN if none): unlike :func:`cell_score`, a part
    of the plate that is far off raises it."""
    cx = np.clip((x / imwidth * NUM_CELLS).astype(int), 0, NUM_CELLS - 1)
    cy = np.clip((y / imheight * NUM_CELLS).astype(int), 0, NUM_CELLS - 1)
    cell = cx * NUM_CELLS + cy
    off = []

    for c in np.unique(cell):
        m = cell == c

        if m.sum() >= MIN_CELL_STARS:
            off.append(np.hypot(np.median(rx[m]), np.median(ry[m])))

    return float(np.sqrt(np.mean(np.square(off)))) if off else np.nan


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
        num_solutions: int, imwidth: int, imheight: int,
        weights: np.ndarray | None = None,
        radial: bool = False) -> MagtermFit | None:
    """
    Fit the magnitude term to matched sources and decide whether to apply
    it.

    The decision fits half of the matches (fixed random split) with and
    without the magnitude part and compares the cell scores of the other
    half, for bright (G < GMAG_BRIGHT) and faint stars. The term that is
    returned is fitted to all matches.

    With ``radial``, an applied term is also fitted with the radial part
    about a fitted optical centre, on the same half; the radial part is
    used if the held-out cell scores of the bright and faint stars
    together drop by at least MIN_GAIN_RADIAL and neither rises by more
    than MAX_LOSS_RADIAL. The errors of the optical centre come from
    NUM_BOOTSTRAP resamplings of the matches.

    Parameters
    ----------
    x, y
        Source positions (pixels).
    mag
        Instrumental magnitudes (``mag_iso``) of the sources.
    gmag
        Gaia G magnitudes of the matched stars.
    sol_index
        Index of the solution of each match (0 .. num_solutions-1).
    rx, ry
        Residuals: source minus reference star position (pixels).
    num_solutions, imwidth, imheight
        Number of solutions and image size.
    weights
        Weight of each match (the inverse of its positional scatter);
        equal weights if None.
    radial
        Whether to try the radial part.

    Returns
    -------
    MagtermFit or None
        None if there are fewer than MIN_MATCHES matches.

    """
    wt = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    ok = (np.isfinite(x) & np.isfinite(y) & np.isfinite(mag)
          & np.isfinite(rx) & np.isfinite(ry) & np.isfinite(wt))
    x, y, mag, gmag, wt = x[ok], y[ok], mag[ok], gmag[ok], wt[ok]
    sol_index, rx, ry = sol_index[ok], rx[ok], ry[ok]
    n = len(x)

    if n < MIN_MATCHES:
        return None

    mag_min, mag_max = np.percentile(mag, MAG_RANGE)
    u, v = scale(x, 0., imwidth), scale(y, 0., imheight)
    w = scale(mag, mag_min, mag_max)

    # Decision on held-out stars
    half = np.random.default_rng(0).random(n) < 0.5
    test = ~half
    bright = gmag < GMAG_BRIGHT
    groups = (('bright', test & bright), ('faint', test & ~bright))
    scores = {}

    for with_mag in (False, True):
        a = design_matrix(u, v, w, sol_index, num_solutions, with_mag)
        cx, cy, _ = robust_fit(a[half], rx[half], ry[half],
                               weights=wt[half])
        ex, ey = rx - a @ cx, ry - a @ cy

        for name, sel in groups:
            scores[name, with_mag] = cell_score(x[sel], y[sel], ex[sel],
                                                ey[sel], imwidth, imheight)

    gain = scores['bright', False] - scores['bright', True]
    loss = scores['faint', True] - scores['faint', False]
    applied = bool(gain >= MIN_GAIN_BRIGHT and loss <= MAX_LOSS_FAINT)

    # The term fitted to all matches
    a = design_matrix(u, v, w, sol_index, num_solutions)
    cx, cy, keep = robust_fit(a, rx, ry, weights=wt)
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

    result = MagtermFit(term=term, applied=applied,
                        num_matches=int(keep.sum()),
                        score_bright_before=scores['bright', False],
                        score_bright_after=scores['bright', True],
                        score_faint_before=scores['faint', False],
                        score_faint_after=scores['faint', True],
                        center_x=center_x, center_y=center_y,
                        center_xerr=float(np.nanstd(centers[:, 0])),
                        center_yerr=float(np.nanstd(centers[:, 1])))

    if not radial:
        return result

    if not applied:
        result.radial_note = 'magnitude term not applied'
        return result

    # The radial part, started from the radial centre of the linear part
    start = ((center_x, center_y) if np.isfinite([center_x, center_y]).all()
             else (imwidth / 2., imheight / 2.))
    knots = radial_knots(mag_min, mag_max)
    rf = RadialFit(a[half], x[half], y[half], mag[half], rx[half], ry[half],
                   wt[half], imwidth, imheight, start, knots)
    ex, ey = rf.residuals(a, x, y, mag, rx, ry)

    for name, sel in groups:
        scores[name, 'radial'] = cell_score(x[sel], y[sel], ex[sel], ey[sel],
                                            imwidth, imheight)

    result.score_bright_radial = scores['bright', 'radial']
    result.score_faint_radial = scores['faint', 'radial']
    changes = [scores[name, 'radial'] - scores[name, True]
               for name in ('bright', 'faint')]

    if not (-sum(changes) >= MIN_GAIN_RADIAL
            and max(changes) <= MAX_LOSS_RADIAL):
        result.radial_note = 'radial part does not improve the held-out scores'
        return result

    # The radial part fitted to all matches, the errors of the centre from
    # resamplings
    rf = RadialFit(a, x, y, mag, rx, ry, wt, imwidth, imheight, rf.center,
                   knots)
    cax, cay, crad = rf.coefficients()
    rng = np.random.default_rng(2)
    boot = []

    for _ in range(NUM_BOOTSTRAP):
        i = rng.integers(0, n, n)
        boot.append(RadialFit(a[i], x[i], y[i], mag[i], rx[i], ry[i], wt[i],
                              imwidth, imheight, rf.center, knots).center)

    boot = np.array(boot)
    err_x, err_y = float(np.std(boot[:, 0])), float(np.std(boot[:, 1]))
    edge = EDGE_FRAC * rf.rnorm
    x0, y0 = rf.center

    if max(err_x, err_y) > MAX_CENTER_ERR_FRAC * rf.rnorm:
        result.radial_note = ('optical centre unreliable: errors {:.0f}, '
                              '{:.0f} px'.format(err_x, err_y))
        return result

    if (min(x0, imwidth - x0) < edge) or (min(y0, imheight - y0) < edge):
        result.radial_note = 'optical centre unreliable: at the image edge'
        return result

    result.term = MagnitudeTerm(
        coeff_x=cax[-nq:].reshape(MAG_DEGREE, -1),
        coeff_y=cay[-nq:].reshape(MAG_DEGREE, -1),
        mag_min=float(mag_min), mag_max=float(mag_max),
        mag_ref=float(np.median(mag[rf.keep])), imwidth=imwidth,
        imheight=imheight, coeff_radial=crad, center_x=rf.center[0],
        center_y=rf.center[1], rho_max=rf.rho_max)
    result.radial_applied = True
    result.num_matches = int(rf.keep.sum())
    result.optical_center_x, result.optical_center_y = rf.center
    result.optical_center_xerr, result.optical_center_yerr = err_x, err_y
    return result


def relation_mag(gmag: np.ndarray, mag: np.ndarray
                 ) -> Callable[[np.ndarray], np.ndarray]:
    """The plate's relation of mag_iso with G from matched stars: medians
    in bins of 0.5 mag (at least 5 stars), interpolated, and extended
    linearly beyond the end bins."""
    c, m = [], []

    for lo in np.arange(np.floor(gmag.min()), gmag.max(), 0.5):
        t = (gmag >= lo) & (gmag < lo + 0.5)

        if t.sum() >= 5:
            c.append(np.median(gmag[t]))
            m.append(np.median(mag[t]))

    c, m = np.array(c), np.array(m)

    if len(c) < 2:
        offset = np.median(mag - gmag)
        return lambda g: np.asarray(g, float) + offset

    s0 = (m[1] - m[0]) / (c[1] - c[0])
    s1 = (m[-1] - m[-2]) / (c[-1] - c[-2])

    def h(g):
        g = np.asarray(g, float)
        out = np.interp(g, c, m)
        out = np.where(g < c[0], m[0] + s0 * (g - c[0]), out)
        return np.where(g > c[-1], m[-1] + s1 * (g - c[-1]), out)

    return h


def fit_inside_out(xy_src: np.ndarray, mag_src: np.ndarray,
                   xy_ref: np.ndarray, gmag_ref: np.ndarray,
                   sol_ref: np.ndarray, num_solutions: int, imwidth: int,
                   imheight: int, radial: bool = True,
                   size_src: np.ndarray | None = None,
                   log: Callable[[str], None] | None = None
                   ) -> tuple[MagtermFit | None, np.ndarray, np.ndarray]:
    """
    Match the reference stars with the sources from the inside out and fit
    the magnitude term (:func:`fit`, with weights and the radial part).

    The inner zone (INNER_FRAC of the half-diagonal around the scan
    centre) is matched within MATCH_RADIUS; it gives the plate's relation
    of mag_iso with G and the magnitude tolerance. Then, ring by ring
    (RING_FRAC of the half-diagonal), the position and magnitude parts
    are fitted to the matches so far, weighted with the inverse scatter
    at the radius of each star; every reference star within the next ring
    is matched with the nearest source to its predicted position, within
    MATCH_NSIGMA times the scatter of the ring before (grown in
    proportion to the radius, at least MATCH_RADIUS) and within the
    magnitude tolerance of its expected mag_iso. A star that is not
    matched so is matched with the nearest source whose isophotal radius
    (``size_src``) is at least its distance from the predicted position,
    within the magnitude tolerance. On a plate whose
    residuals stay small, the radius stays MATCH_RADIUS. With ``radial``,
    the predictions include the radial part once RADIAL_MIN_RINGS rings
    are matched.

    Parameters
    ----------
    xy_src, mag_src
        Positions (pixels) and mag_iso of the sources.
    xy_ref, gmag_ref, sol_ref
        Positions (pixels), G magnitudes and solution index of the
        reference stars.
    num_solutions, imwidth, imheight
        Number of solutions and image size.
    radial
        Whether to try the radial part.
    size_src
        Isophotal radii (pixels) of the sources, sqrt(isoarea / pi); no
        matching within the isophote if None.
    log
        Function that takes a line of the log (one per ring); none if None.

    Returns
    -------
    MagtermFit or None, ind_ref, ind_src
        The fit (None with fewer than MIN_MATCHES matches) and the indices
        of the matched reference stars and sources.

    """
    log = log or (lambda msg: None)
    xc, yc = imwidth / 2., imheight / 2.
    rmax = float(np.hypot(xc, yc))
    rr = np.hypot(xy_ref[:, 0] - xc, xy_ref[:, 1] - yc)
    tree = KDT(xy_src)
    rings = []

    tree_large = None

    if size_src is not None:
        size_src = np.asarray(size_src, float)
        large = np.where(size_src > MATCH_RADIUS)[0]

        if len(large):
            tree_large = KDT(xy_src[large])
            size_max = float(size_src[large].max())

    def match(pred, zone, radius, expected=None, tol=None):
        d, i = tree.query(pred[zone])
        ok = d <= radius[zone]

        if expected is not None:
            ok &= np.abs(mag_src[i] - expected[zone]) <= tol

        ind_zone = np.where(zone)[0]

        if expected is None or tree_large is None:
            return ind_zone[ok], i[ok]

        # Stars not matched: the nearest large source whose isophote
        # contains the predicted position
        rest = np.where(~ok)[0]
        k = min(8, len(large))
        dl, il = tree_large.query(pred[ind_zone[rest]], k=k,
                                  distance_upper_bound=size_max)
        dl, il = dl.reshape(len(rest), k), il.reshape(len(rest), k)
        found = np.isfinite(dl)
        j = large[np.where(found, il, 0)]
        found &= dl <= size_src[j]
        found &= (np.abs(mag_src[j] - expected[ind_zone[rest]][:, None])
                  <= tol)
        has = found.any(axis=1)
        first = np.argmax(found, axis=1)
        i = i.copy()
        i[rest[has]] = j[has, first[has]]
        ok[rest[has]] = True
        return ind_zone[ok], i[ok]

    # Inner zone
    r_zone = INNER_FRAC * rmax
    zone = rr < r_zone
    ind_ref, ind_src = match(xy_ref, zone, np.full(len(rr), MATCH_RADIUS))

    if len(ind_ref) < 10:
        log('Too few matches in the inner zone: {:d}'.format(len(ind_ref)))
        return None, ind_ref, ind_src

    h = relation_mag(gmag_ref[ind_ref], mag_src[ind_src])
    dm = mag_src[ind_src] - h(gmag_ref[ind_ref])
    mag_tol = max(MATCH_NSIGMA * 1.4826 * np.median(np.abs(dm - np.median(dm))),
                  MIN_MAG_TOLERANCE)
    prof_r, prof_s = [], []
    center = None

    def weights(r):
        if not prof_r:
            return np.ones(len(r))
        return 1. / np.maximum(np.interp(r, prof_r, prof_s), 0.1)

    while True:
        # Fit the matches so far
        xs, ys = xy_src[ind_src, 0], xy_src[ind_src, 1]
        rx, ry = xs - xy_ref[ind_ref, 0], ys - xy_ref[ind_ref, 1]
        degree = 3 if r_zone >= CUBIC_FRAC * rmax else 1
        mag_min, mag_max = np.percentile(mag_src[ind_src], MAG_RANGE)
        sol = sol_ref[ind_ref]
        w_src = scale(mag_src[ind_src], mag_min, mag_max)
        a = design_matrix(scale(xs, 0., imwidth), scale(ys, 0., imheight),
                          w_src, sol, num_solutions, degree=degree)
        wt = weights(rr[ind_ref])
        cx, cy, keep = robust_fit(a, rx, ry, weights=wt)
        rf = None

        if radial and len(rings) >= RADIAL_MIN_RINGS:
            # The radial part follows a shift that grows faster than
            # linearly towards the edge; it only predicts here, whether it
            # is applied is decided at the end
            if center is None:
                nq = MAG_DEGREE * len(POS_TERMS)
                center = radial_center(cx[-nq:].reshape(MAG_DEGREE, -1),
                                       cy[-nq:].reshape(MAG_DEGREE, -1),
                                       imwidth, imheight)
                if not np.isfinite(center).all():
                    center = (xc, yc)
            rf = RadialFit(a, xs, ys, mag_src[ind_src], rx, ry, wt, imwidth,
                           imheight, center, radial_knots(mag_min, mag_max))
            center = rf.center
            ex, ey = rf.residuals(a, xs, ys, mag_src[ind_src], rx, ry)
        else:
            ex, ey = rx - a @ cx, ry - a @ cy

        # Scatter in the outermost ring of the zone
        outer = rr[ind_ref] >= r_zone - RING_FRAC * rmax
        e = np.hypot(ex, ey)

        if outer.sum() >= 20:
            prof_r.append(r_zone - RING_FRAC * rmax / 2.)
            prof_s.append(1.4826 * np.median(e[outer]) / 1.1774)

        if r_zone >= rmax:
            break

        # Match the next ring around the predicted positions
        r_next = min(r_zone + RING_FRAC * rmax, rmax)
        expected = h(gmag_ref)
        w_exp = scale(expected, mag_min, mag_max)
        a = design_matrix(scale(xy_ref[:, 0], 0., imwidth),
                          scale(xy_ref[:, 1], 0., imheight), w_exp, sol_ref,
                          num_solutions, degree=degree)

        if rf is not None:
            pred = xy_ref + np.column_stack(
                rf.predict(a, xy_ref[:, 0], xy_ref[:, 1], expected))
        else:
            pred = xy_ref + np.column_stack([a @ cx, a @ cy])
        sigma = prof_s[-1] if prof_s else 1.
        r_sigma = prof_r[-1] if prof_r else r_zone / 2.
        radius = np.maximum(MATCH_RADIUS, MATCH_NSIGMA * sigma
                            * np.maximum(rr, r_sigma) / r_sigma)
        ind_ref, ind_src = match(pred, rr < r_next, radius, expected,
                                 mag_tol)
        ring = (rr >= r_zone) & (rr < r_next)
        ring_info = {'r_min': r_zone, 'r_max': r_next,
                     'num_stars': int(ring.sum()),
                     'num_matches': int(ring[ind_ref].sum()),
                     'radius': float(np.median(radius[ring]))
                     if ring.any() else np.nan,
                     'sigma': sigma}
        rings.append(ring_info)
        log('Magnitude term, ring {r_min:.0f}-{r_max:.0f} px: {num_matches:d} '
            'of {num_stars:d} stars matched within {radius:.1f} px '
            '(scatter {sigma:.2f} px)'.format(**ring_info))
        h = relation_mag(gmag_ref[ind_ref], mag_src[ind_src])
        r_zone = r_next

    xs, ys = xy_src[ind_src, 0], xy_src[ind_src, 1]
    res = fit(xs, ys, mag_src[ind_src], gmag_ref[ind_ref], sol_ref[ind_ref],
              xs - xy_ref[ind_ref, 0], ys - xy_ref[ind_ref, 1],
              num_solutions, imwidth, imheight,
              weights=weights(rr[ind_ref]), radial=radial)

    if res is not None:
        res.rings = rings

    return res, ind_ref, ind_src
