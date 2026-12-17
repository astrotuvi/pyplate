# Magnitude term in the astrometric solution

This document describes a correction of the source positions for a magnitude
equation: a shift of the measured position that depends on the brightness of
the star and varies across the plate. It is implemented in
`solve/magterm.py` and `solve/refcat.py`; the decision thresholds (section 5)
are starting values, to be set on a wider test set (section 9). For plates
with strong coma (reflectors), the term has a radial part about a fitted
optical centre (3.2), the stars are matched from the inside out (3.3), and
the SCAMP refinement after the correction is chosen on held-out stars
(6.2). The tests of sections 1 and 6.1 were made with `mag_auto` as the
plate magnitude; the term now uses `mag_iso` (section 3). It
complements [DESIGN.md](../DESIGN.md), which describes the
current `solve/` package (6.4), and [solving.md](solving.md).

## 1. The problem

`SolveProcess.improve_solutions()` refines each solution with SCAMP against
reference stars from `gaiaedr3_pyplate.fits` in `[Files] gaia_dir`, which
holds the whole sky down to G = 12. The positions of fainter stars are then
off by 0.5 to 0.9 px in parts of the plate. With references down to G = 16
the faint stars fit, but the bright stars move off instead. The offset
depends on the magnitude, and its direction and size change across the plate,
growing outwards like coma. No WCS can describe it, because a WCS maps pixel
positions to the sky independently of magnitude.

Offline tests on six plates of the V466 Cyg field (four from the Vatican
Observatory, two from another archive). The held-out Gaia stars are scored
by the median over a 6 x 6 grid of cells of the |median offset| in each
cell, in pixels. The two values are for G < 12 / 12 <= G < 16.

| Plate | References to G < 16 | + magnitude term |
|---|---|---|
| A1689_1600 | 0.44 / 0.21 | 0.26 / 0.21 |
| A1719_1600 | 0.70 / 0.50 | 0.60 / 0.52 |
| A1775_1600 | 0.48 / 0.28 | 0.33 / 0.31 |
| A1780_1600 | 0.50 / 0.24 | 0.35 / 0.25 |
| LA06962_x | 0.95 / 0.15 | 0.22 / 0.16 |
| LA06930_y | 0.49 / 0.48 | 0.31 / 0.40 |

For comparison, the stored solution of A1689_1600 (references to G < 12)
scores 0.19 / 0.52.

The same run with references and fit stars cut at G < 15, scored on held-out
stars in bins G < 12 / 12-15 / 15-16:

| Plate | G < 16, + magnitude term | G < 15, + magnitude term |
|---|---|---|
| A1689_1600 | 0.26 / 0.20 / 0.21 | 0.27 / 0.21 / 0.21 |
| A1719_1600 | 0.60 / 0.51 / 0.50 | 0.57 / 0.58 / 0.62 |
| A1775_1600 | 0.33 / 0.31 / 0.31 | 0.31 / 0.31 / 0.32 |
| A1780_1600 | 0.35 / 0.25 / 0.25 | 0.35 / 0.26 / 0.27 |
| LA06962_x | 0.22 / 0.15 / 0.33 | 0.22 / 0.15 / 0.33 |
| LA06930_y | 0.31 / 0.39 / 1.09 | 0.31 / 0.39 / 1.19 |

G < 15 is as good as G < 16 on four plates, including the stars of
G = 15-16 outside the fit, which get the correction of the faint end of the
fitted range (section 3.1). On A1719_1600, already the worst plate, the faint
stars get worse by 0.07 to 0.12 px, and on LA06930_y the 15-16 bin, poor in
every variant, gets worse by 0.1 px. The fitted `mag_auto` range moves by
only 0.1 to 0.4 mag at the faint end.

These plates reach only G = 16 (Vatican) and G = 13 to 15 (the other
archive), so G < 15 covers nearly their whole depth. A deeper plate tests the
extrapolation: HS01546_x, a 5.7 degree Schmidt plate at high galactic
latitude (0.91 arcsec/px, 85 % of the Gaia stars detected down to G = 18,
about 280 stars per square degree to G = 15). Bins G < 12 / 12-15 / 15-16 /
16-17 / 17-18:

| References | No magnitude term | + magnitude term |
|---|---|---|
| G < 12 (stored) | 0.15 / 0.35 / 0.44 / 0.47 / 0.47 | |
| G < 18 | 0.46 / 0.20 / 0.19 / 0.17 / 0.18 | 0.26 / 0.16 / 0.18 / 0.18 / 0.18 |
| G < 16 | 0.42 / 0.15 / 0.21 / 0.21 / 0.24 | 0.23 / 0.15 / 0.20 / 0.18 / 0.21 |
| G < 15 | 0.36 / 0.18 / 0.26 / 0.26 / 0.29 | 0.22 / 0.17 / 0.24 / 0.21 / 0.22 |

With references to G < 15 and the magnitude term, the stars 3 mag fainter
than the references are 0.03 to 0.06 px worse than with references to the
plate limit, and half as far off as with the stored solution. The term also
helps them: without it, G < 15 references leave them 0.26 to 0.29 px off.
This is one plate; the faint end of the term is held constant (section 3.1),
and plates where the shift keeps changing towards the plate limit would do
worse.

What was tested and rejected:

- **Iterating SCAMP** (repeating the refinement until the number of matches
  is stable), a 3 sigma clip instead of 1.5 sigma, and giving SCAMP all clean
  sources instead of the isolated ones: no consistent gain. Iterating often
  makes the worst cell worse. The depth of the references was the only real
  lever.
- **SCAMP's own magnitude term** (`DISTORT_KEYS X_IMAGE,Y_IMAGE,MAG`): SCAMP
  fits it, but the `.head` output holds only the x, y part, so the term
  cannot be applied to the sources afterwards.
- **A pure magnitude shift** (the same for the whole plate): removes little,
  because the term varies across the plate.
- **A radial model in place of the free model** (shift along the radius
  from one centre, any function of the magnitude): the free model of
  section 3 is better on all plates tested. The fitted centre is off the
  scan centre (by 15 to 40 % of the half-width), so a model centred on the
  scan would be wrong. On a reflector with strong coma, a radial part on
  top of the free model is needed (3.2).
- **A colour term**: after the magnitude term, red and blue stars still
  differ by 0.1 to 0.17 px per magnitude of BP-RP on the Vatican plates. At
  low altitude the shift points away from the zenith, as differential
  refraction would. It is left out: it is small, it needs the colours of the
  stars, which are known only for the matched stars, and a physical
  refraction model is a separate topic.

## 2. Overview

The correction is per **solution set**: one magnitude term for the plate,
shared by all its solutions. All exposures, fragments and fields of a plate
were taken with the same telescope and are measured on the same emulsion and
scan, so they share the term, and fitting it jointly gives the most stars.

1. After `improve_solutions()`, match the sources with Gaia stars down to
   G = 15 from a local file (section 4), from the inside out (3.3).
2. Fit the residuals of all solutions together (section 3).
3. Decide with held-out stars whether to apply the term, and whether to add
   its radial part (section 5).
4. If yes: correct `x_source`, `y_source` of all sources, and refine every
   solution once more with SCAMP on the corrected positions and the deeper
   references (6.2). If no: keep the solutions of `improve_solutions()` as
   they are now.
5. Store the coefficients and the diagnostics (section 7).

One round is enough: a second fit and SCAMP run changed nothing on the test
plates.

## 3. The model

For each matched source, the residual is the position of the source minus
the position of its Gaia star through the WCS of its solution, in pixels,
separately in x and y. The residuals are fitted with

```
r(x, y, m) = P_s(u, v) + sum_{k=1..3} (a_k + b_k u + c_k v) L_k(w)
```

- `u`, `v`: `x_source`, `y_source` scaled to [-1, 1] over the image;
- `w`: the instrumental `mag_iso` scaled to [-1, 1] over the full range
  of the matched sources (3.1), and clipped to it;
- `L_k`: Legendre polynomials;
- `P_s`: a cubic in `u`, `v` for each solution `s`, the part that the WCS of
  the solution takes up; it is fitted but not applied;
- the magnitude part (9 coefficients per axis) is shared by all solutions.

The fit is a linear least-squares fit with 3 sigma clipping, each star
weighted with the inverse of the scatter at its distance from the scan
centre (3.3). Reference stars and sources are isolated (no neighbour within
5 px), and the clipping removes the wrong matches.

The correction applied to a source is the magnitude part at its `w` minus
the magnitude part at `w0`, the scaled median `mag_iso` of the matches:

```
x_source -= sum_k (a_k + b_k u + c_k v) (L_k(w) - L_k(w0))
```

So stars of the median magnitude are not moved, and the WCS refined
afterwards fits them.

- **Linear in position:** the term of a coma-like aberration grows linearly
  from the optical axis. Higher orders in `u`, `v` gave no gain on the test
  plates.
- **Cubic in magnitude:** a linear term misses the curvature at the bright
  end; a cubic follows the binned residuals within the fitted range.
- **`mag_iso`:** measured over the same pixels above the detection threshold
  as the isophotal position `x_source`, so it follows how much of the image
  pulls the position; it is also the plate magnitude of the photometry. On
  the coma plate S04023_y it lowers the held-out score of the bright stars
  from 1.38 to 0.77 px against `mag_auto` (faint 0.49 to 0.47 px); on the
  other test plates the two are about equal. Of the size measures,
  `sqrt_isoarea` works as well as `mag_auto`; `flux_radius` is worse.
- **No assumed centre:** the linear terms take up an optical axis anywhere,
  including off the scan centre, without comparing plates. Scans are
  processed independently, so a centre per telescope is not available. The
  radial part (3.2) fits its centre from the plate itself.

The tests of sections 1 and 6.1 used `mag_auto`; with `mag_iso` the term
was compared on three plates (6.3).

### 3.1 Bright end

Outside the fitted magnitude range the correction is held at its value at
the end of the range (the clip of `w`), not extrapolated. The range is the
full range of `mag_iso` of the matches. It was the 1 to 99 % range: on
S04023_y that held the correction of the brightest 1 % (`mag_iso` < 4.81,
among them V466 Cyg at 4.38) at the value of 4.81, while their shift at the
edge still grows by about 9 px from `mag_iso` 6 to 4. On LA06962_x the
offset also keeps growing beyond the 1 % cut, while on A1689_1600 the
saturated stars turn back; the full range follows both, as far as the
cubic can. A cut at a saturation measure was not tested (section 10).

### 3.2 Radial part and optical centre

On a reflector with strong coma (S04023_y, a 1-m mirror telescope, 6.3)
the shift grows faster than linearly towards the edge of the field; without
the term, the held-out cell score of the bright stars is 9 px. The linear
magnitude part cannot follow it, and the WCS cannot either, because the shift depends
on the magnitude. A radial part about the optical centre `(x0, y0)` is
added:

```
r(x, y, m) = P_s(u, v) + sum_k (a_k + b_k u + c_k v) L_k(w)
             + e_r rho F(q),   q = m + 5 log10(rho)
```

- `rho`: the distance from `(x0, y0)` over the half-diagonal of the image,
  held at `rho_max`, the largest `rho` of the matches;
- `e_r`: the unit vector away from `(x0, y0)`;
- `F`: a linear spline in `q` with knots every 1 mag from
  `mag_min + 5 log10(0.1)` to `mag_max`, held beyond them; one coefficient
  per knot (11 on S04023_y), the same for x and y, so the part points
  along the radius.

Third-order coma moves the light centre of an image linearly with the
field angle; that is in the linear part. `x_source` is the centroid of the
isophote, though, and how far the comatic tail pulls it depends on how
much of the tail lies above the detection threshold. The tail spreads over
an area that grows as `rho^2`, so `q`, the magnitude per that area, sets
it: near the axis the shift grows faster than linearly, farther out it
levels off as the tail sinks below the threshold, and it does so at a
larger `rho` for a brighter star. One function `F` of `q` replaces a
surface in `rho` and `m`. The model is a description, not a derivation:
it is used because it fits better with fewer coefficients (below).

Earlier forms, on S04023_y (held-out cell score of the bright / faint
stars, px; offset of V466 Cyg, mag_iso 4.38 at 7400 px from the centre,
from its Gaia position relative to its neighbours):

| Radial part | Coefficients | Bright | Faint | V466 Cyg |
|---|---|---|---|---|
| `rho^2`, `rho^3` times `L_k(w)`, 1-99 % range | 6 | applied, but it turns over: -31 px at 5500 px, +26 px at 9000 px for `mag_iso` 3-5 | | 20 px |
| none (full range) | 0 | 1.66 | 0.99 | 9.9 px |
| linear spline in `rho` (knots every 0.1) times `L_k(w)` | 27 | 1.10 | 0.59 | 4.8 px |
| `rho F(q)` | 11 | 0.86 | 0.48 | 4.5 px |

The cubic in `rho` cannot follow a shift that levels off: it overshot to
45 px at 6800 px and fell back to 4 px at the edge, where the bright stars
were few, and it pushed them outward instead of in. After the `rho F(q)`
correction the radial offsets of all magnitudes agree within 1 to 3 px at
every distance (what is common to them, the WCS takes up). A check that
rejected a radial part turning over towards the edge was tried and
dropped: the isophotal shift can turn over for real at the faint end,
where the tail is lost first, and both splines are held beyond the
matches, so they do not extrapolate.

The optical centre is found by Nelder-Mead over `(x0, y0)`, bounded to
the image; for a given centre, the rest is one linear least-squares fit of
x and y together (the shared `d_jk`). The fit starts from the centre of the
radial field that best matches the linear magnitude part. Its errors come
from 20 bootstrap resamplings of the matches.

The centre is used only if it is reliable (section 5). On a Schmidt
plate, or an astrograph where the term is small or linear, it is not: the
radial part is then not used, the centre is not determined, and the log
says why. The optical centre is a property of the telescope, and on the
plates where it is found, it is logged (and is to be stored, 7.2).

The correction of a source includes the radial part at its `q` minus that
at the `q` of the reference magnitude, at its own position:
`rho (F(q) - F(q_ref))`.

### 3.3 Matching from the inside out

On S04023_y the shift reaches 20 px at the edge, far beyond a fixed match
radius of 3 px, so a plain match finds no stars there, and the fit cannot
learn the shift. The stars are therefore matched from the inside out:

1. **Inner zone:** the stars within 0.15 of the half-diagonal from the scan
   centre are matched with the nearest source within 3 px. They give the
   plate's relation of `mag_iso` with G (medians in 0.5 mag bins, extended
   linearly beyond the end bins) and the magnitude tolerance (3 times the
   robust scatter about the relation, at least 0.5 mag).
2. **Fit:** the position part and the magnitude part are fitted to the
   matches so far, weighted with the inverse of the scatter at the distance
   of each star. The position part is linear until the zone reaches 0.7 of
   the half-diagonal (a cubic fitted on a small zone extrapolates badly),
   then cubic. Once two rings are matched, the radial part (3.2) is fitted
   too, for the prediction only; whether it is applied is decided at the
   end.
3. **Next ring** (0.10 of the half-diagonal): every reference star within
   the next ring is matched with the nearest source to its predicted
   position (its expected `mag_iso` from the relation with G), within 3
   times the scatter measured in the outermost ring so far, grown in
   proportion to the distance, at least 3 px, and within the magnitude
   tolerance. The stars inside are matched again around their predicted
   positions too. A star not matched so is matched with the nearest source
   whose isophote (radius `sqrt(isoarea / pi)`) contains its predicted
   position, within the magnitude tolerance: the centroid of a large
   comatic image can lie farther from its star than the scatter of the
   ring allows. On S04023_y this adds the bright stars at the edge that
   the ring radius missed (G < 11.5 beyond 7500 px from the optical
   centre: 92 instead of 41), and removes the bias towards those already
   near their prediction.
4. Repeat 2 and 3 to the corner; then fit the term on all matches
   (section 5).

The scatter of each ring is logged. On a plate whose residuals stay small,
the match radius stays at 3 px, and the result is the plain match. On
S04023_y it grows from 3.9 px in the first ring to 21 px at the edge, with
a scatter of 0.6 px at 2000 px from the centre and about 6 px beyond
7000 px.

## 4. Reference stars

The solving has to work without querying a database or a service, so the
reference stars come from a local file in `[Files] gaia_dir`, as now. The
fit needs stars fainter than G = 12; G = 15 is enough (section 1).

### 4.1 The catalogue

A new file `gaiadr4_g15.parquet` holds the Gaia DR4 stars with G < 15. It
replaces `gaiaedr3_pyplate.fits` (Gaia EDR3, G < 12): the solving steps that
use stars to G = 12 select them from the new file.

| Column | Type | Content |
|---|---|---|
| `source_id` | int64 | Gaia DR4 source identifier |
| `healpix29` | int64 | HEALPix index of the star at level 29, nested, as in Gaia DR4 |
| `ra`, `dec` | double | position at the reference epoch (deg) |
| `pmra`, `pmdec` | float | proper motion (mas/yr) |
| `phot_g_mean_mag`, `phot_bp_mean_mag`, `phot_rp_mean_mag` | float | Gaia magnitudes |

- **Stars:** `phot_g_mean_mag < 15 AND ruwe < 1.4 AND pmra IS NOT NULL`,
  applied in the query. Every star then has a proper motion, as in the old
  file (which kept only 5-parameter solutions). The condition is on the
  proper motion rather than on `astrometric_params`, because DR4 has more
  codes than 31 (5 parameters) and 95 (6 parameters), some with and some
  without a proper motion. On HS01546_x, of the stars with G < 15, 8 % have
  RUWE >= 1.4 and 6 % no proper motion; all stars flagged with
  `unreliable_astrometry` have RUWE >= 1.4, so that flag is not needed.
  The query is recorded in the file metadata.
- **`healpix29`** is a column of `gaiadr4.gaia_source` ("Level 29 HEALPix
  index for HATS", from the archive's column descriptions), copied as it
  is. It is computed from the position of the star, unlike the level-12
  index in `source_id`, which comes from an early position in the mission.
  HATS uses the nested scheme, so the index at a lower level `k` is
  `healpix29 >> (2 * (29 - k))`. That it is nested is to be checked against
  the DR4 documentation (unavailable when this was written).
- **Reference epoch:** the same for all DR4 stars (J2017.5). It is stored
  in the file metadata, not as a column, and `select_reference_stars()`
  takes it from there instead of the fixed 2016.0 of EDR3.
- **BP and RP** are not used by the solving, but the astrometry.net index
  files (`AstrometryNetIndex` in `astrometry.py`) are built from this
  catalogue and sort or select by them.
- **`source_id`** links the reference stars to Gaia; its use in the solving
  is only for log and debug output.

Size: an estimated 30 to 40 million stars (the V466 Cyg field has 15 times
as many stars to G = 15 as to G = 12, fields away from the Milky Way fewer;
`gaiaedr3_pyplate.fits` has 2.9 million to G = 12), less about 15 % for the
RUWE and proper-motion conditions. At 52 bytes per star before compression,
about 1.5 to 2 GB.

### 4.2 Reading by region

`select_reference_stars()` now reads the whole file for every solution,
which is not possible at this size. In the new file:

- the rows are sorted by `healpix29`, so the stars of one HEALPix pixel at
  any level are together;
- the row groups are small (about 20 000 rows), so their `healpix29`
  minimum and maximum statistics select few groups.

For a solution, `healpy.query_disc(nside=32, nest=True, inclusive=True)`
around the field centre with the radius `half_diag` gives the level-5
pixels (3.4 square degrees each). Each pixel `p` is the range
`p << 48 <= healpix29 < (p + 1) << 48`; neighbouring pixels are merged into
one range, and `pyarrow.parquet.read_table(..., filters=...)` with these
ranges reads only the row groups that hold them. The stars are then moved
to the plate epoch and cut to the image, as now. A 1 degree plate reads a
few row groups; a 30 x 30 degree plate in the Milky Way about 300 pixels
and 3.5 million stars. The level of the selection is a constant of the
reading, not of the file. healpy is already a dependency; pyarrow becomes
one.

### 4.3 Building the catalogue

A function that builds the file, in place of `AstrometryNetIndex.
query_gaia()`, run once and not during processing. It queries the Gaia
archive with the conditions of 4.1, in pieces by `healpix29` range (one
HEALPix pixel of a low level per query, so that no query exceeds the row
limit of the archive), and writes the file sorted by `healpix29`. The
astrometry.net index files are then rebuilt from it, so that the solving
uses one catalogue (section 10).

As in `improve_solutions()`, only isolated reference stars and isolated
clean sources in annular bins 1 to 9 are used. On a plate with several
solutions, a source within the match radius of stars of two solutions is
left out.

## 5. Decision per plate

The term is applied only where it helps:

1. Split the matched stars in two halves (fixed seed).
2. Fit the model of section 3 with and without the magnitude part on one
   half.
3. On the other half, compute the cell score (median over 6 x 6 cells with
   at least 15 stars of the |median residual|) for bright (G < 12) and
   faint (12 <= G < 15) stars.
4. Apply the term if it lowers the bright score by more than a threshold
   and does not raise the faint score by more than a tolerance.
5. If the term is applied, fit it with the radial part (3.2) on the same
   half. Use the radial part if it lowers the sum of the bright and faint
   held-out scores by at least 0.03 px and raises neither by more than
   0.02 px.
6. Then refit on all matches; that fit is the one applied. The optical
   centre is reliable if both its bootstrap errors are at most 5 % of the
   half-diagonal and it is farther than 1 % of the half-diagonal from the
   image edges (a centre at the edge is the bound of the search, not a
   measurement). If it is not reliable, the radial part is not used, and
   the centre is left undetermined.

This decision uses only the polynomial fits, without SCAMP runs.

A plate with too few matches (below a minimum, to be set on the test set,
section 9) keeps the solutions of `improve_solutions()`. So does a plate where
the term does not help, e.g. a small-field astrograph where it should be
close to zero.

## 6. Place in the code

- `SolveProcess.solve_plate()` keeps its flow, `improve_solutions(
  distort=3)`, then `improve_solutions()`, and then calls
  `fit_magnitude_term()`, which reads the G < 15 stars of each solution from
  the reference catalogue (section 4).
- The term is fitted on the positions corrected for the scanner pattern of
  `improve_solutions()`. The scanner pattern is not refitted after the
  correction.
- If the term is applied, each solution is refined once more with SCAMP
  (`_improve_solution()`, as in `improve_solutions()`) on the corrected
  positions of the matched sources, with the G < 15 stars as references;
  they also replace the reference stars of the solution. Where the rings
  needed a wider match radius than 3 px, the refinement is chosen among
  three candidates (6.2).
- The result goes into `SolutionSet` (coefficients and diagnostics, section
  7). `PlateProcess.solve_plate()` applies the scanner pattern to the
  sources as before, and then, if the term was applied,
  `SourceTable.apply_magnitude_term()` corrects `x_source`, `y_source`.
- A `[Solve]` switch `magnitude_term` (default on) turns the step off; the
  thresholds are constants of `magterm.py` (`MIN_MATCHES` = 500,
  `MIN_GAIN_BRIGHT` = 0.03 px, `MAX_LOSS_FAINT` = 0.02 px).
- Log messages use event 33 (improving the solutions), so no event number
  changes. The log records one line per ring of the matching (3.3), the
  decision and the scores, whether the radial part is used, with the
  optical centre and its errors or the reason it is not determined, and the
  choice of refinement (6.2). The radial centre of the linear part is
  logged as a diagnostic, but not used.
- The plate magnitude of the term is `magterm.MAG_COLUMN` (`mag_iso`), used
  by both the fit and `SourceTable.apply_magnitude_term()`.

### 6.1 First run

HS01546_x (section 1), `PlateProcess.solve_plate()` on the sources of an
earlier extraction, with a local test catalogue (the G < 12 stars of
`gaiaedr3_pyplate.fits` moved to J2017.5, with the DR4 stars to G = 15 in
the field of the plate). Cell score of the final source positions and WCS
against all Gaia DR4 stars to G = 18 (stars with G >= 15 were not used in
the fit), G < 12 / 12-15 / 15-16 / 16-17 / 17-18:

| `magnitude_term` | Cell score (px) |
|---|---|
| off (references to G = 12) | 0.18 / 0.31 / 0.40 / 0.42 / 0.43 |
| on (applied, 5750 matches) | 0.22 / 0.18 / 0.19 / 0.18 / 0.20 |

The faint stars are half as far off, the bright stars 0.04 px further. The
decision compares the fits with and without the magnitude part on the same
G < 15 references, not with the solution to G = 12; a plate where the term
is applied therefore always moves to the deeper references.

### 6.2 Refinement after the correction

After the correction, the stars still carry the shift of the reference
magnitude `w0`, which the WCS has to take up. SCAMP matches within 3 px, so
on S04023_y it could not take up the 6 to 10 px left at 3000 to 6000 px
from the optical centre. Where the rings of 3.3 needed a match radius
above 3 px, three candidates are tried from the same starting solution:

- **A:** SCAMP within 3 px with all the G < 15 stars (the refinement of
  plates whose rings stay at 3 px);
- **B:** SCAMP with only the matched stars, within the largest match
  radius of the rings;
- **C:** B, followed by A.

They are compared on held-out stars: a random half of the matched pairs
(fixed seed) is left out of all three (A's references lose those stars
too), and each is scored on it with the rms over the 6 x 6 cells of the
median offset (`magterm.cell_rms`). The median over the cells, the cell
score of section 5, missed a part of the plate left far off: on S04023_y it
chose a candidate that had spoiled the edge. A is kept unless B or C has a
lower score; the chosen candidate is then run again with all the stars.
This costs up to six SCAMP runs per solution, a few seconds each, only on
plates whose rings needed more than 3 px.

A single pass B without the choice helps S04023_y, but made A1719_1600,
whose rings stay near 3 px, worse by 0.03 to 0.05 px. An earlier choice by
the median offset of all matched pairs, without holding them out, picked B
there by a margin of 1 %, because B is fitted on the same pairs.

**SCAMP's limits.** On S04023_y, SCAMP with degree 5, with the measured
scatter as position errors (weights 1/σ² or 1/σ) and with clipping at 3σ
gave no robust gain. Its WCS leaves a systematic offset (rms over 12 x 9
cells of the median offset from Gaia DR4 G < 16) of 2.8 px, while a
least-squares polynomial fitted to the same pairs leaves 1.8 px at degree
3, 1.0 px at degree 5 and 0.9 px at degree 7. There are two causes:

- `FLAGS_MASK 0x00ff` drops the sources flagged as blended or with
  neighbours. On this plate that is 87 % of the matched sources at
  4500-6000 px from the optical centre and 95 % beyond 7500 px, so SCAMP
  fits mainly the centre.
- With those kept, SCAMP's cross-identification within 20 px still leaves
  about half of the sources near the left and right edges unmatched. The
  degree-5 polynomial then runs away there by 5 to 14 px. A 30" (40 px)
  radius fixes it.

SCAMP is therefore to be replaced by our own matching and fit of a TPV
WCS, which are being tried in the Jupyter repository (`wcs_fit.py`).

### 6.3 Coma plate S04023_y

S04023_y is from a 1-m reflector with strong off-axis coma. Share of the
Gaia stars with G < 12 with a clean source within 3 px / 8 px, by the
distance from the scan centre:

| r (px) | 0-1500 | 1500-3000 | 3000-4500 | 4500-6000 | 6000-7500 | 7500-9000 |
|---|---|---|---|---|---|---|
| without radial part and inside-out matching | 0.88 / 0.96 | 0.79 / 0.94 | 0.46 / 0.78 | 0.18 / 0.47 | 0.07 / 0.28 | 0.03 / 0.15 |
| radial part, refinement A only | 0.90 / 0.96 | 0.76 / 0.97 | 0.20 / 0.63 | 0.02 / 0.18 | 0.01 / 0.08 | 0.01 / 0.06 |
| radial part, refinement chosen (C) | 0.90 / 0.96 | 0.81 / 0.98 | 0.66 / 0.90 | 0.26 / 0.72 | 0.25 / 0.60 | 0.06 / 0.19 |

(with `mag_auto`). The optical centre is at (8226 +- 15, 5702 +- 18) px,
about 440 px from the scan centre. The held-out score of the bright stars
falls from 9.2 px without the term to 1.9 px with the linear term and
1.2 px with the radial part. With refinement A only, the WCS fits the inner
stars and leaves a radial offset of -6 to -9.5 px at 3000 to 6000 px; the
chosen refinement leaves -2 to -4 px there and +1 px inside 3000 px. The
tangential offsets are below 0.1 px.

What remains is mostly the scatter of single stars: 3 to 6 px beyond
4500 px, about as much as the remaining systematic offset. A polynomial of
degree 5 instead of 3 would take up part of the systematic offset (the
share within 3 px at 4500-6000 px from 0.18 to 0.44 in an offline test),
not the scatter. The crossmatch has to use a match radius that grows with
the distance from the centre on such plates.

`mag_iso` against `mag_auto`, fitted offline with the same source
positions, references and WCS (held-out scores of the bright / faint stars
with the term, px):

| Plate | `mag_auto` | `mag_iso` |
|---|---|---|
| S04023_y | 1.38 / 0.49 (radial) | 0.77 / 0.47 (radial) |
| LA06962_x | 0.86 / 0.77 | 0.92 / 0.69 (radial, centre unstable) |
| A1719_1600 | not applied | not applied |

On S04023_y the ring scatter is also about 10 % lower with `mag_iso`.

In the pipeline (all steps, refinement chosen as in 6.2), the two are about
equal. Cell score against Gaia DR4 to G = 18, G < 12 / 12-15 / 15-16 /
16-17 / 17-18:

| Plate | `mag_auto` | `mag_iso` |
|---|---|---|
| A1719_1600 | 0.372 / 0.364 / 0.472 / 0.317 / 0.132 | 0.402 / 0.391 / 0.463 / 0.330 / 0.133 |
| LA06962_x | 0.167 / 0.142 / 0.277 / 0.338 / 0.279 | 0.159 / 0.145 / 0.251 / 0.344 / 0.284 |

On S04023_y the shares within 3 px and 8 px of the table above change by at
most 0.03, except G < 12 at 1500-3000 px (0.81 to 0.89); the optical centre
is (8231 +- 23, 5722 +- 26) px, the same within the errors. With `mag_iso`
the radial part lowers the held-out score of the faint stars (0.87 to
0.46 px), not of the bright ones (1.42 to 1.43 px). On LA06962_x the
centre is now rejected as unreliable (errors 311 and 425 px). `mag_iso` is
kept for its consistency with the photometry and the isophotal position,
not for a gain in accuracy.

## 7. What to record

Proposed DR5 schema changes (`applause_dr5.yaml`), added when the step is
implemented.

### 7.1 New table `astrom_magterm`

One row per coefficient of the magnitude part, enough to recompute the
correction of any source:

| Column | Type | Content |
|---|---|---|
| `magterm_id` | serial | key |
| `solutionset_id`, `process_id`, `scan_id`, `plate_id`, `archive_id` | int | as in `scanner_pattern` |
| `axis` | tinyint | 1: x, 2: y |
| `pos_term` | tinyint | 0: constant, 1: `u`, 2: `v` |
| `mag_order` | tinyint | `k` of `L_k` (1 to 3) |
| `coeff` | real | coefficient in pixels |

The radial part (3.2) adds rows with `axis` 0 (along the radius), one per
knot of `F`, with the knot's `q` and the optical centre and `rho_max` of
7.2 (the columns for them are to be decided). `MagnitudeTerm.table()` writes only the linear rows
so far.

### 7.2 `solution_set`

| Column | Type | Content |
|---|---|---|
| `magterm_applied` | bool | the term was applied (NULL: not fitted) |
| `magterm_num_matches` | int | matches used in the final fit |
| `magterm_mag_min`, `magterm_mag_max` | real | the `mag_iso` range of the fit (all matches) |
| `magterm_mag_ref` | real | `w0` as `mag_iso`: the magnitude with zero correction |
| `magterm_score_bright_before`, `magterm_score_bright_after` | real | held-out cell score of G < 12 without and with the term (px) |
| `magterm_score_faint_before`, `magterm_score_faint_after` | real | the same for 12 <= G < 15 |
| `magterm_rms` | real | rms correction over the clean sources (px) |
| `magterm_center_x`, `magterm_center_y` | real | centre of the radial model (diagnostic) |
| `magterm_center_xerr`, `magterm_center_yerr` | real | their errors |
| `magterm_radial_applied` | bool | the radial part (3.2) was used (NULL: not tried) |
| `magterm_score_bright_radial`, `magterm_score_faint_radial` | real | held-out cell scores with the radial part (px) |
| `optical_center_x`, `optical_center_y` | real | the optical centre (px); NULL if not reliable |
| `optical_center_xerr`, `optical_center_yerr` | real | its bootstrap errors (px) |
| `magterm_radial_note` | text | why the radial part was not used |
| `magterm_refinement` | char(1) | the refinement chosen (6.2): A, B or C; NULL if only A was run |

Not yet in `applause_dr5.yaml`: the columns from `magterm_radial_applied`
on, and the radial rows of 7.1. Until then they are only in the log. The
optical centre is a property of the telescope; stored per plate, it can be
compared across the plates of a telescope in the database.

The scores of plates where the term was not applied are stored too, so the
decision can be checked afterwards across a telescope or an archive in the
database. Comparing plates is not possible during processing.

### 7.3 Other tables

- `source`: no new columns. `x_source`, `y_source` include the correction;
  `x_image`, `y_image` and `x_psf`, `y_psf` stay as measured. The column
  descriptions of `x_source`, `y_source` will say so, when the descriptions
  are added to `applause_dr5.yaml` (DESIGN.md, decision 14).
- `solution.header_wcs` and `solution_set.header_wcs`: the WCS gives correct
  positions only for stars at `magterm_mag_ref`. For other stars, the
  correction (7.1) has to be applied to the pixel position first. This goes
  into the column descriptions (when they are added) and the user
  documentation.

## 8. Out of scope

- A colour term (section 1).
- SCAMP iteration (section 1).
- Moving the solving itself to deeper references: astrometry.net and the
  first SCAMP runs keep the stars to G = 12.
- Querying Gaia during the solving: the solving reads only local files.

## 9. Order of work and testing

| Step | Content | Check |
|---|---|---|
| 1 | Gaia DR4 G < 15 catalogue in parquet, read by HEALPix pixel (section 4); the solving steps use its G < 12 stars | solutions as good as with the EDR3 file on the reference plates; time to read the reference stars |
| 2 | Fit, decision and correction (sections 3, 5, 6); log only, nothing applied | scores of the test set in the log |
| 3 | Set the thresholds (minimum matches, gain, tolerance) on the test set; apply the term and refit with SCAMP | held-out scores as in section 1; plates where the term is not applied are unchanged |
| 4 | Schema columns and table (section 7) | written for all backends |

The test set needs more than the six plates of section 1, which share one
field and come from two archives:

- plates from several telescopes, including astrographs with a small field
  (the term should be close to zero and skipped);
- wide-field plates with large coma (S04023_y so far, 6.3);
- plates with several exposures and broken plates (the joint fit over
  solutions);
- plates with few stars (the minimum number of matches);
- A1718_1600 is broken (its right third is shifted relative to the left part)
  and is left out until the solver handles fragments ([solving.md](solving.md)).

## 10. Open questions

- **Coma plates beyond S04023_y.** The radial part and the inside-out
  matching are tested on one reflector plate. A plate with several
  exposures and coma is untested; the radial part is shared by all
  solutions, like the rest of the term.
- **The position measure.** `x_source` is the isophotal barycentre
  (`X_IMAGE`), which the coma flare pulls outwards. A peak or windowed
  position may scatter less on coma plates; not tested.
- **Colour of the coma scatter.** Whether the scatter of single stars on
  S04023_y depends on BP-RP is not tested. A correction would need the
  colours at solving time.
- **Distortion degree.** On S04023_y a least-squares fit of degree 5
  leaves a third of the systematic offset of degree 3 (6.2). SCAMP keeps
  degree 3 until it is replaced. In the own fit (Jupyter `wcs_fit.py`),
  each refinement candidate of 6.2 is also tried with degree 5, and the
  held-out choice picks the degree with the refinement. Tying degree 5 to
  the radial part failed on LA02333_x: with the full magnitude range
  (3.1) its radial part no longer gains enough to be used, while degree 5
  still lowers its systematic offset. With the choice, degree 5 wins on
  all four test plates; systematic offset against isolated Gaia G < 15
  stars (rms of the cell medians, px), SCAMP / own fit at degree 3 /
  chosen degree: S04023_y 2.81 / – / 0.90 (degree 5 before too), A1719_1600
  0.96 / 1.00 / 0.52, LA06962_x 0.37 / 0.35 / 0.22, LA02333_x 0.27 / 0.27 /
  0.21 (solutions 1-4 averaged). Whether degree 5 overfits plates with few
  stars is not tested; the held-out choice should keep degree 3 there.
- **The faint end of the refinement choice.** The candidates of 6.2 are
  fitted and scored on stars to G = 15. On A1719_1600 the chosen candidate
  is better for G < 15 and up to 0.02 px worse for G = 15-17.

- **Bright-end cutoff:** the full range of the matches, or a cut at a
  saturation measure (section 3.1).
- **Plate halves exposed with different methods** (e.g. a direct image and
  an objective-prism exposure, [solving.md](solving.md)): one shared term
  may not fit both. If the joint fit is worse than separate fits per field
  or fragment, a term per group may be needed.
- **The scanner pattern** is fitted before the term, with the G < 12 stars.
  Whether refitting it after the correction gains anything is not tested.
- **astrometry.net index files.** They are built from the EDR3 file now.
  Rebuilding them from the DR4 catalogue (section 4.3) is a separate run,
  long for all epochs; until then astrometry.net uses the EDR3 index files
  and SCAMP the DR4 stars, which is no problem for an initial solution.
- **Small deep fields.** At high galactic latitude there are about 150 to
  300 stars per square degree to G = 15. A plate of 1 x 1 degree has a few
  hundred, most of them saturated on a deep plate: too few for the 6 x 6
  cell score of section 5, and their magnitude range does not reach the
  faint stars. Such plates skip the term and keep the G < 12 solution. The
  decision rule (grid size, minimum matches) has to be set for them, and the
  test set needs such plates; none of the plates tested so far is smaller
  than 15 square degrees.
- **The table name** `astrom_magterm` and the column names.
- **G < 15 or G < 14.** G < 14 halves the catalogue (an estimated 15 to 20
  million stars, about 0.75 to 1 GB with the columns of 4.1). With the
  magnitude term, G < 12 / 12-15 / 15-16 scores at G < 14 compared with
  G < 15: as good or better on A1689_1600, A1775_1600 and LA06930_y; mixed on
  A1719_1600 (0.57 / 0.61 / 0.54 against 0.57 / 0.58 / 0.62); worse for the
  faint stars on A1780_1600 (15-16: 0.33 against 0.27) and LA06962_x
  (0.22 / 0.38 against 0.15 / 0.33). The bright stars are as good or better
  on all six. The differences are of the size of the differences between
  G < 16 and G < 15, so the six plates do not settle it; the wider test set
  of section 9 does.
