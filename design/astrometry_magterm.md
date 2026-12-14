# Magnitude term in the astrometric solution

This document describes a correction of the source positions for a magnitude
equation: a shift of the measured position that depends on the brightness of
the star and varies across the plate. It is implemented in
`solve/magterm.py` and `solve/refcat.py`; the decision thresholds (section 5)
are starting values, to be set on a wider test set (section 9). It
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
- **A radial model** (shift along the radius from one centre, any function
  of the magnitude): the free model of section 3 is better on all plates
  tested. The fitted centre is off the scan centre (by 15 to 40 % of the
  half-width), so a model centred on the scan would be wrong.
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
   G = 15 from a local file (section 4).
2. Fit the residuals of all solutions together (section 3).
3. Decide with held-out stars whether to apply the term (section 5).
4. If yes: correct `x_source`, `y_source` of all sources, and refine every
   solution once more with SCAMP on the corrected positions and the deeper
   references. If no: keep the solutions of `improve_solutions()` as they
   are now.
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
- `w`: the instrumental `mag_auto` scaled to [-1, 1] over the 1 to 99 %
  range of the matched sources, and clipped to it;
- `L_k`: Legendre polynomials;
- `P_s`: a cubic in `u`, `v` for each solution `s`, the part that the WCS of
  the solution takes up; it is fitted but not applied;
- the magnitude part (9 coefficients per axis) is shared by all solutions.

The fit is a linear least-squares fit with 3 sigma clipping. Each reference
star is matched with the nearest source within 3 px; as both are isolated
(no neighbour within 5 px), a match is unambiguous, and the clipping removes
the wrong ones.

The correction applied to a source is the magnitude part at its `w` minus
the magnitude part at `w0`, the scaled median `mag_auto` of the matches:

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
- **`mag_auto`:** `sqrt_isoarea` works equally well; `flux_radius` is worse.
- **No assumed centre:** the linear terms take up an optical axis anywhere,
  including off the scan centre, without comparing plates. Scans are
  processed independently, so a centre per telescope is not available.

### 3.1 Bright end

Outside the fitted magnitude range the correction is held at its value at
the end of the range (the clip of `w`), not extrapolated. The 1 % cut is a
compromise: on LA06962_x the offset keeps growing beyond it, while on
A1689_1600 the saturated stars turn back. A cut at a saturation measure
instead of a percentile was not tested (section 10).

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
5. Then refit on all matches; that fit is the one applied.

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
  they also replace the reference stars of the solution.
- The result goes into `SolutionSet` (coefficients and diagnostics, section
  7). `PlateProcess.solve_plate()` applies the scanner pattern to the
  sources as before, and then, if the term was applied,
  `SourceTable.apply_magnitude_term()` corrects `x_source`, `y_source`.
- A `[Solve]` switch `magnitude_term` (default on) turns the step off; the
  thresholds are constants of `magterm.py` (`MIN_MATCHES` = 500,
  `MIN_GAIN_BRIGHT` = 0.03 px, `MAX_LOSS_FAINT` = 0.02 px).
- Log messages use event 33 (improving the solutions), so no event number
  changes. The log records the decision and the scores; the radial centre is
  logged as a diagnostic, but not used.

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

### 7.2 `solution_set`

| Column | Type | Content |
|---|---|---|
| `magterm_applied` | bool | the term was applied (NULL: not fitted) |
| `magterm_num_matches` | int | matches used in the final fit |
| `magterm_mag_min`, `magterm_mag_max` | real | the `mag_auto` range of the fit (1 and 99 %) |
| `magterm_mag_ref` | real | `w0` as `mag_auto`: the magnitude with zero correction |
| `magterm_score_bright_before`, `magterm_score_bright_after` | real | held-out cell score of G < 12 without and with the term (px) |
| `magterm_score_faint_before`, `magterm_score_faint_after` | real | the same for 12 <= G < 15 |
| `magterm_rms` | real | rms correction over the clean sources (px) |
| `magterm_center_x`, `magterm_center_y` | real | centre of the radial model (diagnostic) |
| `magterm_center_xerr`, `magterm_center_yerr` | real | their errors |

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
- wide-field plates with large coma;
- plates with several exposures and broken plates (the joint fit over
  solutions);
- plates with few stars (the minimum number of matches);
- A1718_1600 is broken (its right third is shifted relative to the left part)
  and is left out until the solver handles fragments ([solving.md](solving.md)).

## 10. Open questions

- **Bright-end cutoff:** the 1 % percentile clip, or a cut at a saturation
  measure (section 3.1).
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
