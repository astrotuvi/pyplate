# Astrometric solving of plates with several solutions

This document proposes how to combine the available methods (exposure
grouping, clustering, astrometry.net, SCAMP) into one solver that finds all
astrometric solutions of a plate, whatever the plate holds. It is a proposal:
nothing here is implemented yet. It complements [DESIGN.md](../DESIGN.md),
which describes the current `solve/` package (6.4).

## 1. Goals

- Find **all** solutions of a plate, even at the cost of a longer run. A
  missing solution is worse than a slow one. The exception is small
  fragments: they may be left unsolved, and no extra effort is spent on them.
- Do not depend on `numexp` from the plate metadata. It may be wrong, so it is
  used only as a hint: it sets what is tried first and breaks ties, but never
  rejects a result.
- Handle every kind of plate with the same solver:

| Kind of plate | What the sources look like |
|---|---|
| Single exposure | one solution |
| Multi-exposure | the same star field repeated with a fixed pixel pattern (2 to about 40 images per star); images of neighbouring stars may overlap or merge |
| Broken plate, fragments scanned together | separate areas of the scan, each with its own small shift, rotation and possibly scale; their solutions differ only a little |
| Two or more unrelated fields | exposures of different sky areas on one plate, with no pattern between them |
| Plate halves exposed with different methods | each half holds its own exposure, e.g. a direct image on one half and a multi-exposure or spectra on the other; one half may not be solvable at all |
| Combinations | e.g. a broken multi-exposure plate |

- Verify the result with two independent methods wherever possible: the
  pattern found from the pixel positions and the pattern given by the solved
  WCS solutions.

## 2. The current solver and its limits

`SolveProcess.solve_plate()` selects the astrometric sources, runs
`multiexp.find_pattern()` when `numexp > 4`, then calls
`find_next_solution()` until it returns no solution. Its limits:

- **The pattern search depends on numexp.** It runs only for `numexp > 4`,
  and the clustering numbers are used only when they give exactly `numexp`
  exposures (the grouping tries `numexp ± 1`).
- **The loop stops at the first failure.** One failed `solve-field` run ends
  the solving, although other source selections might still solve.
- **The exposure counter is wrong after a duplicate.** `select_sources()`
  selects `exp_numbers == solution_seq`, but `solution_seq` also counts the
  duplicate solutions. After a duplicate, an exposure is skipped and a later
  pass can get an empty source list, which ends the loop with a real solution
  missing. (Fix: select by a counter of the exposures tried, and test
  `solution_seq <= exp_numbers.max()` rather than the number of solutions.)
- **Duplicates are decided by the field centre.** A solution within 10 pixels
  of an earlier one is a duplicate (`add_solution()`). Fragment solutions
  differ only a little, so this rule throws them away.
- **The grouping looks only at the centre of the plate.** It finds the
  offsets from the central 3000 x 3000 px and labels the central
  5000 x 5000 px before extending to the rest. A pattern that does not cover
  the centre is missed.
- **A solution removes sources it does not explain.** After each solution,
  `remove_matched_sources` removes the remaining astrometric sources within
  20 sigma of a Gaia star (in the WCS of astrometry.net). On a broken plate
  that includes the bright sources of the neighbouring fragment, which may
  then have too few sources left to be solved.
- **The final crossmatch uses each solution over the whole image.** Every
  Gaia star is projected through every solution onto the whole image
  (`ReferenceStars.from_catalog`), so on a broken plate a source can be
  matched through the solution of another fragment.
- **Nothing checks for left-over sources.** When the loop stops, no one asks
  whether the solutions explain the plate.

## 3. Overview

The loop is steered by the question "are there sources left that no solution
explains?", not by `numexp` or the exposure numbers. Exposure numbers,
patterns and `numexp` only decide which sources to try first. Every accepted
solution is checked against Gaia, and that check decides when the work is
done.

1. Find the structure of the plate before solving (section 4).
2. Solve until the sources are explained (section 5), classifying each new
   solution (section 6).
3. Use the solutions to check the pattern, and the pattern to find missing
   solutions (section 7).
4. A final check of what is left (section 8).
5. The areas of the solutions from all sources, and the final crossmatch
   limited to them (section 9).

## 4. Structure of the plate before solving

All pattern methods run on the same bright subset: the astrometric sources
plus the brightest clean sources up to `NUM_PATTERN_SOURCES` (3000), taken
from the whole image. The methods work on the whole image too, not only on
its centre (section 2). Each
method gives a hypothesis (pattern, number of images, labels per source) or
"no pattern".

| Method | Gives | Strong on |
|---|---|---|
| Offset histogram (`grouping._offset_peaks`) | whether a repeating pattern exists at all | any plate; no peaks means probably no multi-exposure pattern |
| Grouping (`grouping.find_with_hint`), sizes `numexp - 1` to `numexp + 1`, plus the estimate without a hint (partners found) | pattern and labels | crowded plates, rows of images, merged images of different stars |
| Clustering (`multiexp.find_cluster_pattern`, DBSCAN) | pattern and labels; the cluster sizes give the number of images | sparse plates |

- **Where the methods agree** (same number of images, labels agree for at
  least 99 % of the sources), the hypothesis is confident.
- **Where they disagree, both are kept**, and the solving decides between
  them (section 7).
- Clustering fails when images of two or more stars merge into larger
  clusters; the grouping relies on offsets between pairs of sources and is
  not affected by overlap. On crowded plates the grouping is the main method.
- The grouping uses a linear model for the offsets. On the test plates the
  residuals at the plate edge stay within the matching tolerance (6 px), so
  optical aberrations do not prevent it; a quadratic model would halve them
  if needed.

A pattern that exists only on part of the plate (one half exposed with
another method, one fragment) gives fewer pairs in the offset histogram, but
it is not lost as long as the whole image is searched. Which part of the plate
it covers is not known in advance: the metadata may say that a plate was
exposed with two methods, but not which half holds which. It is found from the
labelled sources, and checked again by the offset search on the unexplained
sources after solving (section 8).

Fragments and unrelated fields cannot be recognised at this stage. Two
unrelated fields look like "no pattern", and fragments look like an ordinary
pattern or none. They are handled by the solving (sections 5 and 6).

## 5. Solving until the sources are explained

The loop works on the sources **not yet explained** by any solution. On each
pass it tries the selections below in order and takes the first that solves:

1. the sources of the next exposure of the current hypothesis, tracked by
   its own counter (not `solution_seq`);
2. the sources at the positions that the pattern predicts from the solutions
   already found (section 7);
3. neighbour selection (`_select_by_neighbours`);
4. all remaining bright sources;
5. **by region:** the remaining sources split into spatial groups (density
   clusters, halves, or quadrants), each solved on its own; this is the step
   for fragments and for plate halves exposed with different methods. It
   uses the same thresholds as the other selections, so a fragment too small
   to solve with them stays unsolved;
6. force mode (sources classified as true by the artifact model).

The loop ends only when **every** selection fails on the remaining sources.

A new solution removes from the remaining sources only those it explains:
the matched sources where it fits locally (the local residual test of 6.1,
on the bright sources), not all within the match radius. Sources of a
neighbouring fragment stay for its own solution.

- `numexp` affects only the effort: CPU limits, and whether force mode runs
  when fewer solutions than expected have been found.
- A plate with two unrelated fields needs no special case. Astrometry.net
  solves one field among the interleaved sources (it needs only four sources
  of the same field that match a quad in its index), its sources are
  removed, and the other field then solves cleanly.
- A plate half that cannot be solved (e.g. spectra) ends the loop through
  failed selections like any other unsolvable remainder. That costs run time
  on every such plate, so the effort spent on a region that has failed
  all selections once is limited.

## 6. Classifying a new solution

Instead of the distance between field centres, each new solution is compared
with the existing ones by the sources it explains (crossmatched with Gaia)
and by the area it covers (6.1):

| Relation to an existing solution | Classification |
|---|---|
| explains mostly the **same sources** | duplicate; dropped |
| explains a **separate area** of the plate, similar sky position, slightly different scale, rotation or shift | **fragment**; kept, with the area it covers |
| explains the **same area**, with a constant pixel offset between the two WCS solutions | **another exposure**; kept |
| far away on the sky, overlapping area | **another field**; kept |

### 6.1 The area a solution covers

The matched sources alone do not give the area. Fragments differ only by a
small shift and rotation, so a solution also matches sources of a
neighbouring fragment, near the break or even across the whole fragment. A
hull of all matched sources would take in the other fragment too.

What tells them apart is how well the solution fits locally:

- on its own area, the residuals are random, at the level of its fit (SCAMP
  sigma), with no systematic offset;
- on another fragment, the residuals are systematic: a common shift, growing
  with the distance from the break if the fragment is rotated;
- random matches elsewhere (e.g. images of another exposure) are a small
  share of the sources around them.

A fragment is a polygon: its edges are the edges of the scan and the breaks,
which are close to straight lines at any angle to the scan edges. A grid of
cells would follow them only in steps, so the area is found from the sources
themselves and described as a polygon:

1. **Assign the sources.** For each matched source, the residual vectors of
   its nearest matched neighbours (e.g. 20 to 50) give the local mean
   residual and scatter. The source belongs to the solution if the local
   mean residual is consistent with zero (small compared with the scatter).
   A systematic offset means the source is on another fragment, even though
   it matched. If two solved fragments both fit a source, the one with the
   smaller local residual takes it. The neighbourhood follows the sources,
   so it follows a break at any angle.
2. **Drop stray sources.** Sources of the solution far from the others of
   the solution (in a neighbourhood that mostly belongs to another solution
   or to no solution) are left out of the area; they are accidental matches.
3. **Fit the edges.** Where the sources of the solution meet the sources of
   another solution, or the unexplained sources of an unsolved fragment, the
   edge is a straight line that separates the two sets best (a linear
   classifier on the pixel positions, e.g. from scikit-learn). Where they
   meet the scan edge, the scan edge is the polygon edge.
4. **The polygon** is the area bounded by these lines and the scan edges.
   For a fragment without solved or unexplained neighbours on some side, the
   convex hull of its assigned sources closes the polygon there.

For a multi-exposure plate, every exposure covers nearly the whole plate;
the type of the solution tells them apart.

The values computed now from all matched sources (`x_centroid`,
`y_centroid`, `num_xmatch`, `solution_healpix`) count the accidental matches
of another fragment too. They are computed from the sources inside the area
instead.

### 6.2 Plate edges

Near the plate edges there may be many spurious detections that are not real
sources; this is why annular bin 9 is left out of the solving. Some plates
are good to the edges, though. Spurious detections are never explained by a
solution, so if they are counted, they look like an unsolved region along
the edge (section 8), and they pull the fitted polygon edge (6.1) inwards as
if an unsolved fragment were there.

Whether the edge of a plate is good is decided from the solutions, per
plate:

- the share of matched sources in annular bin 9, compared with bins 7 and 8
  (among the sources classified as true);
- if it is similar, the edge is good: bin 9 counts like the rest of the plate
  for the areas and the unexplained remainder;
- if it is clearly lower, bin 9 holds spurious detections: its unexplained
  sources are left out of the unexplained remainder and of the edge fitting,
  and a solution whose sources reach bin 8 near the scan edge gets the scan
  edge as its polygon edge there;
- in between, or with few sources in bin 9, the same per side of the plate
  (a plate may be good on one side and not on the other).

The solving itself keeps leaving bin 9 out of the source selections. On
plates with a good edge, bin 9 could be used in the SCAMP refinement for a
better distortion model near the edge; that is a separate decision.

## 7. Pattern and solutions check each other

Once two exposures are solved, the pattern is known from the astrometry
itself: the same Gaia stars projected through both WCS solutions give the
pixel offsets.

- **A pattern image without a solution:** predict its WCS by shifting a
  solved one by the pattern offset, and refine it with SCAMP directly, or run
  `solve-field` with position, scale and a small search radius as hints. This
  is faster and more reliable than a blind solve, and it searches for exactly
  the missing solution.
- **A solution without a pattern image:** the hypothesis was incomplete
  (`numexp` wrong, an exposure missing), or the solution belongs to a
  fragment or another field. Rerun the grouping with the measured offsets as
  the pattern.
- **Competing hypotheses:** keep the one that the solutions confirm.
- **An incomplete hypothesis is not a final answer.** On its own (as when
  the clustering finds no pattern), the grouping finds only 6 of the 11
  exposures of plate 65301 and still passes its own checks. The loop does not stop there: the sources of the
  missing exposures stay unexplained, so the loop goes on with the other
  selections, and each new solution without a pattern image extends the
  pattern. The plate must end with all 11 solutions.

## 8. Final check

After the loop:

- **The unexplained remainder:** the share of bright sources classified as
  true that no solution explains, over the whole plate and locally (among
  the nearest neighbours of each source, as in 6.1). A high share overall,
  or in one area, means a missing solution or fragment, or a
  region that cannot be solved (a plate half exposed with a method that gives
  no star images, such as spectra). The final check does not tell these
  apart; it records the unsolved regions, and the metadata (the exposures of
  the plate and their methods) or a manual check decides.
- **A second offset search** on the unexplained sources. Peaks there mean a
  missed exposure.

This check works on the bright sources of the solving, without bin 9, so
that a missing solution can still be searched for. It is repeated with all
sources after the first crossmatch pass (section 9), with bin 9 where the
edge is good (6.2); that result is the one recorded.

## 9. Solving and crossmatching

The solving needs to be fast, so it works on the bright sources: astrometry.net
gives the initial solution from a few bright sources, SCAMP refines it, and a
quick crossmatch of the bright astrometric sources with the Gaia reference
stars of the solution decides which sources are explained (section 5). The
areas from these matches are rough, but enough for the decisions of the loop:
the selections, the classification (section 6), the targeted search
(section 7) and the final check (section 8).

The final areas (6.1) and the edge check (6.2) need all sources, bin 9
included, and those are matched only by the crossmatch step
(`PlateProcess.match_catalog`). The crossmatch in turn needs the areas, so
that each solution matches only within its own area. The two are run in two
passes:

| Step | Sources | Gives |
|---|---|---|
| solving loop | bright astrometric sources | solutions, rough areas, what is explained |
| `improve_solutions` | as now | refined WCS solutions |
| crossmatch, pass 1 | all sources; Gaia through each solution over the whole image (as now) | residuals of every source |
| areas and edge check (6.1, 6.2) | all sources classified as true, bin 9 included | polygons, edge decision, final unexplained remainder |
| crossmatch, pass 2 | all sources; Gaia of each solution only inside its polygon | final matches, `solution_num`, counts per solution |

Pass 2 reuses the Gaia catalogue of pass 1 and reruns only the matching. When
every polygon covers the whole image (single exposure, multi-exposure plate
without fragments), pass 2 gives the same result as pass 1 and is skipped.

## 10. What to record

Per solution: which sky field, which area of the plate (fragment or half)
and which image of the multi-exposure pattern it belongs to, the exposure of
the metadata when known, how it was found, and its area (6.1).

Per scan: the structure found (fields, fragments, pattern), whether the
pattern methods agreed, how much of the image the solutions cover, the
unexplained remainder (section 8), the unsolved parts and the edge decision
(6.2). This makes plates that need a manual check easy to query.

Proposed DR5 schema changes (`applause_dr5.yaml`), added when the
corresponding step is implemented.

### 10.1 `solution`

| Column | Type | Content |
|---|---|---|
| `field_num` | tinyint | sky field of the solution (1, 2, ...); the solutions of one field share it |
| `fragment_num` | tinyint | area of the plate (fragment or half) of the solution; 1 for an unbroken plate |
| `pattern_pos` | tinyint | position of the image in the multi-exposure pattern of its field and fragment; NULL for a single exposure |
| `exposure_num` | tinyint | exposure of the metadata the solution belongs to, when known (NULL otherwise) |
| `found_by` | tinyint | the selection that found the solution (code): exposure labels, pattern prediction, targeted search, neighbours, all sources, region, force |
| `pixel_polygon` | text | polygon of the area of the solution (6.1) in pixel coordinates |
| `area_fraction` | real | area of the polygon divided by the image area |
| `num_area_sources` | int | sources classified as true inside the polygon |

Three group numbers instead of one type code, because the kinds of plates
combine: on a broken multi-exposure plate a solution is both a fragment and
an exposure. The kind follows from the numbers (more than one `field_num`:
separate fields; more than one `fragment_num`: a broken plate or halves; a
`pattern_pos`: a multi-exposure plate), and the solutions of one group are a
simple query.

Existing columns that change their meaning:

| Column | Change |
|---|---|
| `stc_polygon` | the polygon of the area projected through the WCS, instead of the corners of the whole image, so that a fragment or a plate half does not claim the whole plate; `varchar(200)` holds only 4 vertices, so it becomes `text` (or the number of vertices is limited to about 10) |
| `stc_box` | the bounding box of the area on the sky, instead of a box around CRVAL with the full field of view |
| `x_centroid`, `y_centroid`, `rel_x_centroid`, `rel_y_centroid`, `num_xmatch`, `num_gaia_dr4`, `solution_healpix` | computed from the sources inside the area only (no change for a solution covering the whole image) |

Changing `stc_polygon` and `stc_box` changes columns that users may query
(e.g. through the VO); keeping them as they are and adding new columns for
the real area is the alternative. To be decided with the schema change.

### 10.2 `solution_set`

| Column | Type | Content |
|---|---|---|
| `num_fields` | smallint | number of sky fields |
| `num_fragments` | smallint | number of areas of the plate |
| `num_pattern_images` | smallint | size of the multi-exposure pattern found before solving (NULL if none) |
| `pattern_method` | tinyint | what gave the pattern (code): none, grouping, clustering, both agreeing, both disagreeing |
| `pattern_agreement` | real | share of the sources with the same label from both methods (NULL unless both ran) |
| `area_fraction` | real | share of the image covered by the solution polygons together |
| `unexplained_share` | real | the final unexplained remainder: share of the sources classified as true that no solution explains (section 8) |
| `num_unexplained` | int | the same as a number of sources |
| `unsolved_polygon` | text | polygons of the parts of the scan with unexplained sources that no solution covers (NULL if none) |
| `residual_pattern` | bool | the second offset search found peaks among the unexplained sources: probably a missed exposure |
| `edge_flags` | tinyint | one bit per side of the scan (left, right, bottom, top), set if the edge is good and bin 9 is used (6.2) |

### 10.3 Other tables

- `process` gets `unexplained_share`, copied from `solution_set` like
  `num_solutions` and `pattern_ratio`, as the main value for finding plates
  that need a manual check.
- `source` and `source_calib` need no new columns: `source_calib.solution_num`
  gives the solution of each source (NULL: unexplained), and it is reliable on
  broken plates with the second crossmatch pass (section 9).
- The codes of `found_by`, `pattern_method` and `edge_flags` are documented
  with the column descriptions of the YAML (DESIGN.md, decision 14).

## 11. Order of work

Each step is checked against the reference plates (DESIGN.md 7.1) and DR4
before the next one.

| Step | Content | Check |
|---|---|---|
| 1 | Classify new solutions by the sources they explain (section 6); remove only the sources a solution explains (section 5); end the loop only when all selections fail; fix the exposure counter | fragments and unrelated fields are found; no change for the reference plates |
| 2 | `numexp` as a hint: remove the `numexp` gate in `find_pattern` and pass all hypotheses to the loop; pattern search over the whole image instead of its centre; the optimal `NUM_PATTERN_SOURCES` (section 12) | plates with a wrong `numexp` get all solutions; patterns off the plate centre are found |
| 3 | Pattern prediction from the solutions and the targeted search for missing ones (section 7) | more complete multi-exposure plates, shorter runs |
| 4 | Solving by region (fragments, plate halves) and the final check (section 8); the areas and the two crossmatch passes (section 9); schema columns (section 10) | broken plates, plates with halves exposed with different methods; the unexplained share of the test set |

## 12. Testing

A small set of plates of each kind, with known answers:

- multi-exposure, sparse and crowded;
- `numexp` wrong in the metadata;
- merged exposures;
- broken plates;
- two unrelated fields;
- halves exposed with different methods, with both halves solvable and with
  one half not solvable;
- plates good to the edges and plates with many spurious detections at the
  edges;
- single exposures as a control.

For each, compare the solutions found, the unexplained share and the run
time. Plate 65301 (11 exposures) must get all its solutions, also when the
clustering finds no pattern and the grouping alone finds only 6 of them. The
grouping test plates (`tests/data/grouping/`) cover part of the
multi-exposure cases.

The optimal `NUM_PATTERN_SOURCES` is found on the same set, once the pattern
search covers the whole image (step 2). The current 3000 was chosen for a
search in the plate centre; spread over the whole image, the sources are
sparser per area, and a pattern on only part of the plate gets fewer pairs.
For a range of values, compare the share of numbered sources, the share of
wrong numbers, the exposures found and the run time, and check whether the
optimum depends on the plate size or the source density (a fixed number, or
one that scales with them).

## 13. Assumptions and open questions

Confirmed:

- Fragments appear as separate areas of the scan, each with its own small
  shift and rotation.
- Small fragments may be left unsolved. If they get solved, fine, but no
  extra effort (lower thresholds, extra runs) is spent on them.
- Astrometry.net solves interleaved fields, as long as it finds four sources
  of the same field that it has in its index.
- The metadata may say that a plate was exposed with two methods, but not
  which half holds which. It is a hint that the plate has two parts, like
  `numexp`; the solver works on the whole image and finds the parts itself.
- The DR5 schema needs new fields for the type and area of each solution.

To check:

- The optimal `NUM_PATTERN_SOURCES` has to be found (section 12).
- The number of neighbours and the thresholds for the area of a solution
  (residual offset compared with the scatter; 6.1), and how well straight
  edges fit real breaks, to be found on the broken plates of the test set.
- The thresholds for a good plate edge (6.2), on plates with good and with
  spurious edges.
