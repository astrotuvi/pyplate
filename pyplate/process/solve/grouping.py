"""Grouping the sources of a multi-exposure plate by exposure.

The offsets between nearby bright sources pile up at the offsets between the
images of a star, which give the candidate patterns. Each source is labelled
with its image in the pattern (its slot) by looking for the other images of
the star where the pattern puts them. The pattern drifts across the plate;
the offset of slot k from image A is modelled as::

    dx = a + b*x + c*y
    dy = d + e*x + f*y

and refitted from the labelled sources. Only x, y and the magnitude of the
sources are used. The thresholds were tuned on the source tables of APPLAUSE
DR4 scans; those in pixels assume their resolution.
"""
from itertools import combinations, product
from math import comb
from typing import NamedTuple

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

_WORKERS = 2                # threads per KD-tree query
_MIN_GAP = 15               # px; closer images are a star split in two
_MAG_TOLERANCE = 1          # mag; images of a star differ less than this
_N_SHAPES = 3               # shapes judged at a time
_MAX_BATCHES = 5            # batches of shapes judged, with 4 or fewer images
_RETRY_BELOW = 0.05         # labelled share below which a batch is not enough
_MAX_COMBINATIONS = 50_000  # more combinations of peaks are not tried
_EMPTY = 0.1                # a slot under this share of the median is empty
_FULL = 0.25                # an added slot needs this share of the median
_CLEARLY = 1.1              # another pattern must label this many times more
_FINAL_BELOW = 0.02         # labelled share below which _final_labels runs
_FINAL_AGREE = 0.99         # agreement _final_labels needs with the labels


class Grouping(NamedTuple):
    """
    A pattern of exposures and the labels it gives the sources.

    Attributes
    ----------
    n
        Number of images in the pattern.
    pattern
        Offset of each image from image A near the middle of the plate,
        shape (n, 2), ordered along the long direction of the pattern.
    slot
        Image of each source in the pattern (0 = A, 1 = B, ...), or -1 if
        not labelled.
    score
        Partner score of each source for its best slot (up to n - 1).
    table
        The pattern across the plate, shape (n, 6): row k = [a, b, c, d, e, f]
        puts image k at dx = a + b*x + c*y, dy = d + e*x + f*y from image A.

    """
    n: int
    pattern: np.ndarray
    slot: np.ndarray
    score: np.ndarray
    table: np.ndarray


def find_with_hint(x: np.ndarray, y: np.ndarray, mag: np.ndarray,
                   numexp: int) -> Grouping:
    """
    Find the exposure pattern and label the sources, with numexp as a hint.

    numexp comes from the metadata and can be off by one. With more than 4
    exposures, patterns of numexp - 1 and numexp + 1 images are searched
    too. The numexp pattern is also tried without its emptiest image and
    with one image added. numexp is kept unless another candidate labels
    clearly more sources. If the result labels almost nothing, the plate is
    labelled again with `_final_labels`.

    Parameters
    ----------
    x, y
        Pixel coordinates of the sources of one scan.
    mag
        Magnitudes of the sources (99 where unknown).
    numexp
        Number of exposures from the metadata.

    Returns
    -------
    Grouping
        The pattern used (numexp - 1, numexp or numexp + 1 images) and the
        labels.

    Raises
    ------
    ValueError
        If no pattern is found.

    """
    sizes = (numexp, numexp - 1, numexp + 1) if numexp > 4 else (numexp,)
    searched = {}
    error = None
    for n in sizes:
        try:
            searched[n] = _find_and_label(x, y, mag, n)
        except ValueError as e:
            error = error or e
    if not searched:
        raise error

    # Every candidate is labelled with at least numexp's margin: without it,
    # a pattern of 4 or fewer images wins by accepting near-ties.
    need = _pick_margin(numexp)
    results = [found if _pick_margin(found.n) >= need
               else _relabel(x, y, mag, found.pattern, need)
               for found in searched.values()]
    factors = [_CLEARLY] * len(results)
    if numexp in searched:
        for pattern, factor in _variants(x, y, mag, searched[numexp]):
            margin = max(_pick_margin(len(pattern)), need)
            results.append(_relabel(x, y, mag, pattern, margin))
            factors.append(factor)

    if len(results) == 1:
        result = results[0]
    else:
        labelled = [(r.slot >= 0).sum() for r in results]
        if numexp in searched:
            good = [0] + [i for i in range(1, len(results))
                          if labelled[i] > 0
                          and labelled[i] >= factors[i] * labelled[0]]
        else:
            good = range(len(results))
        best = max(good, key=lambda i: (labelled[i], -i))
        result = _swap_check(x, y, mag, numexp, results[best])
    if numexp > 4 and (result.slot >= 0).mean() < _FINAL_BELOW:
        result = _final_labels(x, y, mag, numexp, result)
    return result


def _find_and_label(x, y, mag, n_images):
    """A pattern of n_images images and its labels (a Grouping).

    The candidate shapes are judged a few at a time, best match to the
    offset peaks first, until the best labels a fair share of the sources.
    With more than 4 images `_find_long_pattern` is used instead. Raises
    ValueError if no pattern is found.
    """
    if n_images > 4:
        return _find_long_pattern(x, y, mag, n_images)
    peaks = _offset_peaks(x, y, mag)
    if len(peaks) < n_images - 1:
        raise ValueError(f"only {len(peaks)} offset peaks")
    shapes = _distinct((pos for _, pos in _candidate_shapes(peaks, n_images)),
                       limit=_N_SHAPES * _MAX_BATCHES)
    if not shapes:
        raise ValueError("no shape with the images far enough apart")

    best_points, best = -1, None
    for start in range(0, len(shapes), _N_SHAPES):
        points, result = _judge(x, y, mag, shapes[start:start + _N_SHAPES])
        if points > best_points:
            best_points, best = points, result
        if (best.slot >= 0).mean() >= _RETRY_BELOW:
            break
    return best


def _variants(x, y, mag, found):
    """The pattern of found without its nearly empty image and with one image
    added, where these look right, each with the factor of found's labelled
    count it must reach."""
    variants = []
    empty = _empty_slot(found)
    if found.n > 2 and empty is not None:
        variants.append((np.delete(found.pattern, empty, axis=0), 1.0))
    margin = _pick_margin(found.n + 1)
    base = _slot_counts(x, y, mag, found.pattern, margin).sum()
    peaks = _offset_peaks(x, y, mag, max_peaks=40, weak=0.05)
    for spot in _extra_spots(found.pattern, peaks):
        extended = np.vstack([found.pattern, spot])
        counts = _slot_counts(x, y, mag, extended, margin)
        if (counts[-1] >= _FULL * np.median(counts[:-1])
                and counts.sum() > base):
            variants.append((extended, _CLEARLY))
            break
    return variants


def _empty_slot(found):
    """The slot with the fewest sources if it is nearly empty, else None."""
    counts = np.bincount(found.slot[found.slot >= 0], minlength=found.n)
    k = counts.argmin()
    return k if counts[k] < _EMPTY * np.median(counts) else None


def _swap_check(x, y, mag, numexp, result):
    """If the added image left another one nearly empty, it replaced a wrong
    one: drop that one if this labels as many sources."""
    if result.n <= numexp:
        return result
    empty = _empty_slot(result)
    if empty is None:
        return result
    swapped = _relabel(x, y, mag, np.delete(result.pattern, empty, axis=0))
    if (swapped.slot >= 0).sum() >= (result.slot >= 0).sum():
        return swapped
    return result


def _relabel(x, y, mag, pattern, margin=None):
    """Label the whole plate with the shape pattern."""
    pattern = _tidy(pattern)
    slot, score, table = _run_loop(x, y, mag, _start_table(pattern),
                                   margin=margin)
    return Grouping(len(pattern), pattern, slot, score, table)


# --- The labeller ------------------------------------------------------------


def _start_table(positions):
    """A table without drift for the (dx, dy) positions, A first at (0, 0)."""
    positions = np.asarray(positions, dtype=float)
    table = np.zeros((len(positions), 6))
    table[:, 0] = positions[:, 0]
    table[:, 3] = positions[:, 1]
    return table


def _pick_tolerance(table):
    """How close (px) a partner must be: 6, or less so that it stays well
    below the shortest gap between two images."""
    pos = table[:, [0, 3]]
    shortest = min(np.hypot(*(p - q)) for p, q in combinations(pos, 2))
    return float(min(6.0, shortest / 3))


def _pick_min_score(n):
    """Points a source needs for a label: 1, or 0.5 with 2 images, where the
    only partner would otherwise have to match exactly."""
    return 1.0 if n > 2 else 0.5


def _pick_margin(n):
    """Points by which the best slot must beat the second best: 1 with more
    than 4 images, where a star read one image along nearly ties, else 0."""
    return 1.0 if n > 4 else 0.0


def _offsets(table, px, py):
    """Offsets (ox, oy) from A at (px, py) of the slots in table, one row per
    slot (of one slot if table is a single row)."""
    a, b, c, d, e, f = (table[..., i, None] for i in range(6))
    return a + b * px + c * py, d + e * px + f * py


def _points_found(tree, spots, mag, n_spots, tolerance):
    """Score of each source for the sources found at its n_spots spots (one
    block of len(mag) rows per spot): up to 1 per spot, more the closer."""
    N = len(mag)
    dists, js = tree.query(spots, distance_upper_bound=tolerance,
                           workers=_WORKERS)
    score = np.zeros(N)
    for dist, j in zip(dists.reshape(n_spots, N), js.reshape(n_spots, N)):
        found = np.isfinite(dist)
        j[~found] = 0
        found &= np.abs(mag[j] - mag) < _MAG_TOLERANCE
        score += np.where(found, 1 - dist / tolerance, 0)
    return score


def _a_position(table, guess, x, y):
    """Position of image A if the source at (x, y) is image `guess`.

    Looked up twice, at the source and then at the A found, because a late
    slot of a long row sits far from A, where the drift differs.
    """
    ax, ay = x, y
    for _ in range(2):
        gx, gy = _offsets(table[guess], ax, ay)
        ax, ay = x - gx, y - gy
    return ax, ay


def _label_all(x, y, mag, table, tolerance, min_score, margin,
               anchored=False, beyond=()):
    """Give every source its best slot (0 = A, 1 = B, ...), or -1 if not sure.

    Each slot is tried in turn and scored by the other images of the star
    found where that slot puts them. The best slot needs min_score points
    and must beat the second best by margin.

    anchored: look the offsets up at image A of the star (`_a_position`).
    beyond: spots beyond the pattern (`_open_ends`), where a source found
    costs points; this tells a star read one image along from the right
    reading in an evenly spaced row.
    """
    N = len(x)
    tree = cKDTree(np.column_stack([x, y]))
    best_guess = np.full(N, -1)
    best_score = np.zeros(N)
    second_score = np.zeros(N)
    n_slots = len(table)
    ox, oy = _offsets(table, x, y)
    for guess in range(n_slots):
        if anchored:
            ox, oy = _offsets(table, *_a_position(table, guess, x, y))
        others = [other for other in range(n_slots) if other != guess]
        spots = np.concatenate([
            np.column_stack([x + ox[other] - ox[guess],
                             y + oy[other] - oy[guess]])
            for other in others])
        score = _points_found(tree, spots, mag, len(others), tolerance)
        if beyond:
            spots = np.concatenate([
                np.column_stack([x + ox[i] + ox[j] - ox[k] - ox[guess],
                                 y + oy[i] + oy[j] - oy[k] - oy[guess]])
                for i, j, k in beyond])
            score -= _points_found(tree, spots, mag, len(beyond), tolerance)
        better = score > best_score
        second_score = np.where(better, best_score,
                                np.maximum(second_score, score))
        best_guess[better] = guess
        best_score[better] = score[better]
    unsure = (best_score < min_score) | (best_score - second_score < margin)
    best_guess[unsure] = -1
    return best_guess, best_score


def _remeasure(x, y, slot, table, tolerance):
    """Refit the table from the offsets between the labelled images A and
    their partners. A slot with fewer than 5 pairs keeps its row."""
    tree = cKDTree(np.column_stack([x, y]))
    new = table.copy()
    a = np.flatnonzero(slot == 0)
    for k in range(1, len(table)):
        ox, oy = _offsets(table[k], x[a], y[a])
        dist, j = tree.query(np.column_stack([x[a] + ox, y[a] + oy]),
                             distance_upper_bound=tolerance)
        found = np.isfinite(dist)
        src, partner = a[found], j[found]
        keep = slot[partner] == k
        src, partner = src[keep], partner[keep]
        if len(src) < 5:
            continue
        M = np.column_stack([np.ones(len(src)), x[src], y[src]])
        dx, dy = x[partner] - x[src], y[partner] - y[src]
        new[k, 0:3] = np.linalg.lstsq(M, dx, rcond=None)[0]
        new[k, 3:6] = np.linalg.lstsq(M, dy, rcond=None)[0]
    return new


def _run_loop(x, y, mag, start, rounds=6, margin=None, anchored=False,
              beyond=()):
    """Label and remeasure in turn until the labels stop changing; returns
    slot, score and table. margin defaults to `_pick_margin`."""
    tolerance = _pick_tolerance(start)
    min_score = _pick_min_score(len(start))
    if margin is None:
        margin = _pick_margin(len(start))
    table = start.copy()
    previous = None
    for _ in range(rounds):
        slot, score = _label_all(x, y, mag, table, tolerance, min_score,
                                 margin, anchored=anchored, beyond=beyond)
        if previous is not None and np.array_equal(slot, previous):
            break
        previous = slot
        table = _remeasure(x, y, slot, table, tolerance)
    return slot, score, table


# --- The pattern search ------------------------------------------------------


def _canonical(v):
    """Flip the offsets to point one way (dx > 0, or dx = 0 and dy > 0)."""
    v = np.array(v, dtype=float)
    flip = (v[..., 0] < 0) | ((v[..., 0] == 0) & (v[..., 1] < 0))
    v[flip] *= -1
    return v


def _central(x, y, half):
    """Mask of the sources within half px of the middle of the plate."""
    xc, yc = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    return (np.abs(x - xc) < half) & (np.abs(y - yc) < half)


def _bright_central(x, y, mag, half, n):
    """Indices of the n brightest sources within half px of the middle."""
    idx = np.flatnonzero((mag < 90) & _central(x, y, half))
    return idx[np.argsort(mag[idx])[:n]]


def _offset_peaks(x, y, mag, half=1500, n_bright=3000, max_gap=300,
                  max_peaks=15, weak=0.15):
    """Offsets (dx, dy) between bright sources near the middle of the plate
    that occur far more often than by chance, strongest first: at most
    max_peaks, none weaker than `weak` times the strongest."""
    bright = _bright_central(x, y, mag, half, n_bright)
    bx, by = x[bright], y[bright]
    tree = cKDTree(np.column_stack([bx, by]))
    pairs = tree.query_pairs(max_gap, output_type="ndarray")
    d = _canonical(np.column_stack([bx[pairs[:, 1]] - bx[pairs[:, 0]],
                                    by[pairs[:, 1]] - by[pairs[:, 0]]]))
    d = d[np.hypot(d[:, 0], d[:, 1]) > 5]  # closer pairs are blends

    # 2 px bins summed over 3x3 blocks, so that a peak on a bin edge is not
    # split
    H, ex, ey = np.histogram2d(d[:, 0], d[:, 1],
                               bins=[np.arange(-1, max_gap + 2, 2),
                                     np.arange(-max_gap - 1, max_gap + 2, 2)])
    S = sum(np.roll(np.roll(H, i, 0), j, 1)
            for i in (-1, 0, 1) for j in (-1, 0, 1))
    peak = (S > 8 * S.mean()) & (S >= 10) & (S == maximum_filter(S, size=3))
    peak[[0, -1], :] = False
    peak[:, [0, -1]] = False
    i, j = np.nonzero(peak)
    found = sorted(zip(S[i, j], (ex[i] + ex[i + 1]) / 2,
                       (ey[j] + ey[j + 1]) / 2), reverse=True)
    if not found:
        return np.zeros((0, 2))
    found = [f for f in found if f[0] > weak * found[0][0]]

    peaks = []
    for _, px, py in found:
        near = (np.abs(d[:, 0] - px) <= 3) & (np.abs(d[:, 1] - py) <= 3)
        p = d[near].mean(axis=0)
        if all(np.hypot(*(p - q)) > 3 for q in peaks):
            peaks.append(p)
    return np.array(peaks[:max_peaks])


def _candidate_shapes(peaks, n_images):
    """Shapes of A at (0, 0) and n_images - 1 peaks, as (mismatch, positions),
    best match to the peaks first, without images closer than _MIN_GAP."""
    shapes = []
    for chosen in combinations(range(len(peaks)), n_images - 1):
        for signs in product((1, -1), repeat=n_images - 2):
            pos = np.vstack([[0, 0]] + [s * peaks[k] for s, k
                                        in zip((1, *signs), chosen)])
            gaps = _canonical([pos[b] - pos[a] for a, b
                               in combinations(range(n_images), 2)])
            if np.hypot(gaps[:, 0], gaps[:, 1]).min() < _MIN_GAP:
                continue
            dist = np.linalg.norm(gaps[:, None, :] - peaks[None, :, :], axis=2)
            mismatch = dist.min(axis=1).sum() + dist.min(axis=0).sum()
            shapes.append((mismatch, pos))
    shapes.sort(key=lambda s: s[0])
    return shapes


def _spots_by_support(pos, signed, near=4):
    """Spots one peak away from an image of pos and at least _MIN_GAP from
    all of them, most supported first (a peak away from most images of pos,
    then nearest). Returns the spots and, per spot and image of pos, whether
    it is a peak away and which peak of `signed`."""
    spots = (pos[:, None, :] + signed[None, :, :]).reshape(-1, 2)
    spots = np.unique(np.round(spots / 2) * 2, axis=0)
    gap = np.linalg.norm(spots[:, None] - pos[None], axis=2).min(axis=1)
    spots = spots[gap >= _MIN_GAP]
    dist, which = cKDTree(signed).query(
        (spots[:, None, :] - pos[None, :, :]).reshape(-1, 2))
    hits = (dist < near).reshape(len(spots), len(pos))
    nearness = np.linalg.norm(spots - pos.mean(axis=0), axis=1)
    order = np.lexsort((nearness, -hits.sum(axis=1)))
    which = which.reshape(len(spots), len(pos))
    return spots[order], hits[order], which[order]


def _grow_shape(peaks, n_images, first):
    """Build a shape image by image: A at (0, 0), B at the peak `first`, then
    the spot a peak away from the most images so far.

    Returns the positions and how many images confirmed each added one on
    average, or None if it gets stuck.
    """
    signed = np.vstack([peaks, -peaks])
    pos = [np.zeros(2), np.asarray(first, dtype=float)]
    confirmed = []
    while len(pos) < n_images:
        have = np.array(pos)
        spots, hits, which = _spots_by_support(have, signed)
        if len(spots) == 0:
            return None
        support = hits[0].sum()
        if len(pos) >= 3 and support < 2:
            return None
        k = np.flatnonzero(hits[0])
        pos.append((have[k] + signed[which[0, k]]).mean(axis=0))
        confirmed.append(support)
    return np.array(pos), float(np.mean(confirmed)) if confirmed else 1.0


def _tidy(pos):
    """The positions in order along the long axis of the shape, A at (0, 0)."""
    pos = pos - pos.mean(axis=0)
    direction = _canonical(np.linalg.svd(pos)[2][0])
    pos = pos[np.argsort(pos @ direction)]
    return pos - pos[0]


def _same_shape(p, q):
    return len(p) == len(q) and np.abs(_tidy(p) - _tidy(q)).max() < 3


def _distinct(shapes, limit=None):
    """The shapes that differ from every earlier one, at most limit of them."""
    kept = []
    for pos in shapes:
        if not any(_same_shape(pos, k) for k in kept):
            kept.append(pos)
            if len(kept) == limit:
                break
    return kept


def _points(slot, score):
    """Partner points of the labelled sources per source. A shape with one
    image wrong can label as many sources as the right one, but scores less."""
    return score[slot >= 0].sum() / len(slot)


def _central_labels(x, y, mag, pos, margin=None):
    """Slot and score of the sources within 2500 px of the middle after 3
    rounds of the label loop with the shape pos: a quick check of a shape."""
    centre = _central(x, y, 2500)
    slot, score, _ = _run_loop(x[centre], y[centre], mag[centre],
                               _start_table(pos), rounds=3, margin=margin)
    return slot, score


def _judge(x, y, mag, shapes):
    """The best of the shapes and their mirror images by `_points`, as
    (points, Grouping).

    All are labelled in the middle of the plate, the best two on the whole
    plate, where near-identical shapes can differ.
    """
    tries = _distinct(s for p in shapes for s in (_tidy(p), _tidy(-p)))
    ranked = sorted(tries, key=lambda pos:
                    -_points(*_central_labels(x, y, mag, pos)))
    best_points, best = -1, None
    for pos in ranked[:2]:
        slot, score, table = _run_loop(x, y, mag, _start_table(pos))
        points = _points(slot, score)
        if points > best_points:
            best_points = points
            best = Grouping(len(pos), pos, slot, score, table)
    return best_points, best


def _find_long_pattern(x, y, mag, n_images):
    """The pattern search for more than 4 images.

    The candidate shapes are combinations of the strongest peaks (if there
    are at most _MAX_COMBINATIONS), shapes grown image by image and shapes
    followed star by star.
    """
    shapes = []
    peaks = _offset_peaks(x, y, mag)
    n = len(peaks)
    if (n >= n_images - 1 and comb(n, n_images - 1) * 2 ** (n_images - 2)
            <= _MAX_COMBINATIONS):
        shapes = _distinct((pos for _, pos
                            in _candidate_shapes(peaks, n_images)),
                           limit=_N_SHAPES)

    more = _offset_peaks(x, y, mag, max_peaks=40, weak=0.05)
    # Grown a few images too long, then pruned to the fullest positions
    extra = max(2, n_images // 8)
    grown = []
    for first in more[:5]:
        g = (_grow_shape(more, n_images + extra, first)
             or _grow_shape(more, n_images, first))
        if g and not any(_same_shape(g[0], h[0]) for h in grown):
            grown.append(g)
    grown.sort(key=lambda g: -g[1])
    for pos, _ in grown[:_N_SHAPES]:
        if len(pos) > n_images:
            pos = _prune(x, y, mag, pos, n_images)
        shapes.append(pos)

    shapes = _distinct(shapes + _chain_shapes(x, y, mag, n_images, more))
    if not shapes:
        raise ValueError(f"no shape found ({len(more)} offset peaks)")
    return _judge(x, y, mag, shapes)[1]


def _chain_shapes(x, y, mag, n_images, peaks, half=1500, n_bright=1000,
                  min_chains=5):
    """Shapes followed star by star, for patterns that are one row.

    With each of the 5 strongest peaks as the step, bright stars are
    followed from image to image, also over one empty position. The chains
    of n_images images with the most common layout give the shape (their
    median) if there are at least min_chains of them.
    """
    ok = mag < 90
    tree = cKDTree(np.column_stack([x[ok], y[ok]]))
    index = np.flatnonzero(ok)
    bright = _bright_central(x, y, mag, half, n_bright)

    def next_image(chain, step, reach):
        here = chain[-1]
        for k in (1, 2):
            spot = (x[here] + k * step[0], y[here] + k * step[1])
            for j in index[tree.query_ball_point(spot, k * reach)]:
                if abs(mag[j] - mag[here]) < _MAG_TOLERANCE and j not in chain:
                    return j
        return None

    def walk(start, step, reach):
        chain = [start]
        while len(chain) <= 2 * n_images:
            j = next_image(chain, step, reach)
            if j is None:
                break
            chain.append(j)
        return chain

    shapes = []
    for step in peaks[:5]:
        length = np.hypot(*step)
        if length < _MIN_GAP:
            continue
        reach = max(6.0, 0.15 * length)
        starts, copies = set(), {}
        for b in bright:
            start = walk(b, -step, reach)[-1]
            if start in starts:
                continue
            starts.add(start)
            chain = walk(start, step, reach)
            if len(chain) != n_images:
                continue
            pos = np.column_stack([x[chain] - x[start], y[chain] - y[start]])
            layout = tuple(np.round(pos @ step / length ** 2).astype(int))
            copies.setdefault(layout, []).append(pos)
        if copies:
            found = max(copies.values(), key=len)
            if len(found) >= min_chains:
                shapes.append(np.median(found, axis=0))
    return _distinct(shapes)


def _slot_counts(x, y, mag, pos, margin=None):
    """Number of sources each position of pos collects in the middle of the
    plate."""
    slot, _ = _central_labels(x, y, mag, pos, margin)
    return np.bincount(slot[slot >= 0], minlength=len(pos))


def _prune(x, y, mag, pos, n_images):
    """The n_images positions of pos that collect the most sources; the
    offsets alone cannot tell where a row ends or which position is empty."""
    keep = np.sort(np.argsort(-_slot_counts(x, y, mag, pos))[:n_images])
    return pos[keep] - pos[keep][0]


def _extra_spots(pos, peaks, how_many=3):
    """The best places for one more image, best first (see
    _spots_by_support)."""
    if len(peaks) == 0:
        return []
    spots, _, _ = _spots_by_support(pos, np.vstack([peaks, -peaks]))
    return spots[:how_many]


# --- The final labels: evenly spaced rows ------------------------------------


def _final_labels(x, y, mag, numexp, result):
    """Label the plate again with the pattern of result, anchored at image A
    and with the spots beyond the pattern (see _label_all).

    The new labels are kept unless they disagree with the old ones on more
    than 1 - _FINAL_AGREE of the (at least 100) sources both label.
    """
    start = _start_table(result.pattern)
    beyond = _open_ends(x, y, mag, result.table, result.slot,
                        _pick_tolerance(start))
    slot, score, table = _run_loop(x, y, mag, start,
                                   margin=_pick_margin(numexp),
                                   anchored=True, beyond=beyond)
    both = (result.slot >= 0) & (slot >= 0)
    if (both.sum() >= 100
            and (result.slot[both] == slot[both]).mean() < _FINAL_AGREE):
        return result
    return result._replace(slot=slot, score=score, table=table)


def _step_ends(table, px, py, tolerance):
    """Spots one step beyond the pattern at (px, py), as (i, j, k): the spot
    is at offset(i) + offset(j) - offset(k) from A.

    The step is the offset between two images that moves the most images
    onto other images (in a row, one image along). Every image moved one
    step either way that lands off the pattern gives a spot.
    """
    pos = np.column_stack(_offsets(table, px, py))
    n = len(pos)
    j, k = np.where(~np.eye(n, dtype=bool))
    steps = pos[j] - pos[k]
    lengths = np.hypot(steps[:, 0], steps[:, 1])
    near = np.maximum(tolerance, 0.15 * lengths)
    moved = (pos[None, :, :] + steps[:, None, :]).reshape(-1, 2)
    dist, _ = cKDTree(pos).query(moved)
    hits = (dist.reshape(len(steps), n) < near[:, None]).sum(axis=1)
    best = np.lexsort((lengths, -hits))[0]
    j, k, near = j[best], k[best], near[best]
    spots, ends = [], []
    for i in range(n):
        for a, b in ((j, k), (k, j)):
            spot = pos[i] + pos[a] - pos[b]
            if (np.hypot(*(pos - spot).T).min() > near
                    and all(np.hypot(*(spot - s)) > near for s in spots)):
                spots.append(spot)
                ends.append((i, a, b))
    return ends


def _open_ends(x, y, mag, table, slot, tolerance, limit=0.1):
    """The _step_ends spots where at most `limit` of the labelled sources
    have a source of similar brightness; where more do, the pattern lacks an
    image. All spots if nothing is labelled."""
    ends = _step_ends(table, x.mean(), y.mean(), tolerance)
    labelled = np.flatnonzero(slot >= 0)
    if len(labelled) == 0 or not ends:
        return ends
    tree = cKDTree(np.column_stack([x, y]))
    xl, yl, sl = x[labelled], y[labelled], slot[labelled]
    ox, oy = _offsets(table, xl, yl)
    me = np.arange(len(labelled))
    kept = []
    for i, j, k in ends:
        spots = np.column_stack([xl + ox[i] + ox[j] - ox[k] - ox[sl, me],
                                 yl + oy[i] + oy[j] - oy[k] - oy[sl, me]])
        dist, found = tree.query(spots, distance_upper_bound=tolerance)
        hit = np.isfinite(dist)
        found[~hit] = 0
        hit &= np.abs(mag[found] - mag[labelled]) < _MAG_TOLERANCE
        if hit.mean() <= limit:
            kept.append((i, j, k))
    return kept
