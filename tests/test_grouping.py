"""Grouping sources by exposure (grouping.py and multiexp.find_pattern), on
fake plates with a known answer and on APPLAUSE DR4 scans, checked against
DR4's solution_num."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from pyplate.process.solve import grouping, multiexp, solve

HERE = os.path.dirname(os.path.abspath(__file__))
DR4_DIR = os.path.join(HERE, 'data', 'grouping')


class _Log:

    def __init__(self):
        self.messages = []
        self.levels = []

    def write(self, message, **kwargs):
        self.messages.append(message)
        self.levels.append(kwargs.get('level'))


class _Context:

    def __init__(self, size=4000):
        self.log = _Log()
        self.imwidth = size
        self.imheight = size


def _grouping_only(monkeypatch):
    """find_pattern without find_cluster_pattern, as without scikit-learn."""
    monkeypatch.setattr(multiexp, 'have_sklearn', False)


def _fake_plate(pattern, n_stars=600, size=4000, seed=1, drift=2e-5):
    """x, y, mag of the sources and the true exposure of each (-1 for a
    random speck). The pattern stretches and tilts by `drift` per pixel."""
    rng = np.random.default_rng(seed)
    star_x = rng.uniform(0, size, n_stars)
    star_y = rng.uniform(0, size, n_stars)
    star_mag = rng.uniform(8, 14, n_stars)
    x, y, mag, truth = [], [], [], []

    for i in range(n_stars):
        for k, gap in enumerate(pattern):
            if star_mag[i] > 12 and rng.random() < 0.3:
                continue
            x.append(star_x[i] + gap * (1 + drift * (star_y[i] - size / 2))
                     + rng.normal(0, 0.5))
            y.append(star_y[i] + gap * drift * (star_x[i] - size / 2)
                     + rng.normal(0, 0.5))
            mag.append(star_mag[i] + rng.normal(0, 0.1))
            truth.append(k)

    for _ in range(300):
        x.append(rng.uniform(0, size))
        y.append(rng.uniform(0, size))
        mag.append(rng.uniform(8, 15))
        truth.append(-1)

    return np.array(x), np.array(y), np.array(mag), np.array(truth)


def _source_table(x, y, mag, source_num=None):
    sources = np.zeros(len(x), dtype=[('source_num', 'i4'), ('x_source', 'f8'),
                                      ('y_source', 'f8'), ('mag_auto', 'f8')])
    sources['source_num'] = np.arange(1, len(x) + 1) if source_num is None else source_num
    sources['x_source'] = x
    sources['y_source'] = y
    sources['mag_auto'] = mag
    return sources


def _random_sources(n):
    rng = np.random.default_rng(5)
    return _source_table(rng.uniform(0, 4000, n), rng.uniform(0, 4000, n),
                         rng.uniform(8, 15, n))


def _wrong_share(slot, truth):
    """Share of the labelled sources not in the exposure that most sources
    of their slot are in."""
    labelled = slot >= 0
    wrong = labelled & (truth < 0)

    for s in np.unique(slot[labelled]):
        in_slot = (slot == s) & (truth >= 0)
        if in_slot.any():
            exposure = np.bincount(truth[in_slot]).argmax()
            wrong |= in_slot & (truth != exposure)

    return wrong.sum() / labelled.sum()


def _labels(n_sources, labelled, n=6):
    """The first `labelled` sources in slots 0, 1, ..., n - 1 in turn."""
    slot = np.full(n_sources, -1)
    slot[:labelled] = np.arange(labelled) % n
    return slot


def _stub_grouping(monkeypatch, slot, score=5.0, n=6):
    """Replace the search with a stub that gives these labels."""
    found = grouping.Grouping(n, np.zeros((n, 2)), slot,
                              np.broadcast_to(score, slot.shape),
                              np.zeros((n, 6)))
    monkeypatch.setattr(grouping, 'find_with_hint', lambda *args: found)


def _no_grouping(*args, **kwargs):
    raise AssertionError('grouping.find_with_hint should not be called')


def _no_pattern(*args, **kwargs):
    raise ValueError('no pattern')


def test_four_exposures():
    x, y, mag, truth = _fake_plate([0, 110, 165, 215])
    n, pattern, slot, _, _ = grouping.find_with_hint(x, y, mag, 4)
    assert n == 4
    assert np.allclose(pattern[:, 0], [0, 110, 165, 215], atol=2)
    assert (slot[truth >= 0] >= 0).mean() > 0.5
    assert _wrong_share(slot, truth) < 0.01


def test_eleven_exposures():
    # Steps differ by up to 8%; nearly even rows are the hard case
    pattern = np.cumsum([0, 88, 101, 93, 99, 87, 102, 95, 90, 100, 92])
    x, y, mag, truth = _fake_plate(pattern, n_stars=500)
    n, _, slot, _, _ = grouping.find_with_hint(x, y, mag, 11)
    assert n == 11
    assert (slot[truth >= 0] >= 0).mean() > 0.5
    assert _wrong_share(slot, truth) < 0.02


def test_final_labels_on_evenly_spaced_row():
    # The label loop labels almost nothing here; _final_labels must
    pattern = np.column_stack([np.arange(5) * 100.0, np.zeros(5)])
    x, y, mag, truth = _fake_plate(pattern[:, 0])
    slot, score, table = grouping._run_loop(x, y, mag, grouping._start_table(pattern))
    assert (slot >= 0).mean() < 0.02

    first = grouping.Grouping(5, pattern, slot, score, table)
    n, _, slot, _, _ = grouping._final_labels(x, y, mag, 5, first)
    assert n == 5
    assert (slot[truth >= 0] >= 0).mean() > 0.7
    assert _wrong_share(slot, truth) < 0.01


def test_numexp_hint_finds_missing_image():
    x, y, mag, truth = _fake_plate(np.cumsum([0, 88, 101, 93, 99, 87, 102]))
    n, _, slot, _, _ = grouping.find_with_hint(x, y, mag, 6)

    assert n == 7
    assert _wrong_share(slot, truth) < 0.01


def test_find_pattern_numbers_astrometric_sources(monkeypatch):
    _grouping_only(monkeypatch)
    x, y, mag, truth = _fake_plate([0, 110, 165, 215])
    sources = _source_table(x, y, mag)
    sources['mag_auto'][::50] = np.nan
    before = sources.copy()
    ind = np.argsort(mag)[:1000]
    exp_num = multiexp.find_pattern(_Context(), sources, sources[ind], 4)

    for name in sources.dtype.names:
        assert np.array_equal(sources[name], before[name], equal_nan=True)
    assert exp_num is not None
    assert len(exp_num) == 1000
    assert set(np.unique(exp_num)) <= {0, 1, 2, 3, 4}
    assert (exp_num > 0).mean() > 0.5
    assert _wrong_share(exp_num - 1, truth[ind]) < 0.01


def test_find_pattern_skips_and_orders_exposures(monkeypatch):
    _grouping_only(monkeypatch)
    x, y, mag, truth = _fake_plate([0, 110, 165, 215])
    sources = _source_table(x, y, mag)

    # All of exposure 4, 3/4 of 1, 1/2 of 3 and only 5 sources of 2
    ind = np.argsort(mag)[:1000]
    first, third = ind[truth[ind] == 0], ind[truth[ind] == 2]
    ind = np.concatenate([ind[truth[ind] == 3], first[:3 * len(first) // 4],
                          third[:len(third) // 2], ind[truth[ind] == 1][:5]])
    ctx = _Context()
    exp_num = multiexp.find_pattern(ctx, sources, sources[ind], 4)

    assert exp_num is not None
    assert set(np.unique(exp_num)) == {0, 1, 2, 3}
    assert (exp_num[truth[ind] == 1] == 0).all()
    assert [np.bincount(truth[ind][exp_num == k]).argmax() for k in (1, 2, 3)] == [3, 0, 2]
    assert _wrong_share(exp_num - 1, truth[ind]) < 0.01
    assert any('numbered 3 exposures' in m for m in ctx.log.messages)


def test_find_pattern_six_exposures(monkeypatch):
    # Source numbers neither contiguous nor in row order
    _grouping_only(monkeypatch)
    x, y, mag, truth = _fake_plate(np.cumsum([0, 88, 101, 93, 99, 87]))
    order = np.random.default_rng(3).permutation(len(x))
    sources = _source_table(x, y, mag, source_num=7 * order + 5)
    ind = np.argsort(mag)[:1000]
    exp_num = multiexp.find_pattern(_Context(), sources, sources[ind], 6)

    assert exp_num is not None
    assert set(np.unique(exp_num)) == set(range(7))
    assert (exp_num > 0).mean() > 0.5
    assert _wrong_share(exp_num - 1, truth[ind]) < 0.01


@pytest.mark.parametrize('clustering', [True, False])
def test_find_pattern_evenly_spaced_row(monkeypatch, clustering):
    # Either None or right numbers, never wrong ones
    if not clustering:
        _grouping_only(monkeypatch)
    x, y, mag, truth = _fake_plate(np.arange(6) * 100.0, n_stars=3000, size=10000,
                                   seed=4, drift=2e-6)
    sources = _source_table(x, y, mag)
    ind = np.argsort(mag)[:1000]
    exp_num = multiexp.find_pattern(_Context(10000), sources, sources[ind], 6)

    assert exp_num is None or _wrong_share(exp_num - 1, truth[ind]) < 0.01


def test_find_pattern_without_pattern():
    rng = np.random.default_rng(2)
    sources = _source_table(rng.uniform(0, 4000, 3000), rng.uniform(0, 4000, 3000),
                            rng.uniform(8, 15, 3000))
    ctx = _Context()

    assert multiexp.find_pattern(ctx, sources, sources[:1000], 6) is None
    assert any('failed' in m or 'Not enough' in m for m in ctx.log.messages)


def test_find_pattern_uses_clusters_with_all_exposures(monkeypatch):
    monkeypatch.setattr(multiexp, 'have_sklearn', True)
    numbers = np.repeat([1, 2, 3, 4, 5, 6, 0], [30, 50, 40, 20, 60, 5, 10])

    def clusters(ctx, coords, dist_peak, numexp):
        assert numexp == 6
        assert np.isfinite(coords).all()
        return numbers.copy()
    monkeypatch.setattr(multiexp, 'find_cluster_pattern', clusters)
    monkeypatch.setattr(grouping, 'find_with_hint', _no_grouping)
    sources = _random_sources(len(numbers))
    sources['mag_auto'][::7] = np.nan
    exp_num = multiexp.find_pattern(_Context(), sources, sources, 6, exp_factor=2.)

    assert np.array_equal(exp_num, numbers)


@pytest.mark.parametrize('found', [np.repeat([1, 2, 3, 4, 5, 0], 100),
                                   np.repeat(np.arange(1, 8), 100),
                                   None])
def test_find_pattern_groups_unless_clusters_find_numexp(monkeypatch, found):
    monkeypatch.setattr(multiexp, 'have_sklearn', True)
    monkeypatch.setattr(multiexp, 'find_cluster_pattern', lambda *args: found)
    sources = _random_sources(600)
    slot = _labels(600, 600)
    _stub_grouping(monkeypatch, slot)

    assert np.array_equal(multiexp.find_pattern(_Context(), sources, sources, 6), slot + 1)


def test_find_pattern_uses_clusters_short_of_numexp_if_grouping_fails(monkeypatch):
    monkeypatch.setattr(multiexp, 'have_sklearn', True)
    numbers = np.repeat([1, 2, 3, 4, 5], 100)
    monkeypatch.setattr(multiexp, 'find_cluster_pattern', lambda *args: numbers)
    monkeypatch.setattr(grouping, 'find_with_hint', _no_pattern)
    sources = _random_sources(500)
    ctx = _Context()

    assert np.array_equal(multiexp.find_pattern(ctx, sources, sources, 6), numbers)
    assert any('found 5 exposures, not 6' in m for m in ctx.log.messages)
    assert any('Using the 5 exposures found by clustering' in m
               for m in ctx.log.messages)


@pytest.mark.skipif(not multiexp.have_sklearn, reason='needs scikit-learn')
def test_find_pattern_no_warning_if_grouping_succeeds(monkeypatch):
    # The clustering fails on random sources; that is no warning when the
    # grouping numbers the sources
    sources = _random_sources(600)
    _stub_grouping(monkeypatch, _labels(600, 600))
    ctx = _Context()

    assert multiexp.find_pattern(ctx, sources, sources, 6) is not None
    assert any('Not enough source clusters' in m for m in ctx.log.messages)
    assert all(level is None or level > 2 for level in ctx.log.levels)


def test_find_pattern_survives_grouping_error(monkeypatch):
    _grouping_only(monkeypatch)

    def broken(*args):
        raise IndexError('index 5 is out of bounds')
    monkeypatch.setattr(grouping, 'find_with_hint', broken)
    ctx = _Context()

    assert multiexp.find_pattern(ctx, _random_sources(500), _random_sources(500), 6) is None
    assert any('failed with IndexError: index 5' in m for m in ctx.log.messages)


def test_find_pattern_without_sklearn(monkeypatch):
    _grouping_only(monkeypatch)

    def clusters(*args):
        raise AssertionError('find_cluster_pattern needs scikit-learn')
    monkeypatch.setattr(multiexp, 'find_cluster_pattern', clusters)
    sources = _random_sources(600)
    slot = _labels(600, 600)
    _stub_grouping(monkeypatch, slot)

    assert np.array_equal(multiexp.find_pattern(_Context(), sources, sources, 6), slot + 1)


def test_find_pattern_clustering_coordinates(monkeypatch):
    # x, y and mag * 10 * dist_peak / exp_factor**2 (99 for unknown mag),
    # from float32 magnitudes as in SourceTable, without changing the input
    monkeypatch.setattr(multiexp, 'have_sklearn', True)
    sources = _random_sources(300).astype([('source_num', 'i4'), ('x_source', 'f8'),
                                           ('y_source', 'f8'), ('mag_auto', 'f4')])
    sources['mag_auto'][::7] = np.nan
    astrom = sources[np.argsort(sources['mag_auto'])]
    before = astrom.copy()
    seen = {}

    def clusters(ctx, coords, dist_peak, numexp):
        seen['coords'], seen['dist_peak'] = coords.copy(), dist_peak
        return np.repeat(np.arange(1, 7), 50)
    monkeypatch.setattr(multiexp, 'find_cluster_pattern', clusters)
    monkeypatch.setattr(grouping, 'find_with_hint', _no_grouping)
    multiexp.find_pattern(_Context(), sources, astrom, 6, exp_factor=2.)

    xy = np.column_stack([astrom['x_source'], astrom['y_source']])
    dist_peak = multiexp.find_peak_separation(xy)
    mag = np.where(np.isfinite(astrom['mag_auto']), astrom['mag_auto'], 99.)
    assert seen['dist_peak'] == dist_peak
    assert np.array_equal(seen['coords'][:, :2], xy)
    assert np.allclose(seen['coords'][:, 2], mag * dist_peak * 10. / 2.**2)
    for name in astrom.dtype.names:
        assert np.array_equal(astrom[name], before[name], equal_nan=True)


@pytest.mark.parametrize('labelled, score_in, score_out, none_expected', [
    (200, 2.0, 5.0, True),     # 20% numbered, mean score 2.0 over the numbered
    (200, 4.0, 5.0, False),    # 20% numbered, but a good score
    (400, 2.0, 0.0, False),    # 40% of the astrometric sources (20% of all)
    (50, 5.0, 5.0, True),      # under 10 per exposure
    (60, 5.0, 5.0, False),     # exactly 10 per exposure
])
def test_find_pattern_check_counts(monkeypatch, labelled, score_in, score_out,
                                   none_expected):
    _grouping_only(monkeypatch)
    sources = _random_sources(2000)
    slot = _labels(2000, labelled)
    _stub_grouping(monkeypatch, slot, np.where(slot >= 0, score_in, score_out))
    exp_num = multiexp.find_pattern(_Context(), sources, sources[:1000], 6)

    assert (exp_num is None) == none_expected


def test_find_pattern_puts_merged_exposure_last(monkeypatch):
    # Slot 2 has twice the median count: it holds two exposures. Slot 4 has
    # fewer than 10 sources. The others are numbered most sources first.
    _grouping_only(monkeypatch)
    slot = np.repeat([0, 1, 2, 3, 4, 5], [100, 120, 230, 110, 5, 90])
    _stub_grouping(monkeypatch, slot)
    sources = _random_sources(len(slot))
    exp_num = multiexp.find_pattern(_Context(), sources, sources, 6)

    assert np.array_equal(exp_num, np.array([3, 1, 5, 2, 0, 4])[slot])


def test_find_pattern_logs_every_exposure(monkeypatch):
    # Slot 5 has no astrometric source, but it is in the pattern
    _grouping_only(monkeypatch)
    slot = np.repeat(np.arange(6), 100)
    _stub_grouping(monkeypatch, slot)
    sources = _random_sources(600)
    ctx = _Context()
    multiexp.find_pattern(ctx, sources, sources[:500], 6)

    assert any('per exposure: [100, 100, 100, 100, 100, 0]' in m
               for m in ctx.log.messages)


@pytest.mark.parametrize('numexp', [4, 6])
def test_solve_plate_calls_find_pattern(tmp_path, monkeypatch, numexp):
    # With more than 4 exposures: the pattern sources, the astrometric
    # sources, numexp and the exposure factor (log10(100 / 10) + 1 = 2); the
    # numbers it returns are what the solver uses
    calls = []
    numbers = np.arange(1, numexp + 1)

    def fake_find_pattern(*args):
        calls.append(args)
        return numbers

    monkeypatch.setattr(multiexp, 'find_pattern', fake_find_pattern)
    monkeypatch.setattr(solve.sp, 'check_output', lambda *args: b'0\n1\n2\n3\n4\n')
    monkeypatch.setattr(solve.SolveProcess, 'find_next_solution',
                        lambda self, **kwargs: (None, None))
    exposures = [SimpleNamespace(exptime=t) for t in [10.] + [100.] * (numexp - 1)]
    ctx = SimpleNamespace(
        log=_Log(), imwidth=4000, imheight=4000, work_dir=str(tmp_path),
        basefn='plate', plate_epoch=1950., plate_year=1950,
        plate=SimpleNamespace(numexp=numexp, exposures=exposures),
        cfg=SimpleNamespace(
            solve=SimpleNamespace(repeat_find=True, sip=3, skip_bright=10,
                                  allow_force=False),
            programs=SimpleNamespace(solve_field_path='solve-field',
                                     scamp_path='scamp')))
    rng = np.random.default_rng(1)
    sources = np.zeros(3000, dtype=[('source_num', 'i4'), ('x_source', 'f8'),
                                    ('y_source', 'f8'), ('mag_auto', 'f4'),
                                    ('flux_auto', 'f4'), ('flag_clean', 'i2'),
                                    ('annular_bin', 'i2'),
                                    ('model_prediction', 'f4')])
    sources['source_num'] = np.arange(1, 3001)
    sources['x_source'] = rng.uniform(0, 4000, 3000)
    sources['y_source'] = rng.uniform(0, 4000, 3000)
    sources['mag_auto'] = rng.uniform(8, 15, 3000)
    sources['flux_auto'] = 1.
    sources['flag_clean'] = rng.random(3000) < 0.8
    sources['annular_bin'] = rng.integers(1, 10, 3000)
    table = SimpleNamespace(as_array=lambda: sources, num_sources_sixbins=2000,
                            rel_area_sixbins=0.5)
    proc = solve.SolveProcess(ctx, table)
    proc.solve_plate()

    if numexp > 4:
        assert len(calls) == 1
        _, pattern, astrom, n, exp_factor = calls[0]
        assert pattern is proc.pattern_sources and astrom is proc.astrom_sources
        assert len(astrom) < len(pattern)
        assert np.array_equal(pattern[:len(astrom)], astrom)
        assert n == numexp and exp_factor == pytest.approx(2.)
        assert proc.exp_numbers is numbers
    else:
        assert calls == [] and proc.exp_numbers is None


@pytest.mark.skipif(not multiexp.have_sklearn, reason='needs scikit-learn')
def test_find_cluster_pattern_six_exposures(monkeypatch):
    monkeypatch.setattr(grouping, 'find_with_hint', _no_grouping)
    x, y, mag, truth = _fake_plate(np.cumsum([0, 88, 101, 93, 99, 87]), n_stars=300,
                                   size=8000)
    sources = _source_table(x, y, mag)
    ind = np.argsort(mag)[:1000]
    exp_num = multiexp.find_pattern(_Context(8000), sources, sources[ind], 6)

    assert exp_num is not None
    assert set(np.unique(exp_num)) == set(range(7))
    assert (exp_num > 0).mean() > 0.5
    assert _wrong_share(exp_num - 1, truth[ind]) < 0.01


@pytest.mark.skipif(not multiexp.have_sklearn, reason='needs scikit-learn')
def test_find_pattern_crowded_plate():
    # Overlapping images defeat the clustering; the grouping takes over
    x, y, mag, truth = _fake_plate(np.cumsum([0, 88, 101, 93, 99, 87]))
    sources = _source_table(x, y, mag)
    ind = np.argsort(mag)[:1000]
    ctx = _Context()
    exp_num = multiexp.find_pattern(ctx, sources, sources[ind], 6)

    assert any('Not enough source clusters' in m for m in ctx.log.messages)
    assert any('Found a pattern of 6 images' in m for m in ctx.log.messages)
    assert exp_num is not None
    assert (exp_num > 0).mean() > 0.5
    assert _wrong_share(exp_num - 1, truth[ind]) < 0.01


def _real_plate(plate_id, scan_id):
    """find_pattern's arguments for an APPLAUSE DR4 scan, and DR4's
    solution_num of each astrometric source (0 for none).

    The pattern sources are the astrometric sources and then the brightest
    of the others, up to NUM_PATTERN_SOURCES, as SolveProcess gives them
    (but without flag_clean, which the files do not have).
    """
    name = 'plate_{}_scan_{}.fits.gz'.format(plate_id, scan_id)

    with fits.open(os.path.join(DR4_DIR, name)) as hdul:
        data, header = hdul[1].data, hdul[1].header
        sources = _source_table(data['x_source'], data['y_source'],
                                data['mag_auto'])
        rank = data['astrom'].astype(int)
        solution = data['solution_num'].astype(int)

    ctx = _Context()
    ctx.imwidth, ctx.imheight = header['IMWIDTH'], header['IMHEIGHT']
    ind = np.flatnonzero(rank)[np.argsort(rank[rank > 0])]
    others = np.flatnonzero(rank == 0)
    others = others[np.argsort(sources['mag_auto'][others])]
    pattern = np.concatenate([ind, others[:solve.NUM_PATTERN_SOURCES - len(ind)]])
    return ((ctx, sources[pattern], sources[ind], header['NUMEXP'],
             header['EXPFACT']), solution[ind])


def _dr4_check(exp_num, solution):
    """The DR4 solution most sources of each exposure 1, 2, ... are in (0
    if none is in one), and the share of the numbered sources that are in
    another solution than most of their exposure."""
    known = solution > 0
    majority = [np.bincount(solution[known & (exp_num == k)],
                            minlength=1).argmax()
                for k in range(1, exp_num.max() + 1)]
    return majority, _wrong_share(exp_num[known] - 1, solution[known])


@pytest.mark.skipif(not multiexp.have_sklearn, reason='needs scikit-learn')
def test_real_plate_clustering(monkeypatch):
    # The clustering finds all 11 exposures; the grouping does not run
    monkeypatch.setattr(grouping, 'find_with_hint', _no_grouping)
    args, solution = _real_plate(65301, 73451)
    exp_num = multiexp.find_pattern(*args)

    majority, wrong = _dr4_check(exp_num, solution)
    assert exp_num.max() == 11
    assert (exp_num > 0).mean() > 0.15
    assert wrong < 0.01
    assert len(set(majority) - {0}) == 10


def test_real_plate_grouping():
    # The metadata says 8 exposures; the grouping finds the 9 DR4 solved
    args, solution = _real_plate(4362, 5103)
    exp_num = multiexp.find_pattern(*args)

    majority, wrong = _dr4_check(exp_num, solution)
    assert args[3] == 8 and exp_num.max() == 9
    assert (exp_num > 0).mean() > 0.6
    assert wrong < 0.01
    assert sorted(majority) == list(range(1, 10))


def test_real_plate_eleven_of_twelve():
    # 12 DR4 solutions; 11 exposures are found, each one DR4 solution (with
    # all sources, an exposure held three solutions)
    args, solution = _real_plate(5869, 7441)
    exp_num = multiexp.find_pattern(*args)

    assert exp_num.max() == 11
    assert (exp_num > 0).mean() > 0.5
    majority, wrong = _dr4_check(exp_num, solution)
    assert wrong < 0.01
    assert len(set(majority) - {0}) == 11


def test_real_plate_poor_fit():
    # 5 images found, but 17% of the sources numbered, with a low score
    args, _ = _real_plate(24616, 27073)

    assert multiexp.find_pattern(*args) is None
    assert any('fit the pattern poorly' in m for m in args[0].log.messages)
