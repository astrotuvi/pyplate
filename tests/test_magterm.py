"""Tests of the magnitude term (solve/magterm.py) and the reference
catalogue (solve/refcat.py) on synthetic data."""
import healpy as hp
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table

from pyplate.process.solve import magterm, refcat

W, H = 10000, 8000


def synthetic_matches(amp, center=(3000., 5000.), n=4000, seed=2):
    """Matches with a radial magnitude term: shift A(m) (r - center) with
    A growing towards bright stars, plus a cubic position part, plus
    0.1 px noise. Returns the inputs of magterm.fit and the true shift."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, W, n), rng.uniform(0, H, n)
    gmag = rng.uniform(8., 15., n)
    mag = gmag - 2. + rng.normal(0., 0.05, n)
    a = amp * np.clip(13. - gmag, 0., None) ** 2 / 25.
    tx, ty = a * (x - center[0]), a * (y - center[1])
    u, v = x / W * 2 - 1, y / H * 2 - 1
    px, py = 0.3 * u * v ** 2, -0.2 * u ** 3
    rx = tx + px + rng.normal(0., 0.1, n)
    ry = ty + py + rng.normal(0., 0.1, n)
    sol = np.zeros(n, int)
    return (x, y, mag, gmag, sol, rx, ry), (tx, ty)


def test_term_recovered_and_applied():
    args, (tx, ty) = synthetic_matches(amp=3e-4)
    res = magterm.fit(*args, num_solutions=1, imwidth=W, imheight=H)
    assert res.applied
    assert res.score_bright_after < res.score_bright_before - 0.1
    x, y, mag = args[:3]
    dx, dy = res.term.correction(x, y, mag)
    # The correction is relative to the median magnitude, so compare
    # differences between stars
    ref = np.abs(mag - res.term.mag_ref) < 0.05
    ex = (tx - dx) - np.median((tx - dx)[ref])
    within = (mag > res.term.mag_min) & (mag < res.term.mag_max)
    assert np.sqrt(np.mean(ex[within] ** 2)) < 0.1
    assert abs(res.center_x - 3000.) < 300.
    assert abs(res.center_y - 5000.) < 300.
    assert res.center_xerr > 0.


def test_no_term_not_applied():
    args, _ = synthetic_matches(amp=0.)
    res = magterm.fit(*args, num_solutions=1, imwidth=W, imheight=H)
    assert not res.applied


def test_too_few_matches():
    args, _ = synthetic_matches(amp=3e-4, n=magterm.MIN_MATCHES - 1)
    assert magterm.fit(*args, num_solutions=1, imwidth=W,
                       imheight=H) is None


def test_correction_zero_at_reference_and_nan_magnitude():
    args, _ = synthetic_matches(amp=3e-4)
    res = magterm.fit(*args, num_solutions=1, imwidth=W, imheight=H)
    term = res.term
    dx, dy = term.correction([100., 9000.], [100., 7000.],
                             [term.mag_ref, np.nan])
    assert np.allclose(dx, 0.) and np.allclose(dy, 0.)
    t = term.table()
    assert len(t) == 2 * magterm.MAG_DEGREE * len(magterm.POS_TERMS)


def test_shared_term_over_two_solutions():
    """Two solutions with their own position parts share one term."""
    args, (tx, ty) = synthetic_matches(amp=3e-4, n=6000)
    x, y, mag, gmag, sol, rx, ry = args
    sol = (np.arange(len(x)) % 2)
    rx = rx + np.where(sol == 1, 0.5 + 0.2 * (x / W), 0.)
    res = magterm.fit(x, y, mag, gmag, sol, rx, ry, num_solutions=2,
                      imwidth=W, imheight=H)
    assert res.applied


def coma_shift(x, y, gmag, center, amp):
    """Radial shift away from center, rho F(q) with q = mag + 5 log10(rho)
    (mag = G - 2): large for bright stars and levelling off towards the
    edge, as the isophotal centroid of a comatic image does (a term that a
    linear magnitude part cannot follow)."""
    rnorm = np.hypot(W, H) / 2.
    ex, ey = (x - center[0]) / rnorm, (y - center[1]) / rnorm
    rho = np.hypot(ex, ey)
    q = gmag - 2. + 5. * np.log10(np.maximum(rho, 1e-6))
    f = amp * rnorm / 1000. / (1. + 10. ** (0.4 * (q - 8.)))
    return f * ex, f * ey


def coma_matches(amp, center=(4300., 3500.), n=6000, seed=4):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, W, n), rng.uniform(0, H, n)
    gmag = rng.uniform(8., 15., n)
    mag = gmag - 2. + rng.normal(0., 0.05, n)
    tx, ty = coma_shift(x, y, gmag, center, amp)
    rx = tx + rng.normal(0., 0.1, n)
    ry = ty + rng.normal(0., 0.1, n)
    return (x, y, mag, gmag, np.zeros(n, int), rx, ry), (tx, ty)


def test_radial_part_and_optical_centre():
    args, (tx, ty) = coma_matches(amp=10.)
    res = magterm.fit(*args, num_solutions=1, imwidth=W, imheight=H,
                      radial=True)
    assert res.applied and res.radial_applied
    assert res.score_bright_radial < res.score_bright_after
    assert abs(res.optical_center_x - 4300.) < 200.
    assert abs(res.optical_center_y - 3500.) < 200.
    assert 0. < res.optical_center_xerr < 200.
    x, y, mag = args[:3]
    dx, dy = res.term.correction(x, y, mag)
    # The true shift at the measured magnitude (mag = G - 2 apart from its
    # noise), relative to the reference magnitude at the same position
    tm, _ = coma_shift(x, y, mag + 2., (4300., 3500.), 10.)
    tx0, _ = coma_shift(x, y, np.full(len(x), res.term.mag_ref + 2.),
                        (4300., 3500.), 10.)
    ex = (tm - tx0) - dx
    within = (mag > res.term.mag_min) & (mag < res.term.mag_max)
    # The shift reaches tens of pixels; what is left is below 1 % of it
    assert (np.sqrt(np.mean(ex[within] ** 2))
            < 0.01 * np.sqrt(np.mean(tx[within] ** 2)))


def test_no_radial_pattern_centre_not_determined():
    """A linear magnitude term only (as on a Schmidt plate): the radial
    part is not used and the optical centre is left undetermined."""
    args, _ = synthetic_matches(amp=3e-4)
    res = magterm.fit(*args, num_solutions=1, imwidth=W, imheight=H,
                      radial=True)
    assert res.applied and not res.radial_applied
    assert res.radial_note
    assert np.isnan(res.optical_center_x) and np.isnan(res.optical_center_y)
    assert res.term.coeff_radial is None


def plate_sources(amp, noise_edge=1.5, n_ref=12000, n_extra=20000, seed=5):
    """Reference stars and the sources of a synthetic plate: each star
    shifted by the coma term, with noise growing towards the edge, plus
    unrelated sources."""
    rng = np.random.default_rng(seed)
    xy_ref = np.column_stack([rng.uniform(0, W, n_ref),
                              rng.uniform(0, H, n_ref)])
    gmag = rng.uniform(9., 15., n_ref)
    tx, ty = coma_shift(xy_ref[:, 0], xy_ref[:, 1], gmag, (4300., 3500.), amp)
    r = np.hypot(xy_ref[:, 0] - W / 2, xy_ref[:, 1] - H / 2)
    noise = 0.3 + noise_edge * r / np.hypot(W, H) * 2
    xy_src = xy_ref + np.column_stack([tx, ty]) + rng.normal(
        0., 1., (n_ref, 2)) * noise[:, None]
    mag = gmag - 2. + rng.normal(0., 0.1, n_ref)
    extra = np.column_stack([rng.uniform(0, W, n_extra),
                             rng.uniform(0, H, n_extra)])
    xy_src = np.vstack([xy_src, extra])
    mag = np.concatenate([mag, rng.uniform(7., 15., n_extra)])
    return xy_src, mag, xy_ref, gmag, np.hypot(tx, ty)


def test_inside_out_follows_large_shifts():
    xy_src, mag, xy_ref, gmag, shift = plate_sources(amp=10.)
    assert np.percentile(shift, 99) > 15.     # beyond a fixed 3-px match
    lines = []
    res, iref, isrc = magterm.fit_inside_out(
        xy_src, mag, xy_ref, gmag, np.zeros(len(xy_ref), int), 1, W, H,
        log=lines.append)
    assert len(lines) == len(res.rings) > 3
    # Most stars are matched, also those shifted by more than 10 px, and
    # almost all with their own source
    assert len(iref) > 0.8 * len(xy_ref)
    assert (shift[iref] > 10.).sum() > 0.7 * (shift > 10.).sum()
    assert np.mean(isrc == iref) > 0.97
    assert res.radial_applied
    assert abs(res.optical_center_x - 4300.) < 300.
    assert abs(res.optical_center_y - 3500.) < 300.


def test_inside_out_small_shifts_keep_radius():
    """Residuals that stay small keep the match radius at MATCH_RADIUS."""
    xy_src, mag, xy_ref, gmag, _ = plate_sources(amp=0., noise_edge=0.)
    res, iref, isrc = magterm.fit_inside_out(
        xy_src, mag, xy_ref, gmag, np.zeros(len(xy_ref), int), 1, W, H)
    assert all(r['radius'] == magterm.MATCH_RADIUS for r in res.rings)
    assert not res.radial_applied


def catalog_stars(n=20000, seed=3):
    rng = np.random.default_rng(seed)
    ra = rng.uniform(0., 360., n)
    dec = np.degrees(np.arcsin(rng.uniform(-1., 1., n)))
    t = Table()
    t['source_id'] = np.arange(n, dtype=np.int64)
    t['healpix29'] = hp.ang2pix(2 ** 29, ra, dec, lonlat=True, nest=True)
    t['ra'], t['dec'] = ra, dec
    t['pmra'] = rng.normal(0., 5., n)
    t['pmdec'] = rng.normal(0., 5., n)
    t['phot_g_mean_mag'] = rng.uniform(5., 15., n)
    t['phot_bp_mean_mag'] = t['phot_g_mean_mag'] + 0.3
    t['phot_rp_mean_mag'] = t['phot_g_mean_mag'] - 0.5
    return t


def test_refcat_read_by_region(tmp_path):
    stars = catalog_stars()
    fn = str(tmp_path / refcat.REFCAT_FILENAME)
    # Written in two parts, in HEALPix order
    order = np.argsort(stars['healpix29'])
    refcat.write_catalog(fn, [stars[order[:5000]], stars[order[5000:]]],
                         2017.5, 'test')
    assert refcat.reference_epoch(fn) == 2017.5

    ra0, dec0, radius = 120., 40., 6.
    t = refcat.read_stars(fn, ra0, dec0, radius)
    sep = SkyCoord(stars['ra'], stars['dec'], unit='deg').separation(
        SkyCoord(ra0, dec0, unit='deg')).deg
    inside = set(stars['source_id'][sep < radius])
    got = set(t['source_id'])
    assert inside <= got
    # Only pixels around the area are read
    assert len(got) < 0.05 * len(stars)
    assert np.all(np.diff(t['healpix29']) >= 0)

    t = refcat.read_stars(fn, ra0, dec0, radius, gmag_max=12.)
    assert np.all(t['phot_g_mean_mag'] < 12.)
    assert set(stars['source_id'][(sep < radius)
                                  & (stars['phot_g_mean_mag'] < 12.)]) \
        <= set(t['source_id'])


def test_build_catalog_joins_pieces(tmp_path):
    # Pieces of all level-0 pixels as build_catalog() writes the query
    # results, with a star without BP and an empty piece: the build only
    # joins them
    stars = catalog_stars()
    stars['ref_epoch'] = 2017.5
    stars['phot_bp_mean_mag'] = np.ma.masked_array(
        stars['phot_bp_mean_mag'], mask=np.arange(len(stars)) == 0)
    piece_dir = tmp_path / 'pieces'
    piece_dir.mkdir()
    level0 = stars['healpix29'] >> 58

    for p in range(12):
        piece = stars[level0 == p] if p != 3 else stars[:0]
        piece.write(piece_dir / '{:06d}.parquet'.format(p), format='parquet')

    fn = str(tmp_path / refcat.REFCAT_FILENAME)
    refcat.build_catalog(fn, level=0, piece_dir=str(piece_dir))
    assert refcat.reference_epoch(fn) == 2017.5

    t = Table.read(fn, format='parquet')
    kept = stars[level0 != 3]
    assert len(t) == len(kept)
    assert np.all(np.diff(t['healpix29']) >= 0)
    assert set(t['source_id']) == set(kept['source_id'])
    assert np.isnan(t['phot_bp_mean_mag'][t['source_id'] == 0][0])


def test_pixel_ranges_merge_neighbours():
    assert refcat._pixel_ranges(np.array([5, 3, 4, 9]), 28) == \
        [(3 << 2, 6 << 2), (9 << 2, 10 << 2)]


def test_build_query():
    q = refcat.build_query(0, 1 << 48)
    assert 'ruwe < 1.4' in q and 'phot_g_mean_mag < 15.0' in q
    assert 'pmra IS NOT NULL' in q and 'healpix29 < 281474976710656' in q
