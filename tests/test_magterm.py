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


def test_pixel_ranges_merge_neighbours():
    assert refcat._pixel_ranges(np.array([5, 3, 4, 9]), 28) == \
        [(3 << 2, 6 << 2), (9 << 2, 10 << 2)]


def test_build_query():
    q = refcat.build_query(0, 1 << 48)
    assert 'ruwe < 1.4' in q and 'phot_g_mean_mag < 15.0' in q
    assert 'pmra IS NOT NULL' in q and 'healpix29 < 281474976710656' in q
