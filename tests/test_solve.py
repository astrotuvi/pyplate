"""Steps of SolveProcess that need neither astrometry.net nor SCAMP."""
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from pyplate.process.solve import anet, solve


class _Log:

    def write(self, message, **kwargs):
        pass


def test_remove_matched_sources_with_star_off_the_wcs(monkeypatch):
    # A reference star on the far side of the sky has no pixel position
    # (NaN), which the k-d tree does not accept
    header = fits.Header({'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN',
                          'CRVAL1': 10., 'CRVAL2': 20., 'CRPIX1': 2000.,
                          'CRPIX2': 2000., 'CD1_1': -1e-3, 'CD1_2': 0.,
                          'CD2_1': 0., 'CD2_2': 1e-3})
    stars = np.array([100., 500., 1500., 3000.])
    ra, dec = WCS(header).all_pix2world(stars, stars, 1)
    astref = Table({'ra': np.append(ra, 190.), 'dec': np.append(dec, -20.)})

    sources = np.zeros(50, dtype=[('x_source', 'f8'), ('y_source', 'f8')])
    rng = np.random.default_rng(1)
    sources['x_source'] = rng.uniform(0, 4000, 50)
    sources['y_source'] = rng.uniform(0, 4000, 50)
    sources['x_source'][:4] = sources['y_source'][:4] = stars
    proc = solve.SolveProcess.__new__(solve.SolveProcess)
    proc.ctx = SimpleNamespace(log=_Log(), imwidth=4000, imheight=4000)
    proc.astrom_sources = sources
    proc.exp_numbers = np.arange(50) % 6 + 1
    monkeypatch.setattr(anet, 'read_correspondences', lambda *args: Table(
        {'field_x': [1e6], 'field_y': [1e6]}))
    solution = SimpleNamespace(scamp_sigma_mean=None)
    proc.remove_matched_sources(solution, astref, header, 'plate-01')

    assert solution.num_xmatch == 4
    assert len(proc.astrom_sources) == 46 and len(proc.exp_numbers) == 46
