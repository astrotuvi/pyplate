"""The astrometric reference catalogue: Gaia DR4 stars with G < 15 in a
parquet file, sorted by the HEALPix index ``healpix29`` so that the stars
around a position are read without reading the whole file."""
from __future__ import annotations
import json
import os
from collections.abc import Iterable

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.table import Table

# File name in [Files] gaia_dir
REFCAT_FILENAME = 'gaiadr4_g15.parquet'

# Columns of the file
REFCAT_COLUMNS = ['source_id', 'healpix29', 'ra', 'dec', 'pmra', 'pmdec',
                  'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag']

# HEALPix level of the pixels that select the stars around a position
SELECT_LEVEL = 5

# Rows per row group of the file: small groups let the reader skip most of
# the file
ROW_GROUP_SIZE = 20000

# Gaia stars of the catalogue
GMAG_LIMIT = 15.
RUWE_LIMIT = 1.4


def refcat_path(gaia_dir: str) -> str:
    """Path of the reference catalogue in ``gaia_dir``."""
    return os.path.join(gaia_dir, REFCAT_FILENAME)


def reference_epoch(filename: str) -> float:
    """Reference epoch of the positions (Julian year), from the file
    metadata."""
    meta = pq.read_schema(filename).metadata
    return float(meta[b'ref_epoch'])


def _pixel_ranges(pixels: np.ndarray, level: int) -> list[tuple[int, int]]:
    """Ranges [lo, hi) of level-29 indices covered by nested HEALPix pixels
    of the given level, with neighbouring pixels merged."""
    shift = 2 * (29 - level)
    ranges = []

    for p in np.sort(pixels):
        lo, hi = int(p) << shift, (int(p) + 1) << shift

        if ranges and ranges[-1][1] == lo:
            ranges[-1] = (ranges[-1][0], hi)
        else:
            ranges.append((lo, hi))

    return ranges


def read_stars(filename: str, ra: float, dec: float, radius: float,
               gmag_max: float | None = None) -> Table:
    """
    Read the stars of the reference catalogue within a radius of a
    position (at least; the selection is by HEALPix pixel).

    Parameters
    ----------
    filename
        The catalogue file.
    ra, dec, radius
        Centre and radius of the area (deg).
    gmag_max
        Read only stars brighter than this G magnitude.

    Returns
    -------
    Table
        The columns of the file, at the reference epoch of the file.

    """
    nside = 2 ** SELECT_LEVEL
    vec = hp.ang2vec(ra, dec, lonlat=True)
    pixels = hp.query_disc(nside, vec, np.radians(radius), inclusive=True,
                           nest=True)
    filters = [[('healpix29', '>=', lo), ('healpix29', '<', hi)]
               for lo, hi in _pixel_ranges(pixels, SELECT_LEVEL)]

    if gmag_max is not None:
        filters = [f + [('phot_g_mean_mag', '<', gmag_max)] for f in filters]

    tab = pq.read_table(filename, filters=filters)
    return Table({c: tab[c].to_numpy() for c in tab.column_names})


SCHEMA = pa.schema([('source_id', pa.int64()), ('healpix29', pa.int64()),
                    ('ra', pa.float64()), ('dec', pa.float64()),
                    ('pmra', pa.float32()), ('pmdec', pa.float32()),
                    ('phot_g_mean_mag', pa.float32()),
                    ('phot_bp_mean_mag', pa.float32()),
                    ('phot_rp_mean_mag', pa.float32())])


def _arrow_table(t: Table) -> pa.Table:
    """The catalogue columns of a table of stars, sorted by healpix29;
    missing values become NaN."""
    t = t[np.argsort(np.asarray(t['healpix29']), kind='stable')]
    arrays = []

    for field in SCHEMA:
        col = t[field.name]

        if pa.types.is_floating(field.type):
            col = np.ma.filled(np.ma.asarray(col, dtype=float), np.nan)
        else:
            col = np.asarray(col)

        arrays.append(pa.array(col, type=field.type))

    return pa.Table.from_arrays(arrays, schema=SCHEMA)


def write_catalog(filename: str, tables: Iterable[Table], ref_epoch: float,
                  query: str) -> None:
    """Write stars to a reference catalogue file, in small row groups, with
    the reference epoch and the query in the metadata. Each table is sorted
    by ``healpix29``; the tables must follow each other in HEALPix order."""
    schema = SCHEMA.with_metadata({'ref_epoch': repr(float(ref_epoch)),
                                   'query': query})

    with pq.ParquetWriter(filename, schema) as writer:
        for t in tables:
            if len(t) > 0:
                writer.write_table(_arrow_table(t).cast(schema),
                                   row_group_size=ROW_GROUP_SIZE)


def build_query(lo: int, hi: int, table: str = 'gaiadr4.gaia_source') -> str:
    """ADQL query of the catalogue stars with ``lo <= healpix29 < hi``."""
    return ('SELECT source_id, healpix29, ra, dec, ref_epoch, pmra, pmdec, '
            'phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag '
            'FROM {} '
            'WHERE phot_g_mean_mag < {} AND ruwe < {} AND pmra IS NOT NULL '
            'AND healpix29 >= {:d} AND healpix29 < {:d}'
            .format(table, GMAG_LIMIT, RUWE_LIMIT, lo, hi))


def build_catalog(filename: str,
                  tap_url: str = 'https://gaia.aip.de/tap',
                  table: str = 'gaiadr4.gaia_source', level: int = 3,
                  piece_dir: str | None = None, token: str = '') -> None:
    """
    Build the reference catalogue from a Gaia DR4 TAP service.

    The stars are queried one HEALPix pixel of the given level at a time,
    so that no query exceeds the row limit of the service; each pixel is
    kept as a parquet file in ``piece_dir`` (default:
    ``<filename>.pieces``), so that an interrupted build continues where it
    stopped. The pieces are then joined in HEALPix order into ``filename``.
    ``token`` is the token of the service (default: the environment variable
    ``GAIA_AIP_TOKEN``).

    """
    from ..tap import tap_service

    if piece_dir is None:
        piece_dir = filename + '.pieces'

    def piece_file(p):
        return os.path.join(piece_dir, '{:06d}.parquet'.format(p))

    os.makedirs(piece_dir, exist_ok=True)
    service = tap_service(tap_url, token)
    shift = 2 * (29 - level)
    npix = 12 * 4 ** level

    for p in range(npix):
        fn_piece = piece_file(p)

        if os.path.exists(fn_piece):
            continue

        query = build_query(p << shift, (p + 1) << shift, table)
        t = service.run_async(query, maxrec=10 ** 8).to_table()
        t.write(fn_piece + '.tmp', format='parquet', overwrite=True)
        os.replace(fn_piece + '.tmp', fn_piece)

    def pieces():
        for p in range(npix):
            t = Table.read(piece_file(p), format='parquet')

            if len(t) > 0 and not np.all(t['ref_epoch'] == ref_epoch):
                raise ValueError('Reference epochs of the stars differ')

            yield t

    ref_epoch = None

    for p in range(npix):
        t = Table.read(piece_file(p), format='parquet')

        if len(t) > 0:
            ref_epoch = float(t['ref_epoch'][0])
            break

    query = json.dumps({'service': tap_url,
                        'query': build_query(0, 12 << 58, table)})
    write_catalog(filename + '.tmp', pieces(), ref_epoch, query)
    os.replace(filename + '.tmp', filename)
