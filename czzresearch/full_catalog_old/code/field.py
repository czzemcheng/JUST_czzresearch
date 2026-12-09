"""Count guides and find rotations for fields centered on the full v1 catalog."""

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy.spatial import cKDTree

from legacy_rotation import camera_unit_vectors, solve_rotation
from rotation import CAMERA_OFFSET_DEG, FOV_CHORD, POSITION_ANGLES_DEG


# Bound temporary FITS column conversions during construction of the global index.
GUIDE_READ_ROWS = 250_000


def _coordinates(rows, start_index, catalog):
    """Read ICRS degrees; report bad input using its zero-based FITS row index."""
    ra = np.asarray(rows["ra"], dtype=np.float64)
    dec = np.asarray(rows["dec"], dtype=np.float64)
    valid = np.isfinite(ra) & np.isfinite(dec) & (np.abs(dec) <= 90.0)
    if not valid.all():
        first = start_index + int(np.flatnonzero(~valid)[0])
        raise ValueError(f"{catalog}: invalid RA/Dec at FITS table row {first}")
    return ra, dec


def _guide_vectors(guide_path):
    with fits.open(guide_path, memmap=True) as hdus:
        table = hdus[1].data
        if table is None:
            raise ValueError(f"No binary table data in extension 1 of {guide_path}")
        # cKDTree uses a C-contiguous array of native doubles. Fill that final
        # buffer directly so tree construction need not duplicate the catalog.
        xyz = np.empty((len(table), 3), dtype=np.float64)
        for start in range(0, len(table), GUIDE_READ_ROWS):
            stop = min(start + GUIDE_READ_ROWS, len(table))
            ra, dec = _coordinates(table[start:stop], start, guide_path)
            ra = np.deg2rad(ra)
            dec = np.deg2rad(dec)
            cos_dec = np.cos(dec)
            # The earlier study rounded the unit vectors to float32 before
            # passing them to SciPy. Preserve that rounding at field edges.
            xyz[start:stop, 0] = (cos_dec * np.cos(ra)).astype(np.float32)
            xyz[start:stop, 1] = (cos_dec * np.sin(ra)).astype(np.float32)
            xyz[start:stop, 2] = np.sin(dec).astype(np.float32)
    return xyz


class GuideField:
    """One spatial index for all guide rows, shared by all center blocks."""

    def __init__(self, guide_path, workers=1):
        self.workers = workers
        self.tree = cKDTree(_guide_vectors(guide_path), copy_data=False)


def analyze_block(field, center_rows, start_index):
    """Return per-field results in original central-star catalog order.

    The primary key center_index is the zero-based FITS row. Initially complete
    fields have missing rotation outputs; unsolved blind fields have solved=0
    and no angle or rotated counts.
    """
    ra, dec = _coordinates(center_rows, start_index, "Central-star catalog")
    source_ids = np.asarray(center_rows["source_id"])
    if source_ids.dtype.kind not in "iu":
        raise ValueError("Gaia source_id must be an integer FITS column")
    source_ids = source_ids.astype(np.int64, copy=False)
    centers = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    galactic = centers.galactic
    n_fields = len(center_rows)
    initial = np.empty((n_fields, 4), dtype=np.int64)
    for camera, position_angle in enumerate(POSITION_ANGLES_DEG):
        cameras = centers.directional_offset_by(position_angle * u.deg, CAMERA_OFFSET_DEG * u.deg)
        points = camera_unit_vectors(cameras).astype(np.float32)
        initial[:, camera] = field.tree.query_ball_point(
            points, FOV_CHORD, workers=field.workers, return_length=True,
        )

    # Each table column has an explicit integer or floating dtype. In particular
    # Gaia identifiers never pass through floating point during construction.
    data = {
        "center_index": np.arange(start_index, start_index + n_fields, dtype=np.int64),
        "source_id": source_ids,
        "ra_deg": ra,
        "dec_deg": dec,
        "galactic_l_deg": galactic.l.deg,
        "galactic_b_deg": galactic.b.deg,
    }
    for column, name in enumerate("ABCD"):
        data[f"initial_count_{name}"] = initial[:, column]

    # Negative sentinel stays internal. Convert to nullable integers at output.
    status = np.full(n_fields, -1, dtype=np.int8)
    nearby = np.full(n_fields, -1, dtype=np.int64)
    angle_deg = np.full(n_fields, np.nan)
    rotated = np.full_like(initial, -1)
    for i in np.flatnonzero((initial == 0).any(axis=1)):
        angle, counts, nearby[i] = solve_rotation(field.tree, ra[i], dec[i])
        status[i] = int(angle is not None)
        if angle is not None:
            angle_deg[i] = angle
            rotated[i] = counts

    data["nearby_guide_count"] = pd.arrays.IntegerArray(nearby, nearby < 0)
    data["solved"] = pd.arrays.IntegerArray(status, status < 0)
    data["rotation_deg"] = angle_deg
    for column, name in enumerate("ABCD"):
        counts = rotated[:, column]
        data[f"rotated_count_{name}"] = pd.arrays.IntegerArray(counts, counts < 0)
    return pd.DataFrame(data)
