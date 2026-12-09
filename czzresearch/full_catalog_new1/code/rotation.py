"""Four circular guide cameras on the ICRS sky. All public angles are in degrees."""

import numpy as np


# Same plate geometry as the previous guide_camera_analysis.py.
PLATE_SCALE_MM_PER_ARCSEC = 0.128
CAMERA_OFFSET_DEG = 317.5 / PLATE_SCALE_MM_PER_ARCSEC / 3600.0
FOV_RADIUS_DEG = (36.0 / 2.0) / PLATE_SCALE_MM_PER_ARCSEC / 3600.0
POSITION_ANGLES_DEG = (0.0, 90.0, 180.0, 270.0)
ROTATION_LIMIT_DEG = 44.9

_OFFSET_RAD = np.deg2rad(CAMERA_OFFSET_DEG)
_FOV_RAD = np.deg2rad(FOV_RADIUS_DEG)
_SIN_OFFSET = np.sin(_OFFSET_RAD)
_COS_OFFSET = np.cos(_OFFSET_RAD)
FOV_CHORD = 2.0 * np.sin(_FOV_RAD / 2.0)
_OUTER_CHORD = 2.0 * np.sin((_OFFSET_RAD + _FOV_RAD) / 2.0)
# The indexed guide vectors can have float32 rounding in their lengths.
_SEARCH_CHORD = _OUTER_CHORD + 2.0 * np.finfo(np.float32).eps
SOLVER_VERSION = "spherical_intervals_v2"


def sky_basis(ra_deg, dec_deg):
    """ICRS center, local north and local east as (..., 3) unit vectors.

    RA fixes the local meridian even at a celestial pole.
    """
    ra, dec = np.broadcast_arrays(np.deg2rad(ra_deg), np.deg2rad(dec_deg))
    sin_ra, cos_ra = np.sin(ra), np.cos(ra)
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)
    center = np.stack((cos_dec * cos_ra, cos_dec * sin_ra, sin_dec), axis=-1)
    north = np.stack((-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec), axis=-1)
    east = np.stack((-sin_ra, cos_ra, np.zeros_like(ra)), axis=-1)
    return center, north, east


def camera_xyz(center, north, east, angle_deg):
    """Camera center at position angle angle_deg, east of local north.

    angle_deg broadcasts against the leading dimensions of each input vector.
    """
    angle = np.deg2rad(angle_deg)[..., None]
    tangent = np.cos(angle) * north + np.sin(angle) * east
    return _COS_OFFSET * center + _SIN_OFFSET * tangent


def camera_unit_vectors(cameras):
    """Return Astropy camera coordinates as dimensionless Cartesian vectors."""
    cart = cameras.cartesian
    return np.stack((cart.x.value, cart.y.value, cart.z.value), axis=-1)


def _guide_arcs(local_guides, center, north, east):
    """Position angle and visible half-width of every guide in the swept annulus."""
    n = np.einsum("ij,j->i", local_guides, north)
    e = np.einsum("ij,j->i", local_guides, east)
    c = np.einsum("ij,j->i", local_guides, center)
    transverse = np.hypot(n, e)
    # Moving by delta from the guide's position angle adds this term to the
    # nearest squared chord distance: 4 * transverse * sin(offset) * sin(delta/2)**2.
    # The formula preserves the actual lengths of rounded guide vectors.
    closest_squared = (transverse - _SIN_OFFSET) ** 2 + (c - _COS_OFFSET) ** 2
    room = FOV_CHORD ** 2 - closest_squared
    within = room >= 0.0
    guide_pa = np.rad2deg(np.arctan2(e[within], n[within]))

    denominator = 4.0 * transverse[within] * _SIN_OFFSET
    half_width = 2.0 * np.arcsin(np.sqrt(np.clip(room[within] / denominator, 0.0, 1.0)))
    return guide_pa, np.rad2deg(half_width)


def _camera_intervals(guide_pa, half_width, base_pa):
    """Union of closed rotation intervals in which this camera has a guide."""
    # The sweep spans less than 90 degrees and all arcs are narrower than
    # a semicircle, so no arc crossing +/-180 can reach the allowed sweep.
    angle = (guide_pa - base_pa + 180.0) % 360.0 - 180.0
    # Previous study used strict limits; both nearest interior floats are valid.
    limit = np.nextafter(ROTATION_LIMIT_DEG, 0.0)
    low = np.maximum(angle - half_width, -limit)
    high = np.minimum(angle + half_width, limit)
    keep = low <= high
    low, high = low[keep], high[keep]
    if not len(low):
        return []

    order = np.argsort(low)
    low = low[order]
    running_high = np.maximum.accumulate(high[order])
    starts = np.flatnonzero(low[1:] > running_high[:-1]) + 1
    first = np.r_[0, starts]
    last = np.r_[starts - 1, len(low) - 1]
    return list(zip(low[first], running_high[last]))


def _intersect(first, second):
    """Intersect two sorted, disjoint lists of closed intervals."""
    out = []
    i = j = 0
    while i < len(first) and j < len(second):
        low = max(first[i][0], second[j][0])
        high = min(first[i][1], second[j][1])
        if low <= high:
            out.append((low, high))
        if first[i][1] <= second[j][1]:
            i += 1
        else:
            j += 1
    return out


def _verified_angle(tree, basis, intervals):
    """Choose the nearest feasible rotation and check actual camera counts."""
    # Keep the returned angle just inside a feasible interval so independent
    # spherical coordinate calculations agree at detector edges. Use the
    # midpoint for intervals narrower than this numerical margin.
    candidates = []
    for low, high in intervals:
        closest = float(np.clip(0.0, low, high))
        middle = low + (high - low) / 2.0
        if closest == 0.0 and low < 0.0 < high:
            candidates.append(closest)
        else:
            inset = closest + np.clip(middle - closest, -1e-8, 1e-8)
            candidates.append(float(inset))
        candidates.append(float(middle))

    for angle in sorted(set(candidates), key=lambda value: (abs(value), -value)):
        centers = camera_xyz(*basis, np.asarray(POSITION_ANGLES_DEG) + angle)
        counts = tree.query_ball_point(centers, FOV_CHORD, return_length=True)
        if np.all(counts > 0):
            return angle, tuple(int(count) for count in counts)
    return None, None


def solve_rotation(tree, ra_deg, dec_deg):
    """Find the smallest absolute rotation giving all four cameras a guide.

    tree.data contains ICRS Cartesian vectors, optionally rounded to float32
    before indexing. Returns (rotation_deg,
    counts_ABCD, nearby_count). The first two values are None when there is no
    solution. nearby_count includes the whole outer search disk, as in the
    earlier report. Ties in absolute angle favor a positive rotation.
    """
    basis = sky_basis(ra_deg, dec_deg)
    center, north, east = basis
    guides = tree.data[tree.query_ball_point(center, _SEARCH_CHORD)]
    nearby_count = int(np.count_nonzero(np.linalg.norm(guides - center, axis=1) <= _OUTER_CHORD))
    # These four detectors are disjoint at any given rotation.
    if len(guides) < len(POSITION_ANGLES_DEG):
        return None, None, nearby_count

    guide_pa, half_width = _guide_arcs(guides, center, north, east)
    if len(guide_pa) < len(POSITION_ANGLES_DEG):
        return None, None, nearby_count

    intervals = _camera_intervals(guide_pa, half_width, POSITION_ANGLES_DEG[0])
    for base_pa in POSITION_ANGLES_DEG[1:]:
        if not intervals:
            return None, None, nearby_count
        intervals = _intersect(intervals, _camera_intervals(guide_pa, half_width, base_pa))
    angle, counts = _verified_angle(tree, basis, intervals)
    return angle, counts, nearby_count
