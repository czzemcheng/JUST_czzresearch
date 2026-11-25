"""Reproduce the candidate-angle and verification procedure of the earlier sky cut."""

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

from rotation import (
    CAMERA_OFFSET_DEG,
    FOV_CHORD,
    FOV_RADIUS_DEG,
    POSITION_ANGLES_DEG,
    ROTATION_LIMIT_DEG,
    sky_basis,
)


_OUTER_CHORD = 2.0 * np.sin(np.deg2rad(CAMERA_OFFSET_DEG + FOV_RADIUS_DEG) / 2.0)
_VERIFY_OFFSETS_DEG = np.arange(-0.05, 0.051, 0.01)


def camera_unit_vectors(cameras):
    """Return dimensionless (x, y, z) along the last axis of a camera grid."""
    cart = cameras.cartesian
    # Stack plain arrays. Stacking Astropy quantities through .xyz on Dongfang
    # dispatches to a concatenate implementation that rejects NumPy's dtype.
    return np.stack(
        (cart.x.to_value(u.one), cart.y.to_value(u.one), cart.z.to_value(u.one)),
        axis=-1,
    )


def _merge(pieces):
    """Merge intervals on a line, using the earlier tolerance in degrees."""
    ordered = sorted((low, high) for low, high in pieces if high > low)
    merged = []
    for low, high in ordered:
        if merged and low <= merged[-1][1] + 1e-10:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return merged


def _wrap(pieces, shift=0.0):
    """Shift the position-angle arcs and split them at the zero meridian."""
    wrapped = []
    for low, high in pieces:
        lo = (low + shift) % 360.0
        hi = (high + shift) % 360.0
        if lo <= hi:
            wrapped.append((lo, hi))
        else:
            wrapped.extend(((lo, 360.0), (0.0, hi)))
    return _merge(wrapped)


def _overlap(first, second):
    i = j = 0
    overlap = []
    while i < len(first) and j < len(second):
        low = max(first[i][0], second[j][0])
        high = min(first[i][1], second[j][1])
        if high > low:
            overlap.append((low, high))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return _merge(overlap)


def _visibility_arcs(center32, guides32, basis):
    # Preserve float32 dot products from the prior analysis. Its approximate
    # annulus and planar half-width are used only to locate the candidate angle.
    cos_distance = np.clip(guides32 @ center32, -1.0, 1.0)
    distance_deg = np.rad2deg(np.arccos(cos_distance))
    in_ring = np.abs(distance_deg - CAMERA_OFFSET_DEG) <= FOV_RADIUS_DEG
    if not np.any(in_ring):
        return []

    north = np.array([0.0, 0.0, 1.0]) - center32[2] * center32
    north_norm = np.linalg.norm(north)
    if north_norm < 1e-14:
        # At a pole the input RA defines the local meridian.
        _, north, east = basis
    else:
        north /= north_norm
        east = np.cross(north, center32)
        east /= np.linalg.norm(east)
    ring = guides32[in_ring]
    position = np.rad2deg(np.arctan2(ring @ east, ring @ north)) % 360.0
    distance = np.deg2rad(distance_deg[in_ring])
    radius = np.deg2rad(CAMERA_OFFSET_DEG)
    field = np.deg2rad(FOV_RADIUS_DEG)
    cos_width = (distance**2 + radius**2 - field**2) / (2.0 * distance * radius)
    half_width = np.rad2deg(np.arccos(np.clip(cos_width, -1.0, 1.0)))
    return _wrap(zip(position - half_width, position + half_width))


def _candidate_angle(arcs):
    feasible = arcs
    for base_angle in POSITION_ANGLES_DEG[1:]:
        if not feasible:
            return None
        feasible = _overlap(feasible, _wrap(arcs, -base_angle))
    feasible = _overlap(
        feasible, [(0.0, ROTATION_LIMIT_DEG), (360.0 - ROTATION_LIMIT_DEG, 360.0)]
    )
    if not feasible:
        return None
    nearest = [
        low if abs(low) <= abs(high - 360.0) else high - 360.0
        for low, high in feasible
    ]
    return (min(nearest, key=abs) + 180.0) % 360.0 - 180.0


def solve_rotation(tree, ra_deg, dec_deg):
    """Return the verified signed angle, four final counts and nearby guide count.

    The tree holds the previous study's ICRS coordinates rounded to float32,
    stored by SciPy as float64. Verification uses spherical camera centers
    against the same local guide sample as the candidate-angle search.
    """
    basis = sky_basis(float(ra_deg), float(dec_deg))
    center32 = np.asarray(basis[0], dtype=np.float32)
    indices = tree.query_ball_point(center32, _OUTER_CHORD)
    nearby_count = len(indices)
    if nearby_count < len(POSITION_ANGLES_DEG):
        return None, None, nearby_count

    guides32 = np.asarray(tree.data[indices], dtype=np.float32)
    candidate = _candidate_angle(_visibility_arcs(center32, guides32, basis))
    if candidate is None:
        return None, None, nearby_count

    angles = candidate + _VERIFY_OFFSETS_DEG
    angles = angles[np.abs(angles) < ROTATION_LIMIT_DEG]
    positions = angles[:, None] + np.asarray(POSITION_ANGLES_DEG)
    center = SkyCoord(ra=ra_deg, dec=dec_deg, unit="deg", frame="icrs")
    cameras = center.directional_offset_by(positions * u.deg, CAMERA_OFFSET_DEG * u.deg)
    camera_centers = camera_unit_vectors(cameras)
    local_tree = cKDTree(guides32)
    counts = local_tree.query_ball_point(camera_centers, FOV_CHORD, return_length=True)
    valid = np.flatnonzero(np.all(counts > 0, axis=1))
    if not len(valid):
        return None, None, nearby_count
    best = valid[np.argmin(np.abs(angles[valid]))]
    return float(angles[best]), tuple(int(value) for value in counts[best]), nearby_count
