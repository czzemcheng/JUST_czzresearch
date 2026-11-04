"""Search focal-plane rotations that give every guide camera a guide star."""

from dataclasses import dataclass
from pathlib import Path
import time

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from matplotlib.patches import Circle
from scipy.spatial import cKDTree

import guide_camera_analysis as gca


ROTATION_MIN_DEG = -44.9
ROTATION_MAX_DEG = 44.9
ROTATION_STEP_DEG = 0.05
POSITION_ANGLES_DEG = np.array([0.0, 90.0, 180.0, 270.0])


@dataclass
class RotationSolution:
    center_index: int
    center_ra_deg: float
    center_dec_deg: float
    center_l_deg: float
    center_b_deg: float
    initial_counts: tuple
    rotation_deg: float | None
    rotated_counts: tuple | None
    guide_count_nearby: int

    @property
    def found(self):
        return self.rotation_deg is not None


def angular_chord(angle_deg):
    return 2.0 * np.sin(np.deg2rad(angle_deg) / 2.0)


def local_guide_tree(global_tree, guide_xyz, ra_deg, dec_deg):
    """Keep only guide stars close enough to enter any rotated camera."""
    center_xyz = gca.radec_to_unit_xyz([ra_deg], [dec_deg])[0]
    max_radius_deg = gca.CAMERA_OFFSET_DEG + gca.FOV_RADIUS_DEG
    local_indices = global_tree.query_ball_point(
        center_xyz,
        r=angular_chord(max_radius_deg),
    )
    local_xyz = guide_xyz[np.asarray(local_indices, dtype=np.int64)]
    return cKDTree(local_xyz), len(local_indices)


def count_at_rotations(center, local_tree, rotation_angles_deg):
    """Count guide stars in four cameras for every trial rotation."""
    counts = np.zeros(
        (len(rotation_angles_deg), len(POSITION_ANGLES_DEG)),
        dtype=np.int32,
    )
    fov_chord = angular_chord(gca.FOV_RADIUS_DEG)

    for camera_index, base_angle in enumerate(POSITION_ANGLES_DEG):
        position_angles = rotation_angles_deg + base_angle
        camera_centers = center.directional_offset_by(
            position_angles * u.deg,
            gca.CAMERA_OFFSET_DEG * u.deg,
        )
        camera_xyz = np.column_stack(
            (
                camera_centers.cartesian.x.value,
                camera_centers.cartesian.y.value,
                camera_centers.cartesian.z.value,
            )
        )
        counts[:, camera_index] = local_tree.query_ball_point(
            camera_xyz,
            r=fov_chord,
            workers=-1,
            return_length=True,
        )

    return counts


def required_rotation(
    center_index,
    center_stars,
    guide_xyz,
    global_tree,
    rotation_angles_deg,
    initial_counts,
):
    """Find the feasible rotation closest to zero for one center star."""
    ra_deg = float(center_stars["ra"][center_index])
    dec_deg = float(center_stars["dec"][center_index])
    center = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    local_tree, nearby_count = local_guide_tree(
        global_tree,
        guide_xyz,
        ra_deg,
        dec_deg,
    )
    trial_counts = count_at_rotations(
        center,
        local_tree,
        rotation_angles_deg,
    )

    feasible = np.all(trial_counts > 0, axis=1)
    if not np.any(feasible):
        rotation_deg = None
        rotated_counts = None
    else:
        feasible_indices = np.flatnonzero(feasible)
        best_index = feasible_indices[
            np.argmin(np.abs(rotation_angles_deg[feasible_indices]))
        ]
        rotation_deg = float(rotation_angles_deg[best_index])
        rotated_counts = tuple(int(value) for value in trial_counts[best_index])

    return RotationSolution(
        center_index=int(center_index),
        center_ra_deg=ra_deg,
        center_dec_deg=dec_deg,
        center_l_deg=float(center_stars["l"][center_index]),
        center_b_deg=float(center_stars["b"][center_index]),
        initial_counts=tuple(int(value) for value in initial_counts),
        rotation_deg=rotation_deg,
        rotated_counts=rotated_counts,
        guide_count_nearby=nearby_count,
    )


def merge_intervals(intervals, tolerance=1e-10):
    """Merge overlapping one-dimensional intervals."""
    intervals = np.asarray(intervals, dtype=np.float64)
    if intervals.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    intervals = intervals[intervals[:, 1] > intervals[:, 0]]
    if len(intervals) == 0:
        return np.empty((0, 2), dtype=np.float64)

    intervals = intervals[np.argsort(intervals[:, 0])]
    merged = [intervals[0].copy()]
    for low, high in intervals[1:]:
        if low <= merged[-1][1] + tolerance:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append(np.array([low, high], dtype=np.float64))
    return np.asarray(merged, dtype=np.float64)


def shift_intervals(intervals, shift_deg):
    """Shift intervals on a circle and split those crossing 0/360 degrees."""
    if len(intervals) == 0:
        return np.empty((0, 2), dtype=np.float64)

    shifted = (np.asarray(intervals, dtype=np.float64) + shift_deg) % 360.0
    pieces = []
    for low, high in shifted:
        if low <= high:
            pieces.append((low, high))
        else:
            pieces.append((low, 360.0))
            pieces.append((0.0, high))
    return merge_intervals(pieces)


def intersect_intervals(first, second):
    """Intersect two sorted sets of disjoint intervals."""
    first = merge_intervals(first)
    second = merge_intervals(second)
    intersections = []
    i = 0
    j = 0

    while i < len(first) and j < len(second):
        low = max(first[i, 0], second[j, 0])
        high = min(first[i, 1], second[j, 1])
        if high > low:
            intersections.append((low, high))

        if first[i, 1] < second[j, 1]:
            i += 1
        else:
            j += 1

    return merge_intervals(intersections)


def tangent_basis(center_xyz):
    """Return local north and east unit vectors at a sky position."""
    north = np.array([0.0, 0.0, 1.0]) - center_xyz[2] * center_xyz
    north /= np.linalg.norm(north)
    east = np.cross(north, center_xyz)
    east /= np.linalg.norm(east)
    return north, east


def guide_visibility_intervals(
    center_xyz,
    local_guide_xyz,
    camera_radius_deg=None,
    fov_radius_deg=None,
):
    """Angles where one base-orientation camera sees at least one guide star."""
    camera_radius_deg = (
        gca.CAMERA_OFFSET_DEG
        if camera_radius_deg is None
        else camera_radius_deg
    )
    fov_radius_deg = gca.FOV_RADIUS_DEG if fov_radius_deg is None else fov_radius_deg

    if len(local_guide_xyz) == 0:
        return np.empty((0, 2), dtype=np.float64)

    dot_products = np.clip(local_guide_xyz @ center_xyz, -1.0, 1.0)
    separations_deg = np.rad2deg(np.arccos(dot_products))
    annulus = np.abs(separations_deg - camera_radius_deg) <= fov_radius_deg
    if not np.any(annulus):
        return np.empty((0, 2), dtype=np.float64)

    local_guide_xyz = local_guide_xyz[annulus]
    separations_rad = np.deg2rad(separations_deg[annulus])
    north, east = tangent_basis(center_xyz)
    north_component = local_guide_xyz @ north
    east_component = local_guide_xyz @ east
    position_angles_deg = np.rad2deg(
        np.arctan2(east_component, north_component)
    ) % 360.0

    radius_rad = np.deg2rad(camera_radius_deg)
    fov_rad = np.deg2rad(fov_radius_deg)
    cosine_half_width = (
        separations_rad**2
        + radius_rad**2
        - fov_rad**2
    ) / (2.0 * separations_rad * radius_rad)
    half_width_deg = np.rad2deg(
        np.arccos(np.clip(cosine_half_width, -1.0, 1.0))
    )

    raw_intervals = np.column_stack(
        (
            position_angles_deg - half_width_deg,
            position_angles_deg + half_width_deg,
        )
    )
    intervals = []
    for low, high in raw_intervals:
        low %= 360.0
        high %= 360.0
        if low <= high:
            intervals.append((low, high))
        else:
            intervals.append((low, 360.0))
            intervals.append((0.0, high))
    return merge_intervals(intervals)


def closest_angle_in_intervals(intervals, min_deg, max_deg):
    """Pick the feasible angle with the smallest absolute value."""
    allowed = np.array([[max(min_deg, 0.0), max_deg], [360.0 + min_deg, 360.0]])
    feasible = intersect_intervals(intervals, allowed)
    if len(feasible) == 0:
        return None

    candidates = []
    for low, high in feasible:
        if low <= 0.0 <= high:
            candidates.append(0.0)
        else:
            candidates.append(low if abs(low) <= abs(high - 360.0) else high - 360.0)

    angle_deg = min(candidates, key=abs)
    return (angle_deg + 180.0) % 360.0 - 180.0


def solve_rotation_with_intervals(
    center_index,
    center_stars,
    guide_xyz,
    global_tree,
    initial_counts,
):
    """Solve one center star using angular interval intersections."""
    ra_deg = float(center_stars["ra"][center_index])
    dec_deg = float(center_stars["dec"][center_index])
    center_xyz = gca.radec_to_unit_xyz([ra_deg], [dec_deg])[0]
    max_radius_deg = gca.CAMERA_OFFSET_DEG + gca.FOV_RADIUS_DEG
    local_indices = global_tree.query_ball_point(
        center_xyz,
        r=angular_chord(max_radius_deg),
    )
    local_guide_xyz = guide_xyz[np.asarray(local_indices, dtype=np.int64)]

    base_union = guide_visibility_intervals(center_xyz, local_guide_xyz)
    feasible = base_union
    for base_angle in POSITION_ANGLES_DEG[1:]:
        feasible = intersect_intervals(
            feasible,
            shift_intervals(base_union, -base_angle),
        )
        if len(feasible) == 0:
            break

    rotation_deg = closest_angle_in_intervals(
        feasible,
        ROTATION_MIN_DEG,
        ROTATION_MAX_DEG,
    )

    rotated_counts = None
    if rotation_deg is not None:
        center = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        local_tree = cKDTree(local_guide_xyz)
        verify_angles = rotation_deg + np.arange(-0.05, 0.051, 0.01)
        verify_angles = verify_angles[
            (verify_angles > ROTATION_MIN_DEG)
            & (verify_angles < ROTATION_MAX_DEG)
        ]
        verify_counts = count_at_rotations(center, local_tree, verify_angles)
        valid = np.all(verify_counts > 0, axis=1)
        if np.any(valid):
            valid_indices = np.flatnonzero(valid)
            best_index = valid_indices[
                np.argmin(np.abs(verify_angles[valid_indices]))
            ]
            rotation_deg = float(verify_angles[best_index])
            rotated_counts = tuple(int(value) for value in verify_counts[best_index])
        else:
            rotation_deg = None

    return RotationSolution(
        center_index=int(center_index),
        center_ra_deg=ra_deg,
        center_dec_deg=dec_deg,
        center_l_deg=float(center_stars["l"][center_index]),
        center_b_deg=float(center_stars["b"][center_index]),
        initial_counts=tuple(int(value) for value in initial_counts),
        rotation_deg=rotation_deg,
        rotated_counts=rotated_counts,
        guide_count_nearby=len(local_guide_xyz),
    )


def find_example(guide_xyz, center_stars, max_candidates=100):
    """Find an initially blind center star that can be fixed by rotation."""
    initial_counts = gca.count_guide_stars_per_camera(
        guide_xyz,
        center_stars,
    )
    global_tree = cKDTree(guide_xyz)
    blind_indices = np.flatnonzero(np.any(initial_counts == 0, axis=1))
    print(f"Center stars with at least one blind camera: {len(blind_indices):,}")

    angles = np.arange(
        ROTATION_MIN_DEG,
        ROTATION_MAX_DEG + ROTATION_STEP_DEG / 2.0,
        ROTATION_STEP_DEG,
    )
    attempted = 0
    for center_index in blind_indices[:max_candidates]:
        attempted += 1
        solution = required_rotation(
            center_index,
            center_stars,
            guide_xyz,
            global_tree,
            angles,
            initial_counts[center_index],
        )
        if solution.found:
            print(f"Found a solvable example after {attempted} candidates.")
            return solution

    print(f"No solvable example in the first {attempted} blind candidates.")
    return None


def print_solution(solution):
    print("\nRotation-search result")
    print(f"  center index: {solution.center_index}")
    print(
        f"  center RA/Dec: {solution.center_ra_deg:.6f}, "
        f"{solution.center_dec_deg:.6f} deg"
    )
    print(
        f"  center l/b: {solution.center_l_deg:.3f}, "
        f"{solution.center_b_deg:.3f} deg"
    )
    print(f"  guide stars in search annulus: {solution.guide_count_nearby}")
    print(f"  initial camera counts A/B/C/D: {solution.initial_counts}")
    print(f"  best rotation: {solution.rotation_deg:.3f} deg")
    print(f"  rotated camera counts A/B/C/D: {solution.rotated_counts}")


def tangent_plane_offsets(center, coordinates):
    """Project nearby sky positions onto east/north offsets in arcminutes."""
    separation_arcmin = center.separation(coordinates).deg * 60.0
    position_angle_deg = center.position_angle(coordinates).deg
    east = separation_arcmin * np.sin(np.deg2rad(position_angle_deg))
    north = separation_arcmin * np.cos(np.deg2rad(position_angle_deg))
    return east, north


def plot_rotation_solution(solution, guide_xyz, output_path):
    """Draw camera fields before and after the selected focal rotation."""
    center = SkyCoord(
        ra=solution.center_ra_deg * u.deg,
        dec=solution.center_dec_deg * u.deg,
        frame="icrs",
    )
    center_xyz = gca.radec_to_unit_xyz(
        [solution.center_ra_deg],
        [solution.center_dec_deg],
    )[0]
    max_radius_deg = gca.CAMERA_OFFSET_DEG + 4.0 * gca.FOV_RADIUS_DEG
    guide_tree = cKDTree(guide_xyz)
    local_indices = guide_tree.query_ball_point(
        center_xyz,
        r=angular_chord(max_radius_deg),
    )
    local_xyz = guide_xyz[np.asarray(local_indices, dtype=np.int64)]
    local_guides = SkyCoord(
        x=local_xyz[:, 0],
        y=local_xyz[:, 1],
        z=local_xyz[:, 2],
        representation_type="cartesian",
        frame="icrs",
    )
    guide_east, guide_north = tangent_plane_offsets(center, local_guides)

    camera_radius_arcmin = gca.CAMERA_OFFSET_DEG * 60.0
    fov_radius_arcmin = gca.FOV_RADIUS_DEG * 60.0
    figure, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    camera_names = ("A", "B", "C", "D")

    for axis, rotation_deg, counts, title in (
        (axes[0], 0.0, solution.initial_counts, "Before rotation"),
        (
            axes[1],
            solution.rotation_deg,
            solution.rotated_counts,
            f"After rotation by {solution.rotation_deg:.2f} deg",
        ),
    ):
        axis.scatter(guide_east, guide_north, s=3, alpha=0.35, c="#6baed6")
        axis.scatter(0.0, 0.0, marker="*", s=240, c="gold", edgecolor="black")

        for camera_index, camera_name in enumerate(camera_names):
            position_angle = rotation_deg + POSITION_ANGLES_DEG[camera_index]
            camera_east = camera_radius_arcmin * np.sin(
                np.deg2rad(position_angle)
            )
            camera_north = camera_radius_arcmin * np.cos(
                np.deg2rad(position_angle)
            )
            axis.plot(
                [0.0, camera_east],
                [0.0, camera_north],
                color="0.6",
                linewidth=0.7,
            )
            axis.scatter(
                camera_east,
                camera_north,
                c="#d62728",
                marker="x",
                s=55,
                linewidths=1.5,
            )
            axis.add_patch(
                Circle(
                    (camera_east, camera_north),
                    fov_radius_arcmin,
                    fill=False,
                    color="#d62728",
                    linewidth=1.4,
                )
            )
            axis.annotate(
                f"{camera_name}: {counts[camera_index]}",
                (camera_east, camera_north),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=9,
                color="#a50f15",
            )

        axis.set_title(title)
        axis.set_xlabel("East offset (arcmin)")
        axis.grid(alpha=0.2)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(-55, 55)
        axis.set_ylim(-55, 55)

    axes[0].set_ylabel("North offset (arcmin)")
    figure.suptitle(
        "Focal-plane rotation example: "
        f"RA={solution.center_ra_deg:.3f}, Dec={solution.center_dec_deg:.3f}"
    )
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    start = time.perf_counter()
    guide_xyz = gca.load_selected_guide_stars()
    center_stars = gca.load_selected_center_stars()
    solution = find_example(guide_xyz, center_stars)

    if solution is not None:
        print_solution(solution)
        plot_path = (
            Path(__file__).resolve().parent / "focal_rotation_example.png"
        )
        plot_rotation_solution(solution, guide_xyz, plot_path)
        print(f"Saved example figure: {plot_path}")

    elapsed = time.perf_counter() - start
    print(f"\nTotal runtime: {elapsed:.1f} s")


if __name__ == "__main__":
    main()
