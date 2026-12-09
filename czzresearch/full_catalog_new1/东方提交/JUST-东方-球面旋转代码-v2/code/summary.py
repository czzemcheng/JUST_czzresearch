"""Summarize center-star batch files and reproduce the guide-camera report."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from rotation import ROTATION_LIMIT_DEG


CAMERAS = "ABCD"
INITIAL = [f"initial_count_{camera}" for camera in CAMERAS]
ROTATED = [f"rotated_count_{camera}" for camera in CAMERAS]
# Old camera bins start at b = 21 deg, old rotation bins at b = 20 deg.
# Preserve both grids throughout the new footprint, clipping them at the poles.
CAMERA_EDGES = np.r_[-90, np.arange(-89, 90, 5), 90]
ROTATION_EDGES = np.arange(-90, 91, 5)
HISTOGRAM_EDGES = np.arange(0, 47, 2)


def _bin_indices(latitude, edges):
    # Rightmost bin includes +90 deg. All other bins exclude their right edge.
    return np.minimum(np.searchsorted(edges, latitude, side="right") - 1, len(edges) - 2)


def _ratio(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=denominator != 0)


def _bin_frame(edges):
    return pd.DataFrame({
        "b_low_deg": edges[:-1],
        "b_high_deg": edges[1:],
        "b_center_deg": (edges[:-1] + edges[1:]) / 2,
    })


def _rotation_table(blind, solved):
    return pd.DataFrame({
        "n_initially_blind": blind,
        "n_solved": solved,
        "n_unsolved": blind - solved,
        "solved_among_initially_blind_pct": 100.0 * _ratio(solved, blind),
    })


def _plot_cameras(summary, path):
    figure = Figure(figsize=(10, 8), constrained_layout=True)
    FigureCanvasAgg(figure)
    counts, empty = figure.subplots(2, 1, sharex=True)
    x = summary["b_center_deg"]
    for camera in CAMERAS:
        counts.plot(x, summary[f"mean_camera_{camera}"], ".-", label=f"Camera {camera}")
        empty.plot(x, summary[f"prob_camera_{camera}_empty_pct"], ".--", label=f"Camera {camera}")
    empty.plot(x, summary["prob_any_camera_empty_pct"], "k.-", label="At least one camera")
    counts.set_ylabel("Mean guide stars per camera")
    empty.set(xlabel="Center-star Galactic latitude (deg)", ylabel="Empty fields (%)")
    for axis in (counts, empty):
        axis.legend(ncol=3)
        axis.grid(alpha=0.25)
        axis.set_ylim(bottom=0)
    figure.savefig(path, dpi=160)


def _plot_rotations(abs_angles, by_latitude, cumulative, path):
    figure = Figure(figsize=(11, 8), constrained_layout=True)
    FigureCanvasAgg(figure)
    (cases, histogram), (cdf, latitude) = figure.subplots(2, 2)
    cases.bar(["Recovered", "Unresolved"],
              [by_latitude["n_solved"].sum(), by_latitude["n_unsolved"].sum()],
              color=["#348160", "#ac413b"])
    cases.set_ylabel("Initially blind fields")
    histogram.hist(abs_angles, bins=HISTOGRAM_EDGES, color="#41769a")
    histogram.set(xlabel="Absolute rotation (deg)", ylabel="Recovered fields")
    cdf.plot(cumulative["max_abs_rotation_deg"], cumulative["fraction_of_solved_pct"],
             label="Among recovered fields")
    cdf.plot(cumulative["max_abs_rotation_deg"], cumulative["fraction_of_initially_blind_pct"],
             label="Among all initially blind fields")
    cdf.set(xlabel="Maximum absolute rotation (deg)", ylabel="Recovered within angle (%)",
            ylim=(0, 101))
    cdf.legend(fontsize=9)
    latitude.plot(by_latitude["b_center_deg"], by_latitude["solved_among_initially_blind_pct"], ".-")
    latitude.set(xlabel="Center-star Galactic latitude (deg)",
                 ylabel="Initially blind fields recovered (%)", ylim=(0, 101))
    for axis in (cdf, latitude):
        axis.grid(alpha=0.25)
    figure.savefig(path, dpi=160)


def _summarize(part_files, dest):
    # Accumulate integer counts. Retain only the signed angles of recovered
    # cases to compute exact percentiles and the cumulative distribution.
    n_bins = len(CAMERA_EDGES) - 1
    fields = np.zeros(n_bins, dtype=np.int64)
    blind_fields = np.zeros_like(fields)
    star_totals = np.zeros((n_bins, 4), dtype=np.int64)
    empty_totals = np.zeros_like(star_totals)
    blind_by_lat = np.zeros(len(ROTATION_EDGES) - 1, dtype=np.int64)
    solved_by_lat = np.zeros_like(blind_by_lat)
    blind_by_count = np.zeros(5, dtype=np.int64)
    solved_by_count = np.zeros_like(blind_by_count)
    angle_batches = []
    dtypes = {"source_id": "string", "solved": "Int8", "nearby_guide_count": "Int64"}
    dtypes.update({name: "Int64" for name in ROTATED})
    dtypes.update({name: "int64" for name in INITIAL})
    with (dest / "focal_rotation_all_blind.csv").open("w", encoding="utf-8", newline="") as blind_csv:
        write_header = True
        for part in part_files:
            with pd.read_csv(part, dtype=dtypes, chunksize=50_000, float_precision="round_trip") as batches:
                for frame in batches:
                    counts = frame[INITIAL].to_numpy(dtype=np.int64)
                    latitude = frame["galactic_b_deg"].to_numpy(dtype=float)
                    if np.any(counts < 0) or not np.all(np.abs(latitude) <= 90):
                        raise ValueError(f"Invalid guide counts or Galactic latitude in {part}")
                    empty = counts == 0
                    n_empty = empty.sum(axis=1)
                    blind = n_empty > 0
                    solved = frame["solved"].eq(1).fillna(False).to_numpy(dtype=bool)
                    valid_status = frame["solved"].isin([0, 1]).to_numpy(dtype=bool)
                    if np.any(valid_status != blind) or frame.loc[~blind, "solved"].notna().any():
                        raise ValueError(f"Unexpected rotation status for initial camera counts in {part}")
                    angles = frame.loc[solved, "rotation_deg"].to_numpy(dtype=float)
                    if (not np.isfinite(angles).all() or np.any(np.abs(angles) >= ROTATION_LIMIT_DEG)
                            or frame.loc[~solved, "rotation_deg"].notna().any()):
                        raise ValueError(f"Rotation angle disagrees with solved flag in {part}")
                    verified = frame.loc[solved, ROTATED].fillna(0).to_numpy(dtype=np.int64)
                    if np.any(verified <= 0) or frame.loc[~solved, ROTATED].notna().any(axis=None):
                        raise ValueError(f"Rotated camera counts disagree with solved flag in {part}")
                    if len(angles):
                        angle_batches.append(angles)

                    index = _bin_indices(latitude, CAMERA_EDGES)
                    np.add.at(fields, index, 1)
                    np.add.at(blind_fields, index[blind], 1)
                    np.add.at(star_totals, index, counts)
                    np.add.at(empty_totals, index, empty)

                    rot_index = _bin_indices(latitude, ROTATION_EDGES)
                    np.add.at(blind_by_lat, rot_index[blind], 1)
                    np.add.at(solved_by_lat, rot_index[solved], 1)
                    np.add.at(blind_by_count, n_empty[blind], 1)
                    np.add.at(solved_by_count, n_empty[solved], 1)
                    frame.loc[blind].to_csv(blind_csv, index=False, header=write_header)
                    write_header = False
        if write_header:
            raise ValueError("No center-star batch files with a CSV header were supplied")

    camera = _bin_frame(CAMERA_EDGES)
    camera["n_center_stars"] = fields
    camera["mean_guide_stars_all_cameras"] = _ratio(star_totals.sum(axis=1), 4 * fields)
    camera["n_any_camera_empty"] = blind_fields
    camera["prob_any_camera_empty_pct"] = 100.0 * _ratio(blind_fields, fields)
    for i, name in enumerate(CAMERAS):
        camera[f"mean_camera_{name}"] = _ratio(star_totals[:, i], fields)
        camera[f"n_camera_{name}_empty"] = empty_totals[:, i]
        camera[f"prob_camera_{name}_empty_pct"] = 100.0 * _ratio(empty_totals[:, i], fields)
    camera.to_csv(dest / "guide_camera_latitude_bins.csv", index=False)

    lat_rotation = pd.concat([_bin_frame(ROTATION_EDGES), _rotation_table(blind_by_lat, solved_by_lat)], axis=1)
    lat_rotation.to_csv(dest / "rotation_latitude_bins.csv", index=False)
    multiplicity = _rotation_table(blind_by_count[1:], solved_by_count[1:])
    multiplicity.insert(0, "n_initially_empty_cameras", np.arange(1, 5))
    multiplicity.to_csv(dest / "rotation_by_initial_blind_count.csv", index=False)

    n = fields.sum()
    n_blind = blind_fields.sum()
    angles = np.concatenate(angle_batches) if angle_batches else np.array([], dtype=float)
    abs_angles = np.sort(np.abs(angles))
    percentiles = np.quantile(abs_angles, [0.5, 0.9, 0.99]) if angles.size else [np.nan] * 3
    overall = {
        "n_center_stars": n, "n_initially_four_nonempty": n - n_blind,
        "n_initially_blind": n_blind, "n_solved": angles.size, "n_unsolved": n_blind - angles.size,
        "solved_among_initially_blind_pct": 100.0 * _ratio(angles.size, n_blind).item(),
        "prob_any_camera_empty_pct": 100.0 * _ratio(n_blind, n).item(),
        "mean_guide_stars_all_cameras": _ratio(star_totals.sum(), 4 * n).item(),
        "n_rotation_negative": int((angles < 0).sum()),
        "n_rotation_positive": int((angles > 0).sum()),
        "n_rotation_zero": int((angles == 0).sum()),
        "abs_rotation_p50_deg": percentiles[0], "abs_rotation_p90_deg": percentiles[1],
        "abs_rotation_p99_deg": percentiles[2],
    }
    for i, name in enumerate(CAMERAS):
        overall[f"mean_camera_{name}"] = _ratio(star_totals[:, i].sum(), n).item()
        overall[f"n_camera_{name}_empty"] = empty_totals[:, i].sum()
        overall[f"prob_camera_{name}_empty_pct"] = 100.0 * _ratio(empty_totals[:, i].sum(), n).item()
    pd.DataFrame([overall]).to_csv(dest / "overall_summary.csv", index=False)

    thresholds = np.arange(0.0, 45.5, 0.5)
    within = np.searchsorted(abs_angles, thresholds, side="right")
    cumulative = pd.DataFrame({
        "max_abs_rotation_deg": thresholds, "n_solved_within_angle": within,
        "fraction_of_solved_pct": 100.0 * _ratio(within, angles.size),
        "fraction_of_initially_blind_pct": 100.0 * _ratio(within, n_blind),
    })
    cumulative.to_csv(dest / "rotation_cumulative.csv", index=False)
    histogram, edges = np.histogram(abs_angles, bins=HISTOGRAM_EDGES)
    pd.DataFrame({
        "abs_rotation_low_deg": edges[:-1], "abs_rotation_high_deg": edges[1:],
        "n_solved": histogram, "fraction_of_solved_pct": 100.0 * _ratio(histogram, angles.size),
    }).to_csv(dest / "rotation_histogram.csv", index=False)
    _plot_cameras(camera, dest / "guide_camera_latitude_analysis.png")
    _plot_rotations(abs_angles, lat_rotation, cumulative, dest / "focal_rotation_all_blind_summary.png")


def write_summary(part_files, output_dir):
    """Stream ordered, complete center batches into summary tables and figures.

    Empty latitude bins are included, with missing values for undefined rates.
    Source identifiers remain decimal strings throughout the blind-field export.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".summary-", dir=output_dir) as staging:
        staged = Path(staging)
        _summarize(part_files, staged)
        for result in sorted(staged.iterdir()):
            result.replace(output_dir / result.name)
