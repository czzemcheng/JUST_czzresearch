"""Draw the first recovered field using the same spherical camera geometry as the scan."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rotation import CAMERA_OFFSET_DEG, FOV_RADIUS_DEG, POSITION_ANGLES_DEG, sky_basis


def _project(xyz, center, north, east):
    """Azimuthal equidistant projection in arcminutes (east to the right)."""
    e = xyz @ east
    n = xyz @ north
    transverse = np.hypot(e, n)
    separation = np.arctan2(transverse, xyz @ center)
    scale = np.divide(
        np.rad2deg(separation) * 60, transverse,
        out=np.zeros_like(transverse), where=transverse > 0,
    )
    return e * scale, n * scale


def plot_example(tree, row, path):
    """Write a before/after PNG for one initially blind, recovered center."""
    path = Path(path)
    ra, dec = float(row["ra_deg"]), float(row["dec_deg"])
    center, north, east = sky_basis(ra, dec)
    rotation = float(row["rotation_deg"])
    radius = np.deg2rad(CAMERA_OFFSET_DEG)
    field = np.deg2rad(FOV_RADIUS_DEG)
    plot_radius = radius + 4 * field
    local = tree.query_ball_point(center, 2 * np.sin(plot_radius / 2))
    east_arcmin, north_arcmin = _project(tree.data[local], center, north, east)
    limit = np.rad2deg(plot_radius) * 60
    phase = np.linspace(0, 2 * np.pi, 121)[:, None]

    figure = Figure(figsize=(12, 6), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    for axis, angle, label, prefix in (
        (axes[0], 0.0, "Before rotation", "initial"),
        (axes[1], rotation, f"After rotation ({rotation:+.4f}°)", "rotated"),
    ):
        axis.scatter(east_arcmin, north_arcmin, s=5, color="#507d9f", alpha=0.52)
        axis.scatter(0, 0, marker="*", s=100, color="#b88517", zorder=3)
        for name, base in zip("ABCD", POSITION_ANGLES_DEG):
            pa = np.deg2rad(angle + base)
            radial = np.cos(pa) * north + np.sin(pa) * east
            tangential = -np.sin(pa) * north + np.cos(pa) * east
            camera = np.cos(radius) * center + np.sin(radius) * radial
            outward = -np.sin(radius) * center + np.cos(radius) * radial
            edge = np.cos(field) * camera + np.sin(field) * (
                np.cos(phase) * outward + np.sin(phase) * tangential
            )
            count = int(row[f"{prefix}_count_{name}"])
            color = "#206b49" if count else "#ad3427"
            x, y = np.rad2deg(radius) * 60 * np.array([np.sin(pa), np.cos(pa)])
            axis.plot([0, x], [0, y], color="0.75", linewidth=0.7, zorder=0)
            axis.plot(*_project(edge, center, north, east), color=color, linewidth=1.6)
            axis.annotate(
                f"{name}: {count}", (x, y), xytext=(0, 7), textcoords="offset points",
                ha="center", color=color, fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1},
            )
        axis.set(
            title=label, xlabel="East offset (arcmin)", xlim=(-limit, limit),
            ylim=(-limit, limit), aspect="equal",
        )
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("North offset (arcmin)")
    figure.suptitle(f"Gaia DR3 {row['source_id']}   ·   RA {ra:.5f}°   Dec {dec:+.5f}°")

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as output:
            temp_path = Path(output.name)
            figure.savefig(output, format="png", dpi=160)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
