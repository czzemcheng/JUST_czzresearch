"""Guide-camera availability versus Galactic latitude.

This script follows the three requirements supplied by the project supervisor:
1. Use both guide-star files and Galactic-coordinate sky selection.
2. Bin center stars by Galactic latitude and count guide stars in four cameras.
3. Use a 317.5 mm camera radius, a 36 mm detector, and 128 um/arcsec.
"""

from pathlib import Path
import time

import astropy.units as u
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy.spatial import cKDTree


BASE_DIR = Path(__file__).resolve().parent

GSTAR_FILES = (
    "GaiaReduce_dr3_gstar_magcut18.0_0ra180.fits",
    "GaiaReduce_dr3_gstar12arcsec_gmag18.0_180ra360_NGC.fits",
)
CSTAR_FILE = "GaiaReduce_dr3_cstar.fits"

GALACTIC_L_MIN = 2.0
GALACTIC_L_MAX = 50.0
GALACTIC_B_MIN = 21.0
GALACTIC_B_MAX = 90.0

CAMERA_RADIUS_MM = 317.5
DETECTOR_SIZE_MM = 36.0
PLATE_SCALE_MM_PER_ARCSEC = 128e-3
CAMERA_OFFSET_DEG = CAMERA_RADIUS_MM / PLATE_SCALE_MM_PER_ARCSEC / 3600.0
FOV_RADIUS_DEG = (
    DETECTOR_SIZE_MM / 2.0 / PLATE_SCALE_MM_PER_ARCSEC / 3600.0
)

BIN_EDGES_DEG = np.arange(
    GALACTIC_B_MIN,
    GALACTIC_B_MAX + 5.0,
    5.0,
)
POSITION_ANGLES_DEG = (0.0, 90.0, 180.0, 270.0)
CAMERA_NAMES = ("A", "B", "C", "D")
CHUNK_SIZE = 5_000_000


def data_path(filename):
    path = BASE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return path


def radec_to_unit_xyz(ra_deg, dec_deg):
    """Convert sky coordinates to Cartesian points on the unit sphere."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec)
    xyz = np.column_stack(
        (
            cos_dec * np.cos(ra),
            cos_dec * np.sin(ra),
            np.sin(dec),
        )
    )
    return np.ascontiguousarray(xyz, dtype=np.float32)


def selected_galactic_mask(ra_deg, dec_deg):
    """Return the supervisor's l/b selection and the converted coordinates."""
    coords = SkyCoord(
        ra=np.asarray(ra_deg, dtype=np.float64) * u.deg,
        dec=np.asarray(dec_deg, dtype=np.float64) * u.deg,
        frame="icrs",
    )
    galactic = coords.galactic
    galactic_l = galactic.l.deg
    galactic_b = galactic.b.deg
    mask = (
        (galactic_b > GALACTIC_B_MIN)
        & (galactic_b < GALACTIC_B_MAX)
        & (galactic_l > GALACTIC_L_MIN)
        & (galactic_l < GALACTIC_L_MAX)
    )
    return mask, galactic_l, galactic_b


def load_selected_guide_stars():
    """Load only selected guide stars, in chunks, as unit-sphere coordinates."""
    xyz_chunks = []
    total_rows = 0

    for filename in GSTAR_FILES:
        path = data_path(filename)
        print(f"Reading guide stars: {path.name}")
        with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
            data = hdul[1].data
            row_count = len(data)
            total_rows += row_count
            selected_count = 0

            for start in range(0, row_count, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, row_count)
                ra = np.asarray(data["ra"][start:stop], dtype=np.float64)
                dec = np.asarray(data["dec"][start:stop], dtype=np.float64)
                mask, _, _ = selected_galactic_mask(ra, dec)
                selected_count += int(mask.sum())
                xyz_chunks.append(radec_to_unit_xyz(ra[mask], dec[mask]))
                print(
                    f"  rows {stop:>11,} / {row_count:,}; "
                    f"selected so far: {selected_count:,}",
                    end="\r",
                )

        print()
        print(f"  selected from this file: {selected_count:,}")

    print(f"Guide-star rows read: {total_rows:,}")
    xyz = np.concatenate(xyz_chunks, axis=0)
    del xyz_chunks
    print(f"Guide stars retained: {len(xyz):,}")
    return xyz


def load_selected_center_stars():
    """Load selected center stars and keep their Galactic coordinates."""
    path = data_path(CSTAR_FILE)
    print(f"Reading center stars: {path.name}")

    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        data = hdul[1].data
        row_count = len(data)
        ra = np.asarray(data["ra"], dtype=np.float64)
        dec = np.asarray(data["dec"], dtype=np.float64)

    mask, galactic_l, galactic_b = selected_galactic_mask(ra, dec)
    selected = {
        "ra": ra[mask],
        "dec": dec[mask],
        "l": galactic_l[mask],
        "b": galactic_b[mask],
    }
    print(f"Center-star rows read: {row_count:,}")
    print(f"Center stars retained: {len(selected['ra']):,}")
    return selected


def count_guide_stars_per_camera(guide_xyz, center_stars):
    """Count guide stars in all four cameras with one shared KD-tree."""
    print("Building one KD-tree for all selected guide stars...")
    start = time.perf_counter()
    tree = cKDTree(guide_xyz)

    centers = SkyCoord(
        ra=center_stars["ra"] * u.deg,
        dec=center_stars["dec"] * u.deg,
        frame="icrs",
    )
    chord_radius = 2.0 * np.sin(np.deg2rad(FOV_RADIUS_DEG) / 2.0)
    counts = np.zeros((len(centers), len(POSITION_ANGLES_DEG)), dtype=np.int32)

    print(
        f"Camera angular offset: {CAMERA_OFFSET_DEG:.6f} deg; "
        f"FOV radius: {FOV_RADIUS_DEG:.6f} deg"
    )

    for column, position_angle in enumerate(POSITION_ANGLES_DEG):
        camera_centers = centers.directional_offset_by(
            position_angle * u.deg,
            CAMERA_OFFSET_DEG * u.deg,
        )
        camera_xyz = np.column_stack(
            (
                camera_centers.cartesian.x.value,
                camera_centers.cartesian.y.value,
                camera_centers.cartesian.z.value,
            )
        ).astype(np.float32, copy=False)
        counts[:, column] = tree.query_ball_point(
            camera_xyz,
            r=chord_radius,
            workers=-1,
            return_length=True,
        )
        print(f"  camera {CAMERA_NAMES[column]} finished")

    elapsed = time.perf_counter() - start
    print(f"KD-tree query finished in {elapsed:.1f} s")
    return counts


def summarize_by_latitude(center_stars, counts):
    """Compute per-bin mean counts and no-guide-star probabilities."""
    latitude = center_stars["b"]
    summary_rows = []

    for low, high in zip(BIN_EDGES_DEG[:-1], BIN_EDGES_DEG[1:]):
        mask = (latitude >= low) & (latitude < high)
        bin_counts = counts[mask]
        if len(bin_counts) == 0:
            continue

        empty_per_camera = bin_counts == 0
        row = {
            "b_low_deg": low,
            "b_high_deg": high,
            "b_center_deg": (low + high) / 2.0,
            "n_center_stars": len(bin_counts),
            "mean_guide_stars_all_cameras": float(np.mean(bin_counts)),
            "prob_any_camera_empty_pct": float(
                100.0 * np.mean(np.any(empty_per_camera, axis=1))
            ),
        }
        for column, camera_name in enumerate(CAMERA_NAMES):
            row[f"mean_camera_{camera_name}"] = float(
                np.mean(bin_counts[:, column])
            )
            row[f"prob_camera_{camera_name}_empty_pct"] = float(
                100.0 * np.mean(empty_per_camera[:, column])
            )
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def make_plot(summary, output_path):
    colors = {
        "A": "#1f77b4",
        "B": "#2ca02c",
        "C": "#d62728",
        "D": "#9467bd",
    }

    fig, (count_axis, probability_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 9),
        sharex=True,
        constrained_layout=True,
    )

    for camera_name in CAMERA_NAMES:
        count_axis.plot(
            summary["b_center_deg"],
            summary[f"mean_camera_{camera_name}"],
            marker="o",
            linewidth=1.8,
            color=colors[camera_name],
            label=f"Camera {camera_name}",
        )
        probability_axis.plot(
            summary["b_center_deg"],
            summary[f"prob_camera_{camera_name}_empty_pct"],
            marker="o",
            linewidth=1.0,
            linestyle="--",
            alpha=0.6,
            color=colors[camera_name],
            label=f"Camera {camera_name} empty",
        )

    probability_axis.plot(
        summary["b_center_deg"],
        summary["prob_any_camera_empty_pct"],
        marker="s",
        linewidth=2.8,
        color="black",
        label="At least one camera empty",
        zorder=5,
    )

    count_axis.set_ylabel("Mean guide stars per camera")
    count_axis.set_title(
        "Guide-star availability versus center-star Galactic latitude"
    )
    count_axis.grid(alpha=0.25)
    count_axis.legend(ncol=2)

    probability_axis.set_xlabel("Center-star Galactic latitude b (deg)")
    probability_axis.set_ylabel("Probability of no guide star (%)")
    probability_axis.set_ylim(bottom=0)
    probability_axis.grid(alpha=0.25)
    probability_axis.legend(ncol=2, fontsize=8)

    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    overall_start = time.perf_counter()
    guide_xyz = load_selected_guide_stars()
    center_stars = load_selected_center_stars()
    counts = count_guide_stars_per_camera(guide_xyz, center_stars)
    del guide_xyz

    summary = summarize_by_latitude(center_stars, counts)
    overall_any_empty_pct = 100.0 * np.mean(np.any(counts == 0, axis=1))

    print("\nResults by Galactic-latitude bin")
    display_columns = [
        "b_low_deg",
        "b_high_deg",
        "n_center_stars",
        "mean_camera_A",
        "mean_camera_B",
        "mean_camera_C",
        "mean_camera_D",
        "prob_any_camera_empty_pct",
    ]
    print(summary[display_columns].to_string(index=False))
    print(
        f"\nOverall probability that at least one camera has no guide star: "
        f"{overall_any_empty_pct:.2f}%"
    )

    csv_path = BASE_DIR / "guide_camera_latitude_bins.csv"
    png_path = BASE_DIR / "guide_camera_latitude_analysis.png"
    summary.to_csv(csv_path, index=False, encoding="utf-8")
    make_plot(summary, png_path)
    print(f"\nSaved table: {csv_path}")
    print(f"Saved figure: {png_path}")
    print(f"Total runtime: {time.perf_counter() - overall_start:.1f} s")


if __name__ == "__main__":
    main()
