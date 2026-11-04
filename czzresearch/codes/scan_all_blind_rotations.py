"""Scan all initially blind center stars for a feasible focal rotation."""

import argparse
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import focal_rotation_search as frs
import guide_camera_analysis as gca


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "focal_rotation_all_blind.csv"
PNG_PATH = BASE_DIR / "focal_rotation_all_blind_summary.png"


def plot_summary(results):
    solved = results[results["solved"]]
    total = len(results)
    solved_count = len(solved)
    unsolved_count = total - solved_count
    abs_rotation = solved["rotation_deg"].abs()

    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

    axes[0, 0].bar(
        ["Solved", "Unsolved"],
        [solved_count, unsolved_count],
        color=["#2ca02c", "#d62728"],
    )
    axes[0, 0].set_ylabel("Center stars")
    axes[0, 0].set_title("Blind-camera cases")
    for index, value in enumerate((solved_count, unsolved_count)):
        axes[0, 0].text(index, value, f"{value:,}", ha="center", va="bottom")

    axes[0, 1].hist(
        abs_rotation,
        bins=np.arange(0.0, 45.0 + 2.0, 2.0),
        color="#1f77b4",
        edgecolor="white",
    )
    axes[0, 1].set_xlabel("Absolute required rotation (deg)")
    axes[0, 1].set_ylabel("Center stars")
    axes[0, 1].set_title("Rotation-angle distribution")

    thresholds = np.arange(0.0, 45.0 + 0.5, 0.5)
    cumulative_fraction = [
        100.0 * np.mean(abs_rotation <= threshold)
        for threshold in thresholds
    ]
    axes[1, 0].plot(
        thresholds,
        cumulative_fraction,
        color="#9467bd",
        linewidth=2,
    )
    axes[1, 0].set_xlabel("Maximum allowed absolute rotation (deg)")
    axes[1, 0].set_ylabel("Solved fraction (%)")
    axes[1, 0].set_title("Cumulative success")
    axes[1, 0].grid(alpha=0.25)

    results = results.copy()
    results["b_bin"] = pd.cut(
        results["galactic_b_deg"],
        bins=np.arange(20.0, 95.0, 5.0),
        right=False,
    )
    by_latitude = results.groupby("b_bin", observed=True)["solved"].agg(
        ["mean", "count"]
    )
    axes[1, 1].plot(
        [interval.mid for interval in by_latitude.index],
        100.0 * by_latitude["mean"],
        marker="o",
        color="#ff7f0e",
    )
    axes[1, 1].set_xlabel("Center-star Galactic latitude (deg)")
    axes[1, 1].set_ylabel("Solved fraction (%)")
    axes[1, 1].set_title("Solved fraction by latitude")
    axes[1, 1].grid(alpha=0.25)

    figure.suptitle(
        "Focal-plane rotation search for initially blind center stars"
    )
    figure.savefig(PNG_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)


def print_summary(results):
    solved = results["solved"]
    solved_rotation = results.loc[solved, "rotation_deg"]
    print(f"Initial blind cases: {len(results):,}")
    print(f"Solved within 45 deg: {int(solved.sum()):,}")
    print(f"Still unsolved: {int((~solved).sum()):,}")
    print(f"Solved fraction: {100.0 * solved.mean():.2f}%")
    print(
        "Absolute rotation percentiles (deg): "
        f"50%={solved_rotation.abs().quantile(0.50):.2f}, "
        f"90%={solved_rotation.abs().quantile(0.90):.2f}, "
        f"99%={solved_rotation.abs().quantile(0.99):.2f}"
    )

    latitude_summary = results.copy()
    latitude_summary["b_bin"] = pd.cut(
        latitude_summary["galactic_b_deg"],
        bins=np.arange(20.0, 95.0, 5.0),
        right=False,
    )
    by_latitude = latitude_summary.groupby("b_bin", observed=True)["solved"].agg(
        ["mean", "count"]
    )
    print("\nSolved fraction by Galactic latitude")
    for interval, row in by_latitude.iterrows():
        print(
            f"  {interval.left:.0f}-{interval.right:.0f} deg: "
            f"{int(row['count']):,} cases, "
            f"{100.0 * row['mean']:.2f}% solved"
        )

    sign_counts = solved_rotation.groupby(solved_rotation < 0).size()
    negative = int(sign_counts.get(True, 0))
    positive = int(sign_counts.get(False, 0))
    print(f"\nRotation direction: positive={positive:,}, negative={negative:,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--check-grid", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        results = pd.read_csv(CSV_PATH)
        plot_summary(results)
        print_summary(results)
        print(f"Saved summary figure: {PNG_PATH}")
        return

    start = time.perf_counter()
    guide_xyz = gca.load_selected_guide_stars()
    center_stars = gca.load_selected_center_stars()
    initial_counts = gca.count_guide_stars_per_camera(
        guide_xyz,
        center_stars,
    )
    blind_indices = np.flatnonzero(np.any(initial_counts == 0, axis=1))
    if args.limit is not None:
        blind_indices = blind_indices[: args.limit]

    global_tree = cKDTree(guide_xyz)
    grid_angles = np.arange(
        frs.ROTATION_MIN_DEG,
        frs.ROTATION_MAX_DEG + frs.ROTATION_STEP_DEG / 2.0,
        frs.ROTATION_STEP_DEG,
    )
    rows = []

    for position, center_index in enumerate(blind_indices, start=1):
        solution = frs.solve_rotation_with_intervals(
            center_index,
            center_stars,
            guide_xyz,
            global_tree,
            initial_counts[center_index],
        )

        if args.check_grid:
            grid_solution = frs.required_rotation(
                center_index,
                center_stars,
                guide_xyz,
                global_tree,
                grid_angles,
                initial_counts[center_index],
            )
            print(
                f"check index={center_index}: "
                f"interval={solution.rotation_deg}, "
                f"grid={grid_solution.rotation_deg}, "
                f"interval counts={solution.rotated_counts}, "
                f"grid counts={grid_solution.rotated_counts}"
            )

        rows.append(
            {
                "center_index": solution.center_index,
                "ra_deg": solution.center_ra_deg,
                "dec_deg": solution.center_dec_deg,
                "galactic_l_deg": solution.center_l_deg,
                "galactic_b_deg": solution.center_b_deg,
                "initial_count_A": solution.initial_counts[0],
                "initial_count_B": solution.initial_counts[1],
                "initial_count_C": solution.initial_counts[2],
                "initial_count_D": solution.initial_counts[3],
                "nearby_guide_count": solution.guide_count_nearby,
                "solved": solution.found,
                "rotation_deg": solution.rotation_deg,
                "rotated_count_A": (
                    solution.rotated_counts[0]
                    if solution.rotated_counts is not None
                    else None
                ),
                "rotated_count_B": (
                    solution.rotated_counts[1]
                    if solution.rotated_counts is not None
                    else None
                ),
                "rotated_count_C": (
                    solution.rotated_counts[2]
                    if solution.rotated_counts is not None
                    else None
                ),
                "rotated_count_D": (
                    solution.rotated_counts[3]
                    if solution.rotated_counts is not None
                    else None
                ),
            }
        )

        if position % 100 == 0 or position == len(blind_indices):
            elapsed = time.perf_counter() - start
            solved_so_far = sum(row["solved"] for row in rows)
            print(
                f"processed {position:,} / {len(blind_indices):,}; "
                f"solved {solved_so_far:,}; elapsed {elapsed:.1f} s",
                flush=True,
            )

    results = pd.DataFrame(rows)
    if args.limit is not None or not len(results):
        print(results.to_string(index=False))
        print(f"Total runtime: {time.perf_counter() - start:.1f} s")
        return

    results.to_csv(CSV_PATH, index=False, encoding="utf-8")
    plot_summary(results)

    print_summary(results)
    print(f"Saved table: {CSV_PATH}")
    print(f"Saved summary figure: {PNG_PATH}")
    print(f"Total runtime: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
