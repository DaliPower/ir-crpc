"""Recreate the three-panel clustering scatter plot from a raster reference.

The original plotting data are unavailable.  This script therefore creates a
deterministic, visually matched approximation of the four spatial point
clouds and the two colour assignments visible in the supplied screenshot.

Run from anywhere with::

    python experiments/recreate_three_panel_scatter.py

Outputs are written to ``outputs/recreated_three_panel_scatter`` by default.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "recreated_three_panel_scatter"

# Colours sampled/approximated from the reference raster.
FACE_COLOR = "#E9F5F8"
INK = "#1D292C"
BLUE = "#1D29F8"
CYAN = "#1DF5F8"
RED = "#E8292C"
GREEN = "#1D9D35"
SPINE = "#9AA8AB"
LABEL_ORDER = ("blue", "cyan", "red", "green")
PLOT_BOX_ASPECT = 1 / 1.65  # physical height / width of each axes box


def configure_typography() -> None:
    """Use Times New Roman consistently in raster and vector exports."""

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman"],
            "font.size": 5.0,
            "axes.labelsize": 5.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _sample_cloud(
    rng: np.random.Generator,
    count: int,
    center: tuple[float, float],
    covariance: tuple[tuple[float, float], tuple[float, float]],
) -> np.ndarray:
    """Draw one clipped Gaussian cloud in the visible 1--10 data region."""

    points = rng.multivariate_normal(center, covariance, size=count)
    return np.clip(points, 1.12, 9.88)


def build_reconstructed_data(seed: int = 27) -> dict[str, np.ndarray]:
    """Create fixed point locations and the two reconstructed label sets."""

    rng = np.random.default_rng(seed)
    cloud_specs = (
        (78, (3.05, 3.05), ((0.30, 0.045), (0.045, 0.31))),
        (36, (3.25, 5.95), ((0.13, 0.012), (0.012, 0.11))),
        (42, (7.02, 5.03), ((0.17, 0.018), (0.018, 0.15))),
        (84, (8.02, 8.02), ((0.29, 0.030), (0.030, 0.31))),
    )

    clouds = [
        _sample_cloud(rng, count, center, covariance)
        for count, center, covariance in cloud_specs
    ]
    xy = np.vstack(clouds)
    spatial_group = np.concatenate(
        [np.full(len(cloud), group, dtype=int) for group, cloud in enumerate(clouds)]
    )

    # Middle panel: the upper-right cloud is predominantly red, with only a
    # small green fringe at its upper-left edge, as in the reference image.
    middle_label = np.full(len(xy), "red", dtype="U5")
    middle_label[spatial_group == 0] = "blue"
    middle_label[spatial_group == 1] = "cyan"
    upper_right = spatial_group == 3
    middle_green = upper_right & (xy[:, 1] > 8.15) & (xy[:, 0] < 7.65)
    middle_label[middle_green] = "green"

    # Right panel: the same upper-right cloud has a more visible green cap.
    right_label = middle_label.copy()
    right_green = upper_right & (
        xy[:, 1] > 8.20 + 0.10 * (xy[:, 0] - 8.0)
    )
    right_label[upper_right] = "red"
    right_label[right_green] = "green"

    return {
        "xy": xy,
        "spatial_group": spatial_group,
        "middle_label": middle_label,
        "right_label": right_label,
    }


def style_axis(ax: plt.Axes) -> None:
    """Apply the compact styling visible in the raster reference."""

    ax.set_facecolor(FACE_COLOR)
    ax.set_xlim(1, 10)
    ax.set_ylim(1, 10)
    ax.set_xticks(np.arange(1, 11))
    ax.set_yticks(np.arange(1, 11))
    ax.set_xlabel("x", labelpad=0.6)
    ax.set_ylabel("y", labelpad=0.6)
    ax.set_box_aspect(PLOT_BOX_ASPECT)
    ax.grid(False)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=1.8,
        width=0.45,
        colors="#536165",
        labelsize=4.5,
        pad=1.2,
    )
    for spine in ax.spines.values():
        spine.set_color(SPINE)
        spine.set_linewidth(0.55)


def scatter_unlabelled(ax: plt.Axes, xy: np.ndarray) -> None:
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=5.2,
        c=INK,
        marker="o",
        linewidths=0,
        alpha=0.96,
        rasterized=False,
    )


def scatter_labelled(ax: plt.Axes, xy: np.ndarray, labels: np.ndarray) -> None:
    colours = {"blue": BLUE, "cyan": CYAN, "red": RED, "green": GREEN}
    # Draw the large classes first and green last so the small green fringe is
    # still legible after downsampling to the size of the supplied screenshot.
    for label in LABEL_ORDER:
        selected = labels == label
        ax.scatter(
            xy[selected, 0],
            xy[selected, 1],
            s=5.2,
            c=colours[label],
            marker="o",
            linewidths=0,
            alpha=0.96,
            rasterized=False,
        )


def compute_label_centres(xy: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return the mean x/y position of the four colour-labelled clusters."""

    centres = []
    for label in LABEL_ORDER:
        selected = labels == label
        if not np.any(selected):
            raise ValueError(f"Cannot calculate a centre for empty label: {label}")
        centres.append(xy[selected].mean(axis=0))
    return np.vstack(centres)


def scatter_cluster_centres(ax: plt.Axes, xy: np.ndarray, labels: np.ndarray) -> None:
    """Overlay black diamonds at the current panel's label-wise centres."""

    centres = compute_label_centres(xy, labels)
    ax.scatter(
        centres[:, 0],
        centres[:, 1],
        s=14.0,
        c=INK,
        marker="D",
        edgecolors="none",
        linewidths=0,
        alpha=1.0,
        zorder=5,
        rasterized=False,
    )


def create_combined_figure(data: dict[str, np.ndarray]) -> plt.Figure:
    configure_typography()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.72), facecolor="white")
    fig.subplots_adjust(left=0.045, right=0.993, bottom=0.19, top=0.94, wspace=0.14)

    for ax in axes:
        style_axis(ax)

    xy = data["xy"]
    scatter_unlabelled(axes[0], xy)
    scatter_labelled(axes[1], xy, data["middle_label"])
    scatter_cluster_centres(axes[1], xy, data["middle_label"])
    scatter_labelled(axes[2], xy, data["right_label"])
    scatter_cluster_centres(axes[2], xy, data["right_label"])
    return fig


def create_single_figure(
    xy: np.ndarray,
    labels: np.ndarray | None,
) -> plt.Figure:
    configure_typography()
    fig, ax = plt.subplots(figsize=(2.45, 1.72), facecolor="white")
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.19, top=0.94)
    style_axis(ax)
    if labels is None:
        scatter_unlabelled(ax, xy)
    else:
        scatter_labelled(ax, xy, labels)
        scatter_cluster_centres(ax, xy, labels)
    return fig


def save_figure_set(
    fig: plt.Figure,
    basename: Path,
    formats: Iterable[str],
    dpi: int,
) -> None:
    for extension in formats:
        fig.savefig(
            basename.with_suffix(f".{extension}"),
            dpi=dpi,
            facecolor=fig.get_facecolor(),
            bbox_inches=None,
            metadata={"Creator": "recreate_three_panel_scatter.py"},
        )


def write_csv(data: dict[str, np.ndarray], destination: Path) -> None:
    xy = data["xy"]
    with destination.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["point_id", "x", "y", "spatial_group", "middle_label", "right_label"]
        )
        for point_id, (point, group, middle, right) in enumerate(
            zip(
                xy,
                data["spatial_group"],
                data["middle_label"],
                data["right_label"],
            ),
            start=1,
        ):
            writer.writerow(
                [point_id, f"{point[0]:.8f}", f"{point[1]:.8f}", group, middle, right]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--seed", type=int, default=27, help="Deterministic random seed")
    parser.add_argument("--dpi", type=int, default=600, help="PNG output resolution")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    configure_typography()

    data = build_reconstructed_data(seed=args.seed)
    xy = data["xy"]
    if xy.shape != (240, 2) or not np.isfinite(xy).all():
        raise RuntimeError("Unexpected reconstructed data shape or non-finite values")
    if ((xy < 1) | (xy > 10)).any():
        raise RuntimeError("Reconstructed points fall outside the visible axis range")

    combined = create_combined_figure(data)
    save_figure_set(
        combined,
        args.output_dir / "three_panel_scatter_recreated",
        formats=("png", "pdf", "svg"),
        dpi=args.dpi,
    )
    plt.close(combined)

    individual_specs = (
        ("panel_a_unlabelled", None),
        ("panel_b_middle_labels", data["middle_label"]),
        ("panel_c_right_labels", data["right_label"]),
    )
    for filename, labels in individual_specs:
        figure = create_single_figure(xy, labels)
        save_figure_set(figure, args.output_dir / filename, formats=("png",), dpi=args.dpi)
        plt.close(figure)

    write_csv(data, args.output_dir / "reconstructed_points.csv")
    print(f"Wrote reconstructed figure set to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
