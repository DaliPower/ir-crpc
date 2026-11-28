"""Generate publication figures for the final 1000-episode multiseed study."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "exp/q1_paper/paper_figures"
FIGURE_BASENAMES = (
    "fig10_multiseed_per_seed_violation",
    "fig11_multiseed_mean_summary",
    "fig12_multiseed_validation_selection",
    "fig13_multiseed_mean_minmax_curves",
)

FIGURE_WIDTH = 7.18
ALGORITHMS = ("matd3", "maddpg")
SEEDS = (0, 1, 2)
COLORS = {
    "matd3": "#1764AB",
    "maddpg": "#D97706",
}
LIGHT_COLORS = {
    "matd3": "#A9C9E8",
    "maddpg": "#F2C68D",
}
LABELS = {"matd3": "MATD3", "maddpg": "MADDPG"}
LINESTYLES = {"matd3": "-", "maddpg": "--"}
MARKERS = {"matd3": "o", "maddpg": "D"}
SEED_LINESTYLES = ("-", "--", ":")
SEED_MARKERS = ("o", "s", "^")
SEED_JITTER = np.asarray((-0.13, 0.0, 0.13))

EXPERIMENTS = [
    {
        "key": "case33_1000ep",
        "path": ROOT / "exp/q1_multiseed_1000ep_case33/multiseed_summary.json",
        "root": ROOT / "exp/q1_multiseed_1000ep_case33/case33_3min_final",
        "system": "IEEE 33-bus system",
        "title": "IEEE 33-bus system, 1000 episodes",
    },
    {
        "key": "case141_1000ep",
        "path": ROOT / "exp/q1_multiseed_1000ep_case141/multiseed_summary.json",
        "root": ROOT / "exp/q1_multiseed_1000ep_case141/case141_3min_final",
        "system": "IEEE 141-bus system",
        "title": "IEEE 141-bus system, 1000 episodes",
    },
]

TRAJECTORY_EXPERIMENTS = [
    {
        "root": experiment["root"],
        "title": experiment["title"],
        "system": experiment["system"],
    }
    for experiment in EXPERIMENTS
]

VALIDATION_SELECTION_PANELS = [
    {
        "root": experiment["root"],
        "algorithm": algorithm,
        "title": f"{experiment['system']} | {LABELS[algorithm]} | 1000 episodes",
    }
    for algorithm in ALGORITHMS
    for experiment in EXPERIMENTS
]


def apply_style() -> None:
    """Apply a compact IEEE-compatible style with editable vector text."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.2,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.fontsize": 6.8,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_seed_results(root: Path, algorithm: str) -> list[dict]:
    """Load seed 0/1/2 results in deterministic seed order."""
    return [
        json.loads(
            (root / algorithm / f"seed_{seed}" / "seed_result.json").read_text(
                encoding="utf-8"
            )
        )
        for seed in SEEDS
    ]


def pct(value: float) -> float:
    """Normalize ratio-valued metrics to the 0--100 percentage scale."""
    return value * 100.0 if value <= 1.0 else value


def aggregate_validation_histories(paths: list[Path]) -> dict[str, np.ndarray]:
    """Align validation histories and aggregate seed-wise violation trajectories."""
    if not paths:
        raise ValueError("at least one validation history is required")

    episode_axis: np.ndarray | None = None
    seed_trajectories: list[np.ndarray] = []
    for path in paths:
        history = json.loads(path.read_text(encoding="utf-8"))
        episodes = np.asarray([item["episode"] for item in history], dtype=int)
        values = np.asarray(
            [
                pct(item["validation_metrics"]["percentage_of_v_out_of_control"])
                for item in history
            ],
            dtype=float,
        )
        if episode_axis is None:
            episode_axis = episodes
        elif not np.array_equal(episode_axis, episodes):
            raise ValueError(f"validation episode axes do not align: {path}")
        seed_trajectories.append(values)

    seeds = np.vstack(seed_trajectories)
    return {
        "episodes": episode_axis,
        "seeds": seeds,
        "mean": np.mean(seeds, axis=0),
        "min": np.min(seeds, axis=0),
        "max": np.max(seeds, axis=0),
    }


def _ordered_records(summary: dict, algorithm: str) -> list[dict]:
    records = sorted(summary[algorithm]["records"], key=lambda record: record["seed"])
    if [record["seed"] for record in records] != list(SEEDS):
        raise ValueError(f"{algorithm} summary must contain seeds 0, 1, and 2")
    return records


def _history_paths(root: Path, algorithm: str) -> list[Path]:
    return [
        root / algorithm / f"seed_{seed}" / "validation_history.json"
        for seed in SEEDS
    ]


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _set_zero_based_ylim(ax: plt.Axes, values: list[float], padding: float = 0.16) -> None:
    upper = max(values) if values else 1.0
    upper = 1.0 if upper <= 0 else upper * (1.0 + padding)
    ax.set_ylim(0.0, upper)


def _draw_seed_distribution(
    ax: plt.Axes,
    summary: dict,
    metric: str,
    annotate_values: bool = False,
) -> list[float]:
    """Draw raw seed values plus mean and sample SD without bar patches."""
    observed: list[float] = []
    for x, algorithm in enumerate(ALGORITHMS):
        records = _ordered_records(summary, algorithm)
        values = np.asarray([pct(record[metric]) for record in records], dtype=float)
        observed.extend(values.tolist())

        ax.scatter(
            x + SEED_JITTER,
            values,
            s=28,
            marker=MARKERS[algorithm],
            color=COLORS[algorithm],
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
            clip_on=False,
        )
        mean = pct(summary[algorithm]["metrics"][metric]["mean"])
        sd = pct(summary[algorithm]["metrics"][metric]["std"])
        observed.append(mean + sd)
        ax.errorbar(
            x,
            mean,
            yerr=sd,
            fmt=MARKERS[algorithm],
            ms=6.2,
            mfc="white",
            mec=COLORS[algorithm],
            mew=1.25,
            color=COLORS[algorithm],
            ecolor=COLORS[algorithm],
            elinewidth=1.25,
            capsize=3.5,
            capthick=1.0,
            zorder=4,
        )

        if annotate_values:
            label_offsets = ((-10, 8), (0, 22), (10, 8))
            horizontal_alignment = ("right", "center", "left")
            for seed, x_value, value in zip(SEEDS, x + SEED_JITTER, values):
                ax.annotate(
                    f"s{seed}  {value:.3f}",
                    (x_value, value),
                    xytext=label_offsets[seed],
                    textcoords="offset points",
                    ha=horizontal_alignment[seed],
                    va="bottom",
                    fontsize=5.8,
                    color=COLORS[algorithm],
                    rotation=18,
                )
    ax.set_xticks(range(len(ALGORITHMS)), [LABELS[algorithm] for algorithm in ALGORITHMS])
    ax.tick_params(axis="x", length=0)
    return observed


def save_bundle(fig: plt.Figure, out_dir: Path, basename: str) -> None:
    """Export a 300-dpi raster preview and editable PDF/SVG companions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{basename}.png", dpi=300)
    fig.savefig(out_dir / f"{basename}.pdf")
    fig.savefig(out_dir / f"{basename}.svg")
    plt.close(fig)


def plot_seed_bars(out_dir: Path) -> None:
    """Plot per-seed fixed-test VRate values and mean +/- sample SD."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH, 3.0),
        layout="constrained",
        gridspec_kw={"wspace": 0.16},
    )
    for index, (ax, experiment) in enumerate(zip(axes, EXPERIMENTS)):
        summary = load_summary(experiment["path"])
        observed = _draw_seed_distribution(
            ax,
            summary,
            "percentage_of_v_out_of_control",
            annotate_values=index == 0,
        )
        _set_zero_based_ylim(ax, observed, padding=0.30 if index == 0 else 0.18)
        ax.set_title(experiment["system"], pad=7)
        ax.set_ylabel("Fixed-test VRate (%)")
        _panel_label(ax, chr(ord("a") + index))

    mean_handle = Line2D(
        [0],
        [0],
        marker="o",
        markersize=5.5,
        markerfacecolor="white",
        markeredgecolor="#333333",
        markeredgewidth=1.1,
        linestyle="none",
        label="Mean +/- sample SD",
    )
    seed_handle = Line2D(
        [0],
        [0],
        marker="o",
        markersize=5.0,
        markerfacecolor="#777777",
        markeredgecolor="white",
        linestyle="none",
        label="Seeds 0, 1, and 2",
    )
    fig.legend(
        handles=[seed_handle, mean_handle],
        loc="outside lower center",
        ncol=2,
        handletextpad=0.5,
        columnspacing=1.6,
    )
    save_bundle(fig, out_dir, FIGURE_BASENAMES[0])


def plot_mean_summary(out_dir: Path) -> None:
    """Plot a 2x2 raw-seed summary for VRate and controllable ratio."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(FIGURE_WIDTH, 4.8),
        layout="constrained",
        gridspec_kw={"hspace": 0.18, "wspace": 0.14},
    )
    panel_index = 0
    metrics = (
        ("percentage_of_v_out_of_control", "Fixed-test VRate (%)"),
        ("totally_controllable_ratio", "Controllable ratio, CR (%)"),
    )
    for row, (metric, ylabel) in enumerate(metrics):
        for column, experiment in enumerate(EXPERIMENTS):
            ax = axes[row, column]
            summary = load_summary(experiment["path"])
            observed = _draw_seed_distribution(ax, summary, metric)
            if metric == "totally_controllable_ratio":
                ax.set_ylim(0, 105)
            else:
                _set_zero_based_ylim(ax, observed, padding=0.18)
            ax.set_title(experiment["system"], pad=7)
            ax.set_ylabel(ylabel)
            _panel_label(ax, chr(ord("a") + panel_index))
            panel_index += 1

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker=MARKERS[algorithm],
                markersize=5.5,
                color=COLORS[algorithm],
                linestyle="none",
                label=LABELS[algorithm],
            )
            for algorithm in ALGORITHMS
        ]
        + [
            Line2D(
                [0],
                [0],
                marker="o",
                markersize=5.5,
                markerfacecolor="white",
                markeredgecolor="#333333",
                linestyle="none",
                label="Open marker: mean +/- sample SD",
            )
        ],
        loc="outside lower center",
        ncol=3,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    save_bundle(fig, out_dir, FIGURE_BASENAMES[1])


def plot_validation_selection(out_dir: Path) -> None:
    """Plot all three validation trajectories and their selected checkpoints."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(FIGURE_WIDTH, 4.9),
        layout="constrained",
        gridspec_kw={"hspace": 0.14, "wspace": 0.14},
    )
    for index, (ax, panel) in enumerate(zip(axes.flat, VALIDATION_SELECTION_PANELS)):
        algorithm = panel["algorithm"]
        seed_results = load_seed_results(panel["root"], algorithm)
        all_values: list[float] = []

        for seed, result in zip(SEEDS, seed_results):
            path = panel["root"] / algorithm / f"seed_{seed}" / "validation_history.json"
            history = json.loads(path.read_text(encoding="utf-8"))
            episodes = np.asarray([item["episode"] for item in history], dtype=int)
            values = np.asarray(
                [
                    pct(item["validation_metrics"]["percentage_of_v_out_of_control"])
                    for item in history
                ],
                dtype=float,
            )
            if len(episodes) != 20 or episodes[0] != 50 or episodes[-1] != 1000:
                raise ValueError(f"expected 20 validation points from episode 50 to 1000: {path}")
            all_values.extend(values.tolist())
            ax.plot(
                episodes,
                values,
                color=COLORS[algorithm],
                linestyle=SEED_LINESTYLES[seed],
                marker=SEED_MARKERS[seed],
                markevery=2,
                markersize=2.7,
                linewidth=1.0,
                alpha=0.76,
                label=f"Seed {seed}",
                zorder=2,
            )

            selected_episode = int(result["selected_episode"])
            matches = np.flatnonzero(episodes == selected_episode)
            if len(matches) != 1:
                raise ValueError(f"selected episode {selected_episode} is absent from {path}")
            selected_value = values[matches[0]]
            ax.scatter(
                [selected_episode],
                [selected_value],
                s=62,
                marker="*",
                facecolor="white",
                edgecolor=COLORS[algorithm],
                linewidth=1.15,
                zorder=5,
            )

        _set_zero_based_ylim(ax, all_values, padding=0.20)
        ax.set_xlim(30, 1020)
        ax.set_xticks([50, 250, 500, 750, 1000])
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Validation VRate (%)")
        ax.set_title(panel["title"].replace(" | 1000 episodes", ""), pad=7)
        ax.text(
            0.98,
            0.96,
            "Selected checkpoints: "
            + " | ".join(
                f"s{result['seed']} {result['selected_episode']}"
                for result in seed_results
            ),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=5.5,
            color=COLORS[algorithm],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
            zorder=6,
        )
        _panel_label(ax, chr(ord("a") + index))

    legend_handles = [
        Line2D(
            [0],
            [0],
            color="#555555",
            linestyle=SEED_LINESTYLES[seed],
            marker=SEED_MARKERS[seed],
            markersize=3.2,
            linewidth=1.0,
            label=f"Seed {seed}",
        )
        for seed in SEEDS
    ]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="*",
            markersize=8,
            markerfacecolor="white",
            markeredgecolor="#333333",
            linestyle="none",
            label="Selected checkpoint",
        )
    )
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=4,
        handletextpad=0.5,
        columnspacing=1.3,
    )
    save_bundle(fig, out_dir, FIGURE_BASENAMES[2])


def plot_multiseed_trajectory_envelopes(out_dir: Path) -> None:
    """Plot seed trajectories, means, and Min--Max envelopes for both methods."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(FIGURE_WIDTH, 3.1),
        layout="constrained",
        gridspec_kw={"wspace": 0.14},
    )
    for index, (ax, experiment) in enumerate(zip(axes, TRAJECTORY_EXPERIMENTS)):
        panel_values: list[float] = []
        for algorithm in ALGORITHMS:
            aggregate = aggregate_validation_histories(
                _history_paths(experiment["root"], algorithm)
            )
            episodes = aggregate["episodes"]
            panel_values.extend(aggregate["max"].tolist())

            for seed, trajectory in zip(SEEDS, aggregate["seeds"]):
                ax.plot(
                    episodes,
                    trajectory,
                    color=COLORS[algorithm],
                    linestyle=SEED_LINESTYLES[seed],
                    linewidth=0.65,
                    alpha=0.22,
                    zorder=1,
                )
            ax.fill_between(
                episodes,
                aggregate["min"],
                aggregate["max"],
                color=LIGHT_COLORS[algorithm],
                alpha=0.30,
                linewidth=0,
                zorder=2,
            )
            ax.plot(
                episodes,
                aggregate["mean"],
                color=COLORS[algorithm],
                linestyle=LINESTYLES[algorithm],
                marker=MARKERS[algorithm],
                markevery=2,
                markersize=3.0,
                linewidth=1.55,
                label=f"{LABELS[algorithm]} mean",
                zorder=3,
            )

        _set_zero_based_ylim(ax, panel_values, padding=0.10)
        ax.set_xlim(30, 1020)
        ax.set_xticks([50, 250, 500, 750, 1000])
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Validation VRate (%)")
        ax.set_title(experiment["system"], pad=7)
        _panel_label(ax, chr(ord("a") + index))

    legend_handles: list[Line2D | Patch] = [
        Line2D(
            [0],
            [0],
            color=COLORS[algorithm],
            linestyle=LINESTYLES[algorithm],
            marker=MARKERS[algorithm],
            markersize=3.4,
            linewidth=1.55,
            label=f"{LABELS[algorithm]} mean",
        )
        for algorithm in ALGORITHMS
    ]
    legend_handles.extend(
        [
            Line2D(
                [0],
                [0],
                color="#666666",
                linewidth=0.7,
                alpha=0.45,
                label="Individual seed trajectories",
            ),
            Patch(
                facecolor="#AAAAAA",
                alpha=0.30,
                edgecolor="none",
                label="Min--Max envelope",
            ),
        ]
    )
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=4,
        handletextpad=0.5,
        columnspacing=1.25,
    )
    save_bundle(fig, out_dir, FIGURE_BASENAMES[3])


def generate_all(out_dir: Path) -> None:
    """Generate the complete four-figure PNG/PDF/SVG bundle."""
    apply_style()
    plot_seed_bars(out_dir)
    plot_mean_summary(out_dir)
    plot_validation_selection(out_dir)
    plot_multiseed_trajectory_envelopes(out_dir)


def main() -> None:
    generate_all(DEFAULT_OUT)
    print(f"Saved multiseed figures to {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
