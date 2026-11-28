"""Generate the complete publication figure bundle for the IR-CRPC paper."""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.paper_evidence import build_evidence_manifest


DEFAULT_OUT = ROOT / "exp/q1_paper/paper_figures"

FIGURE_BASENAMES = [
    "fig1_ir_crpc_framework",
    "fig2_network_topologies",
    "fig3_penetration_risk",
    "fig4_ir_crpc_convergence",
    "fig5_unified_1000ep_comparison",
    "fig6_training_violation_curves",
    "fig7_inverter_capacity",
    "fig8_risk_formation_path",
]

TEST_VIOL = "data/mean_test_percentage_of_v_out_of_control"
TRAIN_VIOL = "data/mean_train_percentage_of_v_out_of_control"

COLORS = {
    "blue": "#0F4D92",
    "blue_light": "#8DBCEB",
    "teal": "#42949E",
    "red": "#B64342",
    "orange": "#D78324",
    "violet": "#7C6CCF",
    "gray": "#767676",
    "gray_light": "#D0D0D0",
    "black": "#272727",
    "green": "#3C8D5A",
}
METHOD_COLORS = {
    "matd3": COLORS["blue"],
    "maddpg": COLORS["teal"],
    "mappo": COLORS["orange"],
    "facmaddpg": COLORS["violet"],
}
METHOD_LABELS = {
    "matd3": "IR-CRPC (MATD3)",
    "maddpg": "MADDPG",
    "mappo": "MAPPO",
    "facmaddpg": "FACMADDPG",
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )


def _table_rows(model: dict, table_name: str) -> list[dict]:
    table = model[table_name]["DF"]
    return [dict(zip(table["columns"], row)) for row in table["data"]]


def load_network_model(path: Path) -> dict:
    with path.open("rb") as handle:
        model = pickle.load(handle)
    nodes = [int(index) for index in model["bus"]["DF"]["index"]]
    line_rows = _table_rows(model, "line")
    trafo_rows = _table_rows(model, "trafo")
    edges = [
        (int(row["from_bus"]), int(row["to_bus"]))
        for row in line_rows
        if bool(row.get("in_service", True))
    ]
    edges.extend(
        (int(row["hv_bus"]), int(row["lv_bus"]))
        for row in trafo_rows
        if bool(row.get("in_service", True))
    )
    return {
        "nodes": nodes,
        "edges": edges,
        "pv_buses": [int(row["bus"]) for row in _table_rows(model, "sgen")],
        "slack_buses": [int(row["bus"]) for row in _table_rows(model, "ext_grid")],
    }


def hierarchical_tree_layout(graph: nx.Graph, root: int) -> dict[int, tuple[float, float]]:
    tree = nx.bfs_tree(graph, root, sort_neighbors=sorted)
    children = {node: sorted(tree.successors(node)) for node in tree.nodes}
    depth = nx.single_source_shortest_path_length(graph, root)
    leaf_counter = [0]
    raw_y: dict[int, float] = {}

    def assign_y(node: int) -> float:
        if not children[node]:
            raw_y[node] = float(leaf_counter[0])
            leaf_counter[0] += 1
        else:
            child_y = [assign_y(child) for child in children[node]]
            raw_y[node] = float(np.mean(child_y))
        return raw_y[node]

    assign_y(root)
    max_depth = max(depth.values()) or 1
    max_y = max(raw_y.values()) or 1.0
    return {
        node: (depth[node] / max_depth, 1.0 - raw_y[node] / max_y)
        for node in graph.nodes
    }


def load_tb_series(log_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    if not log_dir.is_dir():
        return np.array([]), np.array([])
    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    if tag not in accumulator.Tags().get("scalars", []):
        return np.array([]), np.array([])
    events = accumulator.Scalars(tag)
    return (
        np.asarray([event.step for event in events], dtype=float),
        np.asarray([event.value for event in events], dtype=float),
    )


def moving_average(values: np.ndarray, window: int = 9) -> np.ndarray:
    if len(values) < window:
        return values.copy()
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def save_bundle(fig: plt.Figure, out_dir: Path, basename: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{basename}.svg", bbox_inches="tight")
    fig.savefig(out_dir / f"{basename}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{basename}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _box(ax, x: float, y: float, w: float, h: float, title: str, body: str, color: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor="white",
        edgecolor=color,
        linewidth=1.4,
    )
    ax.add_patch(patch)
    ax.text(x + 0.025, y + h - 0.055, title, color=color, fontsize=10, weight="bold", va="top")
    ax.text(x + 0.025, y + h - 0.13, body, color=COLORS["black"], fontsize=7.2, va="top", linespacing=1.55)


def plot_framework(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.95, "IR-CRPC 风险评估与协同控制框架", ha="center", va="top", fontsize=12, weight="bold")

    boxes = [
        (0.03, "时序场景输入", "光伏与负荷序列\n光伏缩放系数\n33/141 节点网架", COLORS["gray"]),
        (0.27, "电压风险评估", "电压越限率\n平均电压偏差\n线路损耗与可控时段", COLORS["red"]),
        (0.51, "Dec-POMDP 建模", "局部观测\n连续无功动作\n共享风险—代价奖励", COLORS["teal"]),
        (0.75, "IR-CRPC 策略求解", "MATD3 双 Critic\n目标策略平滑\n延迟策略更新", COLORS["blue"]),
    ]
    for x, title, body, color in boxes:
        _box(ax, x, 0.43, 0.20, 0.36, title, body, color)

    for x1, x2 in ((0.23, 0.27), (0.47, 0.51), (0.71, 0.75)):
        ax.add_patch(
            FancyArrowPatch(
                (x1, 0.61),
                (x2, 0.61),
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.2,
                color=COLORS["gray"],
            )
        )

    _box(
        ax,
        0.25,
        0.08,
        0.50,
        0.20,
        "潮流环境反馈与评价",
        "Pandapower 准稳态潮流 → 节点电压与网损 → 奖励反馈；"
        "最终按越限率、电压偏差、无功代价和可控时段评价",
        COLORS["green"],
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.85, 0.43),
            (0.70, 0.28),
            connectionstyle="arc3,rad=-0.18",
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.2,
            color=COLORS["blue"],
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.30, 0.28),
            (0.53, 0.43),
            connectionstyle="arc3,rad=-0.18",
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.2,
            color=COLORS["green"],
        )
    )
    save_bundle(fig, out_dir, FIGURE_BASENAMES[0])


def _draw_topology(ax: plt.Axes, model: dict, title: str, label_all: bool) -> None:
    graph = nx.Graph()
    graph.add_nodes_from(model["nodes"])
    graph.add_edges_from(model["edges"])
    root = model["slack_buses"][0]
    pos = hierarchical_tree_layout(graph, root)
    pv = set(model["pv_buses"])
    slack = set(model["slack_buses"])
    normal = [node for node in graph if node not in pv and node not in slack]

    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#B8B8B8", width=0.7)
    nx.draw_networkx_nodes(graph, pos, nodelist=normal, node_color="#8A8A8A", node_size=8 if len(graph) > 50 else 18, ax=ax)
    nx.draw_networkx_nodes(graph, pos, nodelist=sorted(pv), node_color=COLORS["blue"], node_size=28 if len(graph) > 50 else 55, ax=ax)
    nx.draw_networkx_nodes(graph, pos, nodelist=sorted(slack), node_color=COLORS["red"], node_size=42 if len(graph) > 50 else 75, ax=ax)
    labels = {node: str(node) for node in graph if label_all or node in pv or node in slack}
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=labels,
        ax=ax,
        font_size=3.6 if len(graph) > 50 else 5.3,
        font_color=COLORS["black"],
    )
    ax.set_title(title, fontsize=9, pad=5)
    ax.axis("off")


def plot_topologies(root: Path, out_dir: Path) -> None:
    case33 = load_network_model(root / "environments/var_voltage_control/data/case33_3min_final/model.p")
    case141 = load_network_model(root / "environments/var_voltage_control/data/case141_3min_final/model.p")
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), gridspec_kw={"height_ratios": [0.75, 1.35]})
    _draw_topology(axes[0], case33, "a  IEEE 33 节点配电网（6 个 PV 智能体）", True)
    _draw_topology(axes[1], case141, "b  IEEE 141 节点配电网（22 个 PV 智能体）", False)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["red"], markeredgecolor="none", markersize=6, label="平衡节点"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["blue"], markeredgecolor="none", markersize=6, label="PV/智能体节点"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#8A8A8A", markeredgecolor="none", markersize=4, label="普通节点"),
        Line2D([0], [0], color="#B8B8B8", lw=1, label="线路"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.005), fontsize=7)
    fig.subplots_adjust(hspace=0.16, bottom=0.08)
    save_bundle(fig, out_dir, FIGURE_BASENAMES[1])


def plot_penetration_risk(evidence: dict, out_dir: Path) -> None:
    scales = np.array([0.5, 1.0, 1.5])
    scans = {
        "IEEE 33 节点": evidence["penetration_scan_case33"],
        "IEEE 141 节点": evidence["penetration_scan_case141"],
    }
    network_styles = {
        "IEEE 33 节点": (COLORS["blue"], ""),
        "IEEE 141 节点": (COLORS["orange"], "//"),
    }
    metrics = [
        ("violation_pct", "a  电压越限率", "VRate（%）", ".2f"),
        ("average_voltage_deviation", "b  平均电压偏差", "平均电压偏差（p.u.）", ".4f"),
        ("total_line_loss", "c  总网损", "总网损", ".4f"),
        ("controllable_pct", "d  全网可控时段比例", "CR（%）", ".2f"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True)
    x = np.arange(len(scales))
    width = 0.34
    for ax, (key, title, ylabel, fmt) in zip(axes.flat, metrics):
        all_values = []
        for index, (network, scan) in enumerate(scans.items()):
            values = np.array(
                [scan[str(scale)]["uncontrolled"][key] for scale in scales]
            )
            all_values.extend(values)
            color, hatch = network_styles[network]
            bars = ax.bar(
                x + (index - 0.5) * width,
                values,
                width,
                color=color,
                hatch=hatch,
                edgecolor="white" if not hatch else COLORS["black"],
                linewidth=0.5,
                label=network,
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    format(value, fmt),
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{scale:.1f}" for scale in scales])
        ax.grid(axis="y", color="#E5E5E5", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(all_values) * 1.2)
    for ax in axes[1]:
        ax.set_xlabel("光伏缩放系数 $\\kappa$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("两种网架在不同光伏缩放水平下的无控风险基线", y=0.995, fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94), h_pad=1.8, w_pad=1.5)
    save_bundle(fig, out_dir, FIGURE_BASENAMES[2])


def _convergence_panel(
    ax: plt.Axes,
    log_dir: Path,
    panel_title: str,
    batch_value: float,
) -> None:
    train_steps, train_values = load_tb_series(log_dir, TRAIN_VIOL)
    test_steps, test_values = load_tb_series(log_dir, TEST_VIOL)
    if len(train_steps):
        ax.plot(train_steps, train_values * 100, color=COLORS["blue_light"], lw=0.45, alpha=0.45, label="训练越限率（原始）")
        ax.plot(train_steps, moving_average(train_values * 100, 11), color=COLORS["teal"], lw=1.1, alpha=0.9, label="训练越限率（平滑）")
    if len(test_steps):
        ax.plot(test_steps, test_values * 100, "o-", color=COLORS["blue"], lw=1.7, ms=3.5, label="阶段测试越限率")
    ax.text(
        0.98,
        0.93,
        f"最优阶段测试：{batch_value:.2f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=COLORS["blue"],
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": COLORS["blue_light"], "lw": 0.7},
    )
    ax.set_title(panel_title, fontsize=9)
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("电压越限率（%）")
    ax.set_ylim(bottom=0)
    ax.grid(color="#E5E5E5", lw=0.55)


def plot_convergence(root: Path, evidence: dict, out_dir: Path) -> None:
    runs = [
        (
            root / "exp/q1_1000ep_case33/tensorboard/var_voltage_control-case33_3min_final-distributed-matd3-l1-cmp1000",
            "a  33 节点：1000 轮训练",
            evidence["best_stage_1000ep"]["case33"]["matd3"]["violation_pct"],
        ),
        (
            root / "exp/q1_1000ep_case141/tensorboard/var_voltage_control-case141_3min_final-distributed-matd3-l1-cmp1000",
            "b  141 节点：1000 轮训练",
            evidence["best_stage_1000ep"]["case141"]["matd3"]["violation_pct"],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))
    for ax, (path, title, batch_value) in zip(axes, runs):
        _convergence_panel(ax, path, title, batch_value)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.015), fontsize=6.5)
    fig.subplots_adjust(bottom=0.22, wspace=0.28)
    save_bundle(fig, out_dir, FIGURE_BASENAMES[3])


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.2f}") -> None:
    ymax = max((bar.get_height() for bar in bars), default=1.0)
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(ymax * 0.025, 0.08),
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=5.8,
        )


def plot_unified_comparison(evidence: dict, out_dir: Path) -> None:
    methods = ["matd3", "maddpg", "mappo", "facmaddpg"]
    labels = [METHOD_LABELS[method].replace(" (MATD3)", "") for method in methods]
    colors = [METHOD_COLORS[method] for method in methods]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1))

    for col, case in enumerate(("case33", "case141")):
        data = evidence["best_stage_1000ep"][case]
        violation = [data[method]["violation_pct"] for method in methods]
        controllable = [data[method]["controllable_pct"] for method in methods]
        baseline_v = data["uncontrolled"]["violation_pct"]
        baseline_c = data["uncontrolled"]["controllable_pct"]

        bars = axes[0, col].bar(np.arange(4), violation, color=colors, width=0.66)
        axes[0, col].axhline(baseline_v, color=COLORS["gray"], ls="--", lw=0.9, label=f"无控 {baseline_v:.2f}%")
        axes[0, col].set_ylabel("电压越限率（%）")
        axes[0, col].set_title(f"{'a' if col == 0 else 'b'}  {case}：1000 轮内最优阶段点")
        axes[0, col].set_xticks(np.arange(4), labels, rotation=18, ha="right")
        axes[0, col].grid(axis="y", color="#E5E5E5", lw=0.55)
        axes[0, col].legend(fontsize=6.5)
        _annotate_bars(axes[0, col], bars)

        bars = axes[1, col].bar(np.arange(4), controllable, color=colors, width=0.66)
        axes[1, col].axhline(baseline_c, color=COLORS["gray"], ls="--", lw=0.9, label=f"无控 {baseline_c:.1f}%")
        axes[1, col].set_ylabel("全网可控时段比例（%）")
        axes[1, col].set_xticks(np.arange(4), labels, rotation=18, ha="right")
        axes[1, col].set_ylim(0, 108)
        axes[1, col].grid(axis="y", color="#E5E5E5", lw=0.55)
        axes[1, col].legend(fontsize=6.5)
        _annotate_bars(axes[1, col], bars, "{:.1f}")

    fig.subplots_adjust(hspace=0.52, wspace=0.30)
    save_bundle(fig, out_dir, FIGURE_BASENAMES[4])


def _detect_algorithm(name: str) -> str | None:
    match = re.search(r"-distributed-(\w+)-l1-", name)
    return match.group(1) if match else None


def plot_training_curves(root: Path, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))
    for ax, case in zip(axes, ("case33", "case141")):
        tb_dir = root / f"exp/q1_1000ep_{case}/tensorboard"
        for method in ("matd3", "maddpg", "mappo", "facmaddpg"):
            candidates = [
                path for path in tb_dir.iterdir()
                if path.is_dir() and _detect_algorithm(path.name) == method
            ]
            if not candidates:
                continue
            steps, values = load_tb_series(candidates[0], TEST_VIOL)
            ax.plot(
                steps,
                values * 100,
                "o-",
                lw=1.35,
                ms=3.2,
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method],
            )
        ax.set_xlabel("训练轮次")
        ax.set_ylabel("阶段测试电压越限率（%）")
        ax.set_title(f"{'a' if case == 'case33' else 'b'}  {case}")
        ax.set_ylim(bottom=0)
        ax.grid(color="#E5E5E5", lw=0.55)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), fontsize=6.3)
    fig.subplots_adjust(bottom=0.22, wspace=0.28)
    save_bundle(fig, out_dir, FIGURE_BASENAMES[5])


def plot_inverter_capacity(out_dir: Path) -> None:
    """Pure flowchart for capacity-aware action mapping (eqs. 12–14).

    No P–Q geometry, capacity circle, or inductive/capacitive axis labels.
    Emphasises the structural mapping chain used by the Dec-POMDP controller.
    """
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, face, text, fontsize=7.5):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor=face,
                edgecolor=COLORS["gray"],
                linewidth=0.95,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=COLORS["black"],
            linespacing=1.35,
        )

    def arrow(y_from, y_to, x=5.35):
        ax.annotate(
            "",
            xy=(x, y_to),
            xytext=(x, y_from),
            arrowprops=dict(arrowstyle="-|>", lw=1.05, color=COLORS["black"]),
        )

    # main vertical pipeline (x starts at 1.6 to leave room for side note)
    box(
        1.6,
        8.35,
        7.5,
        1.25,
        "#f4f6f8",
        "输入：瞬时有功 $p_k^{PV}(t)$ 与逆变器视在容量 $s_k^{\\max}$",
        fontsize=8.0,
    )
    arrow(8.35, 7.55)
    box(
        1.6,
        6.35,
        7.5,
        1.2,
        "#e8f0fa",
        "式 (12) 计算物理可用无功上界\n"
        "$\\bar q_k(t)=\\sqrt{(s_k^{\\max})^2-(p_k^{PV}(t))^2}$",
    )
    arrow(6.35, 5.55)
    box(
        1.6,
        4.35,
        7.5,
        1.2,
        "#eaf2fb",
        "策略输出归一化动作 $a_k(t)\\in[-a^{\\max},a^{\\max}]$\n"
        "（33 / 141 节点：$a^{\\max}=0.8$ / $0.6$）",
    )
    arrow(4.35, 3.55)
    box(
        1.6,
        2.35,
        7.5,
        1.2,
        "#e8f5e9",
        "式 (13) 映射为无功指令\n"
        "$q_k^{PV}(t)=a_k(t)\\,\\bar q_k(t)$",
    )
    arrow(2.35, 1.55)
    box(
        1.6,
        0.25,
        7.5,
        1.3,
        "#fff8e7",
        "式 (14) 由构造自动满足：$(p_k^{PV})^2+(q_k^{PV})^2\\leq(s_k^{\\max})^2$\n"
        "无需额外投影或罚函数",
    )

    # side callout: high-PV shrinks reactive headroom
    box(
        0.15,
        6.45,
        1.25,
        2.95,
        "#fdecea",
        "高出力\n$\\Rightarrow$\n$\\bar q$\n缩小",
        fontsize=7.0,
    )
    ax.annotate(
        "",
        xy=(1.6, 7.0),
        xytext=(1.4, 7.0),
        arrowprops=dict(arrowstyle="-|>", lw=0.85, color=COLORS["red"]),
    )
    ax.text(
        5.35,
        9.88,
        "逆变器容量约束下的动作映射流程",
        ha="center",
        va="top",
        fontsize=8.4,
        color=COLORS["black"],
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02)
    save_bundle(fig, out_dir, FIGURE_BASENAMES[6])


def plot_risk_formation_path(out_dir: Path) -> None:
    """Mechanism flowchart: kappa → reverse flow → voltage rise → risk metrics.

    Pure logic diagram for Section II-A; no P–Q geometry and no algorithm blocks.
    """
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.4, 3.55))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, face, text, fontsize=7.2):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.05,rounding_size=0.12",
                facecolor=face,
                edgecolor=COLORS["gray"],
                linewidth=0.95,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=COLORS["black"],
            linespacing=1.3,
        )

    def harrow(x0, x1, y=3.55):
        ax.annotate(
            "",
            xy=(x1, y),
            xytext=(x0, y),
            arrowprops=dict(arrowstyle="-|>", lw=1.05, color=COLORS["black"]),
        )

    # main chain
    box(0.25, 2.85, 2.15, 1.4, "#f4f6f8",
        "光伏缩放\n$\\kappa\\uparrow$\n式 (3)", fontsize=7.4)
    harrow(2.4, 2.75)
    box(2.75, 2.85, 2.25, 1.4, "#e8f0fa",
        "反向潮流\n$P_{ij}<0$\n式 (4)", fontsize=7.4)
    harrow(5.0, 5.35)
    box(5.35, 2.85, 2.25, 1.4, "#eaf2fb",
        "末端电压抬升\n$v_j\\rightarrow v_{\\max}$\n式 (5)", fontsize=7.4)
    harrow(7.6, 7.95)
    box(7.95, 2.85, 3.7, 1.4, "#fff3e6",
        "时序风险升高\nVRate $\\uparrow$，CR $\\downarrow$\n"
        "（$D_v$ 未必同步恶化）", fontsize=7.2)

    # modulating conditions under the chain
    box(0.25, 0.35, 11.4, 1.85, "#fdecea",
        "条件调制（非充分条件）：末端光伏接入 · 高光伏与低负荷时段重叠 · "
        "高有功时 $\\bar q_k(t)$ 收缩\n"
        "因此 $\\kappa$ 与电压风险相关，但风险增幅不必在所有指标与区间保持线性；"
        "功率倒送亦不必然等价于越限。",
        fontsize=7.0)

    ax.annotate(
        "",
        xy=(6.0, 2.85),
        xytext=(6.0, 2.2),
        arrowprops=dict(arrowstyle="-|>", lw=0.85, color=COLORS["red"]),
    )
    ax.text(
        6.0,
        5.85,
        "高渗透光伏下的电压风险形成路径",
        ha="center",
        va="top",
        fontsize=8.6,
        color=COLORS["black"],
    )
    ax.text(
        6.0,
        5.35,
        "无控潮流机理（式 3–5）→ 工程风险指标；不含控制策略或算法结构",
        ha="center",
        va="top",
        fontsize=6.8,
        color=COLORS["gray"],
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)
    save_bundle(fig, out_dir, FIGURE_BASENAMES[7])


def generate_all(root: Path = ROOT, out_dir: Path = DEFAULT_OUT) -> None:
    apply_style()
    evidence_path = root / "exp/q1_paper/paper_evidence_manifest.json"
    if evidence_path.exists():
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    else:
        evidence = build_evidence_manifest(root)
    plot_framework(out_dir)
    plot_topologies(root, out_dir)
    plot_penetration_risk(evidence, out_dir)
    plot_convergence(root, evidence, out_dir)
    plot_unified_comparison(evidence, out_dir)
    plot_training_curves(root, out_dir)
    plot_inverter_capacity(out_dir)
    plot_risk_formation_path(out_dir)
    print(f"Generated {len(FIGURE_BASENAMES)} figures in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    generate_all(ROOT, args.out)


if __name__ == "__main__":
    main()
