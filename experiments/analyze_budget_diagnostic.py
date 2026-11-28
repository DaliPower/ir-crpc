"""Analyze an isolated 2000-episode training-budget diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

from experiments.risk_aware_protocol import select_best_checkpoint, validation_rank


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_EPISODES = list(range(50, 2001, 50))
CANONICAL_ORIGINAL_HISTORY = (
    ROOT
    / "exp"
    / "q1_multiseed_1000ep_case141"
    / "case141_3min_final"
    / "mappo"
    / "seed_1"
    / "validation_history.json"
)
CANONICAL_DIAGNOSTIC_ROOT = ROOT / "exp" / "q1_budget_diagnostic_2000ep_case141"
CANONICAL_DIAGNOSTIC_HISTORY = (
    CANONICAL_DIAGNOSTIC_ROOT
    / "case141_3min_final"
    / "mappo"
    / "seed_1"
    / "validation_history.json"
)
CANONICAL_DIAGNOSTIC_OUTPUT = CANONICAL_DIAGNOSTIC_ROOT / "diagnostic"


def _validate_history(records: Sequence[dict[str, Any]], *, expected: list[int]) -> None:
    episodes = [int(record["episode"]) for record in records]
    if episodes != expected:
        raise ValueError(f"validation episodes must be exactly {expected}")


def analyze_budget_diagnostic(
    original_history: Sequence[dict[str, Any]],
    diagnostic_history: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare lexicographic validation bests before and after episode 1000."""
    _validate_history(original_history, expected=REQUIRED_EPISODES[:20])
    _validate_history(diagnostic_history, expected=REQUIRED_EPISODES)
    diagnostic_pre_records = list(diagnostic_history[:20])
    pre_best = select_best_checkpoint(diagnostic_pre_records)
    post_records = list(diagnostic_history[20:])
    post_best = select_best_checkpoint(post_records)
    differing_episodes = [
        int(diagnostic_record["episode"])
        for original_record, diagnostic_record in zip(
            original_history, diagnostic_pre_records
        )
        if (
            int(original_record["episode"]) != int(diagnostic_record["episode"])
            or original_record["validation_metrics"]
            != diagnostic_record["validation_metrics"]
        )
    ]
    outcome = (
        "post_budget_improvement"
        if validation_rank(post_best["validation_metrics"], int(post_best["episode"]))
        < validation_rank(pre_best["validation_metrics"], int(pre_best["episode"]))
        else "no_post_budget_improvement"
    )
    return {
        "outcome": outcome,
        "pre_1000_best": pre_best,
        "post_1000_best": post_best,
        "validation_episodes": REQUIRED_EPISODES,
        "original_comparison": {
            "identical": not differing_episodes,
            "matching_records": 20 - len(differing_episodes),
            "differing_records": len(differing_episodes),
            "differing_episodes": differing_episodes,
        },
    }


def _read_history(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"validation history must be a JSON list: {path}")
    return payload


def validate_diagnostic_paths(
    original_history_path: Path,
    diagnostic_history_path: Path,
    output_dir: Path,
) -> None:
    actual = tuple(
        path.resolve()
        for path in (original_history_path, diagnostic_history_path, output_dir)
    )
    expected = tuple(
        path.resolve()
        for path in (
            CANONICAL_ORIGINAL_HISTORY,
            CANONICAL_DIAGNOSTIC_HISTORY,
            CANONICAL_DIAGNOSTIC_OUTPUT,
        )
    )
    if actual != expected:
        raise ValueError(
            "budget analyzer requires canonical original history, diagnostic "
            "history, and output=exp/q1_budget_diagnostic_2000ep_case141/diagnostic"
        )


def write_diagnostic(
    original_history_path: Path,
    diagnostic_history_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Write only new diagnostic artifacts; source validation histories remain read-only."""
    validate_diagnostic_paths(
        original_history_path, diagnostic_history_path, output_dir
    )
    result = analyze_budget_diagnostic(
        _read_history(original_history_path), _read_history(diagnostic_history_path)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result["sources"] = {
        "original_validation_history": str(original_history_path).replace("\\", "/"),
        "diagnostic_validation_history": str(diagnostic_history_path).replace("\\", "/"),
    }
    (output_dir / "budget_diagnostic.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fieldnames = [
        "episode",
        "phase",
        "percentage_of_v_out_of_control",
        "average_voltage_deviation",
        "q_loss",
    ]
    with (output_dir / "budget_diagnostic_plot_source.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in _read_history(diagnostic_history_path):
            metrics = record["validation_metrics"]
            writer.writerow(
                {
                    "episode": int(record["episode"]),
                    "phase": "pre_1000" if int(record["episode"]) <= 1000 else "post_1000",
                    **{key: metrics[key] for key in fieldnames[2:]},
                }
            )
    with (output_dir / "budget_diagnostic.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["outcome", "pre_1000_episode", "post_1000_episode"])
        writer.writeheader()
        writer.writerow(
            {
                "outcome": result["outcome"],
                "pre_1000_episode": result["pre_1000_best"]["episode"],
                "post_1000_episode": result["post_1000_best"]["episode"],
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-history", type=Path, required=True)
    parser.add_argument("--diagnostic-history", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = write_diagnostic(args.original_history, args.diagnostic_history, args.output_dir)
    print(result["outcome"])


if __name__ == "__main__":
    main()
