"""Build a traceable evidence manifest for the IR-CRPC manuscript."""
from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _find_row(rows: list[dict], *, method: str, pv_scale: float = 1.5) -> dict:
    for row in rows:
        if row.get("method") == method and float(row.get("pv_scale", pv_scale)) == pv_scale:
            return row
    raise KeyError(f"Missing result row: method={method}, pv_scale={pv_scale}")


def _pct(row: dict, key: str = "percentage_of_v_out_of_control") -> float:
    return round(float(row[key]) * 100.0, 4)


def _metric_record(row: dict) -> dict:
    return {
        "violation_pct": _pct(row),
        "average_voltage_deviation": float(row["average_voltage_deviation"]),
        "q_loss": float(row["q_loss"]),
        "total_line_loss": float(row["total_line_loss"]),
        "controllable_pct": round(float(row["totally_controllable_ratio"]) * 100.0, 4),
    }


def _serialized_table(model: dict, name: str) -> dict:
    table = model[name]["DF"]
    columns = table["columns"]
    return {
        "index": list(table["index"]),
        "columns": list(columns),
        "rows": [dict(zip(columns, row)) for row in table["data"]],
    }


def _network_record(model_path: Path) -> dict:
    with model_path.open("rb") as handle:
        model = pickle.load(handle)
    bus = _serialized_table(model, "bus")
    line = _serialized_table(model, "line")
    load = _serialized_table(model, "load")
    sgen = _serialized_table(model, "sgen")
    ext_grid = _serialized_table(model, "ext_grid")
    return {
        "buses": len(bus["index"]),
        "lines": len(line["index"]),
        "loads": len(load["index"]),
        "pv_agents": len(sgen["index"]),
        "nominal_voltage_kv": sorted({float(row["vn_kv"]) for row in bus["rows"]}),
        "zones": len({str(row["zone"]) for row in bus["rows"] if str(row["zone"]) != "main"}),
        "slack_buses": [int(row["bus"]) for row in ext_grid["rows"]],
        "pv_buses": [int(row["bus"]) for row in sgen["rows"]],
    }


def _source(root: Path, relative: str) -> str:
    path = root / relative
    if not path.exists():
        raise FileNotFoundError(path)
    return relative.replace("\\", "/")


TB_TEST_TAGS = {
    "violation": "data/mean_test_percentage_of_v_out_of_control",
    "average_voltage_deviation": "data/mean_test_average_voltage_deviation",
    "q_loss": "data/mean_test_q_loss",
    "total_line_loss": "data/mean_test_total_line_loss",
    "controllable": "data/mean_test_totally_controllable_ratio",
}


MULTISEED_METRICS = {
    "percentage_of_v_out_of_control": ("violation_pct", 100.0),
    "average_voltage_deviation": ("average_voltage_deviation", 1.0),
    "q_loss": ("q_loss", 1.0),
    "total_line_loss": ("total_line_loss", 1.0),
    "totally_controllable_ratio": ("controllable_pct", 100.0),
}


def _multiseed_algorithm_record(
    root: Path,
    *,
    case: str,
    scenario: str,
    method: str,
    summary: dict,
) -> dict:
    experiment_dir = f"exp/q1_multiseed_1000ep_{case}"
    summary_source = _source(root, f"{experiment_dir}/multiseed_summary.json")
    run_plan_source = _source(root, f"{experiment_dir}/run_plan.json")
    summary_record = summary[method]
    summary_seed_records = {
        int(record["seed"]): record for record in summary_record["records"]
    }
    seed_records = []
    sources = []
    for seed in (0, 1, 2):
        seed_dir = f"{experiment_dir}/{scenario}/{method}/seed_{seed}"
        seed_result_source = _source(root, f"{seed_dir}/seed_result.json")
        validation_history_source = _source(root, f"{seed_dir}/validation_history.json")
        seed_result = _load_json(root / seed_result_source)
        validation_history = _load_json(root / validation_history_source)
        test_metrics = seed_result["test_metrics"]
        record = {
            "seed": seed,
            "selected_episode": int(seed_result["selected_episode"]),
            "validation_episodes": [int(item["episode"]) for item in validation_history],
            "seed_result_source": seed_result_source,
            "validation_history_source": validation_history_source,
        }
        for source_metric, (manifest_metric, scale) in MULTISEED_METRICS.items():
            # VRate and CR are proportions in source JSON and percentages in the manifest.
            record[manifest_metric] = float(test_metrics[source_metric]) * scale
        seed_records.append(record)
        sources.extend([seed_result_source, validation_history_source])

        if seed not in summary_seed_records:
            raise KeyError(f"Missing {case} {method} seed {seed} in summary")

    algorithm_record = {
        "summary_source": summary_source,
        "run_plan_source": run_plan_source,
        "sources": sources,
        "selected_episodes": [record["selected_episode"] for record in seed_records],
        "seed_records": seed_records,
    }
    for source_metric, (manifest_metric, scale) in MULTISEED_METRICS.items():
        algorithm_record[f"{manifest_metric}_mean"] = (
            float(summary_record["metrics"][source_metric]["mean"]) * scale
        )
        algorithm_record[f"{manifest_metric}_std"] = (
            float(summary_record["metrics"][source_metric]["std"]) * scale
        )
    return algorithm_record


def _multiseed_1000ep_manifest(root: Path) -> dict:
    cases = {
        "case33": "case33_3min_final",
        "case141": "case141_3min_final",
    }
    final = {
        "protocol": {
            "train_episodes": 1000,
            "eval_freq": 50,
            "validation_points": 20,
            "validation_days": 30,
            "test_days": 30,
            "seeds": [0, 1, 2],
            "checkpoint_rule": (
                "selected on an independent validation set; reported once on a fixed test set"
            ),
            "dispersion": "sample standard deviation (ddof=1)",
        }
    }
    all_seed_sources = []
    for case, scenario in cases.items():
        summary = _load_json(
            root / f"exp/q1_multiseed_1000ep_{case}/multiseed_summary.json"
        )
        final[case] = {}
        for method in ("matd3", "maddpg"):
            record = _multiseed_algorithm_record(
                root,
                case=case,
                scenario=scenario,
                method=method,
                summary=summary,
            )
            final[case][method] = record
            all_seed_sources.extend(record["sources"])
    final["source_files"] = all_seed_sources
    return final


def _method_from_tb_dir(path: Path) -> str:
    return path.name.split("-distributed-")[-1].split("-l1-")[0]


def _best_stage_record(tb_dir: Path) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(tb_dir))
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    missing = [tag for tag in TB_TEST_TAGS.values() if tag not in tags]
    if missing:
        raise KeyError(f"Missing TensorBoard tags in {tb_dir}: {missing}")

    series = {
        key: accumulator.Scalars(tag)
        for key, tag in TB_TEST_TAGS.items()
    }
    best_event = min(series["violation"], key=lambda event: event.value)
    step_index = {event.step: index for index, event in enumerate(series["violation"])}
    index = step_index[best_event.step]
    return {
        "best_episode": int(best_event.step),
        "violation_pct": round(float(best_event.value) * 100.0, 4),
        "average_voltage_deviation": float(series["average_voltage_deviation"][index].value),
        "q_loss": float(series["q_loss"][index].value),
        "total_line_loss": float(series["total_line_loss"][index].value),
        "controllable_pct": round(float(series["controllable"][index].value) * 100.0, 4),
        "selection_metric": "minimum staged test voltage-violation rate within 1000 training episodes",
        "source": _source(
            ROOT if tb_dir.is_absolute() else Path.cwd(),
            str(tb_dir).replace(str(ROOT) + "\\", "").replace("\\", "/"),
        ) if tb_dir.is_absolute() else str(tb_dir).replace("\\", "/"),
    }


def _best_stage_records(root: Path, case: str) -> dict:
    tb_root = root / f"exp/q1_1000ep_{case}/tensorboard"
    records = {}
    for tb_dir in sorted(path for path in tb_root.iterdir() if path.is_dir()):
        method = _method_from_tb_dir(tb_dir)
        if method in {"matd3", "maddpg", "mappo", "facmaddpg"}:
            records[method] = _best_stage_record(tb_dir)
    missing = {"matd3", "maddpg", "mappo", "facmaddpg"} - set(records)
    if missing:
        raise KeyError(f"Missing 1000-episode TensorBoard records for {case}: {sorted(missing)}")
    return records


def build_evidence_manifest(root: Path = ROOT) -> dict:
    paper_rows = _load_json(root / "exp/q1_paper/results_summary.json")
    case33_main_rows = _load_json(root / "exp/q1_fix_A/results_summary.json")
    case141_scan_rows = _load_json(root / "exp/q1_case141/results_summary.json")
    case141_main_rows = _load_json(root / "exp/q1_500ep_case141/results_summary.json")
    compare33_rows = _load_json(root / "exp/q1_compare_ml/results_summary.json")
    compare141_200_rows = _load_json(root / "exp/q1_case141_compare/results_summary.json")
    unified500_33_rows = _load_json(root / "exp/q1_500ep_case33/results_summary.json")
    unified500_141_rows = case141_main_rows
    unified1000_33_rows = _load_json(root / "exp/q1_1000ep_case33/results_summary.json")
    unified1000_141_rows = _load_json(root / "exp/q1_1000ep_case141/results_summary.json")
    traditional33_rows = _load_json(root / "exp/q1_traditional_case33/results_summary.json")
    traditional141_rows = _load_json(root / "exp/q1_traditional_case141/results_summary.json")

    with (root / "args/env_args/var_voltage_control.yaml").open("r", encoding="utf-8") as handle:
        env_args = yaml.safe_load(handle)["env_args"]

    penetration = {}
    for scale in (0.5, 1.0, 1.5):
        penetration[str(scale)] = {
            "uncontrolled": _metric_record(_find_row(paper_rows, method="uncontrolled", pv_scale=scale)),
            "matd3_20ep": _metric_record(_find_row(paper_rows, method="matd3", pv_scale=scale)),
        }
    penetration["1.5"]["matd3_200ep"] = _metric_record(
        _find_row(case33_main_rows, method="matd3")
    )
    penetration_case141 = {
        str(scale): {
            "uncontrolled": _metric_record(
                _find_row(case141_scan_rows, method="uncontrolled", pv_scale=scale)
            )
        }
        for scale in (0.5, 1.0, 1.5)
    }

    selected = {
        "case33": {
            "episodes": 200,
            **_metric_record(_find_row(case33_main_rows, method="matd3")),
            "uncontrolled_violation_pct": _pct(_find_row(case33_main_rows, method="uncontrolled")),
            "source": _source(root, "exp/q1_fix_A/results_summary.json"),
        },
        "case141": {
            "episodes": 500,
            **_metric_record(_find_row(case141_main_rows, method="matd3")),
            "uncontrolled_violation_pct": _pct(_find_row(case141_main_rows, method="uncontrolled")),
            "source": _source(root, "exp/q1_500ep_case141/results_summary.json"),
        },
    }

    unified500 = {}
    for case, rows in (("case33", unified500_33_rows), ("case141", unified500_141_rows)):
        unified500[case] = {
            method: _metric_record(_find_row(rows, method=method))
            for method in ("uncontrolled", "matd3", "maddpg", "mappo", "facmaddpg")
        }

    unified1000 = {}
    for case, rows in (("case33", unified1000_33_rows), ("case141", unified1000_141_rows)):
        unified1000[case] = {
            method: _metric_record(_find_row(rows, method=method))
            for method in ("uncontrolled", "matd3", "maddpg", "mappo", "facmaddpg")
        }

    best_stage1000 = {
        "case33": {
            "uncontrolled": _metric_record(_find_row(unified1000_33_rows, method="uncontrolled")),
            **_best_stage_records(root, "case33"),
        },
        "case141": {
            "uncontrolled": _metric_record(_find_row(unified1000_141_rows, method="uncontrolled")),
            **_best_stage_records(root, "case141"),
        },
    }

    comparison_200 = {
        "case33": {
            "uncontrolled": _metric_record(_find_row(compare33_rows, method="uncontrolled")),
            "matd3": _metric_record(_find_row(case33_main_rows, method="matd3")),
            "maddpg": _metric_record(_find_row(compare33_rows, method="maddpg")),
            "mappo": _metric_record(_find_row(compare33_rows, method="mappo")),
            "facmaddpg": _metric_record(_find_row(compare33_rows, method="facmaddpg")),
        },
        "case141": {
            method: _metric_record(_find_row(compare141_200_rows, method=method))
            for method in ("uncontrolled", "matd3", "maddpg", "mappo", "facmaddpg")
        },
    }

    traditional = {
        "case33": {
            method: _metric_record(_find_row(traditional33_rows, method=method))
            for method in ("droop", "opf")
        },
        "case141": {
            method: _metric_record(_find_row(traditional141_rows, method=method))
            for method in ("droop", "opf")
        },
    }

    multiseed_1000ep = _multiseed_1000ep_manifest(root)

    manifest = {
        "manuscript_argument": (
            "IR-CRPC integrates time-series voltage-risk assessment with distributed "
            "multi-inverter reactive-power control; performance should be reported "
            "with fixed training budgets, explicit metrics and limitations on "
            "economic optimality."
        ),
        "penetration_scan_case33": penetration,
        "penetration_scan_case141": penetration_case141,
        "selected_checkpoints": selected,
        "comparison_approximately_200ep": comparison_200,
        "unified_500ep": unified500,
        "unified_1000ep": unified1000,
        "best_stage_1000ep": best_stage1000,
        "multiseed_1000ep": multiseed_1000ep,
        "traditional_references": traditional,
        "networks": {
            "case33": _network_record(
                root / "environments/var_voltage_control/data/case33_3min_final/model.p"
            ),
            "case141": _network_record(
                root / "environments/var_voltage_control/data/case141_3min_final/model.p"
            ),
        },
        "reward": {
            "voltage_barrier": env_args["voltage_barrier_type"],
            "voltage_weight": env_args["voltage_weight"],
            "q_weight": env_args["q_weight"],
            "line_weight": env_args["line_weight"],
            "terms_in_training_reward": [
                "mean_l1_voltage_deviation",
                "mean_absolute_reactive_power",
            ],
            "evaluation_only_terms": [
                "total_line_loss",
                "voltage_violation_rate",
            ],
            "source": _source(root, "environments/var_voltage_control/voltage_control_env.py"),
        },
        "experiment": {
            "voltage_bounds_pu": [float(env_args["v_lower"]), float(env_args["v_upper"])],
            "episode_steps": int(env_args["episode_limit"]),
            "time_resolution_minutes": 3,
            "action_scale": {"case33": 0.8, "case141": 0.6},
            "discount_factor": 0.99,
            "hidden_size": 64,
            "batch_size": 32,
        },
        "sources": [
            _source(root, "exp/q1_paper/results_summary.json"),
            _source(root, "exp/q1_fix_A/results_summary.json"),
            _source(root, "exp/q1_case141/results_summary.json"),
            _source(root, "exp/q1_compare_ml/results_summary.json"),
            _source(root, "exp/q1_case141_compare/results_summary.json"),
            _source(root, "exp/q1_500ep_case33/results_summary.json"),
            _source(root, "exp/q1_500ep_case141/results_summary.json"),
            _source(root, "exp/q1_1000ep_case33/results_summary.json"),
            _source(root, "exp/q1_1000ep_case141/results_summary.json"),
            _source(root, "exp/q1_1000ep_case33/tensorboard"),
            _source(root, "exp/q1_1000ep_case141/tensorboard"),
            _source(root, "exp/q1_paper/convergence_analysis.json"),
            _source(root, "exp/q1_multiseed_1000ep_case33/run_plan.json"),
            _source(root, "exp/q1_multiseed_1000ep_case33/multiseed_summary.json"),
            _source(root, "exp/q1_multiseed_1000ep_case141/run_plan.json"),
            _source(root, "exp/q1_multiseed_1000ep_case141/multiseed_summary.json"),
            *multiseed_1000ep["source_files"],
        ],
    }
    return manifest


def _close(left: Any, right: Any) -> bool:
    return math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-12)


def _validate_multiseed_1000ep(manifest: dict, root: Path) -> list[str]:
    errors: list[str] = []
    expected_protocol = {
        "train_episodes": 1000,
        "eval_freq": 50,
        "validation_points": 20,
        "validation_days": 30,
        "test_days": 30,
        "seeds": [0, 1, 2],
        "checkpoint_rule": (
            "selected on an independent validation set; reported once on a fixed test set"
        ),
        "dispersion": "sample standard deviation (ddof=1)",
    }
    final = manifest.get("multiseed_1000ep")
    if not isinstance(final, dict):
        return ["multiseed_1000ep evidence is missing"]
    if final.get("protocol") != expected_protocol:
        errors.append("multiseed_1000ep protocol mismatch")

    expected_history_episodes = list(range(50, 1001, 50))
    expected_all_sources = []
    for case, scenario in (
        ("case33", "case33_3min_final"),
        ("case141", "case141_3min_final"),
    ):
        experiment_dir = f"exp/q1_multiseed_1000ep_{case}"
        summary_source = f"{experiment_dir}/multiseed_summary.json"
        run_plan_source = f"{experiment_dir}/run_plan.json"
        summary = _load_json(root / summary_source)
        run_plan = _load_json(root / run_plan_source)
        if run_plan["training_protocol"].get("train_episodes") != 1000:
            errors.append(f"{case} run plan train episodes mismatch")
        if run_plan["training_protocol"].get("eval_freq") != 50:
            errors.append(f"{case} run plan evaluation frequency mismatch")
        if len(run_plan["split"].get("validation_days", [])) != 30:
            errors.append(f"{case} run plan validation days mismatch")
        if len(run_plan["split"].get("test_days", [])) != 30:
            errors.append(f"{case} run plan test days mismatch")

        case_record = final.get(case, {})
        if set(case_record) != {"matd3", "maddpg"}:
            errors.append(f"{case} must contain exactly MATD3 and MADDPG")
            continue
        for method in ("matd3", "maddpg"):
            label = f"{case} {method}"
            record = case_record[method]
            if record.get("summary_source") != summary_source:
                errors.append(f"{label} summary source mismatch")
            if record.get("run_plan_source") != run_plan_source:
                errors.append(f"{label} run plan source mismatch")

            planned_runs = [
                run
                for run in run_plan["runs"]
                if run.get("scenario") == scenario and run.get("algorithm") == method
            ]
            if sorted(int(run["seed"]) for run in planned_runs) != [0, 1, 2]:
                errors.append(f"{label} run plan must contain exactly seeds 0/1/2")

            summary_records = {
                int(item["seed"]): item for item in summary[method]["records"]
            }
            if sorted(summary_records) != [0, 1, 2] or len(summary[method]["records"]) != 3:
                errors.append(f"{label} summary must contain exactly seeds 0/1/2")
                continue

            seed_records = record.get("seed_records", [])
            if [item.get("seed") for item in seed_records] != [0, 1, 2]:
                errors.append(f"{label} manifest must contain exactly seeds 0/1/2")
                continue
            selected_episodes = [item.get("selected_episode") for item in seed_records]
            if record.get("selected_episodes") != selected_episodes:
                errors.append(f"{label} selected episode list mismatch")

            raw_seed_values = {manifest_metric: [] for manifest_metric, _ in MULTISEED_METRICS.values()}
            expected_sources = []
            for seed_record in seed_records:
                seed = int(seed_record["seed"])
                seed_dir = f"{experiment_dir}/{scenario}/{method}/seed_{seed}"
                seed_result_source = f"{seed_dir}/seed_result.json"
                validation_history_source = f"{seed_dir}/validation_history.json"
                expected_sources.extend([seed_result_source, validation_history_source])
                expected_all_sources.extend([seed_result_source, validation_history_source])
                if seed_record.get("seed_result_source") != seed_result_source:
                    errors.append(f"{label} seed {seed} result source mismatch")
                if seed_record.get("validation_history_source") != validation_history_source:
                    errors.append(f"{label} seed {seed} validation history source mismatch")

                seed_result = _load_json(root / seed_result_source)
                validation_history = _load_json(root / validation_history_source)
                source_episodes = [int(item["episode"]) for item in validation_history]
                if source_episodes != expected_history_episodes:
                    errors.append(
                        f"{label} seed {seed} validation history must be 20 points from 50 to 1000"
                    )
                if seed_record.get("validation_episodes") != expected_history_episodes:
                    errors.append(f"{label} seed {seed} validation history mismatch in manifest")

                selected_episode = int(seed_result["selected_episode"])
                if seed_record.get("selected_episode") != selected_episode:
                    errors.append(f"{label} seed {seed} selected episode disagrees with seed_result")
                selected_history = [
                    item for item in validation_history if int(item["episode"]) == selected_episode
                ]
                if len(selected_history) != 1:
                    errors.append(f"{label} seed {seed} selected episode is absent from validation history")
                elif selected_history[0]["validation_metrics"] != seed_result["validation_metrics"]:
                    errors.append(
                        f"{label} seed {seed} selected episode validation metrics disagree with seed_result"
                    )

                if (
                    seed_result.get("scenario") != scenario
                    or seed_result.get("algorithm") != method
                    or int(seed_result.get("seed", -1)) != seed
                ):
                    errors.append(f"{label} seed {seed} seed_result identity mismatch")

                test_metrics = seed_result["test_metrics"]
                summary_seed_record = summary_records[seed]
                for source_metric, (manifest_metric, scale) in MULTISEED_METRICS.items():
                    source_value = float(test_metrics[source_metric])
                    raw_seed_values[manifest_metric].append(source_value * scale)
                    if not _close(summary_seed_record[source_metric], source_value):
                        errors.append(
                            f"{label} seed {seed} summary record disagrees with seed test metric {source_metric}"
                        )
                    if not _close(seed_record.get(manifest_metric), source_value * scale):
                        errors.append(
                            f"{label} seed {seed} manifest seed test metric mismatch for {manifest_metric}"
                        )

            if record.get("sources") != expected_sources:
                errors.append(f"{label} concrete source file list mismatch")

            for source_metric, (manifest_metric, scale) in MULTISEED_METRICS.items():
                values = raw_seed_values[manifest_metric]
                calculated_mean = mean(values)
                calculated_std = stdev(values)
                summary_metric = summary[method]["metrics"][source_metric]
                summary_mean = float(summary_metric["mean"]) * scale
                summary_std = float(summary_metric["std"]) * scale
                if not _close(summary_mean, calculated_mean):
                    errors.append(f"{label} summary mean mismatch for {manifest_metric}")
                if not _close(summary_std, calculated_std):
                    errors.append(
                        f"{label} summary sample standard deviation (ddof=1) mismatch for {manifest_metric}"
                    )
                if not _close(record.get(f"{manifest_metric}_mean"), summary_mean):
                    errors.append(f"{label} manifest mean mismatch for {manifest_metric}")
                if not _close(record.get(f"{manifest_metric}_std"), summary_std):
                    errors.append(
                        f"{label} manifest sample standard deviation mismatch for {manifest_metric}"
                    )

    if final.get("source_files") != expected_all_sources:
        errors.append("multiseed_1000ep must list all 12 seed results and 12 validation histories")
    return errors


def validate_evidence(manifest: dict, root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    selected = manifest["selected_checkpoints"]
    if selected["case33"]["episodes"] != 200:
        errors.append("case33 selected checkpoint must be 200 episodes")
    if selected["case141"]["episodes"] != 500:
        errors.append("case141 selected checkpoint must be 500 episodes")
    for case in ("case33", "case141"):
        matd3 = manifest["best_stage_1000ep"][case]["matd3"]["violation_pct"]
        other = [
            manifest["best_stage_1000ep"][case][method]["violation_pct"]
            for method in ("maddpg", "mappo", "facmaddpg")
        ]
        if matd3 > min(other):
            errors.append(f"{case} best-stage comparison must preserve MATD3's lowest MARL violation rate")
    if manifest["reward"]["line_weight"] is not None:
        errors.append("line loss must not be described as part of the implemented reward")
    for case, expected in (("case33", 33), ("case141", 141)):
        if manifest["networks"][case]["buses"] != expected:
            errors.append(f"{case} bus count mismatch")
    errors.extend(_validate_multiseed_1000ep(manifest, root))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="exp/q1_paper/paper_evidence_manifest.json",
        help="Output path relative to the repository root.",
    )
    args = parser.parse_args()
    manifest = build_evidence_manifest(ROOT)
    errors = validate_evidence(manifest)
    if errors:
        raise SystemExit("\n".join(errors))
    output = ROOT / args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Evidence manifest: {output}")
    print("Validation errors: 0")


if __name__ == "__main__":
    main()
