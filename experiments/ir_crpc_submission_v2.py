"""Deterministic experiment registry for the IR-CRPC submission study.

This module deliberately contains no training or power-flow imports.  It freezes the
formal run matrix and validates its output boundary before a later dispatcher is
allowed to execute it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAL_OUTPUT_RELATIVE = Path("exp") / "q1_submission_v2_strict"
SYSTEMS = ("case33_3min_final", "case141_3min_final")
SEEDS = (0, 1, 2)
ACTION_SCALES = {
    "case33_3min_final": 0.8,
    "case141_3min_final": 0.6,
}
REWARD_WEIGHTS = {
    "voltage": 1.0,
    "violation": 0.0,
    "reactive_power": 0.1,
    "line_loss": None,
}
ENVIRONMENT_FIXED_SETTINGS = {
    "voltage_weight": 1.0,
    "violation_weight": 0.0,
    "q_weight": 0.1,
    "line_weight": None,
    "action_bias": 0.0,
}
DATA_SPLIT = {
    "training_start_day": 0,
    "training_stop_day_exclusive": 999,
    "guard_day": 999,
    "validation_start_day": 1000,
    "validation_days": 30,
    "test_start_day": 1030,
    "test_days": 30,
    "unused_start_day": 1060,
}
FIXED_TEST_FILES = (
    "fixed_test_step_metrics.csv",
    "fixed_test_daily_metrics.csv",
    "fixed_test_node_voltages.npz",
    "fixed_test_trajectory_schema.json",
    "fixed_test_summary.json",
)
CONFIGURATION_RELATIVE_PATHS = (
    "args/default.yaml",
    "args/env_args/var_voltage_control.yaml",
    "args/alg_args/matd3.yaml",
    "args/alg_args/maddpg.yaml",
    "args/alg_args/mappo.yaml",
    "args/alg_args/facmaddpg.yaml",
)
DATASET_FILE_NAMES = (
    "model.p",
    "pv_active.csv",
    "load_active.csv",
    "load_reactive.csv",
)
RUNTIME_RELATIVE_PATHS = (
    "experiments/ir_crpc_submission_v2.py",
    "experiments/run_risk_aware_multiseed.py",
    "experiments/fixed_test_protocol.py",
    "experiments/risk_aware_checkpointing.py",
    "experiments/submission_provenance.py",
    "environments/var_voltage_control/voltage_control_env.py",
    "experiments/run_q1_fixed_test_traditional_baselines.py",
    "experiments/traditional_action_limits.py",
)


@dataclass(frozen=True)
class ExperimentVariant:
    variant_id: str
    solver: str
    train_pv_scale: float
    evaluation_pv_scale: float
    action_mapping: str
    evaluate_terminal: bool = False


def submission_variants() -> tuple[ExperimentVariant, ...]:
    """Return the six pre-registered variants in their canonical order."""
    return (
        ExperimentVariant(
            "full_matd3", "matd3", 1.5, 1.5, "capacity_adaptive", True
        ),
        ExperimentVariant(
            "nominal_train_matd3",
            "matd3",
            1.0,
            1.5,
            "capacity_adaptive",
        ),
        ExperimentVariant(
            "static_projected_matd3",
            "matd3",
            1.5,
            1.5,
            "static_projected",
        ),
        ExperimentVariant(
            "full_maddpg", "maddpg", 1.5, 1.5, "capacity_adaptive"
        ),
        ExperimentVariant(
            "full_mappo", "mappo", 1.5, 1.5, "capacity_adaptive"
        ),
        ExperimentVariant(
            "full_facmaddpg", "facmaddpg", 1.5, 1.5, "capacity_adaptive"
        ),
    )


def _evaluation_configuration(
    variant: ExperimentVariant, *, start_day: int, action_scale: float
) -> dict[str, Any]:
    return {
        **ENVIRONMENT_FIXED_SETTINGS,
        "pv_scale": variant.evaluation_pv_scale,
        "action_mapping": variant.action_mapping,
        "action_scale": action_scale,
        "start_day": start_day,
        "days": 30,
        "episode_points": 240,
        "start_hour": 6,
        "start_minute": 0,
        "reset_action": False,
        "add_noise": False,
    }


def _expected_artifacts(evaluate_terminal: bool) -> dict[str, str | None]:
    return {
        "best_checkpoint": "best_model.pt",
        "final_checkpoint": "final_model.pt",
        "validation_history": "validation_history.json",
        "best_result": "seed_result_best.json",
        "final_result": "seed_result_final.json",
        "provenance": "provenance.json",
        "best_fixed_test": "test_best/fixed_test_summary.json",
        "final_fixed_test": (
            "test_final/fixed_test_summary.json" if evaluate_terminal else None
        ),
        "completion_manifest": "completion_manifest.json",
    }


def build_submission_runs(output_root: str | Path) -> list[dict[str, Any]]:
    """Bind the registered variants to two systems and three learning seeds."""
    root = Path(output_root).resolve()
    runs: list[dict[str, Any]] = []
    for variant in submission_variants():
        for scenario in SYSTEMS:
            for seed in SEEDS:
                run_id = f"{variant.variant_id}__{scenario}__seed{seed}"
                runs.append(
                    {
                        "run_id": run_id,
                        "variant_id": variant.variant_id,
                        "solver": variant.solver,
                        "scenario": scenario,
                        "seed": seed,
                        "train_pv_scale": variant.train_pv_scale,
                        "evaluation_pv_scale": variant.evaluation_pv_scale,
                        "action_mapping": variant.action_mapping,
                        "action_scale": ACTION_SCALES[scenario],
                        "evaluate_terminal": variant.evaluate_terminal,
                        "output_dir": str(
                            root / variant.variant_id / scenario / f"seed_{seed}"
                        ),
                        "data_split": dict(DATA_SPLIT),
                        "training": {
                            **ENVIRONMENT_FIXED_SETTINGS,
                            "pv_scale": variant.train_pv_scale,
                            "action_mapping": variant.action_mapping,
                            "action_scale": ACTION_SCALES[scenario],
                            "episodes": 1000,
                            "eval_frequency": 50,
                            "episode_points": 240,
                            "start_hour": 6,
                            "start_minute": 0,
                            "reset_action": False,
                            "add_noise": True,
                            "reward_weights": dict(REWARD_WEIGHTS),
                        },
                        "validation": _evaluation_configuration(
                            variant,
                            start_day=1000,
                            action_scale=ACTION_SCALES[scenario],
                        ),
                        "test": _evaluation_configuration(
                            variant,
                            start_day=1030,
                            action_scale=ACTION_SCALES[scenario],
                        ),
                        "expected_artifacts": _expected_artifacts(
                            variant.evaluate_terminal
                        ),
                    }
                )
    return runs


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def build_submission_plan(output_root: str | Path) -> dict[str, Any]:
    """Build a location-independent plan and attach its deterministic SHA-256."""
    root = Path(output_root).resolve()
    canonical_runs: list[dict[str, Any]] = []
    for run in build_submission_runs(root):
        canonical_run = dict(run)
        canonical_run["output_dir"] = (
            Path(run["output_dir"]).relative_to(root).as_posix()
        )
        canonical_runs.append(canonical_run)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "formal_output_root": FORMAL_OUTPUT_RELATIVE.as_posix(),
        "training_run_count": len(canonical_runs),
        "terminal_evaluation_run_count": sum(
            bool(run["evaluate_terminal"]) for run in canonical_runs
        ),
        "variants": [asdict(variant) for variant in submission_variants()],
        "runs": canonical_runs,
    }
    return {
        **payload,
        "plan_sha256": hashlib.sha256(_canonical_json_bytes(payload)).hexdigest(),
    }


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def validate_formal_output_root(
    output_root: str | Path, *, repo_root: str | Path = REPO_ROOT
) -> Path:
    """Validate the exact formal output boundary without creating anything."""
    repository = Path(repo_root).resolve()
    candidate = Path(output_root).resolve()
    experiment_root = (repository / "exp").resolve()
    exact_root = (repository / FORMAL_OUTPUT_RELATIVE).resolve()

    if "论文手动修改包_20260813" in candidate.parts:
        raise ValueError("formal output must not be inside the manual-edit package")
    if not _is_relative_to(candidate, experiment_root):
        raise ValueError("formal output must be inside the repository exp directory")
    if not _is_relative_to(experiment_root, repository):
        raise ValueError(
            "physical repository exp directory resolves outside the repository"
        )
    if not _is_relative_to(candidate, repository):
        raise ValueError("physical formal output resolves outside the repository")
    if candidate != exact_root:
        raise ValueError(
            "formal execution requires the exact exp/q1_submission_v2_strict root"
        )
    return candidate


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError(f"missing or invalid {label}: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"invalid {label}: {path}")
    return value


def _validated_plan_payload(
    plan: dict[str, Any], *, label: str
) -> tuple[dict[str, Any], str]:
    if not isinstance(plan, dict):
        raise ValueError(f"{label} must be a JSON object")
    claimed_hash = plan.get("plan_sha256")
    if not isinstance(claimed_hash, str):
        raise ValueError(f"{label} has no plan hash")
    payload = {key: value for key, value in plan.items() if key != "plan_sha256"}
    actual_hash = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    if claimed_hash != actual_hash:
        raise ValueError(
            f"{label} hash does not match its complete canonical content"
        )
    return payload, claimed_hash


def _required_completion_artifacts(
    run: dict[str, Any], *, strict_v2: bool = False
) -> tuple[str, ...]:
    required = [
        "best_model.pt",
        "final_model.pt",
        "provenance.json",
        *(f"test_best/{name}" for name in FIXED_TEST_FILES),
    ]
    if strict_v2:
        required[2:2] = [
            "validation_history.json",
            "seed_result_best.json",
            "seed_result_final.json",
        ]
    if run.get("evaluate_terminal") is True:
        required.extend(f"test_final/{name}" for name in FIXED_TEST_FILES)
    return tuple(required)


def _validate_completion_manifest(
    *,
    root: Path,
    run: dict[str, Any],
    entry: dict[str, Any],
    requested_hash: str,
    require_schema_v2: bool = False,
) -> None:
    run_id = run["run_id"]
    output_dir = run.get("output_dir")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError(f"invalid output directory for completed run {run_id}")
    expected_relative = f"{output_dir}/completion_manifest.json"
    relative_manifest = entry.get("completion_manifest")
    if relative_manifest != expected_relative:
        raise ValueError(
            f"completion manifest is not in the corresponding run output: {run_id}"
        )

    run_dir = (root / output_dir).resolve()
    manifest_path = (root / expected_relative).resolve()
    if not _is_relative_to(run_dir, root) or manifest_path != (
        run_dir / "completion_manifest.json"
    ):
        raise ValueError(f"completed run output escapes the formal root: {run_id}")
    try:
        manifest_bytes = manifest_path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(
            f"missing completion manifest for completed run {run_id}"
        ) from exc
    actual_manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if entry.get("completion_manifest_sha256") != actual_manifest_hash:
        raise ValueError(f"completion manifest hash mismatch for {run_id}")

    manifest = _load_json_object(manifest_path, "completion manifest")
    if require_schema_v2 and manifest.get("schema_version") != 2:
        raise ValueError(f"completion manifest schema is not 2 for {run_id}")
    if manifest.get("status") != "completed":
        raise ValueError(f"completion manifest status is not completed for {run_id}")
    if (
        manifest.get("run_id") != run_id
        or manifest.get("plan_sha256") != requested_hash
    ):
        raise ValueError(f"incompatible completion manifest for {run_id}")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"completion manifest artifacts are missing for {run_id}")
    for relative in _required_completion_artifacts(
        run, strict_v2=manifest.get("schema_version") == 2
    ):
        if relative not in artifacts:
            raise ValueError(f"required artifact is absent from manifest: {relative}")
    for relative, claimed_hash in artifacts.items():
        if not isinstance(relative, str) or not relative or "\\" in relative:
            raise ValueError(f"invalid artifact path in completion manifest: {relative!r}")
        artifact_path = (run_dir / relative).resolve()
        if not _is_relative_to(artifact_path, run_dir):
            raise ValueError(f"artifact escapes the corresponding run output: {relative}")
        if not artifact_path.is_file():
            raise ValueError(f"required artifact file is missing: {relative}")
        actual_hash = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        if claimed_hash != actual_hash:
            raise ValueError(f"artifact hash mismatch for {relative}")


def validate_execution_root(
    output_root: str | Path,
    plan: dict[str, Any],
    *,
    resume: bool,
    repo_root: str | Path = REPO_ROOT,
) -> Path:
    """Validate fresh or hash-compatible resumable formal execution state."""
    requested_payload, requested_hash = _validated_plan_payload(
        plan, label="requested plan"
    )
    root = validate_formal_output_root(output_root, repo_root=repo_root)
    if not root.exists() or not any(root.iterdir()):
        return root
    if not resume:
        raise FileExistsError(f"formal output root is not empty: {root}")

    stored_plan = _load_json_object(root / "run_plan.json", "stored run plan")
    stored_payload, stored_hash = _validated_plan_payload(
        stored_plan, label="stored plan"
    )
    metadata = _load_json_object(root / "resume_metadata.json", "resume metadata")
    if (
        stored_hash != requested_hash
        or _canonical_json_bytes(stored_payload)
        != _canonical_json_bytes(requested_payload)
        or metadata.get("plan_sha256") != requested_hash
    ):
        raise ValueError(
            "stored plan content or resume plan hash does not match the requested plan"
        )
    if metadata.get("schema_version") == 1:
        try:
            stored_hash_file = (root / "run_plan.sha256").read_text(
                encoding="ascii"
            ).strip()
        except FileNotFoundError as exc:
            raise ValueError("formal resume is missing the plan hash file") from exc
        if stored_hash_file != requested_hash:
            raise ValueError("formal resume plan hash file does not match the plan")

    known_runs = {run["run_id"]: run for run in plan.get("runs", [])}
    completed = metadata.get("completed_runs")
    if not isinstance(completed, list):
        raise ValueError("resume metadata completed_runs must be a list")
    seen: set[str] = set()
    for entry in completed:
        if not isinstance(entry, dict):
            raise ValueError("invalid completed run entry in resume metadata")
        run_id = entry.get("run_id")
        if run_id not in known_runs or run_id in seen:
            raise ValueError(f"incompatible completed run entry: {run_id!r}")
        seen.add(run_id)
        _validate_completion_manifest(
            root=root,
            run=known_runs[run_id],
            entry=entry,
            requested_hash=requested_hash,
        )
    return root


def _write_plan_exclusive(plan: dict[str, Any], plan_out: Path, formal_root: Path) -> None:
    destination = plan_out.resolve()
    if _is_relative_to(destination, formal_root.resolve()):
        raise ValueError("--plan-out must be outside the formal output root")
    serialized = json.dumps(
        plan, ensure_ascii=False, sort_keys=True, indent=2
    ) + "\n"
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(serialized)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(value, encoding="ascii", newline="\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _hash_file_streaming(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_registered_plan(
    plan: dict[str, Any], output_root: Path
) -> dict[str, Any]:
    """Require the reviewed file to equal the complete current registry."""
    _validated_plan_payload(plan, label="requested plan")
    registered = build_submission_plan(output_root)
    if _canonical_json_bytes(plan) != _canonical_json_bytes(registered):
        raise ValueError(
            "requested plan does not equal the current complete registered plan"
        )
    return registered


def _default_git_probe(repo_root: Path) -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    raw = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    ).stdout
    records = raw.decode("utf-8", errors="surrogateescape").split("\0")
    dirty_paths: list[str] = []
    index = 0
    while index < len(records):
        record = records[index]
        index += 1
        if not record:
            continue
        if len(record) < 4:
            raise ValueError(f"malformed Git status record: {record!r}")
        status = record[:2]
        dirty_paths.append(record[3:].replace("\\", "/"))
        if "R" in status or "C" in status:
            if index >= len(records) or not records[index]:
                raise ValueError("malformed Git rename/copy status record")
            dirty_paths.append(records[index].replace("\\", "/"))
            index += 1
    return {"revision": revision, "dirty_paths": sorted(set(dirty_paths))}


def _preflight_file_entries(repo_root: Path, paths: Sequence[Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for requested in paths:
        path = Path(requested)
        if not path.is_absolute():
            path = repo_root / path
        physical = path.resolve(strict=True)
        if not _is_relative_to(physical, repo_root):
            raise ValueError(f"preflight file resolves outside repository: {path}")
        entries.append(
            {
                "path": physical.relative_to(repo_root).as_posix(),
                "size": physical.stat().st_size,
                "sha256": _hash_file_streaming(physical),
            }
        )
    return sorted(entries, key=lambda item: item["path"])


def build_execution_preflight(
    repo_root: str | Path,
    plan: dict[str, Any],
    *,
    git_probe: Callable[[Path], dict[str, Any]] = _default_git_probe,
    configuration_paths: Sequence[Path] | None = None,
    dataset_paths: Sequence[Path] | None = None,
    runtime_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Freeze code, configuration, data, and Git state before formal writes."""
    repository = Path(repo_root).resolve(strict=True)
    _validated_plan_payload(plan, label="requested plan")
    if configuration_paths is None:
        configuration_paths = [
            repository / relative for relative in CONFIGURATION_RELATIVE_PATHS
        ]
    if dataset_paths is None:
        data_root = repository / "environments" / "var_voltage_control" / "data"
        dataset_paths = [
            data_root / system / name for system in SYSTEMS for name in DATASET_FILE_NAMES
        ]
    if runtime_paths is None:
        runtime_paths = [repository / relative for relative in RUNTIME_RELATIVE_PATHS]
    git_before = git_probe(repository)
    configuration_files = _preflight_file_entries(repository, configuration_paths)
    dataset_files = _preflight_file_entries(repository, dataset_paths)
    runtime_files = _preflight_file_entries(repository, runtime_paths)
    git_after = git_probe(repository)
    if git_after != git_before:
        raise ValueError("Git state changed while execution preflight was hashing files")
    payload = {
        "schema_version": 1,
        "plan_sha256": plan["plan_sha256"],
        "git": git_before,
        "configuration_files": configuration_files,
        "dataset_files": dataset_files,
        "runtime_files": runtime_files,
    }
    return {
        **payload,
        "preflight_sha256": hashlib.sha256(_canonical_json_bytes(payload)).hexdigest(),
    }


def _validated_execution_preflight(
    preflight: dict[str, Any], plan: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(preflight, dict) or preflight.get("schema_version") != 1:
        raise ValueError("execution preflight schema must be 1")
    if preflight.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("execution preflight plan hash mismatch")
    git = preflight.get("git")
    if (
        not isinstance(git, dict)
        or not isinstance(git.get("revision"), str)
        or not isinstance(git.get("dirty_paths"), list)
    ):
        raise ValueError("execution preflight Git record is invalid")
    if git["dirty_paths"]:
        raise ValueError(
            f"formal execution requires a clean Git worktree: {git['dirty_paths']}"
        )
    for group in ("configuration_files", "dataset_files", "runtime_files"):
        if not isinstance(preflight.get(group), list):
            raise ValueError(f"execution preflight {group} is invalid")
    claimed = preflight.get("preflight_sha256")
    payload = {key: value for key, value in preflight.items() if key != "preflight_sha256"}
    actual = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    if claimed is None:
        preflight = {**payload, "preflight_sha256": actual}
    elif claimed != actual:
        raise ValueError("execution preflight hash mismatch")
    return preflight


def build_registered_run_context(
    run: dict[str, Any],
    output_root: str | Path,
    plan: dict[str, Any],
    *,
    git_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate one canonical registry row into the legacy runner boundary."""
    root = Path(output_root).resolve()
    relative_output = run.get("output_dir")
    if not isinstance(relative_output, str) or not relative_output:
        raise ValueError("registered run has no output directory")
    output_dir = _resolved_run_dir(root, {"output_dir": relative_output})

    data_split = run["data_split"]
    split = {
        "training_days": list(
            range(
                int(data_split["training_start_day"]),
                int(data_split["training_stop_day_exclusive"]),
            )
        ),
        "validation_days": list(
            range(
                int(data_split["validation_start_day"]),
                int(data_split["validation_start_day"])
                + int(data_split["validation_days"]),
            )
        ),
        "test_days": list(
            range(
                int(data_split["test_start_day"]),
                int(data_split["test_start_day"]) + int(data_split["test_days"]),
            )
        ),
    }
    training = run["training"]
    execution_run = {
        **run,
        "algorithm": run["solver"],
        "output_dir": str(output_dir),
        "run_plan_content": plan,
        "plan_sha256": plan["plan_sha256"],
    }
    if git_snapshot is not None:
        execution_run["_start_git_snapshot"] = dict(git_snapshot)
    args = {
        "pv_scale": float(training["pv_scale"]),
        "voltage_weight": float(training["voltage_weight"]),
        "violation_weight": float(training["violation_weight"]),
        "q_weight": float(training["q_weight"]),
        "train_episodes": int(training["episodes"]),
        "eval_freq": int(training["eval_frequency"]),
        "max_steps": int(training["episode_points"]),
        "eval_start_hour": int(training["start_hour"]),
        "validation_only": False,
        "retain_validation_trajectories": False,
    }
    return {
        "run": execution_run,
        "split": split,
        "args": args,
        "plan_sha256": plan["plan_sha256"],
    }


def _execute_registered_run(payload: dict[str, Any]) -> dict[str, Any]:
    from experiments.run_risk_aware_multiseed import _run_single

    return _run_single(
        payload["run"], payload["split"], argparse.Namespace(**payload["args"])
    )


def _resolved_run_dir(root: Path, run: dict[str, Any]) -> Path:
    resolved_root = root.resolve()
    output_dir = run.get("output_dir")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("registered run has no output directory")
    resolved = (resolved_root / output_dir).resolve()
    if not _is_relative_to(resolved, resolved_root):
        raise ValueError(f"registered run directory escapes the formal root: {output_dir}")
    return resolved


def _new_process_pool(*, max_workers: int):
    return ProcessPoolExecutor(
        max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")
    )


def _completion_entry(root: Path, run: dict[str, Any], plan_hash: str) -> dict[str, Any]:
    run_dir = _resolved_run_dir(root, run)
    manifest_path = run_dir / "completion_manifest.json"
    marker_path = run_dir / "seed_result.json"
    if not marker_path.is_file():
        raise ValueError(f"completed worker has no final seed_result marker: {run['run_id']}")
    marker = _load_json_object(marker_path, "final seed_result marker")
    if marker.get("status") != "completed" or marker.get("run_id") != run["run_id"]:
        raise ValueError(f"invalid final seed_result marker: {run['run_id']}")
    try:
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    except FileNotFoundError as exc:
        raise ValueError(
            f"completed worker has no completion manifest: {run['run_id']}"
        ) from exc
    entry = {
        "run_id": run["run_id"],
        "completion_manifest": f"{run['output_dir']}/completion_manifest.json",
        "completion_manifest_sha256": manifest_hash,
    }
    _validate_completion_manifest(
        root=root,
        run=run,
        entry=entry,
        requested_hash=plan_hash,
        require_schema_v2=True,
    )
    return entry


def _new_resume_metadata(
    plan: dict[str, Any], preflight: dict[str, Any]
) -> dict[str, Any]:
    git = preflight["git"]
    metadata = {
        "schema_version": 1,
        "plan_sha256": plan["plan_sha256"],
        "preflight_sha256": preflight["preflight_sha256"],
        "initialized_at": _utc_now(),
        "updated_at": _utc_now(),
        "execution_state": "running",
        "git_snapshot": {"revision": git["revision"], "dirty": False},
        "completed_runs": [],
        "failed_runs": [],
        "pending_run_ids": [run["run_id"] for run in plan["runs"]],
    }
    return metadata


def _publish_fresh_execution_state(
    root: Path, plan: dict[str, Any], preflight: dict[str, Any]
) -> dict[str, Any]:
    """Publish a complete fresh root atomically; never initialize in place."""
    if root.exists():
        raise FileExistsError(f"fresh formal output root must not exist: {root}")
    parent = root.parent
    parent.mkdir(parents=True, exist_ok=True)
    if not _is_relative_to(parent.resolve(), root.parent.resolve()):
        raise ValueError("formal staging parent resolves outside the expected exp root")
    lock = parent / f".{root.name}.init-lock"
    staging = parent / f".{root.name}.staging-{os.getpid()}-{id(plan):x}"
    lock.mkdir(exist_ok=False)
    try:
        staging.mkdir(exist_ok=False)
        metadata = _new_resume_metadata(plan, preflight)
        _write_json_atomic(staging / "run_plan.json", plan)
        _write_text_atomic(staging / "run_plan.sha256", plan["plan_sha256"] + "\n")
        _write_json_atomic(staging / "execution_preflight.json", preflight)
        _write_json_atomic(staging / "resume_metadata.json", metadata)

        if _load_json_object(staging / "run_plan.json", "staged run plan") != plan:
            raise ValueError("staged run plan verification failed")
        if (staging / "run_plan.sha256").read_text("ascii").strip() != plan[
            "plan_sha256"
        ]:
            raise ValueError("staged run plan hash verification failed")
        if _load_json_object(
            staging / "execution_preflight.json", "staged execution preflight"
        ) != preflight:
            raise ValueError("staged execution preflight verification failed")
        if _load_json_object(
            staging / "resume_metadata.json", "staged resume metadata"
        ) != metadata:
            raise ValueError("staged resume metadata verification failed")
        os.replace(staging, root)
        return metadata
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    finally:
        try:
            lock.rmdir()
        except FileNotFoundError:
            pass


def _capture_dispatch_git_snapshot(repo_root: Path) -> dict[str, Any]:
    from experiments.submission_provenance import capture_git_snapshot

    return capture_git_snapshot(repo_root)


def _strict_resume_metadata(
    root: Path,
    plan: dict[str, Any],
    current_preflight: dict[str, Any],
) -> dict[str, Any]:
    metadata = _load_json_object(root / "resume_metadata.json", "resume metadata")
    if metadata.get("schema_version") != 1:
        raise ValueError("formal resume metadata schema must be 1")
    if (root / "run_plan.sha256").read_text("ascii").strip() != plan["plan_sha256"]:
        raise ValueError("formal resume plan hash file does not match the plan")
    stored_preflight = _load_json_object(
        root / "execution_preflight.json", "stored execution preflight"
    )
    stored_preflight = _validated_execution_preflight(stored_preflight, plan)
    if (
        metadata.get("preflight_sha256") != stored_preflight["preflight_sha256"]
        or current_preflight["preflight_sha256"]
        != stored_preflight["preflight_sha256"]
        or _canonical_json_bytes(current_preflight)
        != _canonical_json_bytes(stored_preflight)
    ):
        raise ValueError("formal resume execution preflight has changed")

    known_runs = {run["run_id"]: run for run in plan["runs"]}
    completed = metadata.get("completed_runs")
    failed = metadata.get("failed_runs")
    if not isinstance(completed, list) or not isinstance(failed, list):
        raise ValueError("formal resume completed_runs/failed_runs schema is invalid")
    completed_ids = {entry.get("run_id") for entry in completed if isinstance(entry, dict)}
    if len(completed_ids) != len(completed) or not completed_ids <= known_runs.keys():
        raise ValueError("formal resume completed run IDs are invalid")
    failed_ids: set[str] = set()
    for entry in failed:
        if (
            not isinstance(entry, dict)
            or entry.get("status") != "failed"
            or entry.get("run_id") not in known_runs
            or entry.get("plan_sha256") != plan["plan_sha256"]
            or entry.get("run_id") in failed_ids
        ):
            raise ValueError("formal resume failed_runs schema is invalid")
        failed_ids.add(entry["run_id"])
    if completed_ids & failed_ids:
        raise ValueError("formal resume run cannot be both completed and failed")
    for entry in completed:
        _validate_completion_manifest(
            root=root,
            run=known_runs[entry["run_id"]],
            entry=entry,
            requested_hash=plan["plan_sha256"],
            require_schema_v2=True,
        )
    return metadata


def _archive_incomplete_run(root: Path, run: dict[str, Any]) -> None:
    resolved_root = root.resolve()
    run_dir = _resolved_run_dir(resolved_root, run)
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return
    run_key = hashlib.sha256(run["run_id"].encode("utf-8")).hexdigest()[:12]
    archive_root = (resolved_root / "_failed_attempts").resolve()
    if not _is_relative_to(archive_root, resolved_root):
        raise ValueError("failed-attempt archive escapes the formal root")
    archive_parent = (archive_root / run_key).resolve()
    if not _is_relative_to(archive_parent, resolved_root):
        raise ValueError("failed-attempt archive parent escapes the formal root")
    archive_parent.mkdir(parents=True, exist_ok=True)
    attempt = 1
    destination = archive_parent / f"attempt_{attempt:04d}"
    while destination.exists():
        attempt += 1
        destination = archive_parent / f"attempt_{attempt:04d}"
    if not _is_relative_to(destination.resolve(), resolved_root):
        raise ValueError("failed-attempt destination escapes the formal root")
    os.replace(run_dir, destination)
    _write_json_atomic(
        destination / "archive_metadata.json",
        {
            "run_id": run["run_id"],
            "archived_at": _utc_now(),
            "reason": "incomplete run retained before formal resume",
        },
    )


class _ExecutorCleanupError(RuntimeError):
    def __init__(self, failures: Sequence[str], *, retain_execution_lock: bool):
        self.failures = tuple(failures)
        self.retain_execution_lock = retain_execution_lock
        prefix = (
            "fatal dispatcher cleanup; worker process remains alive"
            if retain_execution_lock
            else "dispatcher executor cleanup failed"
        )
        super().__init__(f"{prefix}: {'; '.join(self.failures)}")


def _base_exception_detail(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _attach_cleanup_errors(
    original: BaseException, cleanup_errors: Sequence[BaseException]
) -> None:
    existing = list(getattr(original, "dispatcher_cleanup_errors", ()))
    retain_lock = bool(getattr(original, "retain_execution_lock", False))
    for error in cleanup_errors:
        if isinstance(error, _ExecutorCleanupError):
            existing.extend(error.failures)
            retain_lock = retain_lock or error.retain_execution_lock
        else:
            existing.append(_base_exception_detail(error))
            retain_lock = retain_lock or bool(
                getattr(error, "retain_execution_lock", False)
            )
    if existing:
        original.dispatcher_cleanup_errors = tuple(existing)
    if retain_lock:
        original.retain_execution_lock = True


def _shutdown_isolated_executor(executor: Any, *, terminate: bool) -> None:
    failures: list[str] = []
    retain_execution_lock = False
    processes = list(getattr(executor, "_processes", {}).values())

    def is_alive(process: Any) -> bool:
        nonlocal retain_execution_lock
        try:
            return bool(process.is_alive())
        except BaseException as exc:
            failures.append(f"worker liveness check failed: {_base_exception_detail(exc)}")
            retain_execution_lock = True
            return True

    if terminate:
        if callable(getattr(executor, "terminate", None)):
            try:
                executor.terminate()
            except BaseException as exc:
                failures.append(
                    f"executor terminate failed: {_base_exception_detail(exc)}"
                )
        else:
            for process in processes:
                if is_alive(process):
                    try:
                        process.terminate()
                    except BaseException as exc:
                        failures.append(
                            f"worker terminate failed: {_base_exception_detail(exc)}"
                        )
        for process in processes:
            if not is_alive(process):
                continue
            try:
                process.join(timeout=2)
            except BaseException as exc:
                failures.append(f"worker join failed: {_base_exception_detail(exc)}")
            if is_alive(process):
                kill = getattr(process, "kill", None)
                if callable(kill):
                    try:
                        kill()
                    except BaseException as exc:
                        failures.append(
                            f"worker kill failed: {_base_exception_detail(exc)}"
                        )
                else:
                    failures.append("worker remains alive and has no kill method")
                try:
                    process.join(timeout=2)
                except BaseException as exc:
                    failures.append(
                        f"worker post-kill join failed: {_base_exception_detail(exc)}"
                    )
                if is_alive(process):
                    failures.append(
                        "worker process remains alive after terminate/kill/join"
                    )
                    retain_execution_lock = True
    shutdown = getattr(executor, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown(wait=not terminate, cancel_futures=True)
        except BaseException as exc:
            failures.append(f"executor shutdown failed: {_base_exception_detail(exc)}")
    if failures:
        raise _ExecutorCleanupError(
            failures, retain_execution_lock=retain_execution_lock
        )


def _is_cuda_oom(error: Exception) -> bool:
    name = type(error).__name__.lower()
    message = str(error).lower()
    return "outofmemory" in name or (
        "cuda" in message and "out of memory" in message
    )


@contextmanager
def _formal_execution_lock(root: Path):
    """Hold a process-exclusive sibling lock for the full formal dispatch."""
    parent = root.parent
    parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = parent.resolve()
    lock = parent / f".{root.name}.execution-lock"
    try:
        lock.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"formal execution is already active for output root: {root}"
        ) from exc
    release_lock = True
    escaping_error: BaseException | None = None
    try:
        resolved_lock = lock.resolve()
        if resolved_lock.parent != resolved_parent or not _is_relative_to(
            resolved_lock, resolved_parent
        ):
            raise ValueError("formal execution lock escapes the expected exp root")
        yield
    except BaseException as exc:
        escaping_error = exc
        if getattr(exc, "retain_execution_lock", False):
            release_lock = False
        raise
    finally:
        if release_lock:
            try:
                lock.rmdir()
            except FileNotFoundError:
                pass
            except BaseException as exc:
                if escaping_error is None:
                    raise
                _attach_cleanup_errors(
                    escaping_error,
                    [
                        _ExecutorCleanupError(
                            [
                                "execution lock release failed: "
                                f"{_base_exception_detail(exc)}"
                            ],
                            retain_execution_lock=True,
                        )
                    ],
                )


def _prepare_execution_preflight(
    *,
    repository: Path,
    root: Path,
    plan: dict[str, Any],
    resume: bool,
    git_snapshot_fn: Callable[[Path], dict[str, Any]],
    preflight_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None,
) -> dict[str, Any]:
    if resume and preflight_fn is None and git_snapshot_fn is not _capture_dispatch_git_snapshot:
        current_preflight = _load_json_object(
            root / "execution_preflight.json", "stored execution preflight"
        )
    elif preflight_fn is None and git_snapshot_fn is _capture_dispatch_git_snapshot:
        current_preflight = build_execution_preflight(repository, plan)
    elif preflight_fn is None:
        current_preflight = {}
    else:
        current_preflight = preflight_fn(repository, plan)
    if current_preflight and "preflight_sha256" not in current_preflight:
        payload = dict(current_preflight)
        current_preflight = {
            **payload,
            "preflight_sha256": hashlib.sha256(
                _canonical_json_bytes(payload)
            ).hexdigest(),
        }
    if current_preflight:
        current_preflight = _validated_execution_preflight(current_preflight, plan)
    return current_preflight


def _execute_submission_plan_locked(
    plan: dict[str, Any],
    *,
    output_root: str | Path,
    workers: int,
    resume: bool,
    repo_root: str | Path = REPO_ROOT,
    worker_fn: Callable[[dict[str, Any]], dict[str, Any]] = _execute_registered_run,
    executor_factory: Callable[..., Any] = _new_process_pool,
    git_snapshot_fn: Callable[[Path], dict[str, Any]] = _capture_dispatch_git_snapshot,
    preflight_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
    submission_hook: Callable[[str, dict[str, Any], Any, Any], None] | None = None,
    prepared_preflight: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Execute all incomplete registered rows while the lifecycle lock is held."""
    if workers not in (1, 2, 3):
        raise ValueError("workers must be one of 1, 2, or 3")
    root = validate_formal_output_root(output_root, repo_root=repo_root)
    plan = _validate_registered_plan(plan, root)
    repository = Path(repo_root).resolve()
    if not resume and root.exists():
        raise FileExistsError(f"fresh formal output root must not exist: {root}")
    validate_execution_root(root, plan, resume=resume, repo_root=repo_root)

    current_preflight = prepared_preflight
    if current_preflight is None:
        current_preflight = _prepare_execution_preflight(
            repository=repository,
            root=root,
            plan=plan,
            resume=resume,
            git_snapshot_fn=git_snapshot_fn,
            preflight_fn=preflight_fn,
        )

    if resume:
        metadata = _strict_resume_metadata(root, plan, current_preflight)
        git_snapshot = metadata.get("git_snapshot")
        if not isinstance(git_snapshot, dict):
            raise ValueError("formal resume metadata has no frozen Git snapshot")
    else:
        if preflight_fn is None and git_snapshot_fn is not _capture_dispatch_git_snapshot:
            git_snapshot = git_snapshot_fn(repository)
            compatibility_payload = {
                "schema_version": 1,
                "plan_sha256": plan["plan_sha256"],
                "git": {
                    "revision": git_snapshot["revision"],
                    "dirty_paths": ["<dirty>"] if git_snapshot.get("dirty") else [],
                },
                "configuration_files": [],
                "dataset_files": [],
                "runtime_files": [],
            }
            current_preflight = _validated_execution_preflight(
                {
                    **compatibility_payload,
                    "preflight_sha256": hashlib.sha256(
                        _canonical_json_bytes(compatibility_payload)
                    ).hexdigest(),
                },
                plan,
            )
        git_snapshot = {
            "revision": current_preflight["git"]["revision"],
            "dirty": False,
        }
        metadata = _publish_fresh_execution_state(root, plan, current_preflight)
    completed_ids = {entry["run_id"] for entry in metadata["completed_runs"]}
    pending = [run for run in plan["runs"] if run["run_id"] not in completed_ids]
    skipped = len(plan["runs"]) - len(pending)
    failed_count = 0
    completed_count = 0
    order = {run["run_id"]: index for index, run in enumerate(plan["runs"])}

    if not pending:
        metadata["execution_state"] = "completed"
        metadata["pending_run_ids"] = []
        metadata["updated_at"] = _utc_now()
        _write_json_atomic(root / "resume_metadata.json", metadata)
        return {"completed": 0, "failed": 0, "skipped": skipped}

    queue = deque(pending)
    active: dict[Any, tuple[dict[str, Any], Any]] = {}
    paused_for_oom = False
    oom_run_ids: list[str] = []

    def submit_one(run: dict[str, Any]) -> None:
        run_dir = _resolved_run_dir(root, run)
        if resume:
            _archive_incomplete_run(root, run)
        (run_dir / "error.json").unlink(missing_ok=True)
        payload = build_registered_run_context(
            run, root, plan, git_snapshot=git_snapshot
        )
        isolated = None
        future = None
        dequeued = False
        try:
            isolated = executor_factory(max_workers=1)
            if submission_hook is not None:
                submission_hook("after_executor_created", run, isolated, None)
            future = isolated.submit(worker_fn, payload)
            if submission_hook is not None:
                submission_hook("after_submit", run, isolated, future)
            owned_run = queue.popleft()
            dequeued = True
            if owned_run is not run:
                raise RuntimeError("submission queue ownership changed unexpectedly")
            active[future] = (run, isolated)
            return
        except BaseException as original:
            cleanup_errors: list[BaseException] = []
            if future is not None:
                active.pop(future, None)
                try:
                    future.cancel()
                except BaseException as exc:
                    cleanup_errors.append(exc)
            if dequeued:
                queue.appendleft(run)
            if isolated is not None:
                try:
                    _shutdown_isolated_executor(isolated, terminate=True)
                except BaseException as exc:
                    cleanup_errors.append(exc)
            _attach_cleanup_errors(original, cleanup_errors)
            raise

    def record_failure(run: dict[str, Any], exc: Exception) -> None:
        nonlocal failed_count
        failed_count += 1
        failed_dir = _resolved_run_dir(root, run)
        (failed_dir / "completion_manifest.json").unlink(missing_ok=True)
        (failed_dir / "seed_result.json").unlink(missing_ok=True)
        error = {
            "status": "failed",
            "run_id": run["run_id"],
            "plan_sha256": plan["plan_sha256"],
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            ),
            "recorded_at": _utc_now(),
        }
        _write_json_atomic(failed_dir / "error.json", error)
        metadata["failed_runs"] = [
            item
            for item in metadata.get("failed_runs", [])
            if item.get("run_id") != run["run_id"]
        ] + [error]

    def submit_next() -> bool:
        nonlocal paused_for_oom
        run = queue[0]
        try:
            submit_one(run)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            failed_run = queue.popleft()
            if failed_run is not run:
                raise RuntimeError("failed submission queue ownership changed")
            record_failure(run, exc)
            if _is_cuda_oom(exc):
                paused_for_oom = True
                oom_run_ids.append(run["run_id"])
            metadata["updated_at"] = _utc_now()
            _write_json_atomic(root / "resume_metadata.json", metadata)
            return False
        return True

    def abort_dispatch(original: BaseException) -> None:
        cleanup_errors: list[BaseException] = []
        completed_run_ids = {
            entry.get("run_id")
            for entry in metadata.get("completed_runs", [])
            if isinstance(entry, dict)
        }
        pending_ids = [
            run["run_id"]
            for run in plan["runs"]
            if run["run_id"] not in completed_run_ids
        ]

        for future, (_run, isolated) in list(active.items()):
            try:
                future.cancel()
            except BaseException as exc:
                cleanup_errors.append(exc)
            try:
                _shutdown_isolated_executor(isolated, terminate=True)
            except BaseException as exc:
                cleanup_errors.append(exc)
        active.clear()

        interrupted = isinstance(original, KeyboardInterrupt)
        metadata["execution_state"] = (
            "interrupted" if interrupted else "aborted_exception"
        )
        metadata["pending_run_ids"] = pending_ids
        metadata["updated_at"] = _utc_now()
        metadata["interrupted_at" if interrupted else "aborted_at"] = _utc_now()
        metadata["abort_error"] = {
            "error_type": type(original).__name__,
            "error": str(original),
        }
        recorded_cleanup_errors: list[str] = []
        for error in cleanup_errors:
            if isinstance(error, _ExecutorCleanupError):
                recorded_cleanup_errors.extend(error.failures)
            else:
                recorded_cleanup_errors.append(_base_exception_detail(error))
        if recorded_cleanup_errors:
            metadata["cleanup_errors"] = recorded_cleanup_errors
        else:
            metadata.pop("cleanup_errors", None)
        try:
            _write_json_atomic(root / "resume_metadata.json", metadata)
        except BaseException as exc:
            cleanup_errors.append(exc)
        _attach_cleanup_errors(original, cleanup_errors)

    try:
        while queue and len(active) < workers and not paused_for_oom:
            submit_next()
        while active:
            done, _ = wait(tuple(active), return_when=FIRST_COMPLETED)
            for future in done:
                run, isolated = active[future]
                aborting = False
                try:
                    future.result()
                    entry = _completion_entry(root, run, plan["plan_sha256"])
                except Exception as exc:
                    aborting = True
                    record_failure(run, exc)
                    if _is_cuda_oom(exc):
                        paused_for_oom = True
                        oom_run_ids.append(run["run_id"])
                    aborting = False
                except BaseException:
                    aborting = True
                    raise
                else:
                    completed_count += 1
                    metadata["completed_runs"].append(entry)
                    metadata["completed_runs"].sort(
                        key=lambda item: order[item["run_id"]]
                    )
                    metadata["failed_runs"] = [
                        item
                        for item in metadata.get("failed_runs", [])
                        if item.get("run_id") != run["run_id"]
                    ]
                finally:
                    if not aborting and future in active:
                        _shutdown_isolated_executor(isolated, terminate=False)
                        active.pop(future)
                metadata["updated_at"] = _utc_now()
                _write_json_atomic(root / "resume_metadata.json", metadata)
            while not paused_for_oom and queue and len(active) < workers:
                submit_next()
    except BaseException as original:
        abort_dispatch(original)
        raise

    if paused_for_oom:
        pending_ids = oom_run_ids + [run["run_id"] for run in queue]
        metadata["execution_state"] = "paused_cuda_oom"
        metadata["pending_run_ids"] = pending_ids
        metadata["resume_hint"] = (
            "rerun the unchanged plan with --resume --workers 2"
        )
        metadata["updated_at"] = _utc_now()
        _write_json_atomic(root / "resume_metadata.json", metadata)
        return {
            "state": "paused_cuda_oom",
            "completed": completed_count,
            "failed": failed_count,
            "skipped": skipped,
            "pending": len(pending_ids),
            "resume_hint": metadata["resume_hint"],
        }

    metadata["execution_state"] = (
        "completed" if failed_count == 0 else "completed_with_failures"
    )
    metadata["pending_run_ids"] = [
        run["run_id"]
        for run in plan["runs"]
        if run["run_id"]
        not in {entry["run_id"] for entry in metadata["completed_runs"]}
    ]
    metadata["updated_at"] = _utc_now()
    _write_json_atomic(root / "resume_metadata.json", metadata)

    return {
        "completed": completed_count,
        "failed": failed_count,
        "skipped": skipped,
    }


def execute_submission_plan(
    plan: dict[str, Any],
    *,
    output_root: str | Path,
    workers: int,
    resume: bool,
    repo_root: str | Path = REPO_ROOT,
    worker_fn: Callable[[dict[str, Any]], dict[str, Any]] = _execute_registered_run,
    executor_factory: Callable[..., Any] = _new_process_pool,
    git_snapshot_fn: Callable[[Path], dict[str, Any]] = _capture_dispatch_git_snapshot,
    preflight_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
    submission_hook: Callable[[str, dict[str, Any], Any, Any], None] | None = None,
) -> dict[str, int]:
    """Execute the registered plan under a process-exclusive lifecycle lock."""
    if workers not in (1, 2, 3):
        raise ValueError("workers must be one of 1, 2, or 3")
    root = validate_formal_output_root(output_root, repo_root=repo_root)
    validated_plan = _validate_registered_plan(plan, root)
    repository = Path(repo_root).resolve()

    prepared_preflight = None
    if not resume:
        if root.exists():
            raise FileExistsError(f"fresh formal output root must not exist: {root}")
        validate_execution_root(
            root, validated_plan, resume=False, repo_root=repository
        )
        prepared_preflight = _prepare_execution_preflight(
            repository=repository,
            root=root,
            plan=validated_plan,
            resume=False,
            git_snapshot_fn=git_snapshot_fn,
            preflight_fn=preflight_fn,
        )

    with _formal_execution_lock(root):
        return _execute_submission_plan_locked(
            validated_plan,
            output_root=root,
            workers=workers,
            resume=resume,
            repo_root=repository,
            worker_fn=worker_fn,
            executor_factory=executor_factory,
            git_snapshot_fn=git_snapshot_fn,
            preflight_fn=preflight_fn,
            submission_hook=submission_hook,
            prepared_preflight=prepared_preflight,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze the strict IR-CRPC submission experiment plan."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--plan-out", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None, *, repo_root: str | Path = REPO_ROOT
) -> int:
    args = _parser().parse_args(argv)
    repository = Path(repo_root).resolve()
    formal_root = repository / FORMAL_OUTPUT_RELATIVE
    if args.plan_out is not None and not args.dry_run:
        raise ValueError("--plan-out is permitted only together with --dry-run")
    if args.dry_run and (
        args.plan is not None
        or args.output_root is not None
        or args.resume
        or args.execute
        or args.workers is not None
    ):
        raise ValueError("execution arguments are not valid with --dry-run")
    if args.execute and args.workers is None:
        raise ValueError("--execute requires an explicit --workers value")
    plan = build_submission_plan(formal_root)

    if args.plan_out is not None:
        _write_plan_exclusive(plan, args.plan_out, formal_root)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    if not args.execute:
        raise ValueError("formal execution requires the explicit --execute flag")
    if args.plan is None or args.output_root is None:
        raise ValueError("--execute requires --plan and --output-root")
    requested_plan = _load_json_object(args.plan, "requested plan")
    result = execute_submission_plan(
        requested_plan,
        output_root=args.output_root,
        workers=args.workers,
        resume=args.resume,
        repo_root=repository,
    )
    print(json.dumps(result, sort_keys=True))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
