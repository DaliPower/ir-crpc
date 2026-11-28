"""Verifiable run-level provenance for the strict IR-CRPC protocol."""

from __future__ import annotations

import hashlib
import hmac
import importlib.metadata
import json
import os
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch

PROTOCOL_ID = "ir-crpc-submission-v2-strict"
SCHEMA_VERSION = "1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_run_plan_bytes(content: Any) -> bytes:
    if isinstance(content, Path):
        if not content.is_file():
            raise FileNotFoundError(f"required run plan is missing: {content}")
        content = json.loads(content.read_text(encoding="utf-8"))
    elif isinstance(content, bytes):
        content = json.loads(content.decode("utf-8"))
    elif isinstance(content, str):
        content = json.loads(content)
    return json.dumps(
        content,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _run_plan_sha256(content: Any) -> str:
    if isinstance(content, Path):
        if not content.is_file():
            raise FileNotFoundError(f"required run plan is missing: {content}")
        content = json.loads(content.read_text(encoding="utf-8"))
    elif isinstance(content, bytes):
        content = json.loads(content.decode("utf-8"))
    elif isinstance(content, str):
        content = json.loads(content)

    embedded = content.get("plan_sha256") if isinstance(content, dict) else None
    payload = (
        {key: value for key, value in content.items() if key != "plan_sha256"}
        if embedded is not None
        else content
    )
    computed = hashlib.sha256(_canonical_run_plan_bytes(payload)).hexdigest()
    if embedded is None:
        return computed
    if not isinstance(embedded, str) or not hmac.compare_digest(embedded, computed):
        raise ValueError(
            f"run plan plan_sha256 mismatch: embedded={embedded!r}, computed={computed}"
        )
    return embedded


def _git_value(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _git_info(
    repo_root: Path,
    revision: str | None,
    dirty: bool | None,
) -> dict[str, Any]:
    if revision is None:
        revision = _git_value(repo_root, "rev-parse", "HEAD")
    if dirty is None:
        dirty = bool(_git_value(repo_root, "status", "--porcelain"))
    if not revision:
        raise ValueError("git revision must not be empty")
    return {"revision": str(revision), "dirty": bool(dirty)}


def capture_git_snapshot(repo_root: str | Path) -> dict[str, Any]:
    """Capture revision and dirty state before a formal run creates artifacts."""
    return _git_info(Path(repo_root).resolve(strict=True), None, None)


def _package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _runtime_info() -> tuple[dict[str, str], dict[str, Any]]:
    cuda_available = bool(torch.cuda.is_available())
    return (
        {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "pandapower": _package_version("pandapower"),
        },
        {
            "available": cuda_available,
            "device_name": torch.cuda.get_device_name(0) if cuda_available else None,
        },
    )


def _relative_file_entry(
    path: str | Path,
    *,
    repo_root: Path,
    run_dir: Path,
) -> dict[str, Any]:
    requested = Path(path)
    if not requested.is_absolute():
        requested = repo_root / requested
    if not requested.is_file():
        raise FileNotFoundError(f"required provenance file is missing: {requested}")
    resolved = requested.resolve(strict=True)
    try:
        relative = resolved.relative_to(run_dir)
        relative_to = "run_dir"
    except ValueError:
        try:
            relative = resolved.relative_to(repo_root)
            relative_to = "repo_root"
        except ValueError as exc:
            raise ValueError(
                f"provenance path is outside repo_root and run_dir: {resolved}"
            ) from exc
    return {
        "path": relative.as_posix(),
        "relative_to": relative_to,
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _sorted_entries(
    paths: Iterable[str | Path],
    *,
    repo_root: Path,
    run_dir: Path,
) -> list[dict[str, Any]]:
    entries = [
        _relative_file_entry(path, repo_root=repo_root, run_dir=run_dir)
        for path in paths
    ]
    return sorted(entries, key=lambda row: (row["relative_to"], row["path"]))


def _normalize_weights(
    weight_paths: Mapping[str, str | Path] | Iterable[str | Path],
) -> dict[str, str | Path]:
    if isinstance(weight_paths, Mapping):
        normalized = dict(weight_paths)
    else:
        normalized = {}
        for path in weight_paths:
            name = Path(path).name
            if name == "best_model.pt":
                normalized["best"] = path
            elif name == "final_model.pt":
                normalized["final"] = path
            else:
                raise ValueError(f"unknown retained weight role: {name}")
    missing = {"best", "final"} - set(normalized)
    if missing:
        raise ValueError(f"missing required retained weights: {sorted(missing)}")
    return normalized


def build_provenance(
    repo_root: str | Path,
    data_paths: Iterable[str | Path],
    config_paths: Iterable[str | Path],
    weight_paths: Mapping[str, str | Path] | Iterable[str | Path],
    *,
    run_dir: str | Path,
    run_plan_content: Any,
    best_episode: int,
    final_episode: int,
    git_revision: str | None = None,
    git_dirty: bool | None = None,
) -> dict[str, Any]:
    """Build a deterministic-file-order provenance manifest for one run."""
    root = Path(repo_root).resolve(strict=True)
    resolved_run_dir = Path(run_dir).resolve(strict=True)
    normalized_weights = _normalize_weights(weight_paths)
    software, cuda = _runtime_info()
    weights = []
    for role in ("best", "final"):
        entry = _relative_file_entry(
            normalized_weights[role], repo_root=root, run_dir=resolved_run_dir
        )
        entry.update(
            {
                "role": (
                    "validation-selected"
                    if role == "best"
                    else "terminal-training-state"
                ),
                "episode": int(best_episode if role == "best" else final_episode),
            }
        )
        weights.append(entry)
    weights.sort(key=lambda row: (row["relative_to"], row["path"]))
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace(
            "+00:00", "Z"
        ),
        "software": software,
        "cuda": cuda,
        "git": _git_info(root, git_revision, git_dirty),
        "run_plan_sha256": _run_plan_sha256(run_plan_content),
        "checkpoints": {
            "best": {
                "episode": int(best_episode),
                "role": "validation-selected",
            },
            "final": {
                "episode": int(final_episode),
                "role": "terminal-training-state",
            },
        },
        "files": {
            "data": _sorted_entries(
                data_paths, repo_root=root, run_dir=resolved_run_dir
            ),
            "config": _sorted_entries(
                config_paths, repo_root=root, run_dir=resolved_run_dir
            ),
            "weights": weights,
        },
    }


def write_json_atomic(value: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write JSON through a same-directory temporary and atomic promotion."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def write_provenance_atomic(
    manifest: Mapping[str, Any], output_path: str | Path
) -> Path:
    return write_json_atomic(manifest, output_path)
