"""Validation-only checkpoint persistence for risk-aware experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

from experiments.risk_aware_protocol import validation_rank
from experiments.revision_validation_selection import normalize_validation_metrics


class CheckpointManager:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_path = self.output_dir / "best_model.pt"
        self.final_path = self.output_dir / "final_model.pt"
        self.history_path = self.output_dir / "validation_history.json"
        self._history: list[dict[str, Any]] = []
        self._best_rank: tuple[float, ...] | None = None

    def _write_history(self) -> None:
        temporary = self.history_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self._history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self.history_path)

    @staticmethod
    def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_suffix(f"{path.suffix}.tmp")
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def consider(
        self,
        model_state: dict[str, Any],
        validation_metrics: dict[str, Any],
        episode: int,
    ) -> bool:
        rank = validation_rank(validation_metrics, episode)
        selected = self._best_rank is None or rank < self._best_rank
        record = {
            "episode": int(episode),
            "validation_metrics": normalize_validation_metrics(validation_metrics),
            "selected": selected,
        }
        self._history.append(record)
        self._write_history()
        if selected:
            self._write_checkpoint(
                self.best_path,
                {
                    "model_state_dict": model_state,
                    "episode": int(episode),
                    "validation_metrics": record["validation_metrics"],
                }
            )
            self._best_rank = rank
        return selected

    def save_final(self, model_state: dict[str, Any], episode: int) -> Path:
        """Atomically persist the terminal training state independently of selection."""
        self._write_checkpoint(
            self.final_path,
            {
                "model_state_dict": model_state,
                "episode": int(episode),
            },
        )
        return self.final_path

    def finalize(self) -> Path:
        if self._best_rank is None or not self.best_path.exists():
            raise RuntimeError("No validation checkpoint has been selected")
        return self.best_path
