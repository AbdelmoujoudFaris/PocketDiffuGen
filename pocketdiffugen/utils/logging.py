"""Thin Weights & Biases helper so training/RL code doesn't need to import
`wandb` directly (keeps it an optional dependency for non-tracked runs)."""
from __future__ import annotations

import logging


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


class WandbRun:
    def __init__(self, enabled: bool, project: str = "pocketdiffugen", config: dict | None = None, run_name: str | None = None) -> None:
        self.enabled = enabled
        self._run = None
        if enabled:
            import wandb

            self._run = wandb.init(project=project, config=config or {}, name=run_name)

    def log(self, data: dict, step: int | None = None) -> None:
        if self.enabled and self._run is not None:
            self._run.log(data, step=step)

    def finish(self) -> None:
        if self.enabled and self._run is not None:
            self._run.finish()
