"""Thin stdlib subprocess adapter for the smart-betting-system Rust CLI.

Strictly virtual/simulation-only: communicates solely via stdin/stdout JSON
with the compiled local binary.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def default_binary() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "target" / "release" / "smart-betting-system"


def _invoke(subcommand: str, payload: dict[str, Any], binary: Path | None = None) -> dict[str, Any]:
    exe = Path(binary) if binary is not None else default_binary()
    proc = subprocess.run(
        [str(exe), subcommand],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        msg = proc.stderr.strip() or f"{subcommand} failed with exit code {proc.returncode}"
        raise RuntimeError(msg)
    return json.loads(proc.stdout)


def fit(
    matches: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    binary: Path | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"matches": matches}
    if config is not None:
        payload["config"] = config
    return _invoke("fit", payload, binary=binary)


def predict(
    params: dict[str, Any],
    fixtures: list[dict[str, Any]],
    max_goals: int = 10,
    binary: Path | None = None,
) -> dict[str, Any]:
    return _invoke(
        "predict",
        {"params": params, "fixtures": fixtures, "max_goals": max_goals},
        binary=binary,
    )


def simulate(
    config: dict[str, Any],
    events: list[dict[str, Any]],
    binary: Path | None = None,
) -> dict[str, Any]:
    return _invoke("simulate", {"config": config, "events": events}, binary=binary)
