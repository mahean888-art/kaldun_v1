"""Weekly loop (spec §1.7): fine-tune dynamics + decoders on the rolling window
and newly resolved questions; refit calibration; re-score the frozen eval sets;
deploy only on no-regression. Exits nonzero when the gate fails so CI/cron can alert.
"""

from __future__ import annotations

import json
import shutil

from kaldun.config import Settings
from kaldun.engine import reset_engine
from kaldun.model.calibrate import run_backtest
from kaldun.model.train import train

GATE_TOLERANCE = 1.02  # new Brier must be <= old x 1.02 on the frozen eval


def run_weekly(settings: Settings) -> dict:
    model_path = settings.artifacts_dir / "model_v0.pt"
    report_path = settings.artifacts_dir / "calibration_report.json"
    backup_model = settings.artifacts_dir / "model_prev.pt"
    backup_report = settings.artifacts_dir / "calibration_report_prev.json"

    old_brier = None
    if report_path.exists():
        old = json.loads(report_path.read_text())
        old_brier = old.get("splits", {}).get("test", {}).get("brier_cal")
        shutil.copy(report_path, backup_report)
    if model_path.exists():
        shutil.copy(model_path, backup_model)

    # fine-tune from the deployed weights at a gentler learning rate
    ft_settings = settings.model_copy(update={"lr": settings.lr * 0.25})
    metrics = train(ft_settings, epochs=15, resume_from=str(backup_model) if backup_model.exists() else None)
    report = run_backtest(settings)
    new_brier = report.get("splits", {}).get("test", {}).get("brier_cal")

    passed = old_brier is None or (new_brier is not None and new_brier <= old_brier * GATE_TOLERANCE)
    if not passed and backup_model.exists():
        shutil.copy(backup_model, model_path)  # roll back: keep the deployed model
        shutil.copy(backup_report, report_path)

    reset_engine()
    out = {
        "gate_passed": bool(passed),
        "old_brier_test": old_brier,
        "new_brier_test": new_brier,
        "tolerance": GATE_TOLERANCE,
        "epochs": metrics.get("epochs_ran"),
        "deployed": bool(passed),
    }
    (settings.artifacts_dir / "weekly_last.json").write_text(json.dumps(out, indent=1))
    return out
