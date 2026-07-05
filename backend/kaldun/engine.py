"""The foresight engine: one latent state answers every question.

Loads the deployed model + state history once; every board question, chat
question, and counterfactual scenario is decoded from the *same* shared rollout
set (per scenario), so cross-question coherence is structural, not incidental.
Counterfactual runs reuse the baseline's random seed (common random numbers),
so card deltas measure the edit, not sampling noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
import torch
from sqlalchemy import select

from kaldun.config import Settings, get_settings
from kaldun.data.asof import AsOfTensor
from kaldun.data.ingest import load_tensor_artifact, load_truth
from kaldun.db import Question, WorldState, from_blob, init_db, session_scope
from kaldun.model.calibrate import apply_calibration
from kaldun.model.core import WorldModel, load_model
from kaldun.model.rollout import Clamp, Injection, RolloutResult, RolloutSpec, rollout
from kaldun.questions.schema import ResolutionRule, eval_on_paths

BOARD_PATHS_SEED_STRIDE = 1000


@dataclass
class Answer:
    question_id: str
    p_raw: float
    p_cal: float
    band_low: float
    band_high: float
    method: str
    horizon_days: int
    outcomes: np.ndarray  # bool per path (for miner impact ranking)


@dataclass
class ScenarioPlan:
    text: str
    kind: str  # evidence | clamp | mixed
    injections: list[Injection] = field(default_factory=list)
    clamps: list[Clamp] = field(default_factory=list)
    description: str = ""
    headlines: list[str] = field(default_factory=list)

    def payload(self) -> dict:
        return {
            "description": self.description,
            "headlines": self.headlines,
            "clamps": [
                {"series_id": c.series_id, "value": c.value,
                 "start_offset": c.start_offset, "end_offset": c.end_offset}
                for c in self.clamps
            ],
            "injections": [
                {"bucket_id": inj.bucket_id, "count": inj.count,
                 "start_offset": inj.start_offset, "end_offset": inj.end_offset}
                for inj in self.injections
            ],
        }


def _wilson(k: float, n: int, z: float = 1.64) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


class Engine:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.tensor: AsOfTensor = load_tensor_artifact(self.settings)
        self.model: WorldModel
        self.model, self.model_version, self.train_metrics = load_model(
            self.settings.artifacts_dir / "model_v0.pt"
        )
        try:
            import joblib

            self.calibrators = joblib.load(self.settings.artifacts_dir / "calibrators.joblib")
        except FileNotFoundError:
            self.calibrators = {}
        self.truth = load_truth(self.settings)
        init_db()
        self.Z = self._load_states()
        self.current_idx = len(self.tensor.dates) - 1
        self.asof: date = self.tensor.dates[self.current_idx].date()
        self.sidx = {s: i for i, s in enumerate(self.tensor.series_ids)}
        self._rollout_cache: dict[tuple, RolloutResult] = {}

    # ------------------------------------------------------------------ states
    def _load_states(self) -> torch.Tensor:
        with session_scope() as s:
            rows = s.execute(
                select(WorldState).where(WorldState.model_version == self.model_version).order_by(WorldState.date)
            ).scalars().all()
        if len(rows) == len(self.tensor.dates):
            return torch.from_numpy(np.stack([from_blob(r.z) for r in rows]))
        with torch.no_grad():  # fallback: recompute
            return self.model.filter_sequence(
                torch.from_numpy(self.tensor.X),
                torch.from_numpy(self.tensor.bucket_emb),
                torch.from_numpy(self.tensor.bucket_n),
            )

    # ------------------------------------------------------------------ questions
    def load_questions(self, include_mined: bool = True) -> list[Question]:
        with session_scope() as s:
            qs = s.execute(select(Question).where(Question.status == "open")).scalars().all()
        qs = [q for q in qs if q.pinned or include_mined]
        return sorted(qs, key=lambda q: (not q.pinned, q.horizon_date))

    def rule_of(self, q: Question) -> ResolutionRule:
        return ResolutionRule(**q.rule)

    # ------------------------------------------------------------------ rollouts
    def board_horizon_bdays(self, rules: list[ResolutionRule]) -> int:
        last = max(pd.Timestamp(r.window_end) + pd.Timedelta(days=r.path_lag_days) for r in rules)
        h = int(np.busday_count(self.asof, last.date())) + 3
        return min(max(h, 10), int(self.settings.max_horizon_days * 5 / 7))

    def shared_paths(
        self,
        horizon_bdays: int,
        n_paths: int | None = None,
        plan: ScenarioPlan | None = None,
        cache_key: str = "baseline",
    ) -> RolloutResult:
        n = n_paths or self.settings.n_paths
        key = (cache_key, horizon_bdays, n, self.model_version)
        if key not in self._rollout_cache:
            spec = RolloutSpec(
                horizon_bdays=horizon_bdays,
                n_paths=n,
                seed=self.settings.seed * BOARD_PATHS_SEED_STRIDE + self.current_idx,  # CRN across scenarios
                injections=plan.injections if plan else [],
                clamps=plan.clamps if plan else [],
            )
            self._rollout_cache[key] = rollout(self.model, self.tensor, self.Z[self.current_idx],
                                               self.current_idx, spec)
            if len(self._rollout_cache) > 24:
                self._rollout_cache.pop(next(iter(self._rollout_cache)))
        return self._rollout_cache[key]

    # ------------------------------------------------------------------ answering
    def answer_with_paths(self, question_id: str, rule: ResolutionRule, res: RolloutResult) -> Answer:
        j = self.sidx[rule.series_id]
        outcomes = eval_on_paths(
            rule,
            history_vals=self.tensor.levels[:, j],
            history_dates=self.tensor.dates,
            path_vals=res.levels[rule.series_id],
            path_dates=res.dates,
        )
        n = len(outcomes)
        k = int(outcomes.sum())
        p_raw = (k + 1) / (n + 2)
        horizon_days = max(1, (rule.window_end - self.asof).days)
        p_cal = apply_calibration(self.calibrators, p_raw, horizon_days)
        lo_raw, hi_raw = _wilson(k, n)
        # sampling uncertainty lives in count space; isotonic is a step function, so
        # carry the raw Wilson half-width around the calibrated point
        half = (hi_raw - lo_raw) / 2
        return Answer(
            question_id=question_id, p_raw=round(p_raw, 4), p_cal=round(p_cal, 4),
            band_low=round(max(0.0, p_cal - half), 4), band_high=round(min(1.0, p_cal + half), 4),
            method="rollout_count", horizon_days=horizon_days, outcomes=outcomes,
        )

    def answer_free_text(self, text: str, horizon_date: date,
                         rule: ResolutionRule | None = None) -> Answer:
        from kaldun.encoder.text import get_text_encoder

        enc = get_text_encoder(self.settings)
        q_emb = torch.from_numpy(enc.encode([text]))
        h = max(1, (horizon_date - self.asof).days)
        q_num = torch.zeros(1, 2)
        if rule is not None and rule.series_id in self.sidx:
            # structured numerics, same features the auto-corpus trains on
            from kaldun.model.baselines import ThresholdBaselines

            if not hasattr(self, "_baselines"):
                self._baselines = ThresholdBaselines(self.tensor, self.settings.train_end)
            cur = float(self.tensor.levels[self.current_idx, self.sidx[rule.series_id]])
            sigma = self._baselines.sigma[(rule.series_id, self._baselines._h(h))]
            gap = (rule.threshold - cur) / max(sigma, 1e-6)
            q_num[0, 0] = float(np.clip(gap, -4.0, 4.0))
            q_num[0, 1] = 1.0 if rule.comparator in (">", ">=") else -1.0
        with torch.no_grad():
            logit = self.model.prop_logit(
                self.Z[self.current_idx].unsqueeze(0), q_emb, torch.tensor([h]), q_num
            )
            p_raw = float(torch.sigmoid(logit)[0])
        p_cal = apply_calibration(self.calibrators, p_raw, h)
        return Answer(
            question_id="freeform", p_raw=round(p_raw, 4), p_cal=round(p_cal, 4),
            band_low=round(max(0.0, p_cal - 0.08), 4), band_high=round(min(1.0, p_cal + 0.08), 4),
            method="prop_head", horizon_days=h, outcomes=np.zeros(0, dtype=bool),
        )

    def board_answers(self, plan: ScenarioPlan | None = None, scenario_id: str | None = None,
                      n_paths: int | None = None) -> dict[str, Answer]:
        qs = self.load_questions()
        rules = {q.id: self.rule_of(q) for q in qs}
        horizon = self.board_horizon_bdays(list(rules.values()))
        res = self.shared_paths(horizon, n_paths=n_paths, plan=plan,
                                cache_key=scenario_id or "baseline")
        return {qid: self.answer_with_paths(qid, rule, res) for qid, rule in rules.items()}

    # ------------------------------------------------------------------ fan charts
    def fan(self, series_id: str, horizon_bdays: int = 135, plan: ScenarioPlan | None = None,
            cache_key: str = "baseline") -> dict:
        res = self.shared_paths(horizon_bdays, plan=plan, cache_key=cache_key)
        hist_n = 90
        hist = self.tensor.levels[-hist_n:, self.sidx[series_id]]
        return {
            "series_id": series_id,
            "history": {
                "dates": [d.date().isoformat() for d in self.tensor.dates[-hist_n:]],
                "values": [round(float(v), 3) for v in hist],
            },
            "future_dates": [d.date().isoformat() for d in res.dates],
            "quantiles": {
                k: [round(float(v), 3) for v in vals]
                for k, vals in res.quantiles(series_id).items()
            },
        }

    # ------------------------------------------------------------------ state diff
    def state_diff(self, back: int = 1) -> dict:
        """What changed since yesterday: ||z_t - z_{t-1}|| attributed through fusion inputs."""
        t = self.current_idx
        t0 = max(0, t - back)
        z_prev, z_now = self.Z[t0], self.Z[t]
        delta = float(torch.linalg.norm(z_now - z_prev))

        X = torch.from_numpy(self.tensor.X[t : t + 1])
        Bemb = torch.from_numpy(self.tensor.bucket_emb[t : t + 1])
        Bn = torch.from_numpy(self.tensor.bucket_n[t : t + 1])
        with torch.no_grad():
            base_next = self.model.step(self.model.fuse(X, Bemb, Bn), z_prev.unsqueeze(0))
            contribs = []
            for k, name in enumerate(self.tensor.bucket_names):
                if float(Bn[0, k]) == 0:
                    continue
                B2, N2 = Bemb.clone(), Bn.clone()
                B2[0, k] = 0
                N2[0, k] = 0
                alt = self.model.step(self.model.fuse(X, B2, N2), z_prev.unsqueeze(0))
                contribs.append({"input": f"news:{name}", "contribution":
                                 round(float(torch.linalg.norm(base_next - alt)), 4)})
            from kaldun.data.panel.registry import REGISTRY

            blocks = sorted({s.block for s in REGISTRY})
            for block in blocks:
                idxs = [self.sidx[s.id] for s in REGISTRY if s.block == block]
                X2 = X.clone()
                S = self.tensor.n_series
                for j in idxs:
                    X2[0, j] = float(self.tensor.X[t0, j])
                    X2[0, S + j] = 0.0
                alt = self.model.step(self.model.fuse(X2, Bemb, Bn), z_prev.unsqueeze(0))
                contribs.append({"input": f"panel:{block}", "contribution":
                                 round(float(torch.linalg.norm(base_next - alt)), 4)})
        contribs.sort(key=lambda c: -c["contribution"])
        return {
            "date": self.asof.isoformat(),
            "prev_date": self.tensor.dates[t0].date().isoformat(),
            "delta_norm": round(delta, 4),
            "top_contributors": contribs[:8],
        }


_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine


def reset_engine() -> None:
    global _engine
    _engine = None
