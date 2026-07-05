"""LLM periphery (spec §1.6): parse questions, convert edits, narrate timelines.

All roles are peripheral — the forecasting engine never depends on an LLM.
When ANTHROPIC_API_KEY is configured, an Anthropic client with Pydantic-validated
structured outputs handles the three roles; otherwise deterministic fallbacks
(regex parser, lexicon edit-converter, grounded templates) keep the full loop
working offline. Same output schemas either way.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel

from kaldun.config import Settings
from kaldun.questions.parser import ParsedQuestion, parse_question


class EditOp(BaseModel):
    """One primitive counterfactual operation."""

    kind: str  # ceasefire | geo | opec_supply | inflation | fed | demand | clamp
    direction: int = 1  # +1 escalate/raise, -1 de-escalate/cut (ignored for clamp)
    strength: float = 1.0  # 0.5 mild .. 2.0 severe
    series_id: str | None = None  # clamp only
    value: float | None = None  # clamp only
    duration_bdays: int = 10_000  # "assume X" is a standing assumption: persists through
    # the horizon unless the edit says otherwise ("for 3 months")


class ParsedEdit(BaseModel):
    ops: list[EditOp]
    description: str


class LLMAdapter:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None
        if settings.anthropic_api_key:
            try:
                import anthropic

                self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
            except Exception:
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    # ------------------------------------------------------------- question parsing
    def parse_question(self, text: str, today: date) -> ParsedQuestion:
        if self._client is not None:
            try:
                return self._parse_question_llm(text, today)
            except Exception:
                pass  # deterministic fallback below
        return parse_question(text, today)

    def _parse_question_llm(self, text: str, today: date) -> ParsedQuestion:
        from kaldun.data.panel.registry import REGISTRY
        from kaldun.questions.schema import ResolutionRule

        class ThresholdSpec(BaseModel):
            is_threshold: bool
            series_id: str | None = None
            agg: str | None = None  # value_at | min_in_window | max_in_window
            comparator: str | None = None  # > | >= | < | <=
            threshold: float | None = None
            window_end: date | None = None

        catalog = "\n".join(f"- {s.id}: {s.name} ({s.unit})" for s in REGISTRY)
        resp = self._client.messages.parse(
            model=self.settings.llm_model,
            max_tokens=2048,
            system=(
                "Map the user's forecasting question onto a panel series and a formal "
                f"threshold condition if possible. Today is {today}. Panel series:\n{catalog}"
            ),
            messages=[{"role": "user", "content": text}],
            output_format=ThresholdSpec,
        )
        spec = resp.parsed_output
        if spec and spec.is_threshold and spec.series_id and spec.window_end and spec.threshold is not None:
            rule = ResolutionRule(
                series_id=spec.series_id, agg=spec.agg or "value_at",
                window_start=today, window_end=spec.window_end,
                comparator=spec.comparator or ">", threshold=spec.threshold,
            )
            return ParsedQuestion(kind="threshold", text=text, rule=rule, horizon_date=spec.window_end)
        return ParsedQuestion(kind="free", text=text, horizon_date=today)

    # ------------------------------------------------------------- edit conversion
    def convert_edit(self, text: str) -> ParsedEdit | None:
        """LLM path; returns None to let the lexicon fallback handle it."""
        if self._client is None:
            return None
        try:
            resp = self._client.messages.parse(
                model=self.settings.llm_model,
                max_tokens=2048,
                system=(
                    "Convert the user's counterfactual assumption into primitive edit "
                    "operations for a world model. kinds: ceasefire, geo (geopolitical "
                    "tension), opec_supply, inflation, fed (policy stance), demand, or "
                    "clamp (pin a series to a value; set series_id and value). "
                    "direction: +1 escalate/raise, -1 de-escalate/cut."
                ),
                messages=[{"role": "user", "content": text}],
                output_format=ParsedEdit,
            )
            return resp.parsed_output
        except Exception:
            return None

    # ------------------------------------------------------------- narration
    def narrate(self, question_text: str, nodes: list[dict], p_base: float) -> list[str] | None:
        """One grounded sentence per node; None -> template fallback."""
        if self._client is None or not nodes:
            return None
        try:
            class Narration(BaseModel):
                sentences: list[str]

            items = "\n".join(
                f"{i + 1}. [{n['date']}] ({n['source']}) \"{n['headline']}\" measured Δp={n['delta_p']:+.3f}"
                for i, n in enumerate(nodes)
            )
            resp = self._client.messages.parse(
                model=self.settings.llm_model,
                max_tokens=2048,
                system=(
                    "Write exactly one connective sentence per retrieved evidence item, in "
                    "order, explaining how it moves the forecast. Be strictly grounded: "
                    "reference only the given items and their measured Δp values. "
                    "Never introduce outside facts."
                ),
                messages=[{
                    "role": "user",
                    "content": f"Question: {question_text}\nBaseline p={p_base:.2f}\nEvidence:\n{items}",
                }],
                output_format=Narration,
            )
            out = resp.parsed_output
            if out and len(out.sentences) == len(nodes):
                return out.sentences
        except Exception:
            pass
        return None


_adapter: LLMAdapter | None = None


def get_llm(settings: Settings) -> LLMAdapter:
    global _adapter
    if _adapter is None:
        _adapter = LLMAdapter(settings)
    return _adapter
