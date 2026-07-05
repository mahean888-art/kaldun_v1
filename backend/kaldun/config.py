"""Central configuration. Every sandbox/production swap is a setting, not a code change."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KALDUN_", env_file=str(REPO_ROOT / ".env"), extra="ignore"
    )

    # --- paths / storage -------------------------------------------------
    data_dir: Path = REPO_ROOT / "data"
    db_url: str | None = None  # default: sqlite file under data_dir; prod: postgres URL

    # --- determinism ------------------------------------------------------
    seed: int = 7

    # --- world clock ------------------------------------------------------
    world_start: date = date(2016, 7, 1)
    asof_date: date = date(2026, 7, 2)  # evidence cutoff = "today" for the demo
    sim_end: date = date(2027, 12, 31)  # generator's hidden future (resolutions, tests)

    # --- data sources -----------------------------------------------------
    panel_source: str = "synthetic"  # synthetic | live
    news_source: str = "synthetic"  # synthetic | live

    # --- text encoder -----------------------------------------------------
    text_backend: str = "hashing"  # hashing | sentence-transformers
    st_model_name: str = "BAAI/bge-small-en-v1.5"  # or BAAI/bge-large-en-v1.5 on a GPU box
    embed_dim: int = 384
    n_buckets: int = 8  # must equal len(CANONICAL_BUCKETS)
    bucket_proj_dim: int = 48  # room for content direction, not just activity level

    # --- model dimensions ---------------------------------------------------
    z_dim: int = 128
    obs_dim: int = 128
    fusion_hidden: int = 256

    # --- training -----------------------------------------------------------
    lr: float = 2e-3
    epochs: int = 60
    lambda_prop: float = 1.0
    train_end: date = date(2024, 12, 31)  # train: [world_start, train_end]
    val_end: date = date(2025, 12, 31)  # val (calibration fit): (train_end, val_end]
    device: str = "cpu"  # cuda on a GPU box

    # --- rollouts -------------------------------------------------------------
    n_paths: int = 500  # board refresh
    n_paths_interactive: int = 256  # scenario edits / attribution
    max_horizon_days: int = 560

    # --- attribution ------------------------------------------------------------
    occlusion_window_days: int = 30
    timeline_max_events: int = 8

    # --- LLM periphery (parsing / edit conversion / narration) --------------------
    anthropic_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("KALDUN_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
    )
    llm_model: str = "claude-opus-4-8"

    # --- serving --------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    @property
    def database_url(self) -> str:
        if self.db_url:
            return self.db_url
        return f"sqlite:///{self.data_dir / 'kaldun.db'}"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.artifacts_dir, self.eval_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


def reset_settings_cache() -> None:
    """Used by tests to re-read env."""
    get_settings.cache_clear()
