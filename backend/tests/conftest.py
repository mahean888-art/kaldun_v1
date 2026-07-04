"""Hermetic test world: a smaller (5-year) instance of the full pipeline, built
once per session in a temp directory. Same code path as the demo, just shorter
history and fewer epochs/paths so CI stays in minutes.
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

_TMP = tempfile.mkdtemp(prefix="kaldun_test_")
os.environ.update(
    {
        "KALDUN_DATA_DIR": os.path.join(_TMP, "data"),
        "KALDUN_DB_URL": f"sqlite:///{os.path.join(_TMP, 'kaldun_test.db')}",
        "KALDUN_WORLD_START": "2021-07-01",
        "KALDUN_EPOCHS": "14",
        "KALDUN_N_PATHS": "128",
        "KALDUN_N_PATHS_INTERACTIVE": "96",
    }
)

import pytest  # noqa: E402

from kaldun.config import get_settings, reset_settings_cache  # noqa: E402


@pytest.fixture(scope="session")
def world():
    """Full pipeline once: ingest -> tensor -> questions -> train -> engine + board."""
    reset_settings_cache()
    settings = get_settings()

    from kaldun.data.ingest import build_tensor, ingest, load_tensor_artifact, load_truth
    from kaldun.model.train import train
    from kaldun.questions.autogen import generate_questions

    stats = ingest(settings)
    tensor = build_tensor(settings)
    qdf = generate_questions(settings, tensor, load_truth(settings))
    metrics = train(settings)

    from kaldun.boardops import refresh_board, seed_board
    from kaldun.engine import Engine

    engine = Engine(settings)
    board_ids = seed_board(engine)
    cards = refresh_board(engine)

    return SimpleNamespace(
        settings=settings,
        tensor=load_tensor_artifact(settings),
        truth=load_truth(settings),
        engine=engine,
        stats=stats,
        qdf=qdf,
        metrics=metrics,
        board_ids=board_ids,
        cards=cards,
    )
