"""API contract tests against the fully-built world."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(world):
    import kaldun.engine as engine_mod

    engine_mod._engine = world.engine  # reuse the session engine
    from kaldun.api.main import create_app

    return TestClient(create_app())


def test_health_and_meta(client):
    assert client.get("/api/health").json()["ok"] is True
    meta = client.get("/api/meta").json()
    assert meta["n_states"] > 1000 and meta["z_dim"] == 128


def test_board(client):
    b = client.get("/api/board").json()
    assert len(b["cards"]) >= 6
    pinned = [c for c in b["cards"] if c["pinned"]]
    assert len(pinned) == 6
    for c in b["cards"]:
        assert 0.0 <= c["p"] <= 1.0
        assert c["band"][0] <= c["p"] <= c["band"][1] or abs(c["p"] - c["band"][0]) < 0.05


def test_question_detail_with_timeline(client):
    d = client.get("/api/questions/fed-hold-july-2026?timeline=true").json()
    assert d["rule_text"].startswith("abs_change")
    assert d["fan"]["quantiles"]["q50"]
    assert "timeline" in d and "drivers" in d["timeline"]


def test_chat_threshold(client):
    r = client.post("/api/chat", json={"text": "will brent be above 200 on 2026-09-30?"}).json()
    assert r["type"] == "threshold_answer"
    assert r["p"] < 0.35, "brent at 200 should be judged unlikely"


def test_scenario_sync_run(client):
    sid = client.post("/api/scenarios", json={"text": "assume the ceasefire fails"}).json()["scenario_id"]
    out = client.post(f"/api/scenarios/{sid}/run").json()
    assert len(out["cards"]) >= 6
    assert any(abs(c["delta"]) > 0.005 for c in out["cards"])
    stored = client.get(f"/api/scenarios/{sid}").json()
    assert stored["status"] == "done"


def test_ledger_and_state_diff(client):
    rows = client.get("/api/ledger").json()["rows"]
    assert rows, "board refresh must have written receipts"
    diff = client.get("/api/state/diff").json()
    assert diff["top_contributors"]
