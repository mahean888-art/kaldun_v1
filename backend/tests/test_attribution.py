"""Attribution must recover the generator's planted drivers — a check real-data
systems cannot even express (spec: the synthetic world's ground-truth event log)."""

from kaldun.attribution.occlusion import attribute_question
from kaldun.attribution.timeline import build_timeline
from kaldun.questions.board import PINNED


def test_energy_question_attributes_to_energy_or_geopolitics(world):
    q = next(p for p in PINNED if p["id"] == "gas-3p70-by-july-31")
    attr = attribute_question(world.engine, q["id"], q["rule"], n_paths=96)
    assert attr.drivers, "occlusion must produce ranked drivers"
    top_keys = [d["key"] for d in attr.drivers[:4]]
    assert any(k in ("geopolitics", "energy_supply", "energy_market", "energy") for k in top_keys), (
        f"expected an energy/geopolitics driver in the top 4, got {top_keys}"
    )


def test_timeline_nodes_are_chronological_and_grounded(world):
    q = next(p for p in PINNED if p["id"] == "cpi-july-above-4p2")
    attr = attribute_question(world.engine, q["id"], q["rule"], n_paths=96)
    tl = build_timeline(world.engine, q["text"], attr)
    dates = [n["date"] for n in tl["nodes"]]
    assert dates == sorted(dates)
    for n in tl["nodes"]:
        assert n["headline"] and n["source"] and isinstance(n["delta_p"], float)
        assert n["narration"], "every node carries one grounded sentence"
