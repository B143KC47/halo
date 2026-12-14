"""Offline checks of the standalone illustration and the measured aggregate."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

COMPETITION = Path(__file__).resolve().parents[2] / "competition"
SPEC = importlib.util.spec_from_file_location("openrouter_blind", COMPETITION / "openrouter_blind.py")
panel = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(panel)


def test_blinding_retains_all_candidates_and_no_identity():
    packet, key = panel.blind(panel.EXAMPLE, panel.random.Random(42))
    assert set(packet) == {"question", "reference", "answers"}
    assert set(packet["answers"]) == set(panel.SLOTS)
    assert set(key.values()) == set(panel.ROLES)
    assert all(packet["answers"][slot] == panel.EXAMPLE[role] for slot, role in key.items())
    with pytest.raises(ValueError):
        panel.blind({**panel.EXAMPLE, "extra": "omit"}, panel.random.Random(42))


def test_one_split_item_per_base_or_tuned_disagreement():
    key = dict(zip(panel.SLOTS, panel.ROLES, strict=True))
    yes = dict.fromkeys(panel.SLOTS, True)
    no = dict.fromkeys(panel.SLOTS, False)
    counts = panel.count_item([yes, yes, no], key)
    assert counts["non_unanimous_base_or_tuned"] == 1
    assert counts["tuned_majority_correct"] == 1
    assert counts["candidate_ratings"] == 9
    assert counts["judge_item_records"] == 3
    assert panel.count_item([yes, yes, dict(yes, C=False)], key)["non_unanimous_base_or_tuned"] == 0


@pytest.mark.parametrize("invalid", [{"A": "false", "B": True, "C": False}, {"A": True}, {}, None])
def test_invalid_votes_never_count(invalid):
    vote = dict.fromkeys(panel.SLOTS, True)
    with pytest.raises(ValueError):
        panel.count_item([vote, vote, invalid], dict(zip(panel.SLOTS, panel.ROLES, strict=True)))
    with pytest.raises(ValueError):
        panel.unique_keys([("A", True), ("A", False)])


def test_default_example_never_transmits(monkeypatch, capsys):
    monkeypatch.setattr(panel.sys, "argv", ["openrouter_blind.py"])
    monkeypatch.setattr(panel, "request_vote", lambda *_: pytest.fail("Unexpected network call"))
    panel.main()
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "synthetic_demo"
    assert set(panel.EXAMPLE).isdisjoint(result)


def test_live_mode_uses_one_packet_per_item_per_judge(monkeypatch, capsys, tmp_path):
    path = tmp_path / "examples.jsonl"
    path.write_text(json.dumps(panel.EXAMPLE) + "\n", encoding="utf-8")
    monkeypatch.setattr(panel.sys, "argv", ["example", "--live", "--input", str(path)])
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test")
    calls = []

    def reply(judge, packet):
        calls.append((judge, packet))
        return dict.fromkeys(panel.SLOTS, False)

    monkeypatch.setattr(panel, "request_vote", reply)
    panel.main()
    result = json.loads(capsys.readouterr().out)
    assert tuple(model for model, _ in calls) == panel.JUDGES
    assert all(packet == calls[0][1] for _, packet in calls)
    assert result["mode"] == "live" and result["candidate_ratings"] == 9


def test_counts_match_published_openrouter_receipt():
    data = COMPETITION / "artifacts"
    aggregate = json.loads((data / "openrouter_disagreement_summary.json").read_text(encoding="utf-8"))
    manifest = yaml.safe_load((COMPETITION / "submission.yaml").read_text(encoding="utf-8"))
    receipt = json.loads((data / "openrouter_blinded_panel_receipt.json").read_text(encoding="utf-8"))["report"]
    track = aggregate["tracks"][manifest["track"]]
    assert track["non_unanimous_items"] == receipt["panel"]["n_disagreements"]
    assert track["scene_delta_pp"] == receipt["clause3"]["summary"]["delta_scene_macro_pp"]
    assert track["judge_item_records"] == sum(
        judge["n_total_items"] for judge in receipt["panel"]["openrouter_usage"]["per_model"]
    )
    assert aggregate["candidate_ratings"] == 3 * aggregate["judge_item_records"] == 6372
    assert {k: v["non_unanimous_items"] for k, v in aggregate["tracks"].items()} == {
        "ft-gemma": 18,
        "ft-hf": 38,
        "ft-mistral": 31,
    }
