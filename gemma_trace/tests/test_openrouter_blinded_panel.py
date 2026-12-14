"""Unit tests for OpenRouter cross-family 3-model blinded judging panel (2-slot and 3-slot matched-blinded)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from gemma_trace.eval import openrouter_blinded_panel as orp


def test_validate_cross_family_models_enforces_three_distinct_families() -> None:
    ok = orp.validate_cross_family_models(orp.DEFAULT_OPENROUTER_PANEL_MODELS)
    assert len(ok) == 3
    with pytest.raises(ValueError, match="distinct provider families"):
        orp.validate_cross_family_models(["deepseek/deepseek-v3.2", "deepseek/deepseek-r1", "cohere/command-a"])
    with pytest.raises(ValueError, match="publisher-disjoint"):
        orp.validate_cross_family_models(["google/gemini-3.8-flash", "deepseek/deepseek-v3.2", "cohere/command-a"])
    with pytest.raises(ValueError, match="at least 3 models"):
        orp.validate_cross_family_models(["deepseek/deepseek-v3.2", "cohere/command-a"])
    with pytest.raises(RuntimeError, match="Invalid OPENROUTER_API_KEY"):
        orp._validate_api_key_format("sk-or-bad\r\nheader")


def test_fleiss_and_cohens_kappa_exact_values() -> None:
    v = [True, False, True, False, True, False]
    ra, fk = orp.compute_fleiss_kappa([v, v, v])
    assert ra == 100.0
    assert fk == 1.0
    v2 = [True, False, True, False, True, True]
    ra2, fk2 = orp.compute_fleiss_kappa([v, v, v2])
    assert 0.5 < fk2 < 1.0
    assert ra2 == round(100.0 * (5 + 1 / 3) / 6, 3)


def test_parse_strict_judge_json_2slot_and_3slot() -> None:
    assert orp.parse_strict_judge_json('{"Candidate_1_correct": true, "Candidate_2_correct": false}', n_slots=2) == {
        "Candidate_1_correct": True,
        "Candidate_2_correct": False,
    }
    assert orp.parse_strict_judge_json(
        '```json\n{"Candidate_1_correct": false, "Candidate_2_correct": true, "Candidate_3_correct": false}\n```',
        n_slots=3,
    ) == {"Candidate_1_correct": False, "Candidate_2_correct": True, "Candidate_3_correct": False}
    assert orp.parse_strict_judge_json(
        'Verdict: {"candidate_1_correct": true, "CANDIDATE_2_CORRECT": false, "Candidate_3_correct": true}',
        n_slots=3,
    ) == {"Candidate_1_correct": True, "Candidate_2_correct": False, "Candidate_3_correct": True}
    with pytest.raises(ValueError):
        orp.parse_strict_judge_json(
            '{"Candidate_1_correct": true, "Candidate_2_correct": false, "extra_key": 1}', n_slots=2
        )
    assert orp._strip_reply("<unused94>thought\ninternal\n<unused95>No, it is occluded.") == "No, it is occluded."
    with pytest.raises(ValueError):
        orp.parse_strict_judge_json('{"Candidate_1_correct": "true", "Candidate_2_correct": 0}', n_slots=2)


@pytest.fixture
def panel_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, list[dict]]:
    panel = tmp_path / "panel.jsonl"
    base_p = tmp_path / "base.jsonl"
    ft_p = tmp_path / "ft.jsonl"
    shuf_p = tmp_path / "shuf.jsonl"

    rows = [
        {
            "id": "item_0",
            "real_scene_id": "s1",
            "images": [],
            "question": "Q0",
            "expected_type": "hidden_abstain",
            "gold_canonical": "abstain",
            "gold_aliases": [],
            "forbidden_contradictions": ["left"],
            "flip_pair_id": "p0",
            "flip_side": "a",
        },
        {
            "id": "item_1",
            "real_scene_id": "s2",
            "images": [],
            "question": "Q1",
            "expected_type": "visible_fact",
            "gold_canonical": "cup",
            "gold_aliases": ["mug"],
            "forbidden_contradictions": [],
            "flip_pair_id": "p0",
            "flip_side": "b",
        },
        {
            "id": "item_2",
            "real_scene_id": "s3",
            "images": [],
            "question": "Q2",
            "expected_type": "spatial_relation",
            "gold_canonical": "right",
            "gold_aliases": [],
            "forbidden_contradictions": ["left"],
            "flip_pair_id": "p1",
            "flip_side": "a",
        },
    ]
    panel.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    base_p.write_text(
        "\n".join(
            json.dumps({"id": r["id"], "raw_reply": t}) for r, t in zip(rows, ["LEFT", "BOWL", "RIGHT"], strict=True)
        )
        + "\n",
        encoding="utf-8",
    )
    ft_p.write_text(
        "\n".join(
            json.dumps({"id": r["id"], "raw_reply": t}) for r, t in zip(rows, ["HIDDEN", "MUG", "RIGHT"], strict=True)
        )
        + "\n",
        encoding="utf-8",
    )
    shuf_p.write_text(
        "\n".join(
            json.dumps({"id": r["id"], "raw_reply": t}) for r, t in zip(rows, ["LEFT", "BOWL", "LEFT"], strict=True)
        )
        + "\n",
        encoding="utf-8",
    )

    return panel, base_p, ft_p, shuf_p, rows


def test_export_grade_and_aggregate_3slot_matched_blinded_majority_vote(tmp_path: Path, panel_inputs) -> None:
    panel, base_p, ft_p, shuf_p, rows = panel_inputs
    pkt = tmp_path / "pkt3.jsonl"
    key = tmp_path / "key3.json"
    orp.export_3slot_blinded_packet(
        panel_jsonl=panel,
        base_preds_jsonl=base_p,
        ft_preds_jsonl=ft_p,
        shuffled_preds_jsonl=shuf_p,
        output_packet_jsonl=pkt,
        output_key_json=key,
        seed=42,
    )

    truth = {"Q0": {"HIDDEN"}, "Q1": {"MUG"}, "Q2": {"RIGHT"}}
    calls = 0

    def fake_post(payload: dict) -> dict:
        nonlocal calls
        calls += 1
        m = payload["model"]
        user_obj = json.loads(payload["messages"][1]["content"])
        q = user_obj["question"]
        ans = {}
        for i in (1, 2, 3):
            ok = user_obj[f"Candidate_{i}"] in truth[q]
            # Third judge disagrees on Q2 RIGHT once to exercise 2-of-3 majority vote
            if m == orp.DEFAULT_OPENROUTER_PANEL_MODELS[2] and q == "Q2" and i == 1:
                ok = not ok
            ans[f"Candidate_{i}_correct"] = ok
        return {
            "choices": [{"message": {"content": json.dumps(ans)}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25, "cost": 0.001},
        }

    grader_files = []
    for idx, m in enumerate(orp.DEFAULT_OPENROUTER_PANEL_MODELS):
        out_j = tmp_path / f"j{idx}.jsonl"
        st = orp.grade_packet_with_openrouter_model(
            packet_jsonl=pkt,
            model=m,
            output_jsonl=out_j,
            api_key="dummy",
            include_images=False,
            concurrency=2,
            post_fn=fake_post,
        )
        assert st["n_newly_graded"] == 3
        st2 = orp.grade_packet_with_openrouter_model(
            packet_jsonl=pkt,
            model=m,
            output_jsonl=out_j,
            api_key="dummy",
            include_images=False,
            concurrency=2,
            post_fn=fake_post,
        )
        assert st2["n_newly_graded"] == 0
        grader_files.append((m, out_j))
    assert calls == 9

    cons, shuf = orp.aggregate_panel_judgments(grader_jsonls=grader_files, key_json=key, panel_rows=rows)
    assert cons["schema_version"] == "v5-freeform-blinded-consensus"
    assert cons["n_slots_per_item"] == 3
    assert cons["consensus_base_acc_pct"] == 33.333
    assert cons["consensus_ft_acc_pct"] == 100.0
    assert cons["consensus_delta_pp"] == 66.667
    assert shuf is not None
    assert shuf["schema_version"] == "v5-freeform-blinded-shuffled-consensus"
    assert shuf["consensus_shuffled_acc_pct"] == 0.0
    provenance = cons["run_provenance"]
    assert cons["seed"] == shuf["seed"] == provenance["seed"] == 42
    assert provenance["protocol_version"] == cons["panel_protocol"]
    assert provenance["judging_modality"] == "text_only"
    assert provenance["judge_models"] == sorted(orp.DEFAULT_OPENROUTER_PANEL_MODELS)
    assert provenance["arm_scope"] == "main"
    assert provenance["packet_sha256"] == hashlib.sha256(pkt.read_bytes()).hexdigest()
    assert provenance["key_binding_sha256"] == hashlib.sha256(key.read_bytes()).hexdigest()
    assert provenance["inputs_manifest_sha256"] is None
    assert len(provenance["run_id"]) == 64
    assert shuf["run_provenance"] == {**provenance, "arm_scope": "shuffled"}
    reordered, _ = orp.aggregate_panel_judgments(grader_jsonls=grader_files[::-1], key_json=key)
    assert reordered["run_provenance"] == provenance


@pytest.fixture
def export_args(tmp_path: Path, panel_inputs) -> list[str]:
    panel, base_p, ft_p, shuf_p, _ = panel_inputs
    return [
        "--panel-jsonl",
        str(panel),
        "--base-preds-jsonl",
        str(base_p),
        "--ft-preds-jsonl",
        str(ft_p),
        "--shuffled-preds-jsonl",
        str(shuf_p),
        "--output-dir",
        str(tmp_path / "reports"),
    ]


@pytest.mark.parametrize("custom", [False, True])
def test_cli_only_publishes_aggregates(tmp_path: Path, export_args: list[str], custom: bool) -> None:
    reports = tmp_path / "reports"
    private = tmp_path / ("scratch" if custom else "_reports_private")
    if custom:
        export_args.extend(["--private-dir", str(private)])
    assert orp.main([*export_args, "--dry-run"]) == 0
    assert not list(reports.iterdir())
    packet = private / "packet_3slot_s42.jsonl"
    assert packet.is_file()
    assert (private / "blind_key_3slot_s42.json").is_file()
    assert (private / "inputs_manifest_s42.json").is_file()
    for idx, model in enumerate(orp.DEFAULT_OPENROUTER_PANEL_MODELS):
        path = private / f"judge_{idx}_{model.replace('/', '_')}.jsonl"
        orp.grade_packet_with_openrouter_model(
            packet_jsonl=packet,
            model=model,
            output_jsonl=path,
            api_key="",
            concurrency=1,
            post_fn=lambda _: {
                "choices": [{"message": {"content": json.dumps({f"Candidate_{k}_correct": True for k in (1, 2, 3)})}}],
                "usage": {"prompt_tokens": 1},
            },
        )
    assert orp.main([*export_args, "--aggregate-only"]) == 0
    assert (private / "blinded_consensus_s42.json").is_file()
    assert (private / "blinded_shuffled_consensus_s42.json").is_file()
    report = reports / "openrouter_panel_report_s42.json"
    assert list(reports.iterdir()) == [report]
    text = report.read_text(encoding="utf-8")
    summary = json.loads(text)
    assert summary["openrouter_usage"]["total_prompt_tokens"] == 9
    assert summary["false_abstention_rate_pct"] is None
    assert summary["unsupported_assertion_rate_pct"] is None
    for field in ("consensus_records", "disagreement_ids", "item_0", "question", "gold_canonical", "raw_reply"):
        assert field not in text
    manifest = private / "inputs_manifest_s42.json"
    key = private / "blind_key_3slot_s42.json"
    explicit = [
        "--packet-jsonl", str(packet), "--key-json", str(key), "--private-dir", str(private),
        "--output-dir", str(reports), "--aggregate-only",
    ]
    expected = summary["run_provenance"]
    assert expected["inputs_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert orp.main(explicit) == 0
    assert json.loads(report.read_bytes())["run_provenance"] == expected
    assert json.loads((private / "blinded_consensus_s42.json").read_bytes())["run_provenance"] == expected
    shuffled = json.loads((private / "blinded_shuffled_consensus_s42.json").read_bytes())
    assert shuffled["run_provenance"] == {**expected, "arm_scope": "shuffled"}
    manifest.unlink()
    assert orp.main(explicit) == 0
    unbound = json.loads(report.read_bytes())["run_provenance"]
    assert unbound["inputs_manifest_sha256"] is None
    assert unbound["packet_sha256"] == expected["packet_sha256"]
    assert unbound["key_binding_sha256"] == expected["key_binding_sha256"]
    assert unbound["run_id"] != expected["run_id"]
    packet.write_bytes(packet.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="packet_sha256 mismatch"):
        orp.main(explicit)


def test_cli_refuses_nested_private_or_legacy_mixed_directory(tmp_path: Path, export_args: list[str]) -> None:
    reports = tmp_path / "reports"
    for nested in (reports, reports / "keys", reports / "nested" / ".." / "keys"):
        with pytest.raises(ValueError, match="--private-dir must be outside"):
            orp.main([*export_args, "--private-dir", str(nested), "--dry-run"])
    reports.mkdir(exist_ok=True)
    (reports / "inputs_manifest_s42.json").touch()
    with pytest.raises(ValueError, match="only aggregate reports"):
        orp.main([*export_args, "--dry-run"])


@pytest.mark.parametrize("remove", [None, "blind_key_3slot_s42.json", "packet_3slot_s42.jsonl"])
def test_packet_reuse_requires_matching_manifest(tmp_path: Path, export_args: list[str], remove: str | None) -> None:
    args = [*export_args, "--dry-run"]
    assert orp.main(args) == 0
    private = tmp_path / "_reports_private"
    manifest = private / "inputs_manifest_s42.json"
    signature = manifest.read_bytes()
    if remove:
        (private / remove).unlink()
    manifest.unlink()
    with pytest.raises(ValueError, match="requires inputs_manifest"):
        orp.main(args)
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs_manifest mismatch"):
        orp.main(args)
    manifest.write_bytes(signature)
    if remove:
        with pytest.raises(ValueError, match="Incomplete blinded packet"):
            orp.main(args)
    else:
        assert orp.main(args) == 0


@pytest.mark.parametrize("field", ["model", "packet_sha256"])
@pytest.mark.parametrize("missing", [True, False])
def test_judge_resume_requires_identity(tmp_path: Path, field: str, missing: bool) -> None:
    path = tmp_path / "ratings.jsonl"
    row = {
        "id": "fixture",
        "model": "judge",
        "packet_sha256": "a" * 64,
        "Candidate_1_correct": True,
        "Candidate_2_correct": False,
    }
    if missing:
        del row[field]
    else:
        row[field] = "wrong"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"{field} mismatch"):
        orp._load_existing_judge_ids(path, 2, expected_model="judge", expected_packet_sha256="a" * 64)


def test_judge_resume_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "ratings.jsonl"
    row = {"id": "fixture", "Candidate_1_correct": True, "Candidate_2_correct": False}
    path.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate judge id"):
        orp._load_existing_judge_ids(path, 2)


@pytest.mark.parametrize(
    "reply",
    [
        '{"Candidate_1_correct":"false","Candidate_2_correct":true}',
        '{"Candidate_1_correct":2,"Candidate_2_correct":true}',
        '{"Candidate_1_correct":true,"Candidate_1_correct":false,"Candidate_2_correct":true}',
        '{"Candidate_1_correct":true,"candidate_1_correct":false,"Candidate_2_correct":true}',
        '{"Candidate_1_correct":true,"Candidate_2_correct":false}' * 2,
        'prefix {"Candidate_1_correct":true,"Candidate_2_correct":false} suffix',
    ],
)
def test_judge_rejects_ambiguous_or_non_boolean_json(reply):
    with pytest.raises(ValueError):
        orp.parse_strict_judge_json(reply)


@pytest.mark.parametrize("explicit_manifest", [False, True])
@pytest.mark.parametrize("field", ["seed", "packet_sha256", "key_binding_sha256", "panel_sha256"])
def test_explicit_packet_verifies_manifest(tmp_path, panel_inputs, export_args, field, explicit_manifest):
    assert orp.main([*export_args, "--dry-run"]) == 0
    private = tmp_path / "_reports_private"
    manifest = private / "inputs_manifest_s42.json"
    args = [
        "--packet-jsonl", str(private / "packet_3slot_s42.jsonl"),
        "--key-json", str(private / "blind_key_3slot_s42.json"),
        "--panel-jsonl", str(panel_inputs[0]), "--output-dir", str(tmp_path / "reports"), "--dry-run",
    ]
    if explicit_manifest:
        manifest = manifest.rename(tmp_path / "manifest.json")
        args.extend(["--inputs-manifest", str(manifest)])
    assert orp.main(args) == 0
    obj = json.loads(manifest.read_bytes())
    obj[field] = 43 if field == "seed" else "f" * 64
    manifest.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="inputs_manifest"):
        orp.main(args)


def test_explicit_inputs_reject_wrong_seed_and_missing_manifest(tmp_path, export_args):
    assert orp.main([*export_args, "--dry-run"]) == 0
    private = tmp_path / "_reports_private"
    args = [
        "--packet-jsonl", str(private / "packet_3slot_s42.jsonl"),
        "--key-json", str(private / "blind_key_3slot_s42.json"),
        "--output-dir", str(tmp_path / "reports"), "--dry-run",
    ]
    with pytest.raises(ValueError, match="seed mismatch"):
        orp.main([*args, "--seed", "43"])
    (private / "inputs_manifest_s42.json").unlink()
    with pytest.raises(ValueError, match="Missing inputs_manifest"):
        orp.main([*args, "--inputs-manifest", str(tmp_path / "missing.json")])


def _image_request(root, image):
    return orp.build_openrouter_request_payload(
        model="judge",
        item={"Candidate_1": "one", "Candidate_2": "two", "images": [str(image)]},
        image_root=root,
        include_images=True,
    )


def test_images_require_root_and_existing_confined_files(tmp_path, export_args):
    root = tmp_path / "dataset"
    root.mkdir()
    outside = tmp_path / "outside.png"
    Image.new("RGB", (2, 2)).save(outside)
    with pytest.raises(ValueError, match="--image-root"):
        orp.main([*export_args, "--include-images", "--dry-run"])
    with pytest.raises(ValueError, match="--image-root"):
        _image_request(None, outside)
    for path in (outside, "../outside.png"):
        with pytest.raises(ValueError, match="outside"):
            _image_request(root, path)
    with pytest.raises(FileNotFoundError):
        _image_request(root, "absent.jpg")
    for bad in (b"not an image", b"\x89PNG\r\n\x1a\ninvalid"):
        (root / "fake.png").write_bytes(bad)
        with pytest.raises(ValueError, match="image content"):
            _image_request(root, "fake.png")


def test_image_resolution_rejects_symlink_escape(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    link = root / "link.png"
    outside = tmp_path / "outside.png"
    Image.new("RGB", (2, 2)).save(outside)
    try:
        link.symlink_to(outside)
    except OSError:
        # A Windows account without link privileges can still exercise post-resolution containment.
        resolve = Path.resolve
        monkeypatch.setattr(Path, "resolve", lambda p, **kw: outside if p == link else resolve(p, **kw))
    with pytest.raises(ValueError, match="outside"):
        _image_request(root, link)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_image_mime_comes_from_content(tmp_path, fmt):
    path = tmp_path / "image.bin"
    Image.new("RGB", (2, 2)).save(path, format=fmt)
    payload = _image_request(tmp_path, path.name)
    part = payload["messages"][1]["content"][0]
    assert part["image_url"]["url"].startswith(f"data:image/{fmt.lower()};base64,")
