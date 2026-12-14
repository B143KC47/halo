"""The Halo tag must survive, and private paths must never survive model export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from gemma_trace.train import export_merged_model as exporter

QWEN = "Qwen/Qwen3.5-9B"


def _fixture(path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    example = "/" + "workspace" + "/fixture"
    line = json.dumps(["-y", "@modelcontextprotocol/server-filesystem", example])
    text = "---\ntags:\n- halo\n---\n\nExample\n" + line + "\n"
    path.write_bytes(text.encode())
    digest = hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setattr(exporter, "QWEN_EXAMPLE_CARD_SHA256", frozenset([digest]), raising=False)
    return text


def test_rewrite_only_the_verified_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    card = tmp_path / "README.md"
    text = _fixture(card, monkeypatch)
    exporter._prepare_public_files(tmp_path, QWEN, QWEN, None)
    clean = card.read_text(encoding="utf-8")
    assert clean == text.replace("/" + "workspace" + "/fixture", "./shared")
    assert "- halo" in clean
    exporter._check_public_text(clean)
    exporter._prepare_public_files(tmp_path, QWEN, QWEN, None)
    assert card.read_text(encoding="utf-8") == clean


@pytest.mark.parametrize("mismatch", ["model", "content", "extra_path", "missing_example"])
def test_no_exception_for_unknown_or_unsafe_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str):
    card = tmp_path / "README.md"
    text = _fixture(card, monkeypatch)
    model = QWEN
    if mismatch == "model":
        model = "different/model"
    elif mismatch == "content":
        text += "unverified change\n"
    else:
        if mismatch == "extra_path":
            text += "/" + "workspace" + "/second\n"
        else:
            text = text.replace("server-filesystem", "another-example")
        digest = hashlib.sha256(text.encode()).hexdigest()
        monkeypatch.setattr(exporter, "QWEN_EXAMPLE_CARD_SHA256", frozenset([digest]), raising=False)
    card.write_bytes(text.encode())
    with pytest.raises(ValueError):
        exporter._prepare_public_files(tmp_path, model, model, None)
    assert card.read_bytes() == text.encode()
