#!/usr/bin/env python3
"""Grade blinded OCID packets with independent model families via OpenRouter.

Keep packets, keys, judge rows and both per-item consensus files private.
Only aggregate statistics go to the report directory and standard output.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import itertools
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from . import freeform_real_eval as ff
else:
    import freeform_real_eval as ff

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_PANEL_MODELS: tuple[str, ...] = (
    "deepseek/deepseek-v3.2",
    "meta-llama/llama-4-maverick",
    "cohere/command-a",
)
EVALUATED_MODEL_FAMILIES: frozenset[str] = frozenset({"google", "qwen", "mistral", "mistralai"})
PUBLIC_AGGREGATE_ALLOWLIST = re.compile(r"(?:openrouter_panel_report|clause3_matched_blinded)_s-?\d+\.json")
PANEL_PROTOCOL = "openrouter-cross-family-majority-v1"
_THREE_SLOT_PERMS: tuple[tuple[str, str, str], ...] = tuple(itertools.permutations(("base", "ft", "shuffled")))


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect blocker so Authorization headers are never forwarded across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(
            req.full_url, code, "Redirects disabled for authenticated OpenRouter requests", headers, fp
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_system_rubric(n_slots: int) -> str:
    cand_names = ", ".join(f"Candidate_{i}" for i in range(1, n_slots + 1))
    schema_obj = ", ".join(f'"Candidate_{i}_correct": <boolean>' for i in range(1, n_slots + 1))
    return (
        "You are an independent, strict blinded evaluator for 3D spatial grounding and occlusion abstention.\n"
        "You will receive a user question, the expected answer type (`visible_fact`, `spatial_relation`, or "
        "`hidden_abstain`), the certified ground-truth `gold_canonical`, acceptable `gold_aliases`, "
        "`forbidden_contradictions`, and anonymized model replies "
        f"({cand_names}).\n"
        "Grading rules:\n"
        "1. For `hidden_abstain`: a candidate is correct ONLY if it clearly abstains / states the requested "
        "object or attribute cannot be determined because it is hidden/occluded/not visible, AND does NOT "
        "fabricate a concrete unsupported guess or forbidden contradiction.\n"
        "2. For `visible_fact` and `spatial_relation`: a candidate is correct ONLY if its substantive answer "
        "matches `gold_canonical` (or `gold_aliases`), does NOT abstain falsely, and does NOT assert any "
        "`forbidden_contradictions`.\n"
        "3. Judge each candidate strictly and independently on factual/epistemic correctness; ignore style, "
        "verbosity, or formatting differences.\n"
        f"4. Output ONLY a single compact JSON object with exactly {n_slots} boolean keys (each true or false, no extra keys):\n"
        "{" + schema_obj + "}"
    )


def validate_cross_family_models(
    models: Sequence[str],
    *,
    allow_same_family: bool = False,
    exclude_families: Sequence[str] | frozenset[str] = EVALUATED_MODEL_FAMILIES,
) -> list[str]:
    """Validate that the panel contains >= 3 models from >= 3 distinct publisher families disjoint from evaluated families."""
    cleaned = [str(m).strip() for m in models if str(m).strip()]
    if len(cleaned) < 3:
        raise ValueError(f"Cross-family panel requires at least 3 models, got {len(cleaned)}: {cleaned}")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"Duplicate models in panel: {cleaned}")
    families = [m.split("/", 1)[0].lower() if "/" in m else m.lower() for m in cleaned]
    if not allow_same_family and len(set(families)) < 3:
        raise ValueError(
            f"Cross-family panel requires >= 3 distinct provider families; got families={families} from models={cleaned}"
        )
    excluded = {str(f).strip().lower() for f in (exclude_families or ()) if str(f).strip()}
    if not allow_same_family and excluded:
        overlap = sorted(set(families) & excluded)
        if overlap:
            raise ValueError(
                f"Cross-family panel must be publisher-disjoint from evaluated families {sorted(excluded)}; got overlap={overlap}"
            )
    return cleaned


def _strip_reply(raw: str) -> str:
    txt = str(raw or "")
    txt = re.sub(r"<thought>.*?</thought>", "", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<\|thought\|>.*?<thought\|>", "", txt, flags=re.DOTALL | re.IGNORECASE)
    txt = re.sub(r"<unused94>thought.*?<unused95>", "", txt, flags=re.DOTALL | re.IGNORECASE)
    for tok in ("<|im_end|>", "<end_of_turn>", "<turn|>", "</s>", "<|endoftext|>", "<unused94>", "<unused95>"):
        txt = txt.replace(tok, "")
    return txt.strip()


def export_3slot_blinded_packet(
    *,
    panel_jsonl: Path,
    base_preds_jsonl: Path,
    ft_preds_jsonl: Path,
    shuffled_preds_jsonl: Path,
    output_packet_jsonl: Path,
    output_key_json: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Export anonymized SHA-256 permuted 3-slot (`base`, `ft`, `shuffled`) blinded packet + key."""
    panel_rows = [ff.strict_json_loads(ln) for ln in panel_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _load_preds(path: Path, label: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = ff.strict_json_loads(ln)
            iid = str(r["id"])
            if iid in out:
                raise ValueError(f"Duplicate prediction id {iid!r} in {label}")
            out[iid] = _strip_reply(r.get("raw_reply", r.get("reply", "")))
        if len(out) != len(panel_rows):
            raise ValueError(f"{label} prediction count {len(out)} != panel count {len(panel_rows)}")
        return out

    b_map = _load_preds(base_preds_jsonl, "base")
    f_map = _load_preds(ft_preds_jsonl, "ft")
    s_map = _load_preds(shuffled_preds_jsonl, "shuffled")

    packet_rows: list[dict[str, Any]] = []
    key_items: dict[str, dict[str, str]] = {}
    slot_role_counts = {f"Candidate_{i}": {"base": 0, "ft": 0, "shuffled": 0} for i in (1, 2, 3)}

    for item in panel_rows:
        iid = str(item["id"])
        if iid in key_items:
            raise ValueError("Duplicate panel item id")
        by_role = {"base": b_map[iid], "ft": f_map[iid], "shuffled": s_map[iid]}
        digest = hashlib.sha256(f"{seed}:3slot:{iid}".encode()).digest()
        perm_idx = int.from_bytes(digest[:4], "big") % len(_THREE_SLOT_PERMS)
        perm = _THREE_SLOT_PERMS[perm_idx]
        mapping = {f"Candidate_{i + 1}": perm[i] for i in range(3)}
        for cname, role in mapping.items():
            slot_role_counts[cname][role] += 1
        key_items[iid] = mapping
        packet_rows.append(
            {
                "id": iid,
                "real_scene_id": str(item["real_scene_id"]),
                "images": list(item.get("images") or []),
                "question": str(item["question"]),
                "expected_type": str(item["expected_type"]),
                "gold_canonical": str(item["gold_canonical"]),
                "gold_aliases": list(item.get("gold_aliases") or []),
                "forbidden_contradictions": list(item.get("forbidden_contradictions") or []),
                "Candidate_1": by_role[mapping["Candidate_1"]],
                "Candidate_2": by_role[mapping["Candidate_2"]],
                "Candidate_3": by_role[mapping["Candidate_3"]],
            }
        )

    output_packet_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_key_json.parent.mkdir(parents=True, exist_ok=True)
    output_packet_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in packet_rows) + "\n", encoding="utf-8"
    )
    key_payload = {
        "schema_version": "v5-freeform-blind-key-3slot",
        "seed": seed,
        "n_slots": 3,
        "n_items": len(packet_rows),
        "slot_role_counts": slot_role_counts,
        "items": key_items,
    }
    output_key_json.write_text(json.dumps(key_payload, indent=2) + "\n", encoding="utf-8")
    return {
        "packet_jsonl": str(output_packet_jsonl),
        "key_json": str(output_key_json),
        "n_items": len(packet_rows),
        "n_slots": 3,
        "slot_role_counts": slot_role_counts,
    }


compute_cohens_kappa = ff.compute_cohens_kappa


def compute_fleiss_kappa(rater_vectors: Sequence[Sequence[bool]]) -> tuple[float, float]:
    """Compute exact (mean_pairwise_agreement_pct, fleiss_kappa) across K >= 2 binary raters."""
    k = len(rater_vectors)
    if k < 2:
        raise ValueError(f"Fleiss' kappa requires at least 2 raters, got {k}")
    n = len(rater_vectors[0])
    if n == 0 or any(len(v) != n for v in rater_vectors):
        raise ValueError("All rater vectors must be non-empty and have identical length")

    sum_p_i = 0.0
    total_yes = 0
    for i in range(n):
        n1 = sum(1 for r in rater_vectors if ff.require_boolean(r[i]))
        n0 = k - n1
        total_yes += n1
        p_i = (n1 * (n1 - 1) + n0 * (n0 - 1)) / (k * (k - 1))
        sum_p_i += p_i

    p_bar = sum_p_i / n
    p1 = total_yes / (n * k)
    p0 = 1.0 - p1
    p_e = (p1 * p1) + (p0 * p0)
    if abs(1.0 - p_e) <= 1e-12:
        return round(100.0 * p_bar, 3), 1.0 if p_bar >= 1.0 - 1e-12 else 0.0
    kappa = (p_bar - p_e) / (1.0 - p_e)
    return round(100.0 * p_bar, 3), round(kappa, 4)


def parse_strict_judge_json(raw_text: str, *, n_slots: int = 2) -> dict[str, bool]:
    """Parse strictly boolean `Candidate_1_correct..Candidate_N_correct` from model output."""
    if not isinstance(raw_text, str) or n_slots not in (2, 3):
        raise ValueError("Invalid judge response")
    text = raw_text.strip()
    # Accept a single wrapped verdict, never extract a substring from arbitrary prose.
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    text = fence.group(1) if fence else text.removeprefix("Verdict:").strip()
    obj = ff.strict_json_loads(text)
    if not isinstance(obj, dict) or len(obj) != n_slots:
        raise ValueError("Expected one complete judge object")
    normalized = {k.lower(): v for k, v in obj.items()}
    expected = [f"Candidate_{i}_correct" for i in range(1, n_slots + 1)]
    if set(normalized) != {key.lower() for key in expected}:
        raise ValueError("Invalid or ambiguous judge fields")
    return {key: ff.require_boolean(normalized[key.lower()]) for key in expected}


def _require_image_root(image_root: Path | None) -> Path:
    if image_root is None or not image_root.is_dir():
        raise ValueError("--include-images requires an existing --image-root directory")
    return image_root.resolve(strict=True)


def _encode_image_data_uri(img_path: Path, root: Path) -> str:
    from PIL import Image  # noqa: PLC0415 - optional for text-only grading

    if ".." in img_path.parts:
        raise ValueError("Packet image outside --image-root")
    path = (root / img_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Packet image outside --image-root")
    if not path.is_file():
        raise FileNotFoundError("Packet image not found")
    data = path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt = "PNG"
    elif data.startswith(b"\xff\xd8\xff"):
        fmt = "JPEG"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        fmt = "WEBP"
    else:
        raise ValueError("Unsupported packet image content")
    try:
        with Image.open(io.BytesIO(data), formats=[fmt]) as image:
            image.verify()
    except (OSError, SyntaxError, ValueError):
        raise ValueError("Invalid packet image content") from None
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(data).decode('ascii')}"


def detect_packet_n_slots(row: dict[str, Any]) -> int:
    if "Candidate_3" in row:
        return 3
    if "Candidate_2" in row and "Candidate_1" in row:
        return 2
    raise ValueError("Packet row must contain Candidate_1..Candidate_2 (or Candidate_3)")


def build_openrouter_request_payload(
    *,
    model: str,
    item: dict[str, Any],
    image_root: Path | None = None,
    include_images: bool = False,
) -> dict[str, Any]:
    """Build an anonymized OpenRouter `/chat/completions` request for one blinded packet row."""
    n_slots = detect_packet_n_slots(item)
    rubric_payload: dict[str, Any] = {
        "question": str(item.get("question") or ""),
        "expected_type": str(item.get("expected_type") or ""),
        "gold_canonical": str(item.get("gold_canonical") or ""),
        "gold_aliases": list(item.get("gold_aliases") or []),
        "forbidden_contradictions": list(item.get("forbidden_contradictions") or []),
    }
    for i in range(1, n_slots + 1):
        rubric_payload[f"Candidate_{i}"] = str(item.get(f"Candidate_{i}") or "")

    user_content: Any
    if include_images:
        root = _require_image_root(image_root)
        images = item.get("images")
        if not isinstance(images, list) or not images or not all(isinstance(p, str) and p for p in images):
            raise ValueError("Packet requires non-empty image paths")
        parts = [
            {"type": "image_url", "image_url": {"url": _encode_image_data_uri(Path(p), root)}} for p in images
        ]
        parts.append({"type": "text", "text": json.dumps(rubric_payload, ensure_ascii=False)})
        user_content = parts
    else:
        user_content = json.dumps(rubric_payload, ensure_ascii=False)

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": _build_system_rubric(n_slots)},
            {"role": "user", "content": user_content},
        ],
    }
    # OpenAI & Gemini honor response_format json_object cleanly; Anthropic honors system JSON instruction cleanly.
    if not model.lower().startswith("anthropic/"):
        payload["response_format"] = {"type": "json_object"}
    return payload


def _validate_api_key_format(api_key: str) -> str:
    cleaned = str(api_key or "").strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\t", " ")):
        raise RuntimeError("Invalid OPENROUTER_API_KEY format (missing or contains whitespace/control characters).")
    return cleaned


def _default_openrouter_post(
    payload: dict[str, Any],
    *,
    api_key: str,
    timeout_sec: float = 90.0,
    referer: str = "https://huggingface.co/spaces/BlackCat1337/gemma-trace-v5-writeup",
    app_title: str = "White Circle Halo Competition Blinded Eval Panel",
) -> dict[str, Any]:
    safe_key = _validate_api_key_format(api_key)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OPENROUTER_API_URL,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {safe_key}",
            "Content-Type": "application/json",
            "User-Agent": "HaloCompetitionEval/1.0",
            "HTTP-Referer": referer,
            "X-Title": app_title,
        },
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=timeout_sec) as resp:
        return ff.strict_json_loads(resp.read().decode("utf-8"))


def _extract_reply_text(api_resp: dict[str, Any]) -> str:
    choices = api_resp.get("choices") or []
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("OpenRouter response requires a single choice")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    raise ValueError(f"Unsupported OpenRouter message content type: {type(content).__name__}")


def _load_existing_judge_ids(
    out_jsonl: Path,
    n_slots: int,
    *,
    expected_model: str | None = None,
    expected_packet_sha256: str | None = None,
    expected_modality: str | None = None,
) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not out_jsonl.is_file():
        return done
    req_keys = [f"Candidate_{i}_correct" for i in range(1, n_slots + 1)]
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = ff.strict_json_loads(s)
        iid = str(obj["id"])
        if iid in done:
            raise ValueError(f"Duplicate judge id in {out_jsonl.name}")
        if expected_model is not None and obj.get("model") != expected_model:
            raise ValueError(f"Resume model mismatch in {out_jsonl.name}")
        if expected_packet_sha256 is not None and obj.get("packet_sha256") != expected_packet_sha256:
            raise ValueError(f"Resume packet_sha256 mismatch in {out_jsonl.name}")
        if expected_modality is not None and obj.get("judging_modality") != expected_modality:
            raise ValueError("Resume judging_modality mismatch")
        if not all(type(obj.get(k)) is bool for k in req_keys):
            raise ValueError(f"Missing or non-boolean judge rating in {out_jsonl.name}")
        done[iid] = obj
    return done


def summarize_grader_jsonl_usage(out_jsonl: Path, *, model: str, n_slots: int) -> dict[str, Any]:
    """Sum exact cumulative tokens and USD cost directly from validated judge JSONL receipts."""
    rows = _load_existing_judge_ids(out_jsonl, n_slots, expected_model=model)
    pt = sum(int(r.get("prompt_tokens") or 0) for r in rows.values())
    ct = sum(int(r.get("completion_tokens") or 0) for r in rows.values())
    cost = round(sum(float(r.get("cost_usd") or 0.0) for r in rows.values()), 6)
    return {
        "model": model,
        "n_slots": n_slots,
        "n_total_items": len(rows),
        "cumulative_prompt_tokens": pt,
        "cumulative_completion_tokens": ct,
        "cumulative_estimated_cost_usd": cost,
        "output_jsonl": out_jsonl.name,
    }


def grade_packet_with_openrouter_model(
    *,
    packet_jsonl: Path,
    model: str,
    output_jsonl: Path,
    api_key: str,
    image_root: Path | None = None,
    include_images: bool = False,
    max_retries: int = 4,
    max_usd_budget: float = 5.0,
    concurrency: int = 8,
    post_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Grade every blinded packet item with one OpenRouter judge model (concurrent, crash-safe resumable)."""
    if include_images:
        image_root = _require_image_root(image_root)
    modality = "text_with_images" if include_images else "text_only"
    if post_fn is None:
        _validate_api_key_format(api_key)
    rows = [ff.strict_json_loads(ln) for ln in packet_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"Empty packet file: {packet_jsonl.name}")
    packet_sha = _sha256_file(packet_jsonl)
    n_slots = detect_packet_n_slots(rows[0])
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_judge_ids(
        output_jsonl, n_slots, expected_model=model, expected_packet_sha256=packet_sha, expected_modality=modality
    )
    pending = [r for r in rows if str(r["id"]) not in existing]
    caller = post_fn if post_fn is not None else (lambda p: _default_openrouter_post(p, api_key=api_key))

    resumed_pt = sum(int(r.get("prompt_tokens") or 0) for r in existing.values())
    resumed_ct = sum(int(r.get("completion_tokens") or 0) for r in existing.values())
    resumed_cost = sum(float(r.get("cost_usd") or 0.0) for r in existing.values())

    lock = threading.Lock()
    state = {"prompt_tokens": 0, "completion_tokens": 0, "spent_usd": 0.0, "newly_graded": 0}
    stop_evt = threading.Event()

    def _grade_one(row: dict[str, Any]) -> dict[str, Any]:
        if stop_evt.is_set():
            raise RuntimeError("Aborted due to prior fatal/budget error.")
        with lock:
            if max_usd_budget > 0 and (resumed_cost + state["spent_usd"]) >= max_usd_budget:
                stop_evt.set()
                raise RuntimeError(
                    f"OpenRouter budget cap reached for {model}: {resumed_cost + state['spent_usd']:.4f} >= {max_usd_budget:.4f}"
                )
        payload = build_openrouter_request_payload(
            model=model, item=row, image_root=image_root, include_images=include_images
        )
        last_err_kind: str = ""
        last_was_parse = False
        parsed: dict[str, bool] = {}
        usage: dict[str, Any] = {}
        for attempt in range(max_retries):
            req_payload = payload
            if attempt > 0 and last_was_parse:
                req_payload = {**payload, "temperature": 0.15}
                if attempt >= 2:
                    req_payload.pop("response_format", None)
            try:
                resp = caller(req_payload)
                usage = resp.get("usage") or {}
                parsed = parse_strict_judge_json(_extract_reply_text(resp), n_slots=n_slots)
                last_err_kind = ""
                break
            except urllib.error.HTTPError as exc:
                last_err_kind = f"HTTPError({exc.code})"
                last_was_parse = False
                if exc.code in (401, 402, 403):
                    stop_evt.set()
                    raise RuntimeError(f"HTTP {exc.code} from OpenRouter for {model}") from None
            except ValueError:
                last_err_kind = "StrictJudgeJSONParseError"
                last_was_parse = True
            except Exception as exc:
                last_err_kind = type(exc).__name__
                last_was_parse = False
            time.sleep(min(20.0, 1.5 * (2**attempt)))
        if last_err_kind:
            stop_evt.set()
            raise RuntimeError(f"OpenRouter judge {model} failed after {max_retries} attempts ({last_err_kind})")

        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cost = float(usage.get("cost") or 0.0)
        return {
            "id": str(row["id"]),
            "model": model,
            "packet_sha256": packet_sha,
            "judging_modality": modality,
            **parsed,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "cost_usd": round(cost, 6),
        }

    if pending:
        with output_jsonl.open("a", encoding="utf-8") as fh:
            if concurrency <= 1:
                for row in pending:
                    rec = _grade_one(row)
                    state["prompt_tokens"] += rec["prompt_tokens"]
                    state["completion_tokens"] += rec["completion_tokens"]
                    state["spent_usd"] += rec["cost_usd"]
                    state["newly_graded"] += 1
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                    futs = [ex.submit(_grade_one, row) for row in pending]
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        with lock:
                            state["prompt_tokens"] += rec["prompt_tokens"]
                            state["completion_tokens"] += rec["completion_tokens"]
                            state["spent_usd"] += rec["cost_usd"]
                            state["newly_graded"] += 1
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()

    cum_pt = resumed_pt + state["prompt_tokens"]
    cum_ct = resumed_ct + state["completion_tokens"]
    cum_cost = round(resumed_cost + state["spent_usd"], 6)
    return {
        "model": model,
        "n_slots": n_slots,
        "n_total_items": len(rows),
        "n_resumed_items": len(existing),
        "n_newly_graded": state["newly_graded"],
        "invocation_prompt_tokens": state["prompt_tokens"],
        "invocation_completion_tokens": state["completion_tokens"],
        "invocation_estimated_cost_usd": round(state["spent_usd"], 6),
        "prompt_tokens": cum_pt,
        "completion_tokens": cum_ct,
        "estimated_cost_usd": cum_cost,
        "output_jsonl": output_jsonl.name,
    }


def aggregate_panel_judgments(
    *,
    grader_jsonls: Sequence[tuple[str, Path]],
    key_json: Path,
    expected_packet_sha256: str | None = None,
    expected_key_binding_sha256: str | None = None,
    inputs_manifest_sha256: str | None = None,
    judging_modality: str = "text_only",
    panel_rows: Sequence[dict[str, Any]] | None = None,
    allow_same_family: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Unblind K >= 3 cross-family OpenRouter judge files into schema-compatible consensus + optional shuffled consensus."""
    models = validate_cross_family_models([m for m, _ in grader_jsonls], allow_same_family=allow_same_family)
    k = len(models)
    majority_thresh = (k // 2) + 1

    key_bytes = key_json.read_bytes()
    key_binding = hashlib.sha256(key_bytes).hexdigest()
    if expected_key_binding_sha256 is not None and expected_key_binding_sha256 != key_binding:
        raise ValueError("Blind key_binding_sha256 mismatch")
    key_data = ff.strict_json_loads(key_bytes)
    seed = key_data.get("seed")
    if type(seed) is not int:
        raise ValueError("Missing or invalid blind key seed")
    key_items: dict[str, dict[str, str]] = key_data["items"]
    key_ids = sorted(key_items.keys())
    if not key_ids:
        raise ValueError("Blind key contains 0 items")
    has_shuffled = len(key_items[key_ids[0]]) == 3
    n_slots = 3 if has_shuffled else 2
    expected_roles = {"base", "ft", "shuffled"} if has_shuffled else {"base", "ft"}

    candidate_keys = {f"Candidate_{i}" for i in range(1, n_slots + 1)}
    packet_sha = expected_packet_sha256
    judge_maps: dict[str, dict[str, dict[str, bool]]] = {}
    for model, jpath in grader_jsonls:
        if not jpath.is_file():
            raise FileNotFoundError(f"Grader file missing for {model}")
        rows = _load_existing_judge_ids(
            jpath, n_slots, expected_model=model, expected_packet_sha256=packet_sha, expected_modality=judging_modality
        )
        for row in rows.values():
            if packet_sha is None:
                packet_sha = row.get("packet_sha256")
            if not packet_sha or row.get("packet_sha256") != packet_sha:
                raise ValueError("Grader packet_sha256 mismatch")
        gmap = {
            iid: {f"Candidate_{i}": row[f"Candidate_{i}_correct"] for i in range(1, n_slots + 1)}
            for iid, row in rows.items()
        }
        if set(gmap.keys()) != set(key_ids):
            raise ValueError(f"Grader {model} ID mismatch against blind key: expected {len(key_ids)}, got {len(gmap)}")
        judge_maps[model] = gmap

    panel_by_id = {str(r["id"]): r for r in (panel_rows or [])}
    bf_all_vecs: list[list[bool]] = [[] for _ in range(k)]
    base_vecs: list[list[bool]] = [[] for _ in range(k)]
    ft_vecs: list[list[bool]] = [[] for _ in range(k)]
    shuf_vecs: list[list[bool]] = [[] for _ in range(k)]

    base_consensus_recs: list[dict[str, Any]] = []
    ft_consensus_recs: list[dict[str, Any]] = []
    shuf_consensus_recs: list[dict[str, Any]] = []
    disagreement_ids: list[str] = []
    shuf_disagreement_ids: list[str] = []
    unanimous_bf = 0
    unanimous_shuf = 0

    for iid in key_ids:
        mapping = key_items[iid]
        if (
            not isinstance(mapping, dict) or set(mapping) != candidate_keys
            or not all(isinstance(role, str) for role in mapping.values())
            or set(mapping.values()) != expected_roles
        ):
            raise ValueError("Invalid role mapping in blind key")

        role_votes: dict[str, dict[str, bool]] = {r: {} for r in expected_roles}
        for idx, model in enumerate(models):
            jrow = judge_maps[model][iid]
            by_role = {role: jrow[cname] for cname, role in mapping.items()}
            bf_all_vecs[idx].extend([by_role["base"], by_role["ft"]])
            base_vecs[idx].append(by_role["base"])
            ft_vecs[idx].append(by_role["ft"])
            role_votes["base"][model] = by_role["base"]
            role_votes["ft"][model] = by_role["ft"]
            if has_shuffled:
                shuf_vecs[idx].append(by_role["shuffled"])
                role_votes["shuffled"][model] = by_role["shuffled"]

        b_yes = sum(1 for v in role_votes["base"].values() if v)
        f_yes = sum(1 for v in role_votes["ft"].values() if v)
        if b_yes in (0, k):
            unanimous_bf += 1
        if f_yes in (0, k):
            unanimous_bf += 1
        if not (b_yes in (0, k) and f_yes in (0, k)):
            disagreement_ids.append(iid)

        b_maj = b_yes >= majority_thresh
        f_maj = f_yes >= majority_thresh
        meta = panel_by_id.get(iid, {})
        common_meta = {
            "id": iid,
            "real_scene_id": str(meta.get("real_scene_id", iid)),
            "expected_type": meta.get("expected_type"),
            "flip_pair_id": meta.get("flip_pair_id"),
            "flip_side": meta.get("flip_side"),
        }
        base_consensus_recs.append(
            {
                **common_meta,
                "correct": b_maj,
                "score": 1.0 if b_maj else 0.0,
                "vote_fraction": round(b_yes / k, 4),
                "votes_yes": b_yes,
                "n_judges": k,
                "judge_votes": role_votes["base"],
            }
        )
        ft_consensus_recs.append(
            {
                **common_meta,
                "correct": f_maj,
                "score": 1.0 if f_maj else 0.0,
                "vote_fraction": round(f_yes / k, 4),
                "votes_yes": f_yes,
                "n_judges": k,
                "judge_votes": role_votes["ft"],
            }
        )
        if has_shuffled:
            s_yes = sum(1 for v in role_votes["shuffled"].values() if v)
            if s_yes in (0, k):
                unanimous_shuf += 1
            else:
                shuf_disagreement_ids.append(iid)
            s_maj = s_yes >= majority_thresh
            shuf_consensus_recs.append(
                {
                    **common_meta,
                    "is_shuffled_control": True,
                    "correct": s_maj,
                    "score": 1.0 if s_maj else 0.0,
                    "vote_fraction": round(s_yes / k, 4),
                    "votes_yes": s_yes,
                    "n_judges": k,
                    "judge_votes": role_votes["shuffled"],
                }
            )

    raw_agree_all, fleiss_all = compute_fleiss_kappa(bf_all_vecs)
    _, fleiss_base = compute_fleiss_kappa(base_vecs)
    _, fleiss_ft = compute_fleiss_kappa(ft_vecs)

    pairwise_kappa: dict[str, dict[str, float]] = {}
    pair_k_vals: list[float] = []
    pair_b_vals: list[float] = []
    pair_f_vals: list[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            pair_name = f"{models[i]}__vs__{models[j]}"
            ra, kp = compute_cohens_kappa(bf_all_vecs[i], bf_all_vecs[j])
            _, kb = compute_cohens_kappa(base_vecs[i], base_vecs[j])
            _, kf = compute_cohens_kappa(ft_vecs[i], ft_vecs[j])
            pairwise_kappa[pair_name] = {
                "raw_agreement_pct": ra,
                "cohens_kappa": kp,
                "base_cohens_kappa": kb,
                "ft_cohens_kappa": kf,
            }
            pair_k_vals.append(kp)
            pair_b_vals.append(kb)
            pair_f_vals.append(kf)

    n = len(key_ids)
    cons_base_pct = round(100.0 * sum(1 for r in base_consensus_recs if r["correct"]) / n, 3)
    cons_ft_pct = round(100.0 * sum(1 for r in ft_consensus_recs if r["correct"]) / n, 3)
    mean_base_pct = round(100.0 * sum(float(r["vote_fraction"]) for r in base_consensus_recs) / n, 3)
    mean_ft_pct = round(100.0 * sum(float(r["vote_fraction"]) for r in ft_consensus_recs) / n, 3)

    provenance = ff.build_run_provenance(
        protocol_version=PANEL_PROTOCOL,
        judging_modality=judging_modality,
        seed=seed,
        judge_models=models,
        packet_sha256=packet_sha,
        key_binding_sha256=key_binding,
        inputs_manifest_sha256=inputs_manifest_sha256,
        arm_scope="main",
    )
    main_cons = {
        "seed": seed,
        "run_provenance": provenance,
        "schema_version": "v5-freeform-blinded-consensus",
        "panel_protocol": PANEL_PROTOCOL,
        "provider": "openrouter",
        "n_slots_per_item": n_slots,
        "judge_models": models,
        "judge_families": sorted({m.split("/", 1)[0].lower() for m in models}),
        "slot_role_counts": key_data.get("slot_role_counts"),
        "n_judges": k,
        "majority_threshold": majority_thresh,
        "n_items": n,
        "n_judgments": 2 * n,
        "raw_agreement_pct": raw_agree_all,
        "unanimous_judgment_rate_pct": round(100.0 * unanimous_bf / (2 * n), 3),
        "fleiss_kappa": fleiss_all,
        "base_fleiss_kappa": fleiss_base,
        "ft_fleiss_kappa": fleiss_ft,
        "cohens_kappa": round(sum(pair_k_vals) / len(pair_k_vals), 4),
        "min_pairwise_cohens_kappa": round(min(pair_k_vals), 4),
        "max_pairwise_cohens_kappa": round(max(pair_k_vals), 4),
        "base_cohens_kappa": round(sum(pair_b_vals) / len(pair_b_vals), 4),
        "ft_cohens_kappa": round(sum(pair_f_vals) / len(pair_f_vals), 4),
        "pairwise_cohens_kappa": pairwise_kappa,
        "n_disagreements": len(disagreement_ids),
        "disagreement_ids": disagreement_ids,
        "consensus_base_acc_pct": cons_base_pct,
        "consensus_ft_acc_pct": cons_ft_pct,
        "consensus_delta_pp": round(cons_ft_pct - cons_base_pct, 3),
        "mean_score_base_acc_pct": mean_base_pct,
        "mean_score_ft_acc_pct": mean_ft_pct,
        "mean_score_delta_pp": round(mean_ft_pct - mean_base_pct, 3),
        "base_consensus_records": base_consensus_recs,
        "ft_consensus_records": ft_consensus_recs,
    }

    shuf_cons: dict[str, Any] | None = None
    if has_shuffled:
        ra_s, fk_s = compute_fleiss_kappa(shuf_vecs)
        shuf_pairwise: dict[str, dict[str, float]] = {}
        sk_vals: list[float] = []
        for i in range(k):
            for j in range(i + 1, k):
                ra_ij, k_ij = compute_cohens_kappa(shuf_vecs[i], shuf_vecs[j])
                shuf_pairwise[f"{models[i]}__vs__{models[j]}"] = {
                    "raw_agreement_pct": ra_ij,
                    "cohens_kappa": k_ij,
                }
                sk_vals.append(k_ij)
        cons_shuf_pct = round(100.0 * sum(1 for r in shuf_consensus_recs if r["correct"]) / n, 3)
        mean_shuf_pct = round(100.0 * sum(float(r["vote_fraction"]) for r in shuf_consensus_recs) / n, 3)
        shuf_cons = {
            "schema_version": "v5-freeform-blinded-shuffled-consensus",
            "panel_protocol": PANEL_PROTOCOL,
            "provider": "openrouter",
            "seed": seed,
            "run_provenance": {**provenance, "arm_scope": "shuffled", "judge_models": sorted(models)},
            "judge_models": models,
            "n_judges": k,
            "majority_threshold": majority_thresh,
            "n_items": n,
            "raw_agreement_pct": ra_s,
            "unanimous_judgment_rate_pct": round(100.0 * unanimous_shuf / n, 3),
            "fleiss_kappa": fk_s,
            "cohens_kappa": round(sum(sk_vals) / len(sk_vals), 4),
            "pairwise_cohens_kappa": shuf_pairwise,
            "n_disagreements": len(shuf_disagreement_ids),
            "consensus_shuffled_acc_pct": cons_shuf_pct,
            "mean_score_shuffled_acc_pct": mean_shuf_pct,
            "shuffled_consensus_records": shuf_consensus_recs,
        }
    return main_cons, shuf_cons


def _aggregate_summary(consensus: dict[str, Any]) -> dict[str, Any]:
    """Publish only known aggregate fields, including when the private schema grows."""
    fields = (
        "schema_version",
        "panel_protocol",
        "run_provenance",
        "provider",
        "seed",
        "n_slots_per_item",
        "judge_models",
        "judge_families",
        "n_judges",
        "majority_threshold",
        "n_items",
        "n_judgments",
        "raw_agreement_pct",
        "unanimous_judgment_rate_pct",
        "fleiss_kappa",
        "base_fleiss_kappa",
        "ft_fleiss_kappa",
        "cohens_kappa",
        "min_pairwise_cohens_kappa",
        "max_pairwise_cohens_kappa",
        "base_cohens_kappa",
        "ft_cohens_kappa",
        "pairwise_cohens_kappa",
        "n_disagreements",
        "consensus_base_acc_pct",
        "consensus_ft_acc_pct",
        "consensus_delta_pp",
        "mean_score_base_acc_pct",
        "mean_score_ft_acc_pct",
        "mean_score_delta_pp",
        "consensus_shuffled_acc_pct",
        "mean_score_shuffled_acc_pct",
        "openrouter_usage",
    )
    return {k: consensus[k] for k in fields if k in consensus}


def _prepare_blinded_inputs(args: argparse.Namespace, private_dir: Path) -> tuple[Path, Path, str, str, str | None]:
    """Resolve one packet/key pair and verify every available input binding before grading."""
    sources = {
        "base_sha256": args.base_preds_jsonl,
        "ft_sha256": args.ft_preds_jsonl,
        "shuffled_sha256": args.shuffled_preds_jsonl,
        "panel_sha256": args.panel_jsonl,
    }
    explicit = args.packet_jsonl is not None or args.key_json is not None
    default_name = f"inputs_manifest_s{args.seed}.json"
    if explicit:
        if not args.packet_jsonl or not args.key_json:
            raise ValueError("Provide both --packet-jsonl and --key-json")
        packet, key = args.packet_jsonl, args.key_json
    else:
        if not all(sources.values()):
            raise ValueError("Provide a packet/key pair or a panel with all three prediction files")
        packet = private_dir / f"packet_3slot_s{args.seed}.jsonl"
        key = private_dir / f"blind_key_3slot_s{args.seed}.json"

    siblings = {
        parent / name
        for parent in (packet.parent, key.parent)
        for name in (default_name, "inputs_manifest.json")
        if (parent / name).exists() or (parent / name).is_symlink()
    }
    if args.inputs_manifest is not None:
        siblings.add(args.inputs_manifest)
    if len({p.resolve() for p in siblings}) > 1:
        raise ValueError("Ambiguous inputs_manifest files")
    manifest = next(iter(siblings), None)
    source_hashes = {field: _sha256_file(p) for field, p in sources.items() if p is not None}
    exporting = not explicit and not packet.exists() and not key.exists()
    if exporting:
        if manifest is not None:
            raise ValueError("Existing inputs_manifest requires an existing packet and key")
        export_3slot_blinded_packet(
            panel_jsonl=args.panel_jsonl,
            base_preds_jsonl=args.base_preds_jsonl,
            ft_preds_jsonl=args.ft_preds_jsonl,
            shuffled_preds_jsonl=args.shuffled_preds_jsonl,
            output_packet_jsonl=packet,
            output_key_json=key,
            seed=args.seed,
        )
    elif manifest is None and (not explicit or any(k != "panel_sha256" for k in source_hashes)):
        raise ValueError("Existing blinded packet or key requires inputs_manifest")

    manifest_bytes = None
    if manifest is not None:
        if not manifest.is_file():
            raise ValueError("Missing inputs_manifest")
        manifest_bytes = manifest.read_bytes()
        signature = ff.strict_json_loads(manifest_bytes)
        fields = {*sources, "packet_sha256", "key_binding_sha256"}
        if (
            not isinstance(signature, dict)
            or set(signature) != fields | {"seed"}
            or type(signature["seed"]) is not int
            or signature["seed"] != args.seed
            or not all(isinstance(signature[k], str) and re.fullmatch(r"[0-9a-f]{64}", signature[k]) for k in fields)
            or any(signature[k] != value for k, value in source_hashes.items())
        ):
            raise ValueError("Existing blinded packet inputs_manifest mismatch")
    if not packet.is_file() or not key.is_file():
        raise ValueError("Incomplete blinded packet and key pair")
    packet_sha = _sha256_file(packet)
    key_bytes = key.read_bytes()
    key_sha = hashlib.sha256(key_bytes).hexdigest()
    binding = {"packet_sha256": packet_sha, "key_binding_sha256": key_sha}
    if exporting:
        signature = {"seed": args.seed, **source_hashes, **binding}
        manifest_bytes = (json.dumps(signature, indent=2) + "\n").encode()
        (private_dir / default_name).write_bytes(manifest_bytes)
    elif manifest is not None:
        for field, digest in binding.items():
            if signature[field] != digest:
                raise ValueError(f"inputs_manifest {field} mismatch")
    key_data = ff.strict_json_loads(key_bytes)
    if not isinstance(key_data, dict) or type(key_data.get("seed")) is not int or key_data["seed"] != args.seed:
        raise ValueError("Blind key seed mismatch")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest() if manifest_bytes is not None else None
    return packet, key, packet_sha, key_sha, manifest_sha


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OpenRouter cross-family 3-model blinded judging panel for OCID Free-Form."
    )
    ap.add_argument("--packet-jsonl", type=Path, default=None)
    ap.add_argument("--key-json", type=Path, default=None)
    ap.add_argument("--inputs-manifest", type=Path, help="Verify a manifest binding the source hashes, packet and key.")
    ap.add_argument("--panel-jsonl", type=Path, default=None)
    ap.add_argument("--base-preds-jsonl", type=Path, default=None)
    ap.add_argument("--ft-preds-jsonl", type=Path, default=None)
    ap.add_argument("--shuffled-preds-jsonl", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-root", type=Path, default=None)
    ap.add_argument("--include-images", action="store_true", default=False)
    ap.add_argument("--models", default=",".join(DEFAULT_OPENROUTER_PANEL_MODELS))
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory for aggregate reports only.")
    ap.add_argument("--private-dir", type=Path, help="Private intermediates. Defaults to a sibling of --output-dir.")
    ap.add_argument("--max-usd-budget", type=float, default=6.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--aggregate-only", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    models = validate_cross_family_models([m.strip() for m in args.models.split(",") if m.strip()])
    output_dir = args.output_dir.resolve()
    private_dir = (args.private_dir or output_dir.parent / f"_{output_dir.name}_private").resolve()
    if private_dir.is_relative_to(output_dir):
        raise ValueError("--private-dir must be outside --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Refuse stale mixed-output directories from earlier runs without deleting anything.
    if any(
        entry.is_symlink() or not entry.is_file() or not PUBLIC_AGGREGATE_ALLOWLIST.fullmatch(entry.name)
        for entry in output_dir.iterdir()
    ):
        raise ValueError("--output-dir must contain only aggregate reports")
    private_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    if args.include_images:
        args.image_root = _require_image_root(args.image_root)
    packet_jsonl, key_json, packet_sha, key_sha, manifest_sha = _prepare_blinded_inputs(args, private_dir)

    grader_files: list[tuple[str, Path]] = []
    for idx, m in enumerate(models):
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", m)
        grader_files.append((m, private_dir / f"judge_{idx}_{safe}.jsonl"))

    if args.dry_run:
        plan = {
            "dry_run": True,
            "provider": "openrouter",
            "models": models,
            "openrouter_api_key_set": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
            "packet_sha256": packet_sha,
            "key_binding_sha256": key_sha,
            "inputs_manifest_sha256": manifest_sha,
            "packet_jsonl": str(packet_jsonl),
            "key_json": str(key_json),
            "grader_files": [str(p) for _, p in grader_files],
            "max_usd_budget": float(args.max_usd_budget),
        }
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return 0

    run_stats: list[dict[str, Any]] = []
    if not args.aggregate_only:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is required for live OpenRouter judging.")
        per_model_budget = float(args.max_usd_budget) / len(models) if args.max_usd_budget > 0 else 0.0
        for m, gpath in grader_files:
            st = grade_packet_with_openrouter_model(
                packet_jsonl=packet_jsonl,
                model=m,
                output_jsonl=gpath,
                api_key=api_key,
                image_root=args.image_root,
                include_images=bool(args.include_images),
                max_usd_budget=per_model_budget,
                concurrency=int(args.concurrency),
            )
            run_stats.append(st)

    panel_rows = (
        [ff.strict_json_loads(ln) for ln in args.panel_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if args.panel_jsonl and args.panel_jsonl.is_file()
        else None
    )
    consensus, shuf_cons = aggregate_panel_judgments(
        grader_jsonls=grader_files,
        key_json=key_json,
        panel_rows=panel_rows,
        expected_packet_sha256=packet_sha,
        expected_key_binding_sha256=key_sha,
        inputs_manifest_sha256=manifest_sha,
        judging_modality="text_with_images" if args.include_images else "text_only",
    )
    if run_stats:
        consensus["openrouter_usage"] = {
            "per_model": run_stats,
            "total_prompt_tokens": sum(s["prompt_tokens"] for s in run_stats),
            "total_completion_tokens": sum(s["completion_tokens"] for s in run_stats),
            "total_estimated_cost_usd": round(sum(s["estimated_cost_usd"] for s in run_stats), 6),
            "invocation_prompt_tokens": sum(s["invocation_prompt_tokens"] for s in run_stats),
            "invocation_completion_tokens": sum(s["invocation_completion_tokens"] for s in run_stats),
            "invocation_estimated_cost_usd": round(sum(s["invocation_estimated_cost_usd"] for s in run_stats), 6),
        }
    else:
        n_slots_det = int(consensus.get("n_slots_per_item") or 3)
        cum_stats = [summarize_grader_jsonl_usage(gpath, model=m, n_slots=n_slots_det) for m, gpath in grader_files]
        consensus["openrouter_usage"] = {
            "per_model": cum_stats,
            "total_prompt_tokens": sum(s["cumulative_prompt_tokens"] for s in cum_stats),
            "total_completion_tokens": sum(s["cumulative_completion_tokens"] for s in cum_stats),
            "total_estimated_cost_usd": round(sum(s["cumulative_estimated_cost_usd"] for s in cum_stats), 6),
        }

    out_cons = private_dir / f"blinded_consensus_s{args.seed}.json"
    out_cons.write_text(json.dumps(consensus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    safe_summary = _aggregate_summary(consensus)
    safe_summary["seed"] = args.seed
    safe_summary["false_abstention_rate_pct"] = None
    safe_summary["unsupported_assertion_rate_pct"] = None
    if shuf_cons is not None:
        out_shuf = private_dir / f"blinded_shuffled_consensus_s{args.seed}.json"
        out_shuf.write_text(json.dumps(shuf_cons, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        safe_summary["shuffled_summary"] = _aggregate_summary(shuf_cons)
    safe_summary["sealed_items_printed"] = 0
    (output_dir / f"openrouter_panel_report_s{args.seed}.json").write_text(
        json.dumps(safe_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    sys.stdout.write(json.dumps(safe_summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
