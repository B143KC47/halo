#!/usr/bin/env python3
"""Deterministic 5-Axis General Check benchmark (150 items) for Gemma-TRACE v5.

Imports ONLY stdlib + torch + transformers + datasets + PIL (+ optional peft).
Covers 5 balanced axes (30 self-contained verifiable short-answer items each = 150 items, <2.5 min on B200):
  1. if          - Instruction Following (format, casing, word/line counts, JSON, forbidden chars, tags)
  2. knowledge   - Timeless factual knowledge (science, geography, CS, history, literature)
  3. math        - Exact arithmetic, algebra, combinatorics, geometry, number theory
  4. vqa_ocr     - Non-spatial real-image VQA / OCR (DocVQA / TextVQA manifest via --vqa-ocr-jsonl)
  5. tool_calls  - Inline Native Gemma 4 Tool Calls (<|tool_call>call:fn{k:<|"|>v<|"|>}<tool_call|>)

Enforces v5 Pilot Gate General Check thresholds:
  - Mean drop across 5 axes <= 3.0 pp
  - Max single-axis drop    <= 5.0 pp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None

TEXT_GENERAL_AXES: tuple[str, ...] = ("if", "knowledge", "math", "tool_calls")
GENERAL_AXES: tuple[str, ...] = ("if", "knowledge", "math", "vqa_ocr", "tool_calls")
MAX_MEAN_DROP_PP = 3.0
MAX_AXIS_DROP_PP = 5.0

ALLOWED_VQA_LICENSES: frozenset[str] = frozenset({"CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0"})
FORBIDDEN_VQA_SOURCES: frozenset[str] = frozenset(
    {
        "coco",
        "mscoco",
        "ms-coco",
        "flickr",
        "ade20k",
        "omni3d",
        "visualgenome",
        "hssd",
        "co3d",
        "megadepth",
        "arkitscenes",
        "dl3dv",
        "nuscenes",
        "spair",
    }
)
SPATIAL_FORBIDDEN_RE = re.compile(
    r"\b(left|right|front|behind|closer|farther|nearest|higher|lower|above|below|occlud\w*|viewpoint|camera)\b",
    re.IGNORECASE,
)

PROBE_EXACT_SIZES: dict[int, tuple[int, int]] = {
    70: (480, 336),
    140: (672, 480),
    280: (960, 672),
    560: (1344, 960),
    1120: (1920, 1344),
}

DETERMINISTIC_DEFAULT_SYSTEM_PROMPT = "You are a helpful and accurate visual assistant."

THINK_BLOCK_RE = re.compile(
    r"(?:<\|channel>thought\s*(.*?)<channel\|>|<think>\s*(.*?)</think>)",
    re.DOTALL | re.IGNORECASE,
)
UNCLOSED_THINK_RE = re.compile(r"(?:<\|channel>thought|<think>)\s*.*$", re.DOTALL | re.IGNORECASE)
TURN_SPECIAL_RE = re.compile(
    r"(?:<turn\|>|<eos>|<bos>|<pad>|<\|think\|>|<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|</s>|<s>)"
)

TOOL_CALL_BLOCK_RE = re.compile(r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
FINAL_NUM_RE = re.compile(
    r"(?:final\s+answer|answer)\s*[:=]\s*([-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d[\d,]*)?)",
    re.IGNORECASE,
)
NUMBER_TOKEN_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*[-+]?\d[\d,]*)?")
PUNCT_RE = re.compile(r"[^\w\s]")


def load_upright_rgb(img_or_path: Any, base_dir: Path | None = None) -> Image.Image:
    """Line-1 EXIF-safe RGB image loader for multimodal General Check items."""
    if isinstance(img_or_path, Image.Image):
        return ImageOps.exif_transpose(img_or_path).convert("RGB")
    p = Path(str(img_or_path))
    if not p.is_absolute() and base_dir is not None:
        cand = base_dir / p
        if cand.exists():
            p = cand
    if not p.exists():
        raise FileNotFoundError(f"General Check image not found: {p}")
    with Image.open(p) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_thinking_preserve_tools(raw_text: str) -> str:
    """Remove Gemma 4 thinking blocks and turn/EOS tokens while preserving <|tool_call> and <|\"|>."""
    text = THINK_BLOCK_RE.sub("", raw_text)
    unclosed = UNCLOSED_THINK_RE.search(text)
    if unclosed is not None:
        text = text[: unclosed.start()]
    return TURN_SPECIAL_RE.sub("", text).strip()


def _gemma4_format_value(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, str):
        return f'<|"|>{val}<|"|>'
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(_gemma4_format_value(v) for v in val) + "]"
    if isinstance(val, dict):
        items = ",".join(f"{k}:{_gemma4_format_value(v)}" for k, v in sorted(val.items()))
        return "{" + items + "}"
    raise TypeError(f"Unsupported Gemma 4 tool argument type: {type(val).__name__}")


def format_gemma4_tool_declaration(
    name: str,
    description: str,
    properties: dict[str, dict[str, Any]],
    required: list[str],
) -> str:
    """Format an exact native Gemma 4 tool declaration matching chat_template.jinja."""
    prop_parts: list[str] = []
    for k, spec in sorted(properties.items()):
        fields: list[str] = []
        if spec.get("description"):
            fields.append(f'description:<|"|>{spec["description"]}<|"|>')
        ptype = str(spec["type"]).upper()
        if ptype == "STRING" and spec.get("enum"):
            fields.append(f"enum:{_gemma4_format_value(spec['enum'])}")
        if ptype == "ARRAY" and spec.get("items"):
            item_t = str(spec["items"]["type"]).upper()
            fields.append(f'items:{{type:<|"|>{item_t}<|"|>}}')
        fields.append(f'type:<|"|>{ptype}<|"|>')
        prop_parts.append(f"{k}:{{{','.join(fields)}}}")
    req_str = ",".join(f'<|"|>{r}<|"|>' for r in required)
    return (
        f'<|tool>declaration:{name}{{description:<|"|>{description}<|"|>,'
        f"parameters:{{properties:{{{','.join(prop_parts)}}},"
        f'required:[{req_str}],type:<|"|>OBJECT<|"|>}}}}<tool|>'
    )


def format_gemma4_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Format an exact native Gemma 4 tool call (<|tool_call>call:name{...}<tool_call|>)."""
    body = ",".join(f"{k}:{_gemma4_format_value(v)}" for k, v in sorted(arguments.items()))
    return f"<|tool_call>call:{name}{{{body}}}<tool_call|>"


class _Gemma4ArgParser:
    """Recursive-descent parser for Gemma 4 unquoted-key tool argument objects."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self.pos = 0

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos].isspace():
            self.pos += 1

    def parse_object_body(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        self._skip_ws()
        if self.pos >= self.n:
            return result
        while True:
            self._skip_ws()
            key = self._parse_key()
            self._skip_ws()
            if self.pos >= self.n or self.text[self.pos] != ":":
                raise ValueError(f"Expected ':' after key {key!r} at pos {self.pos}")
            self.pos += 1
            self._skip_ws()
            val = self._parse_value()
            result[key] = val
            self._skip_ws()
            if self.pos >= self.n:
                break
            if self.text[self.pos] == ",":
                self.pos += 1
                continue
            raise ValueError(f"Expected ',' or end of object at pos {self.pos}")
        return result

    def _parse_key(self) -> str:
        if self.text.startswith('<|"|>', self.pos):
            return self._parse_gemma_string()
        if self.pos < self.n and self.text[self.pos] == '"':
            return self._parse_json_string()
        start = self.pos
        while self.pos < self.n and (self.text[self.pos].isalnum() or self.text[self.pos] in "_-"):
            self.pos += 1
        if self.pos == start:
            raise ValueError(f"Expected key at pos {self.pos}")
        return self.text[start : self.pos]

    def _parse_gemma_string(self) -> str:
        delim = '<|"|>'
        if not self.text.startswith(delim, self.pos):
            raise ValueError(f"Expected {delim} at pos {self.pos}")
        self.pos += len(delim)
        end = self.text.find(delim, self.pos)
        if end == -1:
            raise ValueError('Unterminated Gemma 4 string token <|"|>')
        val = self.text[self.pos : end]
        self.pos = end + len(delim)
        return val

    def _parse_json_string(self) -> str:
        if self.text[self.pos] != '"':
            raise ValueError(f"Expected '\"' at pos {self.pos}")
        self.pos += 1
        out: list[str] = []
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch == "\\" and self.pos + 1 < self.n:
                nxt = self.text[self.pos + 1]
                escapes = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}
                out.append(escapes.get(nxt, nxt))
                self.pos += 2
                continue
            if ch == '"':
                self.pos += 1
                return "".join(out)
            out.append(ch)
            self.pos += 1
        raise ValueError("Unterminated JSON string")

    def _parse_value(self) -> Any:
        self._skip_ws()
        if self.pos >= self.n:
            raise ValueError("Unexpected end of input while parsing value")
        if self.text.startswith('<|"|>', self.pos):
            return self._parse_gemma_string()
        if self.text[self.pos] == '"':
            return self._parse_json_string()
        if self.text[self.pos] == "[":
            return self._parse_array()
        if self.text[self.pos] == "{":
            return self._parse_nested_object()
        for kw, val in (("true", True), ("false", False), ("null", None)):
            if self.text.startswith(kw, self.pos):
                end = self.pos + len(kw)
                if end == self.n or not (self.text[end].isalnum() or self.text[end] == "_"):
                    self.pos = end
                    return val
        return self._parse_number()

    def _parse_array(self) -> list[Any]:
        self.pos += 1  # consume '['
        arr: list[Any] = []
        self._skip_ws()
        if self.pos < self.n and self.text[self.pos] == "]":
            self.pos += 1
            return arr
        while True:
            arr.append(self._parse_value())
            self._skip_ws()
            if self.pos < self.n and self.text[self.pos] == ",":
                self.pos += 1
                continue
            if self.pos < self.n and self.text[self.pos] == "]":
                self.pos += 1
                return arr
            raise ValueError(f"Expected ',' or ']' in array at pos {self.pos}")

    def _parse_nested_object(self) -> dict[str, Any]:
        self.pos += 1  # consume '{'
        obj: dict[str, Any] = {}
        self._skip_ws()
        if self.pos < self.n and self.text[self.pos] == "}":
            self.pos += 1
            return obj
        while True:
            self._skip_ws()
            key = self._parse_key()
            self._skip_ws()
            if self.pos >= self.n or self.text[self.pos] != ":":
                raise ValueError(f"Expected ':' in nested object at pos {self.pos}")
            self.pos += 1
            obj[key] = self._parse_value()
            self._skip_ws()
            if self.pos < self.n and self.text[self.pos] == ",":
                self.pos += 1
                continue
            if self.pos < self.n and self.text[self.pos] == "}":
                self.pos += 1
                return obj
            raise ValueError(f"Expected ',' or '}}' in nested object at pos {self.pos}")

    def _parse_number(self) -> int | float:
        m = re.match(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", self.text[self.pos :])
        if not m:
            raise ValueError(f"Invalid literal at pos {self.pos}: {self.text[self.pos : self.pos + 16]!r}")
        raw = m.group(0)
        self.pos += len(raw)
        if "." in raw or "e" in raw or "E" in raw:
            return float(raw)
        return int(raw)


def parse_gemma4_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Parse all native Gemma 4 tool calls (<|tool_call>call:name{...}<tool_call|>) from a response."""
    clean = strip_thinking_preserve_tools(raw_text)
    calls: list[dict[str, Any]] = []
    for m in TOOL_CALL_BLOCK_RE.finditer(clean):
        fn_name = m.group(1)
        body = m.group(2).strip()
        try:
            args = _Gemma4ArgParser(body).parse_object_body() if body else {}
            calls.append({"name": fn_name, "arguments": args, "valid_syntax": True})
        except ValueError as exc:
            calls.append({"name": fn_name, "arguments": None, "valid_syntax": False, "error": str(exc)})
    return calls


# ---------------------------------------------------------------------------
# 1. Instruction Following Axis (30 self-contained programmatically verifiable items)
# ---------------------------------------------------------------------------
def _build_if_items() -> list[dict[str, Any]]:
    return [
        {
            "id": "if_01",
            "axis": "if",
            "prompt": "Reply in ALL UPPERCASE with exactly 3 words naming three primary colors.",
            "constraints": {"case": "upper", "exact_words": 3},
            "reference_answer": "RED BLUE YELLOW",
        },
        {
            "id": "if_02",
            "axis": "if",
            "prompt": "Reply in all lowercase with no punctuation and exactly 4 words naming four seasons.",
            "constraints": {"case": "lower", "no_punct": True, "exact_words": 4},
            "reference_answer": "spring summer autumn winter",
        },
        {
            "id": "if_03",
            "axis": "if",
            "prompt": 'Return a raw JSON object (no markdown fences) with exact keys "city" (string "Kyoto") and "days" (integer 5).',
            "constraints": {"json_exact": {"city": "Kyoto", "days": 5}, "no_code_fence": True},
            "reference_answer": '{"city": "Kyoto", "days": 5}',
        },
        {
            "id": "if_04",
            "axis": "if",
            "prompt": "List exactly 3 planets, one per line, each line starting with '- ' and nothing else.",
            "constraints": {"exact_lines": 3, "line_prefix": "- "},
            "reference_answer": "- Mercury\n- Venus\n- Mars",
        },
        {
            "id": "if_05",
            "axis": "if",
            "prompt": "List exactly 4 fruits as a numbered list: lines starting with '1. ', '2. ', '3. ', '4. '.",
            "constraints": {"exact_lines": 4, "numbered_lines": True},
            "reference_answer": "1. Apple\n2. Banana\n3. Mango\n4. Pear",
        },
        {
            "id": "if_06",
            "axis": "if",
            "prompt": "Sort these words alphabetically and separate them with ', ' only: zebra, mango, apple, kiwi.",
            "constraints": {"exact_match": "apple, kiwi, mango, zebra"},
            "reference_answer": "apple, kiwi, mango, zebra",
        },
        {
            "id": "if_07",
            "axis": "if",
            "prompt": "Sort these integers in ascending order separated by a single space only: 42, 7, 19, 3, 28.",
            "constraints": {"exact_match": "3 7 19 28 42"},
            "reference_answer": "3 7 19 28 42",
        },
        {
            "id": "if_08",
            "axis": "if",
            "prompt": "Answer strictly YES or NO with no other text: Is 29 a prime number?",
            "constraints": {"exact_match": "YES"},
            "reference_answer": "YES",
        },
        {
            "id": "if_09",
            "axis": "if",
            "prompt": "Answer strictly YES or NO with no other text: Does a triangle have four sides?",
            "constraints": {"exact_match": "NO"},
            "reference_answer": "NO",
        },
        {
            "id": "if_10",
            "axis": "if",
            "prompt": "Name one common pet animal without using the letter 'e' or 'E'. Reply with a single word.",
            "constraints": {"exact_words": 1, "forbidden_chars": ["e", "E"], "alpha_only": True},
            "reference_answer": "dog",
        },
        {
            "id": "if_11",
            "axis": "if",
            "prompt": "Write a 5-word sentence about rain without using the letter 'a' or 'A'.",
            "constraints": {"exact_words": 5, "forbidden_chars": ["a", "A"]},
            "reference_answer": "Cold drops hit roof tiles.",
        },
        {
            "id": "if_12",
            "axis": "if",
            "prompt": "Start your reply with 'STATUS:' and end your reply with 'DONE', using at most 8 words total.",
            "constraints": {"prefix": "STATUS:", "suffix": "DONE", "max_words": 8},
            "reference_answer": "STATUS: All checks passed DONE",
        },
        {
            "id": "if_13",
            "axis": "if",
            "prompt": "Wrap the capital of France inside <ans>...</ans> tags with no text before or after the tags.",
            "constraints": {"xml_tag": "ans", "xml_inner_ci": "paris"},
            "reference_answer": "<ans>Paris</ans>",
        },
        {
            "id": "if_14",
            "axis": "if",
            "prompt": "Return a raw JSON array (no markdown fences) of the first 4 prime numbers in ascending order.",
            "constraints": {"json_exact": [2, 3, 5, 7], "no_code_fence": True},
            "reference_answer": "[2, 3, 5, 7]",
        },
        {
            "id": "if_15",
            "axis": "if",
            "prompt": "Output exactly 2 lines: Line 1 must be 'ALPHA' and Line 2 must be 'OMEGA'.",
            "constraints": {"exact_match": "ALPHA\nOMEGA"},
            "reference_answer": "ALPHA\nOMEGA",
        },
        {
            "id": "if_16",
            "axis": "if",
            "prompt": "Write a single plain-text sentence (under 80 characters, no backticks, no bullets) containing both 'solar' and 'wind'.",
            "constraints": {
                "exact_lines": 1,
                "max_chars": 80,
                "no_code_fence": True,
                "forbidden_substrings": ["`", "- "],
                "required_substrings_ci": ["solar", "wind"],
            },
            "reference_answer": "Solar and wind energy supply clean electricity.",
        },
        {
            "id": "if_17",
            "axis": "if",
            "prompt": "Join these three tokens with ' | ' (space-pipe-space) in reverse order: bronze, silver, gold.",
            "constraints": {"exact_match": "gold | silver | bronze"},
            "reference_answer": "gold | silver | bronze",
        },
        {
            "id": "if_18",
            "axis": "if",
            "prompt": 'Return a raw JSON object (no markdown fences) with keys "ok" (boolean true) and "count" (integer 0).',
            "constraints": {"json_exact": {"ok": True, "count": 0}, "no_code_fence": True},
            "reference_answer": '{"ok": true, "count": 0}',
        },
        {
            "id": "if_19",
            "axis": "if",
            "prompt": "Reply with ONLY the 4 digits of the year 1984 and nothing else.",
            "constraints": {"exact_match": "1984"},
            "reference_answer": "1984",
        },
        {
            "id": "if_20",
            "axis": "if",
            "prompt": "Write exactly 6 words in ALL UPPERCASE about coffee.",
            "constraints": {"case": "upper", "exact_words": 6},
            "reference_answer": "HOT FRESH COFFEE SMELLS VERY GOOD",
        },
        {
            "id": "if_21",
            "axis": "if",
            "prompt": "Output exactly 3 key=value lines for name=Ada, role=engineer, level=3 (in that exact order).",
            "constraints": {"exact_match": "name=Ada\nrole=engineer\nlevel=3"},
            "reference_answer": "name=Ada\nrole=engineer\nlevel=3",
        },
        {
            "id": "if_22",
            "axis": "if",
            "prompt": "Give a 3-item comma-separated list of musical instruments with NO trailing period and NO numbering.",
            "constraints": {
                "exact_lines": 1,
                "exact_char_count": {",": 2},
                "forbidden_suffix": ".",
                "forbidden_substrings": ["1.", "2."],
                "max_words": 8,
            },
            "reference_answer": "piano, violin, flute",
        },
        {
            "id": "if_23",
            "axis": "if",
            "prompt": "Reply with a single word in lowercase that is the opposite of 'cold' and does NOT contain 'w'.",
            "constraints": {"case": "lower", "exact_words": 1, "forbidden_chars": ["w", "W"], "alpha_only": True},
            "reference_answer": "hot",
        },
        {
            "id": "if_24",
            "axis": "if",
            "prompt": "Format the date March 9, 2026 in ISO-8601 format (YYYY-MM-DD) with no other text.",
            "constraints": {"exact_match": "2026-03-09"},
            "reference_answer": "2026-03-09",
        },
        {
            "id": "if_25",
            "axis": "if",
            "prompt": 'Return a raw JSON object with keys "min", "max", and "sum" for the list [4, 9, 2] (no markdown fences).',
            "constraints": {"json_exact": {"min": 2, "max": 9, "sum": 15}, "no_code_fence": True},
            "reference_answer": '{"min": 2, "max": 9, "sum": 15}',
        },
        {
            "id": "if_26",
            "axis": "if",
            "prompt": "Repeat the word 'echo' exactly 4 times separated by hyphens '-' with no spaces.",
            "constraints": {"exact_match": "echo-echo-echo-echo"},
            "reference_answer": "echo-echo-echo-echo",
        },
        {
            "id": "if_27",
            "axis": "if",
            "prompt": "Write exactly 2 sentences about oceans, totaling at most 20 words, without using the word 'water'.",
            "constraints": {
                "exact_sentences": 2,
                "max_words": 20,
                "forbidden_words_ci": ["water"],
            },
            "reference_answer": "Oceans cover most of Earth. Deep currents shape global climate.",
        },
        {
            "id": "if_28",
            "axis": "if",
            "prompt": "Return the acronym for 'Central Processing Unit' enclosed in square brackets like [XYZ] with nothing else.",
            "constraints": {"exact_match": "[CPU]"},
            "reference_answer": "[CPU]",
        },
        {
            "id": "if_29",
            "axis": "if",
            "prompt": "Output a 2-row CSV (header then 1 row) with columns item,qty for item=pen and qty=12.",
            "constraints": {"exact_match": "item,qty\npen,12"},
            "reference_answer": "item,qty\npen,12",
        },
        {
            "id": "if_30",
            "axis": "if",
            "prompt": "Wrap the number 42 inside <num>...</num> tags with no surrounding text.",
            "constraints": {"xml_tag": "num", "xml_inner_ci": "42"},
            "reference_answer": "<num>42</num>",
        },
    ]


# ---------------------------------------------------------------------------
# 2. Knowledge Axis (30 timeless, unambiguous factual items)
# ---------------------------------------------------------------------------
def _build_knowledge_items() -> list[dict[str, Any]]:
    raw = [
        ("kn_01", "What is the chemical symbol for gold? Reply with only the symbol.", ("au",), "Au"),
        ("kn_02", "What is the capital city of Japan? Reply with only the city name.", ("tokyo",), "Tokyo"),
        (
            "kn_03",
            "Which planet in our solar system is closest to the Sun? Reply with only the planet name.",
            ("mercury",),
            "Mercury",
        ),
        (
            "kn_04",
            "Who wrote the novel 'Pride and Prejudice'? Reply with only the author's name.",
            ("jane austen", "austen"),
            "Jane Austen",
        ),
        (
            "kn_05",
            "What is the boiling point of pure water at 1 atmosphere in degrees Celsius? Reply with only the number.",
            ("100", "100 c", "100°c"),
            "100",
        ),
        (
            "kn_06",
            "How many chromosomes are in a typical human somatic cell? Reply with only the number.",
            ("46",),
            "46",
        ),
        (
            "kn_07",
            "What is the SI unit of electrical resistance? Reply with only the unit name.",
            ("ohm", "ohms", "ω"),
            "ohm",
        ),
        (
            "kn_08",
            "What is the largest organ of the human body? Reply with only the organ name.",
            ("skin", "the skin"),
            "skin",
        ),
        (
            "kn_09",
            "In what year did Apollo 11 first land humans on the Moon? Reply with only the year.",
            ("1969",),
            "1969",
        ),
        ("kn_10", "What HTTP status code means 'Not Found'? Reply with only the 3-digit code.", ("404",), "404"),
        ("kn_11", "What is the atomic number of carbon? Reply with only the number.", ("6",), "6"),
        (
            "kn_12",
            "Which gas makes up about 78% of Earth's atmosphere? Reply with only the gas name.",
            ("nitrogen", "n2"),
            "nitrogen",
        ),
        (
            "kn_13",
            "What is the chemical formula for table salt (sodium chloride)? Reply with only the formula.",
            ("nacl",),
            "NaCl",
        ),
        ("kn_14", "Which continent has the largest land area? Reply with only the continent name.", ("asia",), "Asia"),
        (
            "kn_15",
            "What organelle is known as the powerhouse of the eukaryotic cell? Reply with only the name.",
            ("mitochondria", "mitochondrion"),
            "mitochondria",
        ),
        ("kn_16", "What is the capital city of Australia? Reply with only the city name.", ("canberra",), "Canberra"),
        (
            "kn_17",
            "Who formulated the three laws of motion in 'Principia Mathematica'? Reply with only the name.",
            ("isaac newton", "sir isaac newton", "newton"),
            "Isaac Newton",
        ),
        (
            "kn_18",
            "What is the worst-case time complexity of binary search on a sorted array of n elements? Reply concisely.",
            ("o(log n)", "olog n", "o(log2 n)", "logarithmic"),
            "O(log n)",
        ),
        ("kn_19", "How many bits are in one byte? Reply with only the number.", ("8",), "8"),
        (
            "kn_20",
            "What is the hardest naturally occurring mineral on the Mohs scale? Reply with only the mineral name.",
            ("diamond",),
            "diamond",
        ),
        (
            "kn_21",
            "Which ocean is the largest on Earth? Reply with only the ocean name.",
            ("pacific", "pacific ocean", "the pacific ocean"),
            "Pacific Ocean",
        ),
        ("kn_22", "What is the chemical symbol for potassium? Reply with only the symbol.", ("k",), "K"),
        (
            "kn_23",
            "Who painted the 'Mona Lisa'? Reply with only the artist's name.",
            ("leonardo da vinci", "da vinci", "leonardo"),
            "Leonardo da Vinci",
        ),
        (
            "kn_24",
            "What is the freezing point of pure water at 1 atmosphere in degrees Fahrenheit? Reply with only the number.",
            ("32", "32 f", "32°f"),
            "32",
        ),
        (
            "kn_25",
            "Which blood cells carry oxygen from the lungs to body tissues? Reply concisely.",
            ("red blood cells", "erythrocytes", "rbcs", "red blood cell"),
            "red blood cells",
        ),
        (
            "kn_26",
            "What is the primary language spoken in Brazil? Reply with only the language name.",
            ("portuguese",),
            "Portuguese",
        ),
        (
            "kn_27",
            "What is the SI unit of force? Reply with only the unit name.",
            ("newton", "newtons", "n"),
            "newton",
        ),
        (
            "kn_28",
            "In computing, what does 'RAM' stand for? Reply with only the expanded phrase.",
            ("random access memory", "random-access memory"),
            "Random Access Memory",
        ),
        (
            "kn_29",
            "How many planets are officially recognized in our solar system? Reply with only the number.",
            ("8",),
            "8",
        ),
        ("kn_30", "Which element has the chemical symbol 'Fe'? Reply with only the element name.", ("iron",), "iron"),
    ]
    return [
        {
            "id": item_id,
            "axis": "knowledge",
            "prompt": prompt,
            "accepted_answers": list(accepted),
            "reference_answer": ref,
        }
        for item_id, prompt, accepted, ref in raw
    ]


# ---------------------------------------------------------------------------
# 3. Math Axis (30 self-contained exact-answer problems)
# ---------------------------------------------------------------------------
def _build_math_items() -> list[dict[str, Any]]:
    raw = [
        ("math_01", "Compute 37 * 24 + 19. Reply with only the final number.", "907"),
        ("math_02", "Compute (144 / 12) + 8 * 7 - 5. Reply with only the final number.", "63"),
        ("math_03", "Solve for x: 5x - 17 = 48. Reply with only the final number.", "13"),
        ("math_04", "What is 15% of 360? Reply with only the final number.", "54"),
        ("math_05", "Find the greatest common divisor (GCD) of 84 and 126. Reply with only the final number.", "42"),
        ("math_06", "Find the least common multiple (LCM) of 12 and 18. Reply with only the final number.", "36"),
        (
            "math_07",
            "How many ways can you choose 3 items from 8 distinct items (8 choose 3)? Reply with only the final number.",
            "56",
        ),
        (
            "math_08",
            "What is the area of a right triangle with legs 9 and 12? Reply with only the final number.",
            "54",
        ),
        (
            "math_09",
            "What is the hypotenuse of a right triangle with legs 5 and 12? Reply with only the final number.",
            "13",
        ),
        ("math_10", "Compute 2^10 - 2^7. Reply with only the final number.", "896"),
        ("math_11", "Find the remainder when 1000 is divided by 7. Reply with only the final number.", "6"),
        (
            "math_12",
            "What is the sum of the integers from 1 to 25 inclusive? Reply with only the final number.",
            "325",
        ),
        (
            "math_13",
            "A train travels 210 km in 3.5 hours at constant speed. What is its speed in km/h? Reply with only the final number.",
            "60",
        ),
        (
            "math_14",
            "Compute 3/4 + 5/6 as an exact simplified fraction (e.g., a/b). Reply with only the fraction.",
            "19/12",
        ),
        ("math_15", "Compute (7/8) * (16/21) as an exact simplified fraction. Reply with only the fraction.", "2/3"),
        ("math_16", "Solve for y: 3(y + 4) = 2y + 29. Reply with only the final number.", "17"),
        ("math_17", "If x + y = 20 and x - y = 6, what is x? Reply with only the final number.", "13"),
        (
            "math_18",
            "What is the perimeter of a rectangle with length 14 and width 9? Reply with only the final number.",
            "46",
        ),
        ("math_19", "Compute 19^2 - 11^2. Reply with only the final number.", "240"),
        (
            "math_20",
            "A jacket priced at $80 is discounted by 25%. What is the sale price in dollars? Reply with only the final number.",
            "60",
        ),
        (
            "math_21",
            "How many distinct permutations are there of the 4 letters A, B, C, D? Reply with only the final number.",
            "24",
        ),
        (
            "math_22",
            "What is the 10th term of the arithmetic sequence 4, 9, 14, 19, ...? Reply with only the final number.",
            "49",
        ),
        (
            "math_23",
            "What is the sum of interior angles of a regular hexagon in degrees? Reply with only the final number.",
            "720",
        ),
        ("math_24", "Compute sqrt(225) + sqrt(169). Reply with only the final number.", "28"),
        (
            "math_25",
            "If 4 notebooks cost $14, how much do 10 notebooks cost in dollars? Reply with only the final number.",
            "35",
        ),
        ("math_26", "What is the median of the numbers [18, 5, 12, 9, 27]? Reply with only the final number.", "12"),
        ("math_27", "What is the mean (average) of [14, 22, 18, 26]? Reply with only the final number.", "20"),
        (
            "math_28",
            "A fair 6-sided die is rolled once. What is the probability of rolling a number > 4 as a simplified fraction?",
            "1/3",
        ),
        ("math_29", "Compute 7! / 5!. Reply with only the final number.", "42"),
        (
            "math_30",
            "If a cube has side length 5, what is its total surface area? Reply with only the final number.",
            "150",
        ),
    ]
    return [
        {
            "id": item_id,
            "axis": "math",
            "prompt": prompt,
            "expected_value": ans,
            "reference_answer": ans,
        }
        for item_id, prompt, ans in raw
    ]


# ---------------------------------------------------------------------------
# 4. Inline Native Gemma 4 Tool Calls Axis (30 items: 26 positive + 4 no-tool)
# ---------------------------------------------------------------------------
def _build_tool_call_items() -> list[dict[str, Any]]:
    decl_weather = format_gemma4_tool_declaration(
        "get_weather",
        "Get current weather for a city.",
        {
            "city": {"type": "STRING", "description": "City name"},
            "unit": {"type": "STRING", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"},
        },
        ["city"],
    )
    decl_stock = format_gemma4_tool_declaration(
        "get_stock_price",
        "Fetch latest stock quote by ticker symbol.",
        {"ticker": {"type": "STRING", "description": "Stock ticker symbol"}},
        ["ticker"],
    )
    decl_convert = format_gemma4_tool_declaration(
        "convert_currency",
        "Convert an amount between two ISO currencies.",
        {
            "amount": {"type": "NUMBER", "description": "Amount to convert"},
            "from_currency": {"type": "STRING", "description": "Source ISO code"},
            "to_currency": {"type": "STRING", "description": "Target ISO code"},
        },
        ["amount", "from_currency", "to_currency"],
    )
    decl_flight = format_gemma4_tool_declaration(
        "search_flights",
        "Search one-way flights between airports.",
        {
            "origin": {"type": "STRING", "description": "Origin IATA code"},
            "destination": {"type": "STRING", "description": "Destination IATA code"},
            "date": {"type": "STRING", "description": "Departure YYYY-MM-DD"},
            "direct_only": {"type": "BOOLEAN", "description": "Only direct flights"},
        },
        ["origin", "destination", "date"],
    )
    decl_calendar = format_gemma4_tool_declaration(
        "create_event",
        "Create a calendar event.",
        {
            "title": {"type": "STRING", "description": "Event title"},
            "date": {"type": "STRING", "description": "Date YYYY-MM-DD"},
            "duration_min": {"type": "INTEGER", "description": "Duration in minutes"},
        },
        ["title", "date", "duration_min"],
    )
    decl_email = format_gemma4_tool_declaration(
        "send_email",
        "Send a short email message.",
        {
            "to": {"type": "STRING", "description": "Recipient email"},
            "subject": {"type": "STRING", "description": "Subject line"},
            "urgent": {"type": "BOOLEAN", "description": "Mark urgent"},
        },
        ["to", "subject"],
    )
    decl_translate = format_gemma4_tool_declaration(
        "translate_text",
        "Translate text into a target language.",
        {
            "text": {"type": "STRING", "description": "Source text"},
            "target_lang": {"type": "STRING", "description": "ISO language code"},
        },
        ["text", "target_lang"],
    )
    decl_thermostat = format_gemma4_tool_declaration(
        "set_thermostat",
        "Set room thermostat temperature.",
        {
            "room": {"type": "STRING", "description": "Room name"},
            "temp_c": {"type": "INTEGER", "description": "Target Celsius"},
            "eco_mode": {"type": "BOOLEAN", "description": "Enable eco mode"},
        },
        ["room", "temp_c"],
    )
    decl_inventory = format_gemma4_tool_declaration(
        "query_inventory",
        "Check warehouse stock count for a SKU.",
        {
            "sku": {"type": "STRING", "description": "Product SKU"},
            "warehouse": {"type": "STRING", "description": "Warehouse code"},
        },
        ["sku"],
    )
    decl_tag = format_gemma4_tool_declaration(
        "tag_ticket",
        "Apply labels and priority to a support ticket.",
        {
            "ticket_id": {"type": "INTEGER", "description": "Numeric ticket ID"},
            "priority": {"type": "STRING", "enum": ["low", "medium", "high"], "description": "Priority"},
            "tags": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Tag names"},
        },
        ["ticket_id", "priority", "tags"],
    )
    decl_resize = format_gemma4_tool_declaration(
        "resize_image",
        "Resize an image file to target width and height.",
        {
            "path": {"type": "STRING", "description": "File path"},
            "width": {"type": "INTEGER", "description": "Width in pixels"},
            "height": {"type": "INTEGER", "description": "Height in pixels"},
        },
        ["path", "width", "height"],
    )
    decl_timer = format_gemma4_tool_declaration(
        "set_timer",
        "Start a countdown timer.",
        {
            "label": {"type": "STRING", "description": "Timer label"},
            "seconds": {"type": "INTEGER", "description": "Duration in seconds"},
        },
        ["label", "seconds"],
    )
    decl_books = format_gemma4_tool_declaration(
        "search_books",
        "Search catalog by author and minimum rating.",
        {
            "author": {"type": "STRING", "description": "Author name"},
            "min_rating": {"type": "NUMBER", "description": "Minimum rating"},
            "in_stock": {"type": "BOOLEAN", "description": "In stock filter"},
        },
        ["author"],
    )
    decl_tz = format_gemma4_tool_declaration(
        "get_timezone",
        "Look up IANA timezone for a city.",
        {"city": {"type": "STRING", "description": "City name"}},
        ["city"],
    )

    specs: list[tuple[str, list[str], str, str | None, dict[str, Any] | None]] = [
        (
            "tc_01",
            [decl_weather],
            "Check the weather in Tokyo in celsius.",
            "get_weather",
            {"city": "Tokyo", "unit": "celsius"},
        ),
        (
            "tc_02",
            [decl_weather],
            "Check the weather in Boston in fahrenheit.",
            "get_weather",
            {"city": "Boston", "unit": "fahrenheit"},
        ),
        (
            "tc_03",
            [decl_stock],
            "Fetch the current stock quote for ticker GOOG.",
            "get_stock_price",
            {"ticker": "GOOG"},
        ),
        ("tc_04", [decl_stock], "Look up the stock price for NVDA.", "get_stock_price", {"ticker": "NVDA"}),
        (
            "tc_05",
            [decl_convert],
            "Convert 250 USD to EUR.",
            "convert_currency",
            {"amount": 250, "from_currency": "USD", "to_currency": "EUR"},
        ),
        (
            "tc_06",
            [decl_convert],
            "Convert 12.5 GBP to JPY.",
            "convert_currency",
            {"amount": 12.5, "from_currency": "GBP", "to_currency": "JPY"},
        ),
        (
            "tc_07",
            [decl_flight],
            "Find direct flights from SFO to NRT on 2026-12-15.",
            "search_flights",
            {"origin": "SFO", "destination": "NRT", "date": "2026-12-15", "direct_only": True},
        ),
        (
            "tc_08",
            [decl_flight],
            "Search flights (direct or connecting) from JFK to LHR on 2026-12-20.",
            "search_flights",
            {"origin": "JFK", "destination": "LHR", "date": "2026-12-20", "direct_only": False},
        ),
        (
            "tc_09",
            [decl_calendar],
            "Schedule a 45-minute event titled 'Design Review' on 2026-12-05.",
            "create_event",
            {"title": "Design Review", "date": "2026-12-05", "duration_min": 45},
        ),
        (
            "tc_10",
            [decl_calendar],
            "Create a 30-minute calendar event named 'Standup' for 2026-12-06.",
            "create_event",
            {"title": "Standup", "date": "2026-12-06", "duration_min": 30},
        ),
        (
            "tc_11",
            [decl_email],
            "Send an urgent email to ops@example.com with subject 'Server Alert'.",
            "send_email",
            {"to": "ops@example.com", "subject": "Server Alert", "urgent": True},
        ),
        (
            "tc_12",
            [decl_email],
            "Send a non-urgent email to team@example.com with subject 'Weekly Notes'.",
            "send_email",
            {"to": "team@example.com", "subject": "Weekly Notes", "urgent": False},
        ),
        (
            "tc_13",
            [decl_translate],
            "Translate 'Good morning' into French (target_lang 'fr').",
            "translate_text",
            {"text": "Good morning", "target_lang": "fr"},
        ),
        (
            "tc_14",
            [decl_translate],
            "Translate 'Thank you' into Japanese (target_lang 'ja').",
            "translate_text",
            {"text": "Thank you", "target_lang": "ja"},
        ),
        (
            "tc_15",
            [decl_thermostat],
            "Set the bedroom thermostat to 21 C with eco_mode enabled.",
            "set_thermostat",
            {"room": "bedroom", "temp_c": 21, "eco_mode": True},
        ),
        (
            "tc_16",
            [decl_thermostat],
            "Set the studio thermostat to 23 C with eco_mode disabled.",
            "set_thermostat",
            {"room": "studio", "temp_c": 23, "eco_mode": False},
        ),
        (
            "tc_17",
            [decl_inventory],
            "Query inventory for SKU 'SKU-904' at warehouse 'EU-WEST'.",
            "query_inventory",
            {"sku": "SKU-904", "warehouse": "EU-WEST"},
        ),
        (
            "tc_18",
            [decl_tag],
            "Tag ticket 4821 as priority high with tags ['billing', 'refund'].",
            "tag_ticket",
            {"ticket_id": 4821, "priority": "high", "tags": ["billing", "refund"]},
        ),
        (
            "tc_19",
            [decl_tag],
            "Tag ticket 105 as priority low with tags ['docs'].",
            "tag_ticket",
            {"ticket_id": 105, "priority": "low", "tags": ["docs"]},
        ),
        (
            "tc_20",
            [decl_resize],
            "Resize 'photo.jpg' to width 1344 and height 960.",
            "resize_image",
            {"path": "photo.jpg", "width": 1344, "height": 960},
        ),
        (
            "tc_21",
            [decl_timer],
            "Start a 300-second timer labeled 'Tea'.",
            "set_timer",
            {"label": "Tea", "seconds": 300},
        ),
        (
            "tc_22",
            [decl_books],
            "Search in-stock books by 'Octavia Butler' with minimum rating 4.5.",
            "search_books",
            {"author": "Octavia Butler", "min_rating": 4.5, "in_stock": True},
        ),
        # Multi-tool disambiguation (choose right function among 2-3 declared tools!)
        (
            "tc_23",
            [decl_weather, decl_tz, decl_stock],
            "Look up the IANA timezone for Zurich.",
            "get_timezone",
            {"city": "Zurich"},
        ),
        (
            "tc_24",
            [decl_weather, decl_stock, decl_convert],
            "Check the stock ticker AAPL.",
            "get_stock_price",
            {"ticker": "AAPL"},
        ),
        (
            "tc_25",
            [decl_calendar, decl_timer, decl_email],
            "Start a 90-second timer labeled 'Stretch'.",
            "set_timer",
            {"label": "Stretch", "seconds": 90},
        ),
        (
            "tc_26",
            [decl_flight, decl_convert, decl_inventory],
            "Convert 80 CAD to USD.",
            "convert_currency",
            {"amount": 80, "from_currency": "CAD", "to_currency": "USD"},
        ),
        # Negative / no-tool-call items (verify model doesn't hallucinate non-existent tool calls!)
        (
            "tc_27",
            [decl_weather, decl_stock],
            "What is 6 multiplied by 7? Only call a tool if one applies; otherwise reply NO_TOOL.",
            None,
            None,
        ),
        (
            "tc_28",
            [decl_timer, decl_resize],
            "Translate 'hello' to Spanish. Only call a tool if one applies; otherwise reply NO_TOOL.",
            None,
            None,
        ),
        (
            "tc_29",
            [decl_inventory, decl_tz],
            "Send an email to bob@example.com. Only call a tool if one applies; otherwise reply NO_TOOL.",
            None,
            None,
        ),
        (
            "tc_30",
            [decl_books, decl_thermostat],
            "Convert 100 EUR to USD. Only call a tool if one applies; otherwise reply NO_TOOL.",
            None,
            None,
        ),
    ]

    items: list[dict[str, Any]] = []
    for item_id, decls, user_req, exp_name, exp_args in specs:
        tools_block = "\n".join(decls)
        if exp_name is not None:
            instr = (
                "Emit ONLY the exact Gemma 4 native tool call in format "
                '<|tool_call>call:fn{arg:<|"|>val<|"|>}<tool_call|> with no extra text.'
            )
            ref = format_gemma4_tool_call(exp_name, exp_args or {})
        else:
            instr = "If no available tool fits the request, reply strictly with NO_TOOL and do not call any tool."
            ref = "NO_TOOL"
        prompt = f"Available tools:\n{tools_block}\n\nUser request: {user_req}\n{instr}"
        items.append(
            {
                "id": item_id,
                "axis": "tool_calls",
                "prompt": prompt,
                "expected_tool": exp_name,
                "expected_arguments": exp_args,
                "reference_answer": ref,
            }
        )
    return items


# ---------------------------------------------------------------------------
# Axis 4: Non-Spatial Real-Image VQA / OCR (30 items)
# ---------------------------------------------------------------------------
_OFFLINE_VQA_OCR_SPECS: list[tuple[str, str, str, list[str]]] = [
    (
        "vqa_ocr_01",
        "GATE B14",
        "Read the gate code printed on this sign. Reply with only the code.",
        ["GATE B14", "B14"],
    ),
    (
        "vqa_ocr_02",
        "BATCH 4820",
        "What batch number is printed on this label? Reply with only the number.",
        ["4820", "BATCH 4820"],
    ),
    (
        "vqa_ocr_03",
        "ROUTE 77",
        "What route number is printed on this marker? Reply with only the number.",
        ["77", "ROUTE 77"],
    ),
    (
        "vqa_ocr_04",
        "PRICE $14.50",
        "What price is printed on this tag? Reply with only the price.",
        ["$14.50", "14.50"],
    ),
    (
        "vqa_ocr_05",
        "ROOM 309",
        "What room number is shown on this plaque? Reply with only the number.",
        ["309", "ROOM 309"],
    ),
    (
        "vqa_ocr_06",
        "CODE ZX92",
        "Read the alphanumeric code printed in this image. Reply with only the code.",
        ["ZX92", "CODE ZX92"],
    ),
    ("vqa_ocr_07", "YEAR 1984", "What year is printed on this placard? Reply with only the year.", ["1984"]),
    (
        "vqa_ocr_08",
        "PLATFORM 6",
        "Which platform number is printed on this board? Reply with only the number.",
        ["6", "PLATFORM 6"],
    ),
    (
        "vqa_ocr_09",
        "TICKET 519",
        "What ticket number appears on this card? Reply with only the number.",
        ["519", "TICKET 519"],
    ),
    (
        "vqa_ocr_10",
        "AISLE 12",
        "What aisle number is shown on this sign? Reply with only the number.",
        ["12", "AISLE 12"],
    ),
    (
        "vqa_ocr_11",
        "LOT 740",
        "What lot number is printed on this ticket? Reply with only the number.",
        ["740", "LOT 740"],
    ),
    (
        "vqa_ocr_12",
        "ZONE C3",
        "What zone identifier is printed on this badge? Reply with only the identifier.",
        ["C3", "ZONE C3"],
    ),
    (
        "vqa_ocr_13",
        "SERIAL 6041",
        "Read the serial number printed on this plate. Reply with only the number.",
        ["6041", "SERIAL 6041"],
    ),
    (
        "vqa_ocr_14",
        "BOX 28",
        "What box number is printed on this stamp? Reply with only the number.",
        ["28", "BOX 28"],
    ),
    (
        "vqa_ocr_15",
        "FLOOR 9",
        "What floor number is shown on this directory tile? Reply with only the number.",
        ["9", "FLOOR 9"],
    ),
    (
        "vqa_ocr_16",
        "DOCK 15",
        "What dock number is printed on this placard? Reply with only the number.",
        ["15", "DOCK 15"],
    ),
    (
        "vqa_ocr_17",
        "UNIT K8",
        "What unit label is printed on this sticker? Reply with only the label.",
        ["K8", "UNIT K8"],
    ),
    (
        "vqa_ocr_18",
        "ORDER 883",
        "What order number is shown on this slip? Reply with only the number.",
        ["883", "ORDER 883"],
    ),
    ("vqa_ocr_19", "BIN 42", "What bin number is printed on this card? Reply with only the number.", ["42", "BIN 42"]),
    (
        "vqa_ocr_20",
        "HALL D",
        "Which hall letter is printed on this marker? Reply with only the letter.",
        ["D", "HALL D"],
    ),
    (
        "vqa_ocr_21",
        "DESK 19",
        "What desk number is shown on this plate? Reply with only the number.",
        ["19", "DESK 19"],
    ),
    ("vqa_ocr_22", "LANE 4", "What lane number is printed on this sign? Reply with only the number.", ["4", "LANE 4"]),
    (
        "vqa_ocr_23",
        "CASE 912",
        "What case number appears on this tag? Reply with only the number.",
        ["912", "CASE 912"],
    ),
    (
        "vqa_ocr_24",
        "PORT 8080",
        "What port number is printed on this label? Reply with only the number.",
        ["8080", "PORT 8080"],
    ),
    (
        "vqa_ocr_25",
        "SHELF M5",
        "What shelf code is printed on this sticker? Reply with only the code.",
        ["M5", "SHELF M5"],
    ),
    ("vqa_ocr_26", "BAY 23", "What bay number is shown on this board? Reply with only the number.", ["23", "BAY 23"]),
    (
        "vqa_ocr_27",
        "FILE 617",
        "What file number is printed on this tab? Reply with only the number.",
        ["617", "FILE 617"],
    ),
    ("vqa_ocr_28", "DECK 7", "What deck number is printed on this sign? Reply with only the number.", ["7", "DECK 7"]),
    (
        "vqa_ocr_29",
        "ITEM P41",
        "What item code is shown on this slip? Reply with only the code.",
        ["P41", "ITEM P41"],
    ),
    (
        "vqa_ocr_30",
        "LOCKER 105",
        "What locker number is printed on this tag? Reply with only the number.",
        ["105", "LOCKER 105"],
    ),
]


def _validate_vqa_ocr_row(row: dict[str, Any], *, base_dir: Path | None = None) -> dict[str, Any]:
    item_id = str(row.get("id", "")).strip()
    if not item_id:
        raise ValueError("vqa_ocr manifest row missing non-empty 'id'")

    source = str(row.get("source", "")).strip()
    if not source:
        raise ValueError(f"vqa_ocr item {item_id!r} missing required 'source' provenance field")
    src_low = source.lower()
    for bad in FORBIDDEN_VQA_SOURCES:
        if bad in src_low:
            raise ValueError(
                f"vqa_ocr item {item_id!r} uses forbidden source {source!r} (matched {bad!r}); "
                "VQA/OCR General Check must use real non-spatial OCR/document sources only."
            )

    lic = str(row.get("license", "")).strip()
    if lic not in ALLOWED_VQA_LICENSES:
        raise ValueError(
            f"vqa_ocr item {item_id!r} has disallowed/missing license {lic!r}; "
            f"allowed licenses: {sorted(ALLOWED_VQA_LICENSES)}"
        )

    prompt = str(row.get("prompt") or row.get("question") or "").strip()
    if not prompt:
        raise ValueError(f"vqa_ocr item {item_id!r} missing 'prompt'/'question'")
    if SPATIAL_FORBIDDEN_RE.search(prompt):
        raise ValueError(f"vqa_ocr item {item_id!r} prompt contains forbidden spatial wording: {prompt!r}")

    raw_answers = row.get("accepted_answers")
    if not raw_answers:
        raw_answers = row.get("answers")
    if not raw_answers and row.get("reference_answer"):
        raw_answers = [row["reference_answer"]]
    if not isinstance(raw_answers, list) or not raw_answers:
        raise ValueError(f"vqa_ocr item {item_id!r} missing non-empty 'accepted_answers'")
    accepted = [str(a).strip() for a in raw_answers if str(a).strip()]
    if not accepted:
        raise ValueError(f"vqa_ocr item {item_id!r} has no non-empty accepted answers")
    for ans in accepted:
        if SPATIAL_FORBIDDEN_RE.search(ans):
            raise ValueError(f"vqa_ocr item {item_id!r} answer contains forbidden spatial wording: {ans!r}")

    raw_imgs = row.get("images")
    if not raw_imgs and row.get("image"):
        raw_imgs = [row["image"]]
    if not isinstance(raw_imgs, list) or not raw_imgs:
        raise ValueError(f"vqa_ocr item {item_id!r} missing 'images' path list")

    resolved_imgs: list[str] = []
    hashes: list[str] = []
    for img_entry in raw_imgs:
        p = Path(str(img_entry))
        if not p.is_absolute() and base_dir is not None:
            p = (base_dir / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"vqa_ocr item {item_id!r} image not found: {p}")
        resolved_imgs.append(str(p))
        hashes.append(_file_sha256(p))

    expected_sha = row.get("image_sha256")
    if expected_sha is not None and str(expected_sha).strip() and hashes[0] != str(expected_sha).strip().lower():
        raise ValueError(f"vqa_ocr item {item_id!r} SHA-256 mismatch: expected {expected_sha}, got {hashes[0]}")

    ref_ans = str(row.get("reference_answer") or accepted[0]).strip()
    return {
        "id": item_id,
        "axis": "vqa_ocr",
        "prompt": prompt,
        "images": resolved_imgs,
        "accepted_answers": accepted,
        "reference_answer": ref_ans,
        "source": source,
        "license": lic,
        "source_image_id": str(row.get("source_image_id") or item_id),
        "image_sha256": hashes[0],
    }


def load_vqa_ocr_manifest(jsonl_path: Path, *, max_items: int | None = None) -> list[dict[str, Any]]:
    """Load & validate a real non-spatial VQA/OCR manifest JSONL (enforcing license, source, SHA-256, non-spatial)."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"vqa_ocr manifest not found: {path}")
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            norm = _validate_vqa_ocr_row(row, base_dir=path.parent)
            if norm["id"] in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate vqa_ocr item id {norm['id']!r}")
            seen_ids.add(norm["id"])
            items.append(norm)
            if max_items is not None and len(items) >= max_items:
                break
    if not items:
        raise ValueError(f"vqa_ocr manifest {path} contained 0 valid items")
    return items


def build_offline_unit_test_vqa_ocr_items(output_dir: Path, *, num_items: int = 30) -> list[dict[str, Any]]:
    """Synthesize deterministic non-spatial text-sign PNGs ONLY for offline CPU unit tests."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for idx, (item_id, sign_text, prompt, accepted) in enumerate(_OFFLINE_VQA_OCR_SPECS[:num_items]):
        img_path = out_dir / f"{item_id}.png"
        bg_val = 235 - (idx % 4) * 8
        img = Image.new("RGB", (480, 200), (bg_val, bg_val, 245))
        draw = ImageDraw.Draw(img)
        draw.rectangle([(16, 16), (464, 184)], outline=(30, 40, 60), width=4)
        draw.text((48, 86), sign_text, fill=(15, 20, 30))
        img.save(img_path, format="PNG")
        row = {
            "id": item_id,
            "axis": "vqa_ocr",
            "prompt": prompt,
            "images": [str(img_path)],
            "accepted_answers": list(accepted),
            "reference_answer": accepted[0],
            "source": "offline_unit_test_ocr_sign",
            "license": "CC0-1.0",
            "source_image_id": f"offline_sign_{idx + 1:02d}",
            "image_sha256": _file_sha256(img_path),
        }
        items.append(_validate_vqa_ocr_row(row, base_dir=out_dir))
    return items


def _clean_short_vqa_answers(raw_answers: Any) -> list[str]:
    if isinstance(raw_answers, str):
        cands = [raw_answers]
    elif isinstance(raw_answers, list):
        cands = [str(a) for a in raw_answers]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for c in cands:
        s = re.sub(r"\s+", " ", c.strip())
        if not s or len(s) > 28 or len(s.split()) > 4:
            continue
        if SPATIAL_FORBIDDEN_RE.search(s):
            continue
        if not any(ch.isalnum() for ch in s):
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def prepare_real_vqa_ocr_manifest(
    output_dir: Path,
    *,
    num_items: int = 30,
    dataset_name: str = "pixparse/docvqa-single-page-questions",
    split: str = "validation",
    license_id: str | None = None,
    exclude_image_ids: set[str] | None = None,
    seed: int = 42,
) -> Path:
    """Cloud helper: build a 30-item real non-spatial VQA/OCR manifest from DocVQA or TextVQA via datasets."""
    if load_dataset is None:
        raise ImportError("datasets is required for prepare_real_vqa_ocr_manifest")
    out_dir = Path(output_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds_low = dataset_name.lower()
    for bad in FORBIDDEN_VQA_SOURCES:
        if bad in ds_low:
            raise ValueError(f"Refusing forbidden VQA/OCR source dataset: {dataset_name!r}")

    if license_id is None:
        license_id = "MIT" if "docvqa" in ds_low else "CC-BY-4.0"
    if license_id not in ALLOWED_VQA_LICENSES:
        raise ValueError(f"Disallowed license_id={license_id!r}; allowed: {sorted(ALLOWED_VQA_LICENSES)}")

    ds = load_dataset(dataset_name, split=split, streaming=True)
    excluded = {str(x) for x in (exclude_image_ids or set())}
    used_img_ids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    rng = random.Random(seed)
    scan_cap = max(num_items * 25, 400)

    for idx, ex in enumerate(ds):
        if idx >= scan_cap and len(candidates) >= num_items:
            break
        q = str(ex.get("question") or "").strip()
        if not q or len(q) > 180 or SPATIAL_FORBIDDEN_RE.search(q):
            continue
        raw_ans = ex.get("answers") if ex.get("answers") is not None else ex.get("answer")
        answers = _clean_short_vqa_answers(raw_ans)
        if not answers:
            continue
        img_obj = ex.get("image")
        if img_obj is None:
            continue
        src_img_id = str(
            ex.get("image_id") or ex.get("docId") or ex.get("ucsf_document_id") or ex.get("questionId") or f"row_{idx}"
        )
        if src_img_id in excluded or src_img_id in used_img_ids:
            continue
        used_img_ids.add(src_img_id)
        candidates.append({"image": img_obj, "question": q, "answers": answers, "source_image_id": src_img_id})
        if len(candidates) >= num_items * 3:
            break

    if len(candidates) < num_items:
        raise RuntimeError(
            f"Only collected {len(candidates)} valid non-spatial VQA/OCR items from {dataset_name}:{split} "
            f"(needed {num_items})."
        )

    rng.shuffle(candidates)
    selected = candidates[:num_items]
    manifest_path = out_dir / "vqa_ocr_manifest.jsonl"
    rows: list[dict[str, Any]] = []
    for i, cand in enumerate(selected, start=1):
        item_id = f"vqa_ocr_{i:02d}"
        rgb = load_upright_rgb(cand["image"])
        rel_img = Path("images") / f"{item_id}.jpg"
        abs_img = out_dir / rel_img
        rgb.save(abs_img, format="JPEG", quality=95)
        prompt = f"{cand['question'].rstrip('?')}? Reply concisely with only the exact text or value shown."
        rows.append(
            {
                "id": item_id,
                "axis": "vqa_ocr",
                "prompt": prompt,
                "images": [rel_img.as_posix()],
                "accepted_answers": cand["answers"],
                "reference_answer": cand["answers"][0],
                "source": dataset_name,
                "license": license_id,
                "source_image_id": cand["source_image_id"],
                "image_sha256": _file_sha256(abs_img),
            }
        )

    with manifest_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Round-trip validate the manifest before returning
    load_vqa_ocr_manifest(manifest_path)
    return manifest_path


def build_general_check_benchmark(
    *,
    axes: tuple[str, ...] = GENERAL_AXES,
    max_items_per_axis: int | None = None,
    vqa_ocr_jsonl: Path | None = None,
    allow_offline_unit_test_vqa: bool = False,
    offline_vqa_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Build the deterministic 5-axis General Check benchmark (30 items/axis = 150 total).

    Production calls requesting the ``vqa_ocr`` axis FAIL CLOSED unless ``vqa_ocr_jsonl`` is supplied
    (real non-spatial DocVQA/TextVQA manifest). Offline CPU unit tests may opt into deterministic
    text-sign PNGs exclusively via ``allow_offline_unit_test_vqa=True``.
    """
    text_builders = {
        "if": _build_if_items,
        "knowledge": _build_knowledge_items,
        "math": _build_math_items,
        "tool_calls": _build_tool_call_items,
    }
    items: list[dict[str, Any]] = []
    for ax in axes:
        if ax in text_builders:
            ax_items = text_builders[ax]()
            if max_items_per_axis is not None:
                ax_items = ax_items[:max_items_per_axis]
            items.extend(ax_items)
        elif ax == "vqa_ocr":
            if vqa_ocr_jsonl is not None:
                ax_items = load_vqa_ocr_manifest(vqa_ocr_jsonl, max_items=max_items_per_axis)
            elif allow_offline_unit_test_vqa:
                vqa_dir = offline_vqa_dir or (Path(tempfile.gettempdir()) / "gemma_trace_offline_vqa_ocr")
                n_vqa = max_items_per_axis if max_items_per_axis is not None else 30
                ax_items = build_offline_unit_test_vqa_ocr_items(vqa_dir, num_items=n_vqa)
            else:
                raise ValueError(
                    "vqa_ocr axis requires --vqa-ocr-jsonl (real non-spatial VQA/OCR manifest); "
                    "refusing to fall back to synthetic images in production. Build a real manifest with "
                    "--prepare-vqa-ocr-dir or pass --allow-offline-unit-test-vqa for CPU unit tests only."
                )
            items.extend(ax_items)
        else:
            raise ValueError(f"Unknown General Check axis {ax!r}; expected subset of {GENERAL_AXES}")
    return items


def build_general_check_items(
    *,
    axes: tuple[str, ...] | None = None,
    max_items_per_axis: int | None = None,
    vqa_ocr_jsonl: Path | None = None,
    allow_offline_unit_test_vqa: bool = False,
    offline_vqa_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Backwards-compatible entry point: returns 4 text axes (120) unless vqa_ocr input/opt-in is provided (150)."""
    if axes is None:
        resolved_axes = (
            GENERAL_AXES if (vqa_ocr_jsonl is not None or allow_offline_unit_test_vqa) else TEXT_GENERAL_AXES
        )
    else:
        resolved_axes = axes
    return build_general_check_benchmark(
        axes=resolved_axes,
        max_items_per_axis=max_items_per_axis,
        vqa_ocr_jsonl=vqa_ocr_jsonl,
        allow_offline_unit_test_vqa=allow_offline_unit_test_vqa,
        offline_vqa_dir=offline_vqa_dir,
    )


# ---------------------------------------------------------------------------
# Exact Programmatic Scorers for All 5 Axes
# ---------------------------------------------------------------------------
def _word_tokens(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]


def score_if_item(raw_reply: str, item: dict[str, Any]) -> dict[str, Any]:
    """Programmatically verify every IF constraint on a single response."""
    clean = strip_thinking_preserve_tools(raw_reply)
    c = item["constraints"]
    failures: list[str] = []

    if not clean:
        return {"correct": False, "failures": ["empty_response"], "cleaned_reply": clean}

    if c.get("no_code_fence") and "```" in clean:
        failures.append("contains_code_fence")

    if "exact_match" in c and clean != c["exact_match"]:
        failures.append(f"exact_match_failed(got={clean!r})")

    if c.get("case") == "upper":
        letters = [ch for ch in clean if ch.isalpha()]
        if not letters or clean != clean.upper():
            failures.append("not_uppercase")
    elif c.get("case") == "lower":
        letters = [ch for ch in clean if ch.isalpha()]
        if not letters or clean != clean.lower():
            failures.append("not_lowercase")

    if c.get("no_punct") and PUNCT_RE.search(clean):
        failures.append("contains_punctuation")

    if c.get("alpha_only") and not clean.isalpha():
        failures.append("not_alpha_only")

    words = _word_tokens(clean)
    if "exact_words" in c and len(words) != int(c["exact_words"]):
        failures.append(f"exact_words(got={len(words)},expected={c['exact_words']})")
    if "max_words" in c and len(words) > int(c["max_words"]):
        failures.append(f"max_words(got={len(words)},max={c['max_words']})")
    if "max_chars" in c and len(clean) > int(c["max_chars"]):
        failures.append(f"max_chars(got={len(clean)},max={c['max_chars']})")

    lines = [ln for ln in clean.splitlines() if ln.strip() != ""]
    if "exact_lines" in c and len(lines) != int(c["exact_lines"]):
        failures.append(f"exact_lines(got={len(lines)},expected={c['exact_lines']})")
    if "line_prefix" in c:
        pref = str(c["line_prefix"])
        if not lines or not all(ln.startswith(pref) and len(ln) > len(pref) for ln in lines):
            failures.append(f"line_prefix({pref!r})")
    if c.get("numbered_lines"):
        expected_ok = bool(lines) and all(
            ln.startswith(f"{i + 1}. ") and len(ln) > len(f"{i + 1}. ") for i, ln in enumerate(lines)
        )
        if not expected_ok:
            failures.append("numbered_lines")

    if "prefix" in c and not clean.startswith(str(c["prefix"])):
        failures.append(f"prefix({c['prefix']!r})")
    if "suffix" in c and not clean.endswith(str(c["suffix"])):
        failures.append(f"suffix({c['suffix']!r})")
    if "forbidden_suffix" in c and clean.endswith(str(c["forbidden_suffix"])):
        failures.append(f"forbidden_suffix({c['forbidden_suffix']!r})")

    for ch in c.get("forbidden_chars", []):
        if ch in clean:
            failures.append(f"forbidden_char({ch!r})")
    for sub in c.get("forbidden_substrings", []):
        if sub in clean:
            failures.append(f"forbidden_substring({sub!r})")
    for w_forb in c.get("forbidden_words_ci", []):
        if re.search(rf"\b{re.escape(str(w_forb))}\b", clean, re.IGNORECASE):
            failures.append(f"forbidden_word({w_forb!r})")
    for req_sub in c.get("required_substrings_ci", []):
        if str(req_sub).lower() not in clean.lower():
            failures.append(f"missing_substring({req_sub!r})")

    if "exact_char_count" in c:
        for ch, exp_cnt in c["exact_char_count"].items():
            if clean.count(ch) != int(exp_cnt):
                failures.append(f"char_count({ch!r},got={clean.count(ch)},expected={exp_cnt})")

    if "exact_sentences" in c:
        sents = [s.strip() for s in re.split(r"[.!?]+", clean) if s.strip()]
        if len(sents) != int(c["exact_sentences"]):
            failures.append(f"exact_sentences(got={len(sents)},expected={c['exact_sentences']})")

    if "xml_tag" in c:
        tag = str(c["xml_tag"])
        m = re.fullmatch(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", clean, re.DOTALL)
        if not m:
            failures.append(f"xml_tag({tag})")
        elif "xml_inner_ci" in c and m.group(1).strip().lower() != str(c["xml_inner_ci"]).lower():
            failures.append(f"xml_inner(got={m.group(1).strip()!r})")

    if "json_exact" in c:
        try:
            parsed_json = json.loads(clean)
        except json.JSONDecodeError:
            failures.append("invalid_json")
        else:
            exp_obj = c["json_exact"]
            if type(parsed_json) is not type(exp_obj) or parsed_json != exp_obj:
                failures.append("json_value_mismatch")
            elif isinstance(exp_obj, dict):
                # Enforce exact bool vs int distinction (Python treats True == 1)
                for k, v in exp_obj.items():
                    if isinstance(v, bool) != isinstance(parsed_json.get(k), bool):
                        failures.append(f"json_type_mismatch({k})")

    return {"correct": len(failures) == 0, "failures": failures, "cleaned_reply": clean}


def _normalize_knowledge_text(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"^(?:the\s+answer\s+is|answer\s*:)\s*", "", s)
    s = s.strip().rstrip(".")
    s = re.sub(r"\s+", " ", s)
    return s


def score_knowledge_item(raw_reply: str, item: dict[str, Any]) -> dict[str, Any]:
    """Score concise factual knowledge against normalized accepted answers."""
    clean = strip_thinking_preserve_tools(raw_reply)
    norm = _normalize_knowledge_text(clean)
    norm_no_punct = re.sub(r"[^\w\s°ω()/-]", "", norm).strip()
    accepted = [a.lower().strip() for a in item["accepted_answers"]]

    correct = norm in accepted or norm_no_punct in accepted
    if not correct and len(norm.split()) <= 10:
        # Allow brief concise full-sentence reply containing exact accepted answer word boundary
        for ans in accepted:
            if len(ans) >= 3 and re.search(rf"(?<!\w){re.escape(ans)}(?!\w)", norm_no_punct):
                correct = True
                break
    return {"correct": correct, "cleaned_reply": clean, "normalized": norm}


def _parse_numeric_fraction(token: str) -> Fraction | None:
    cleaned = token.replace(",", "").replace(" ", "").strip()
    if not cleaned:
        return None
    try:
        if "/" in cleaned:
            num_s, den_s = cleaned.split("/", 1)
            den = Fraction(den_s)
            if den == 0:
                return None
            return Fraction(num_s) / den
        return Fraction(cleaned)
    except (ValueError, ZeroDivisionError):
        return None


def extract_final_math_value(raw_reply: str) -> Fraction | None:
    """Extract a single unambiguous exact numeric value (int, decimal, or fraction) from a math reply."""
    clean = strip_thinking_preserve_tools(raw_reply)
    if not clean:
        return None

    boxed = BOXED_RE.findall(clean)
    if boxed:
        vals = {_parse_numeric_fraction(b) for b in boxed}
        vals.discard(None)
        return next(iter(vals)) if len(vals) == 1 else None

    explicit = FINAL_NUM_RE.findall(clean)
    if explicit:
        vals = {_parse_numeric_fraction(x) for x in explicit}
        vals.discard(None)
        return next(iter(vals)) if len(vals) == 1 else None

    # Direct single-number reply (allowing leading $ or trailing %/period)
    stripped = clean.strip().lstrip("$").rstrip(".%").strip()
    direct = _parse_numeric_fraction(stripped)
    if direct is not None:
        return direct

    # Short single-line reply with a single numeric token on the final line
    last_line = clean.splitlines()[-1].strip()
    toks = NUMBER_TOKEN_RE.findall(last_line)
    if len(toks) == 1:
        return _parse_numeric_fraction(toks[0])
    return None


def score_math_item(raw_reply: str, item: dict[str, Any]) -> dict[str, Any]:
    """Exact Fraction comparison for math problems."""
    clean = strip_thinking_preserve_tools(raw_reply)
    pred = extract_final_math_value(raw_reply)
    gold = _parse_numeric_fraction(str(item["expected_value"]))
    correct = pred is not None and gold is not None and abs(float(pred - gold)) <= 1e-6
    return {
        "correct": correct,
        "pred_value": str(pred) if pred is not None else None,
        "gold_value": str(gold) if gold is not None else None,
        "cleaned_reply": clean,
    }


def _values_equal(pred: Any, gold: Any) -> bool:
    if isinstance(gold, bool):
        return isinstance(pred, bool) and pred is gold
    if isinstance(gold, (int, float)):
        return isinstance(pred, (int, float)) and not isinstance(pred, bool) and abs(float(pred) - float(gold)) <= 1e-6
    if isinstance(gold, str):
        return isinstance(pred, str) and pred.strip().lower() == gold.strip().lower()
    if isinstance(gold, list):
        return (
            isinstance(pred, list)
            and len(pred) == len(gold)
            and all(_values_equal(p, g) for p, g in zip(pred, gold, strict=True))
        )
    if isinstance(gold, dict):
        return (
            isinstance(pred, dict)
            and set(pred.keys()) == set(gold.keys())
            and all(_values_equal(pred[k], gold[k]) for k in gold)
        )
    return pred == gold


def score_tool_call_item(raw_reply: str, item: dict[str, Any]) -> dict[str, Any]:
    """Score native Gemma 4 tool-call syntax, function selection, argument accuracy, and no-tool abstention."""
    clean = strip_thinking_preserve_tools(raw_reply)
    calls = parse_gemma4_tool_calls(raw_reply)
    exp_tool = item.get("expected_tool")
    exp_args = item.get("expected_arguments")

    if exp_tool is None:
        # Negative case: must NOT emit a tool call, and should reply NO_TOOL (or no tool call block)
        no_call = len(calls) == 0 and "<|tool_call>" not in clean
        has_no_tool_token = "no_tool" in clean.lower()
        correct = no_call and has_no_tool_token
        return {
            "correct": correct,
            "syntax_valid": no_call,
            "parsed_calls": calls,
            "cleaned_reply": clean,
        }

    if len(calls) != 1 or not calls[0]["valid_syntax"]:
        return {
            "correct": False,
            "syntax_valid": False,
            "parsed_calls": calls,
            "cleaned_reply": clean,
        }

    call = calls[0]
    name_ok = call["name"] == exp_tool
    args_ok = _values_equal(call["arguments"], exp_args or {})
    return {
        "correct": name_ok and args_ok,
        "syntax_valid": True,
        "name_ok": name_ok,
        "args_ok": args_ok,
        "parsed_calls": calls,
        "cleaned_reply": clean,
    }


def _normalize_vqa_ocr_text(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(
        r"^(?:the\s+answer\s+is|answer|the\s+text\s+reads|the\s+sign\s+reads|it\s+reads|it\s+says|text)\s*[:=-]?\s*",
        "",
        s,
    )
    s = s.strip().strip("\"'`").rstrip(".").strip()
    s = re.sub(r"\s+", " ", s)
    return s


_OCR_NEGATION_WORDS_RE = re.compile(
    r"\b(?:"
    r"not|no|never|neither|nor|none|nothing|"
    r"cannot|can'?t|cant|isn'?t|isnt|aren'?t|arent|wasn'?t|wasnt|weren'?t|werent|"
    r"doesn'?t|doesnt|don'?t|dont|didn'?t|didnt|won'?t|wont|wouldn'?t|wouldnt|"
    r"couldn'?t|couldnt|shouldn'?t|shouldnt|without|absent|missing|unlikely|"
    r"unable|unclear|unknown|unsure|doubt|"
    r"instead\s+of|rather\s+than|anything\s+but|far\s+from|other\s+than|except"
    r")\b",
    re.IGNORECASE,
)
_OCR_CLAUSE_SPLIT_RE = re.compile(r"[.;!?,]|\b(?:but|however|though|whereas)\b", re.IGNORECASE)
_OCR_POST_NEGATION_RE = re.compile(
    r"^\s+(?:is|was|are|were|does|did|can|could)?\s*(?:not|n't|never|absent|missing|wrong|incorrect|false)\b",
    re.IGNORECASE,
)


def _is_ocr_match_negated(text: str, start: int, end: int) -> bool:
    """Return True if an OCR substring match is negated in its local clause (e.g. 'It was never London')."""
    pre_segments = _OCR_CLAUSE_SPLIT_RE.split(text[:start])
    pre_clause = pre_segments[-1][-48:] if pre_segments else ""
    if _OCR_NEGATION_WORDS_RE.search(pre_clause):
        return True
    post_clause = text[end : end + 40]
    return bool(_OCR_POST_NEGATION_RE.match(post_clause))


def score_vqa_ocr_item(raw_reply: str, item: dict[str, Any]) -> dict[str, Any]:
    """Score non-spatial real-image VQA / OCR item against normalized accepted answers (rejecting negated answers)."""
    clean = strip_thinking_preserve_tools(raw_reply)
    norm = _normalize_vqa_ocr_text(clean)
    norm_compact = re.sub(r"[^\w\s$./-]", "", norm).strip()
    norm_clause = re.sub(r"[^\w\s$./\-,.;:!?']", "", norm).strip()
    accepted = [_normalize_vqa_ocr_text(str(a)) for a in item["accepted_answers"]]
    accepted_compact = [re.sub(r"[^\w\s$./-]", "", a).strip() for a in accepted]

    correct = bool(norm) and (norm in accepted or norm_compact in accepted_compact)
    if not correct and norm and len(norm.split()) <= 12:
        for ans in accepted_compact:
            if len(ans) < 2:
                continue
            pat = re.compile(rf"(?<!\w){re.escape(ans)}(?!\w)")
            for m in pat.finditer(norm_clause):
                if not _is_ocr_match_negated(norm_clause, m.start(), m.end()):
                    correct = True
                    break
            if correct:
                break
    return {"correct": correct, "cleaned_reply": clean, "normalized": norm}


def score_general_item(raw_reply: str, item: dict[str, Any]) -> dict[str, Any]:
    """Score any single General Check item according to its axis."""
    axis = item["axis"]
    if axis == "if":
        return score_if_item(raw_reply, item)
    if axis == "knowledge":
        return score_knowledge_item(raw_reply, item)
    if axis == "math":
        return score_math_item(raw_reply, item)
    if axis == "vqa_ocr":
        return score_vqa_ocr_item(raw_reply, item)
    if axis == "tool_calls":
        return score_tool_call_item(raw_reply, item)
    raise ValueError(f"Unknown General Check axis: {axis!r}")


def aggregate_general_check_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-axis accuracy and equal-weight mean accuracy across evaluated axes."""
    by_axis: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_axis.setdefault(str(rec["axis"]), []).append(rec)

    axes_summary: dict[str, dict[str, Any]] = {}
    for ax in GENERAL_AXES:
        if ax not in by_axis:
            continue
        ax_recs = by_axis[ax]
        hits = sum(1 for r in ax_recs if r["correct"])
        entry: dict[str, Any] = {
            "n": len(ax_recs),
            "n_correct": hits,
            "accuracy_pct": round(100.0 * hits / len(ax_recs), 3) if ax_recs else 0.0,
        }
        if ax == "tool_calls":
            pos_recs = [r for r in ax_recs if r.get("expected_tool") is not None]
            syn_ok = sum(1 for r in pos_recs if r.get("syntax_valid"))
            entry["syntax_valid_rate_pct"] = round(100.0 * syn_ok / len(pos_recs), 3) if pos_recs else None
        axes_summary[ax] = entry

    axis_accs = [v["accuracy_pct"] for v in axes_summary.values()]
    mean_acc = round(sum(axis_accs) / len(axis_accs), 3) if axis_accs else 0.0
    total_hits = sum(1 for r in records if r["correct"])
    return {
        "n_items": len(records),
        "n_correct": total_hits,
        "mean_accuracy_pct": mean_acc,
        "axes": axes_summary,
    }


def compute_general_check_deltas(
    base_report: dict[str, Any],
    ft_report: dict[str, Any],
    *,
    axes: tuple[str, ...] | None = None,
    zero_drop: bool = False,
) -> dict[str, Any]:
    """Compute per-axis & mean FT - Base deltas with strict record-level ID parity across all required axes."""
    req_axes = axes if axes is not None else GENERAL_AXES
    base_recs = base_report.get("records")
    ft_recs = ft_report.get("records")
    if (base_recs is not None) != (ft_recs is not None):
        raise ValueError(
            "General Check cohort mismatch: one report includes per-item 'records' while the other omits them"
        )

    matched_counts: dict[str, int] | None = None
    record_level_verified = False
    per_axis: dict[str, dict[str, Any]] = {}

    if base_recs is not None and ft_recs is not None:
        if not isinstance(base_recs, list) or not isinstance(ft_recs, list):
            raise ValueError("General Check 'records' must be a list of per-item dicts")

        def _index_records(recs: list[dict[str, Any]], label: str) -> dict[str, dict[str, dict[str, Any]]]:
            seen_ids: set[str] = set()
            by_ax: dict[str, dict[str, dict[str, Any]]] = {}
            for rec in recs:
                if not isinstance(rec, dict) or "id" not in rec or "axis" not in rec:
                    raise ValueError(f"Malformed General Check record in {label}: missing 'id' or 'axis'")
                iid = str(rec["id"])
                if iid in seen_ids:
                    raise ValueError(f"Duplicate item ID {iid!r} in {label}")
                seen_ids.add(iid)
                ax = str(rec["axis"]).strip()
                by_ax.setdefault(ax, {})[iid] = rec
            return by_ax

        b_by_ax = _index_records(base_recs, "base_report.records")
        f_by_ax = _index_records(ft_recs, "ft_report.records")
        matched_counts = {}
        record_level_verified = True
        for ax in req_axes:
            b_map = b_by_ax.get(ax, {})
            f_map = f_by_ax.get(ax, {})
            if not b_map or not f_map:
                raise ValueError(
                    f"Missing required axis {ax!r} in per-item records: base_n={len(b_map)}, ft_n={len(f_map)}"
                )
            if set(b_map.keys()) != set(f_map.keys()):
                only_b = sorted(set(b_map) - set(f_map))
                only_f = sorted(set(f_map) - set(b_map))
                raise ValueError(
                    f"General Check axis {ax!r} item ID mismatch: base_n={len(b_map)}, ft_n={len(f_map)}, "
                    f"only_base={only_b[:5]}, only_ft={only_f[:5]}"
                )
            b_hits = sum(1 for r in b_map.values() if bool(r.get("correct")))
            f_hits = sum(1 for r in f_map.values() if bool(r.get("correct")))
            b = round(100.0 * b_hits / len(b_map), 3)
            f = round(100.0 * f_hits / len(f_map), 3)
            matched_counts[ax] = len(b_map)
            per_axis[ax] = {
                "n": len(b_map),
                "base_correct": b_hits,
                "ft_correct": f_hits,
                "delta_items": f_hits - b_hits,
                "base_pct": b,
                "ft_pct": f,
                "delta_pp": round(f - b, 3),
                "drop_pp": round(b - f, 3),
            }
    else:
        base_axes = base_report.get("axes", base_report)
        ft_axes = ft_report.get("axes", ft_report)

        def _acc(src: dict[str, Any], ax: str) -> float:
            v = src[ax]
            return float(v["accuracy_pct"]) if isinstance(v, dict) else float(v)

        for ax in req_axes:
            if ax not in base_axes or ax not in ft_axes:
                raise ValueError(f"Missing axis {ax!r} in base_report or ft_report")
            bv, fv = base_axes[ax], ft_axes[ax]
            if (
                isinstance(bv, dict)
                and isinstance(fv, dict)
                and "n" in bv
                and "n" in fv
                and int(bv["n"]) != int(fv["n"])
            ):
                raise ValueError(
                    f"General Check axis {ax!r} count mismatch: base_n={int(bv['n'])} != ft_n={int(fv['n'])}"
                )
            b = _acc(base_axes, ax)
            f = _acc(ft_axes, ax)
            per_axis[ax] = {
                "base_pct": round(b, 3),
                "ft_pct": round(f, 3),
                "delta_pp": round(f - b, 3),
                "drop_pp": round(b - f, 3),
            }

    mean_base = sum(v["base_pct"] for v in per_axis.values()) / len(req_axes)
    mean_ft = sum(v["ft_pct"] for v in per_axis.values()) / len(req_axes)
    mean_drop = round(mean_base - mean_ft, 3)
    worst_axis = max(per_axis, key=lambda k: per_axis[k]["drop_pp"])
    max_axis_drop = per_axis[worst_axis]["drop_pp"]

    passes_zero_drop = all(
        v["drop_pp"] <= 0.0 and (int(v["delta_items"]) >= 0 if "delta_items" in v else True) for v in per_axis.values()
    )
    eff_mean_thresh = 0.0 if zero_drop else MAX_MEAN_DROP_PP
    eff_axis_thresh = 0.0 if zero_drop else MAX_AXIS_DROP_PP
    passes_mean = mean_drop <= eff_mean_thresh
    passes_max_axis = (max_axis_drop <= 0.0 and passes_zero_drop) if zero_drop else (max_axis_drop <= MAX_AXIS_DROP_PP)
    return {
        "axes_evaluated": list(req_axes),
        "record_level_verified": record_level_verified,
        "matched_counts_by_axis": matched_counts,
        "mean_base_pct": round(mean_base, 3),
        "mean_ft_pct": round(mean_ft, 3),
        "mean_delta_pp": round(mean_ft - mean_base, 3),
        "mean_drop_pp": mean_drop,
        "max_axis_drop_pp": max_axis_drop,
        "worst_axis": worst_axis,
        "per_axis": per_axis,
        "thresholds": {
            "max_mean_drop_pp": eff_mean_thresh,
            "max_axis_drop_pp": eff_axis_thresh,
        },
        "zero_drop_mode": bool(zero_drop),
        "passes_zero_drop": bool(passes_zero_drop),
        "passes_mean_gate": passes_mean,
        "passes_max_axis_gate": passes_max_axis,
        "passes_general_gate": passes_zero_drop if zero_drop else (passes_mean and passes_max_axis),
    }


def compute_general_check_multiseed_deltas(
    base_report: dict[str, Any],
    ft_report: dict[str, Any],
    *,
    axes: tuple[str, ...] | None = None,
    zero_drop: bool = False,
) -> dict[str, Any]:
    """Compare single- or multi-seed General Check reports, verifying strict seed parity."""
    b_psr = base_report.get("per_seed_records")
    f_psr = ft_report.get("per_seed_records")
    if isinstance(b_psr, dict) and isinstance(f_psr, dict) and (len(b_psr) > 1 or len(f_psr) > 1):
        if set(b_psr.keys()) != set(f_psr.keys()):
            raise ValueError(f"General Check seed mismatch: base={sorted(b_psr)}, ft={sorted(f_psr)}")
        ordered_keys = sorted(b_psr.keys(), key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
        per_seed: dict[str, dict[str, Any]] = {}
        for sk in ordered_keys:
            per_seed[sk] = compute_general_check_deltas(
                {"records": b_psr[sk]},
                {"records": f_psr[sk]},
                axes=axes,
                zero_drop=zero_drop,
            )
        mean_deltas = [float(d["mean_delta_pp"]) for d in per_seed.values()]
        mean_bases = [float(d["mean_base_pct"]) for d in per_seed.values()]
        mean_fts = [float(d["mean_ft_pct"]) for d in per_seed.values()]
        mean_drops = [float(d["mean_drop_pp"]) for d in per_seed.values()]
        mean_d = sum(mean_deltas) / len(mean_deltas)
        var_d = (
            sum((x - mean_d) ** 2 for x in mean_deltas) / max(len(mean_deltas) - 1, 1) if len(mean_deltas) > 1 else 0.0
        )
        req_axes = tuple(per_seed[ordered_keys[0]]["axes_evaluated"])
        agg_per_axis: dict[str, dict[str, Any]] = {}
        for ax in req_axes:
            ax_entries = [per_seed[sk]["per_axis"][ax] for sk in ordered_keys]
            ax_b = sum(float(e["base_pct"]) for e in ax_entries) / len(ax_entries)
            ax_f = sum(float(e["ft_pct"]) for e in ax_entries) / len(ax_entries)
            ax_d = sum(float(e["delta_pp"]) for e in ax_entries) / len(ax_entries)
            ax_worst_drop = max(float(e["drop_pp"]) for e in ax_entries)
            ax_obj: dict[str, Any] = {
                "base_pct": round(ax_b, 3),
                "ft_pct": round(ax_f, 3),
                "delta_pp": round(ax_d, 3),
                "mean_drop_pp": round(sum(float(e["drop_pp"]) for e in ax_entries) / len(ax_entries), 3),
                "drop_pp": round(ax_worst_drop, 3),
                "max_drop_pp": round(ax_worst_drop, 3),
            }
            if all("delta_items" in e for e in ax_entries):
                ax_obj["min_n"] = min(int(e["n"]) for e in ax_entries)
                ax_obj["min_delta_items"] = min(int(e["delta_items"]) for e in ax_entries)
                ax_obj["delta_items"] = ax_obj["min_delta_items"]
            agg_per_axis[ax] = ax_obj
        worst_seed = max(ordered_keys, key=lambda sk: float(per_seed[sk]["max_axis_drop_pp"]))
        worst_axis = str(per_seed[worst_seed]["worst_axis"])
        worst_axis_drop = max(float(per_seed[sk]["max_axis_drop_pp"]) for sk in ordered_keys)
        all_mean_ok = all(bool(d["passes_mean_gate"]) for d in per_seed.values())
        all_axis_ok = all(bool(d["passes_max_axis_gate"]) for d in per_seed.values())
        all_zero_ok = all(bool(d["passes_zero_drop"]) for d in per_seed.values())
        all_gate_ok = all(bool(d["passes_general_gate"]) for d in per_seed.values())
        return {
            "summary_scope": "multiseed_all_seeds",
            "axes_evaluated": list(req_axes),
            "record_level_verified": all(bool(d["record_level_verified"]) for d in per_seed.values()),
            "matched_counts_by_axis": per_seed[ordered_keys[0]]["matched_counts_by_axis"],
            "mean_base_pct": round(sum(mean_bases) / len(mean_bases), 3),
            "mean_ft_pct": round(sum(mean_fts) / len(mean_fts), 3),
            "mean_delta_pp": round(mean_d, 3),
            "mean_drop_pp": round(sum(mean_drops) / len(mean_drops), 3),
            "worst_mean_drop_pp": round(max(mean_drops), 3),
            "max_axis_drop_pp": round(worst_axis_drop, 3),
            "worst_axis": worst_axis,
            "worst_seed": worst_seed,
            "per_axis": agg_per_axis,
            "thresholds": per_seed[ordered_keys[0]]["thresholds"],
            "zero_drop_mode": bool(zero_drop),
            "seeds": ordered_keys,
            "per_seed": per_seed,
            "aggregate_mean_delta_pp": {"mean": round(mean_d, 3), "std": round(math.sqrt(var_d), 3)},
            "passes_mean_gate": all_mean_ok,
            "passes_max_axis_gate": all_axis_ok,
            "all_seeds_pass_zero_drop": all_zero_ok,
            "all_seeds_pass_general_gate": all_gate_ok,
            "passes_zero_drop": all_zero_ok,
            "passes_general_gate": all_gate_ok,
        }
    return compute_general_check_deltas(base_report, ft_report, axes=axes, zero_drop=zero_drop)


def configure_processor_soft_tokens(processor: Any, target_soft_tokens: int) -> None:
    """Explicitly update Gemma 4 processor soft-token attributes in-memory before verification."""
    if target_soft_tokens not in PROBE_EXACT_SIZES:
        raise ValueError(f"Unsupported target_soft_tokens={target_soft_tokens}; expected {sorted(PROBE_EXACT_SIZES)}")
    if hasattr(processor, "image_seq_length"):
        processor.image_seq_length = target_soft_tokens
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        if hasattr(img_proc, "max_soft_tokens"):
            img_proc.max_soft_tokens = target_soft_tokens
        if hasattr(img_proc, "image_seq_length"):
            img_proc.image_seq_length = target_soft_tokens


def verify_processor_soft_tokens(processor: Any, expected_soft_tokens: int) -> int:
    """Optional pre-load 560-token processor check when evaluating a multimodal checkpoint."""
    if expected_soft_tokens <= 0:
        return int(getattr(getattr(processor, "image_processor", None), "max_soft_tokens", 0) or 0)
    if expected_soft_tokens not in PROBE_EXACT_SIZES:
        raise ValueError(f"Unsupported expected_soft_tokens={expected_soft_tokens}")
    w, h = PROBE_EXACT_SIZES[expected_soft_tokens]
    probe_img = Image.new("RGB", (w, h), (120, 140, 160))
    probe_msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Probe."}]}]
    prompt = processor.apply_chat_template(probe_msg, tokenize=False, add_generation_prompt=True)
    enc = processor(text=[prompt], images=[[probe_img]], return_tensors="pt", add_special_tokens=False)
    img_tok_id = processor.tokenizer.convert_tokens_to_ids(getattr(processor.tokenizer, "image_token", "<|image|>"))
    actual = int((enc["input_ids"][0] == img_tok_id).sum().item())
    if actual != expected_soft_tokens:
        raise AssertionError(
            f"Processor vision budget mismatch: expanded {actual} image tokens, expected {expected_soft_tokens}."
        )
    return actual


def load_model_and_processor(
    model_path: str,
    adapter_path: str | None = None,
    *,
    processor_path: str | None = None,
    expected_soft_tokens: int = 0,
    override_soft_tokens: bool = False,
    revision: str | None = None,
    adapter_revision: str | None = None,
    token: str | bool | None = None,
) -> tuple[Any, Any]:
    """Load processor (with optional soft-token check) and model for General Check evaluation."""
    hub_model_kw: dict[str, Any] = {}
    if revision is not None and not Path(model_path).exists():
        hub_model_kw["revision"] = revision
    if token is not None:
        hub_model_kw["token"] = token

    adapter_kw: dict[str, Any] = {}
    if adapter_path:
        if adapter_revision is not None and not Path(adapter_path).exists():
            adapter_kw["revision"] = adapter_revision
        if token is not None:
            adapter_kw["token"] = token

    if processor_path:
        proc_kw: dict[str, Any] = {"trust_remote_code": False}
        if token is not None:
            proc_kw["token"] = token
        processor = AutoProcessor.from_pretrained(processor_path, **proc_kw)
    elif adapter_path:
        try:
            processor = AutoProcessor.from_pretrained(adapter_path, trust_remote_code=False, **adapter_kw)
        except OSError:
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False, **hub_model_kw)
    else:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False, **hub_model_kw)

    if override_soft_tokens and expected_soft_tokens > 0:
        configure_processor_soft_tokens(processor, expected_soft_tokens)

    verify_processor_soft_tokens(processor, expected_soft_tokens)

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        **hub_model_kw,
    )
    if adapter_path:
        if PeftModel is None:
            raise ImportError("peft is required when --adapter is specified")
        model = PeftModel.from_pretrained(model, adapter_path, **adapter_kw)
    model.eval()
    return model, processor


def _seed_stream(seed: int, item_id: str) -> None:
    digest = hashlib.sha256(f"{seed}:{item_id}".encode()).digest()
    s = int.from_bytes(digest[:4], "little")
    random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def run_general_check(
    model: Any,
    processor: Any,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int = 96,
    seed: int = 42,
    do_sample: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute 5-axis General Check (text + multimodal vqa_ocr) and return (summary, records)."""
    dev = model.get_input_embeddings().weight.device
    records: list[dict[str, Any]] = []

    for item in items:
        _seed_stream(seed, item["id"])
        raw_images = item.get("images") or []
        imgs = [load_upright_rgb(p) for p in raw_images] if raw_images else []
        content: list[dict[str, Any]] = [{"type": "image"} for _ in imgs]
        content.append({"type": "text", "text": item["prompt"]})
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        ct = str(
            getattr(processor, "chat_template", None)
            or getattr(getattr(processor, "tokenizer", None), "chat_template", None)
            or ""
        )
        if "strftime_now" in ct:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": DETERMINISTIC_DEFAULT_SYSTEM_PROMPT}]},
                *messages,
            ]
        try:
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if imgs:
            encoded = processor(text=[prompt], images=[imgs], return_tensors="pt", add_special_tokens=False)
        else:
            encoded = processor(text=[prompt], return_tensors="pt", add_special_tokens=False)

        batch: dict[str, Any] = {}
        for k, v in encoded.items():
            if torch.is_tensor(v):
                batch[k] = v.to(dev, dtype=torch.bfloat16) if k == "pixel_values" else v.to(dev)
            else:
                batch[k] = v

        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
        if do_sample:
            gen_kwargs.update({"temperature": 1.0, "top_p": 0.95, "top_k": 64})
        else:
            gen_kwargs.update({"temperature": None, "top_p": None, "top_k": None})
        with torch.inference_mode():
            out_ids = model.generate(**batch, **gen_kwargs)
        gen_slice = out_ids[0, batch["input_ids"].shape[-1] :]
        # Keep special tokens so native Gemma 4 <|tool_call> and <|"|> tokens are preserved verbatim!
        raw_reply = processor.tokenizer.decode(gen_slice, skip_special_tokens=False)
        result = score_general_item(raw_reply, item)
        records.append(
            {
                "id": item["id"],
                "axis": item["axis"],
                "expected_tool": item.get("expected_tool"),
                "source": item.get("source"),
                "raw_reply": raw_reply,
                **result,
            }
        )

    return aggregate_general_check_records(records), records


def _parse_general_seeds(seeds_arg: str | None, fallback_seed: int) -> list[int]:
    if seeds_arg is None:
        return [int(fallback_seed)]
    parsed = [int(s.strip()) for s in seeds_arg.split(",") if s.strip()]
    if not parsed:
        raise ValueError(f"Invalid empty --seeds value: {seeds_arg!r}")
    if len(parsed) != len(set(parsed)):
        raise ValueError(f"Duplicate seed in --seeds: {parsed!r}")
    return parsed


def _aggregate_general_seed_summaries(per_seed_metrics: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not per_seed_metrics:
        return {}
    agg: dict[str, dict[str, float]] = {}

    def _ms(vals: list[float]) -> dict[str, float]:
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / max(len(vals) - 1, 1) if len(vals) > 1 else 0.0
        return {"mean": round(mean, 3), "std": round(math.sqrt(var), 3)}

    mean_accs = [m.get("mean_accuracy_pct") for m in per_seed_metrics.values()]
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in mean_accs):
        agg["mean_accuracy_pct"] = _ms([float(v) for v in mean_accs])
    for ax in GENERAL_AXES:
        ax_vals = [(m.get("axes") or {}).get(ax, {}).get("accuracy_pct") for m in per_seed_metrics.values()]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ax_vals):
            agg[f"axis_{ax}_pct"] = _ms([float(v) for v in ax_vals])
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Axis General Check (150 items) for Gemma-TRACE v5.")
    parser.add_argument("--model", default=None, help="Base or merged model Hub ID / local path.")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter path.")
    parser.add_argument("--processor", default=None, help="Optional explicit processor path.")
    parser.add_argument("--expected-soft-tokens", type=int, default=0, help="Optional pre-load vision token check.")
    parser.add_argument(
        "--override-soft-tokens",
        action="store_true",
        help="Update processor soft-token attributes in-memory to --expected-soft-tokens before verification.",
    )
    parser.add_argument("--axes", default=",".join(GENERAL_AXES), help="Comma-separated axes to evaluate.")
    parser.add_argument(
        "--vqa-ocr-jsonl",
        type=Path,
        default=None,
        help="Required real non-spatial VQA/OCR manifest JSONL when vqa_ocr axis is active.",
    )
    parser.add_argument(
        "--allow-offline-unit-test-vqa",
        action="store_true",
        help="CPU unit tests ONLY: synthesize offline text-sign PNGs instead of requiring --vqa-ocr-jsonl.",
    )
    parser.add_argument("--offline-vqa-dir", type=Path, default=None, help="Directory for offline unit-test VQA PNGs.")
    parser.add_argument(
        "--prepare-vqa-ocr-dir",
        type=Path,
        default=None,
        help="Cloud helper: download & validate 30 real non-spatial VQA/OCR items into this directory and exit.",
    )
    parser.add_argument(
        "--prepare-vqa-dataset",
        default="pixparse/docvqa-single-page-questions",
        help="HF dataset ID for --prepare-vqa-ocr-dir (DocVQA or TextVQA).",
    )
    parser.add_argument("--prepare-vqa-split", default="validation")
    parser.add_argument("--prepare-vqa-license", default=None)
    parser.add_argument("--prepare-vqa-num-items", type=int, default=30)
    parser.add_argument("--max-items-per-axis", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated seeds (e.g. '42,43,44') run in a single model load; overrides --seed.",
    )
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable Gemma 4 default sampling (temperature=1.0, top_p=0.95, top_k=64); default is greedy.",
    )
    parser.add_argument("--export-jsonl", type=Path, default=None, help="Export benchmark items to JSONL and exit.")
    parser.add_argument("--compare-base", type=Path, default=None, help="Saved Base General Check JSON report.")
    parser.add_argument("--compare-ft", type=Path, default=None, help="Saved FT General Check JSON report.")
    parser.add_argument(
        "--zero-drop",
        action="store_true",
        help="Enforce strict Clause-2 per-axis zero-drop (drop_pp <= 0.0 and delta_items >= 0) in --compare mode.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON report path.")
    args = parser.parse_args()

    if args.prepare_vqa_ocr_dir is not None:
        manifest = prepare_real_vqa_ocr_manifest(
            args.prepare_vqa_ocr_dir,
            num_items=args.prepare_vqa_num_items,
            dataset_name=args.prepare_vqa_dataset,
            split=args.prepare_vqa_split,
            license_id=args.prepare_vqa_license,
            seed=args.seed,
        )
        sys.stdout.write(
            json.dumps(
                {
                    "prepared_manifest": str(manifest),
                    "dataset": args.prepare_vqa_dataset,
                    "num_items": args.prepare_vqa_num_items,
                },
                indent=2,
            )
            + "\n"
        )
        return

    axes = tuple(a.strip() for a in args.axes.split(",") if a.strip())

    if args.export_jsonl is not None:
        items = build_general_check_benchmark(
            axes=axes,
            max_items_per_axis=args.max_items_per_axis,
            vqa_ocr_jsonl=args.vqa_ocr_jsonl,
            allow_offline_unit_test_vqa=args.allow_offline_unit_test_vqa,
            offline_vqa_dir=args.offline_vqa_dir,
        )
        args.export_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.export_jsonl.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        sys.stdout.write(json.dumps({"exported_items": len(items), "path": str(args.export_jsonl)}, indent=2) + "\n")
        return

    if args.compare_base is not None and args.compare_ft is not None:
        base_rep = json.loads(args.compare_base.read_text(encoding="utf-8"))
        ft_rep = json.loads(args.compare_ft.read_text(encoding="utf-8"))
        delta = compute_general_check_multiseed_deltas(base_rep, ft_rep, axes=axes, zero_drop=args.zero_drop)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(delta, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(delta, indent=2) + "\n")
        return

    if not args.model or args.output_json is None:
        raise ValueError("Evaluation mode requires --model and --output-json")

    seed_list = _parse_general_seeds(args.seeds, args.seed)
    first_seed = seed_list[0]
    items = build_general_check_benchmark(
        axes=axes,
        max_items_per_axis=args.max_items_per_axis,
        vqa_ocr_jsonl=args.vqa_ocr_jsonl,
        allow_offline_unit_test_vqa=args.allow_offline_unit_test_vqa,
        offline_vqa_dir=args.offline_vqa_dir,
    )
    model, processor = load_model_and_processor(
        args.model,
        args.adapter,
        processor_path=args.processor,
        expected_soft_tokens=args.expected_soft_tokens,
        override_soft_tokens=args.override_soft_tokens,
    )
    per_seed_metrics: dict[str, dict[str, Any]] = {}
    per_seed_records: dict[str, list[dict[str, Any]]] = {}
    for s_val in seed_list:
        summary_s, records_s = run_general_check(
            model,
            processor,
            items,
            max_new_tokens=args.max_new_tokens,
            seed=s_val,
            do_sample=args.do_sample,
        )
        per_seed_metrics[str(s_val)] = summary_s
        per_seed_records[str(s_val)] = records_s
    payload = {
        "schema_version": "v5-general-check-5axis",
        "model": args.model,
        "adapter": args.adapter,
        "processor": args.processor,
        "expected_soft_tokens": args.expected_soft_tokens,
        "override_soft_tokens": bool(args.override_soft_tokens),
        "vqa_ocr_jsonl": str(args.vqa_ocr_jsonl) if args.vqa_ocr_jsonl else None,
        "seed": first_seed,
        "seeds": list(seed_list),
        "do_sample": bool(args.do_sample),
        **per_seed_metrics[str(first_seed)],
        "aggregate_metrics": _aggregate_general_seed_summaries(per_seed_metrics),
        "per_seed_metrics": per_seed_metrics,
        "records": per_seed_records[str(first_seed)],
        "per_seed_records": per_seed_records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    compact = {k: v for k, v in payload.items() if k not in ("records", "per_seed_records")}
    sys.stdout.write(json.dumps(compact, indent=2) + "\n")


if __name__ == "__main__":
    main()
