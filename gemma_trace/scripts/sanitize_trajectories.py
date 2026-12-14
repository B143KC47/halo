#!/usr/bin/env python3
"""Pure-stdlib public event metadata packager and private transcript sanitizer.

The default public archive contains only session-local ordinals, event types, statuses, and tool-call counts.
The explicit private transcript mode redacts credentials, API tokens, Kaggle/Google OAuth tokens, JSON key-value secrets,
URL userinfo credentials, auth headers, private keys, email addresses (while preserving
`@handle` mentions), local OS home-directory paths, and optional `--extra-literal-redact`
strings deterministically. Streams `.jsonl` files line-by-line, runs a fail-closed
post-redaction secret audit (`scan_text_for_secrets`), optionally verifies with
`trufflehog filesystem --json --fail` (native `PATH`, `--trufflehog-bin`, or WSL
`Ubuntu-Colab` / `Ubuntu` fallback; fail-closed under `--require-trufflehog`), and
packages sanitized sessions plus `trajectories/manifest.json` (zero host-dependent fields)
into a deterministic `.tar.gz` (`uid=gid=0`, `uname=gname=""`, `tarinfo.mtime=0`, `gzip mtime=0`;
bit-for-bit identical per Python/zlib build).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

SCHEMA_VERSION = "1.1"

_ENV_SECRET_KEY_PATTERN = (
    r"(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_HUB_TOKEN|HF_OIDC_RESOURCE|"
    r"MODAL_TOKEN_ID|MODAL_TOKEN_SECRET|"
    r"KAGGLE_KEY|KAGGLE_API_TOKEN|"
    r"OPENAI_API_KEY|ANTHROPIC_API_KEY|GOOGLE_API_KEY|GEMINI_API_KEY|"
    r"GITHUB_TOKEN|GH_TOKEN|AWS_ACCESS_KEY_ID|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|"
    r"SLACK_TOKEN|SLACK_BOT_TOKEN|WANDB_API_KEY|COLAB_TOKEN|API_KEY|"
    r"PRIVATE_KEY|SECRET_KEY|ACCESS_KEY|AUTH_KEY|CLIENT_SECRET|"
    r"ACCESS_TOKEN|REFRESH_TOKEN|ID_TOKEN|SESSION_KEY|PASSWORD|PASSWD|"
    r"[A-Z][A-Z0-9_]*(?:_TOKEN|_SECRET|_API_KEY|_ACCESS_KEY|_PRIVATE_KEY|_SECRET_KEY|_AUTH_KEY|_PASSWORD|_PASSWD))"
)

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:[\s\S]*?)-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_PEM_PRIVATE_KEY_HEADER_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")

# Split quoted (including spaces & JSON-escaped quotes) vs unquoted branches (never captures lone `\`).
_CLI_VAL_BRANCHES = (
    r"(?:"
    r'(?<!\\)(?P<eq>\\(?:\\\\){0,3})(?P<eqc>["\'])(?P<eval>(?:(?!(?P=eq)(?P=eqc))[^\r\n])+?)(?P=eq)(?P=eqc)'
    r'|"(?P<dqval>(?:\\[^\r\n]|[^"\\\r\n])+)"'
    r"|'(?P<sqval>(?:\\[^\r\n]|[^'\\\r\n])+)'"
    r"|(?P<uval>(?![\\'\"`])[^\s'\"`<>]+)"
    r")"
)
_CLI_FLAG_VAL_BRANCHES = (
    r"(?:"
    r'(?<!\\)(?P<eq>\\(?:\\\\){0,3})(?P<eqc>["\'])(?P<eval>(?:(?!(?P=eq)(?P=eqc))[^\r\n])+?)(?P=eq)(?P=eqc)'
    r'|"(?P<dqval>(?:\\[^\r\n]|[^"\\\r\n])+)"'
    r"|'(?P<sqval>(?:\\[^\r\n]|[^'\\\r\n])+)'"
    r"|(?P<uval>(?!--)(?![\\'\"`])[^\s'\"`<>]+)"
    r")"
)
_ENV_VAL_BRANCHES = (
    r"(?:"
    r'(?<!\\)(?P<eq>\\(?:\\\\){0,3})(?P<eqc>["\'])(?P<eval>(?:(?!(?P=eq)(?P=eqc))[^\r\n])+?)(?P=eq)(?P=eqc)'
    r'|"(?P<dqval>(?:\\[^\r\n]|[^"\\\r\n])+)"'
    r"|'(?P<sqval>(?:\\[^\r\n]|[^'\\\r\n])+)'"
    r"|(?P<uval>(?![\\'\"`])[^\s'\"`<>#;,\)\]\}]+)"
    r")"
)

_CLI_ENV_FLAG_SECRET_RE = re.compile(
    rf"(?P<prefix>(?:--env|-e|--secret|--secrets)(?:=|\s+)(?P<key>{_ENV_SECRET_KEY_PATTERN})=){_CLI_VAL_BRANCHES}"
)
_CLI_FLAG_TOKEN_RE = re.compile(
    r"(?P<prefix>--(?:hf-token|hf-jobs-token|api-key|auth-token|access-token|"
    rf"refresh-token|secret-key|kaggle-key|token|password|passwd)(?:=|\s+)){_CLI_FLAG_VAL_BRANCHES}"
)
_ENV_ASSIGN_SECRET_RE = re.compile(
    rf"(?P<prefix>(?:\$env:|export\s+|\b)(?P<key>{_ENV_SECRET_KEY_PATTERN})\s*=\s*){_ENV_VAL_BRANCHES}"
)

# Suffix-based JSON/dict/repr key-value secrets (snake_case, kebab-case, camelCase, headers, kaggle.json).
_CAMEL_BOUNDARY_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_SECRET_KEY_SUFFIX_RE = re.compile(
    r"(?:^|_)(?:token|secret|api_key|apikey|access_key|private_key|secret_key|"
    r"auth_key|signing_key|encryption_key|kaggle_key|session_key|password|passwd|cookie)$"
)
_EXPLICIT_SECRET_KEY_ID_NORM: frozenset[str] = frozenset({"aws_access_key_id", "modal_token_id"})
_BENIGN_SECRET_KEY_NORM: frozenset[str] = frozenset(
    {
        "max_tokens",
        "max_new_tokens",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "soft_tokens",
        "max_soft_tokens",
        "expected_soft_tokens",
        "expanded_image_tokens",
        "image_token",
        "video_token",
        "audio_token",
        "eos_token",
        "bos_token",
        "pad_token",
        "unk_token",
        "sep_token",
        "cls_token",
        "mask_token",
        "stop_token",
        "special_token",
        "start_token",
        "end_token",
        "think_token",
        "thought_token",
        "channel_token",
        "turn_token",
        "tool_token",
        "next_token",
        "first_token",
        "last_token",
        "predicted_token",
        "target_token",
        "gold_token",
        "answer_token",
        "choice_token",
        "option_token",
        "enum_token",
        "label_token",
        "chat_token",
        "newline_token",
        "space_token",
        "primary_key",
        "foreign_key",
        "sort_key",
        "group_key",
        "cache_key",
        "partition_key",
        "join_key",
        "lookup_key",
        "merge_key",
        "order_key",
        "public_key",
        "ssh_public_key",
        "dict_key",
        "check_key",
        "rule_key",
        "split_key",
        "prompt_key",
    }
)
_BARE_TOKEN_VAL_RE = re.compile(r"^[A-Za-z0-9._~+/:=-]{12,}$")
_HEX_32_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_KAGGLE_USERNAME_NEAR_RE = re.compile(r'(?i)(?:\\*["\'])(?:kaggle_)?username(?:\\*["\'])\s*:')

_JSON_CANDIDATE_KEY_PATTERN = (
    r"(?=[A-Za-z])[A-Za-z0-9_-]{0,60}"
    r"(?:token|secret|key|password|passwd|cookie|authorization|access_key_id|modal_token_id)"
)
_JSON_KV_DQ_RE = re.compile(
    rf'(?i)(?P<prefix>(?<!\\)(?:\\\\)*"(?P<key>{_JSON_CANDIDATE_KEY_PATTERN})"\s*:\s*")'
    r'(?P<val>(?:\\[^\r\n]|[^"\\\r\n]){4,})(?P<endq>")'
)
_JSON_KV_SQ_RE = re.compile(
    rf"(?i)(?P<prefix>(?<!\\)(?:\\\\)*'(?P<key>{_JSON_CANDIDATE_KEY_PATTERN})'\s*:\s*')"
    r"(?P<val>(?:\\[^\r\n]|[^'\\\r\n]){4,})(?P<endq>')"
)
_JSON_KV_ESC_DQ_RE = re.compile(
    rf'(?i)(?P<prefix>(?<!\\)(?P<bs>\\(?:\\\\){{0,3}})"(?P<key>{_JSON_CANDIDATE_KEY_PATTERN})(?P=bs)"'
    r'\s*:\s*(?P=bs)")(?P<val>(?:[^"\\\r\n]|\\+(?=[^"\\\r\n])|(?P=bs)\\+"){4,})(?P<endq>(?P=bs)")'
)
_JSON_KV_ESC_SQ_RE = re.compile(
    rf"(?i)(?P<prefix>(?<!\\)(?P<bs>\\(?:\\\\){{0,3}})'(?P<key>{_JSON_CANDIDATE_KEY_PATTERN})(?P=bs)'"
    r"\s*:\s*(?P=bs)')(?P<val>(?:[^'\\\r\n]|\\+(?=[^'\\\r\n])|(?P=bs)\\+'){4,})(?P<endq>(?P=bs)')"
)
_JSON_KV_SECRET_RE = _JSON_KV_DQ_RE

# URL userinfo credentials (`user:pass@`, `:TOKEN@`, or single `TOKEN@`) across common schemes.
# Runs BEFORE email regex!
_URL_USERINFO_RE = re.compile(
    r"(?i)(?P<prefix>\b(?:git\+https?|https?|ssh|postgres(?:ql)?|redis|mongodb(?:\+srv)?)://)"
    r"(?P<val>[^/\s'\"`<>@]+)@(?=[A-Za-z0-9._:\[\]-]+)"
)
_BENIGN_SSH_USERS: frozenset[str] = frozenset(
    {
        "git",
        "root",
        "ubuntu",
        "ec2-user",
        "admin",
        "debian",
        "centos",
        "fedora",
        "azureuser",
        "colab",
        "kaggle",
        "runner",
        "user",
        "deploy",
    }
)
_BENIGN_HTTP_SINGLE_USERS: frozenset[str] = frozenset(
    {"git", "user", "oauth2", "x-access-token", "anonymous", "guest", "readonly"}
)
_BENIGN_DB_SINGLE_USERS: frozenset[str] = frozenset(
    {"postgres", "root", "admin", "default", "redis", "mongo", "mongodb", "user", "app", "readonly"}
)

_AUTH_HEADER_RE = re.compile(
    r"(?i)(?P<prefix>\b(?:Proxy-)?Authorization\s*:\s*)"
    r"(?P<val>(?:(?:Bearer|Basic|Token|ApiKey)\s+[A-Za-z0-9._~+/=-]{8,}|(?![<\"'])[^\r\n'\"`},;]{8,}))"
)
_EXTRA_SECRET_HEADER_RE = re.compile(
    r"(?i)(?P<prefix>\b(?:X-Api-Key|X-Goog-Api-Key|X-Colab-Runtime-Proxy-Token|"
    r"X-Auth-Token|X-Access-Token|X-Secret-Key)\s*:\s*)"
    r"(?P<val>(?:(?:Bearer|Basic|Token|ApiKey)\s+[A-Za-z0-9._~+/=-]{8,}|(?![<\"'])[A-Za-z0-9._~+/=-]{6,}))"
)
_COOKIE_HEADER_RE = re.compile(
    r"(?i)(?P<prefix>\b(?:Set-Cookie|Cookie)\s*:\s*)(?P<val>(?![<\"'])[^\r\n'\"`}]*=[^\r\n'\"`}]{4,})"
)
_BEARER_TOKEN_RE = re.compile(r"(?i)(?P<prefix>\bBearer\s+)(?P<val>[A-Za-z0-9._~+/=-]{12,})")
_URL_QUERY_SECRET_RE = re.compile(
    r"(?i)(?P<prefix>[?&](?:access_token|refresh_token|id_token|api_key|apikey|"
    r"auth_token|client_secret|token|secret|sig|signature)=)"
    r"(?P<val>(?![<\"'])[A-Za-z0-9._~%+:/-]{8,})"
)

_HF_OAUTH_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])hf_oauth_[A-Za-z0-9._-]{8,}(?![A-Za-z0-9._-])")
_HF_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])hf_[A-Za-z0-9]{12,}(?![A-Za-z0-9])")
_KAGGLE_KGAT_RE = re.compile(r"(?<![A-Za-z0-9_-])KGAT_[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])")
_GOOGLE_OAUTH_ACCESS_RE = re.compile(r"(?<![A-Za-z0-9_-])ya29\.[A-Za-z0-9._-]{12,}")
_GOOGLE_OAUTH_REFRESH_RE = re.compile(r"(?<![A-Za-z0-9_/-])1//[A-Za-z0-9._-]{20,}")
_MODAL_AK_RE = re.compile(r"(?<![A-Za-z0-9_-])ak-(?:(?=[A-Za-z0-9]*[0-9A-Z])[A-Za-z0-9]{10,}|[A-Za-z0-9]{16,})\b")
_MODAL_AS_RE = re.compile(r"(?<![A-Za-z0-9_-])as-(?:(?=[A-Za-z0-9]*[0-9A-Z])[A-Za-z0-9]{10,}|[A-Za-z0-9]{16,})\b")
_OPENAI_ANTHROPIC_SK_RE = re.compile(
    r"(?<![A-Za-z0-9_-])sk-(?:(?:proj|svcacct|live|test|ant-api\d*|ant)-[A-Za-z0-9_-]{10,}|[A-Za-z0-9_-]{16,})\b"
)
_GOOGLE_API_KEY_RE = re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{20,}\b")
_GITHUB_PAT_RE = re.compile(r"(?<![A-Za-z0-9_-])github_pat_[A-Za-z0-9_]{20,}\b")
_GITHUB_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b")
_SLACK_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])xox[baprs]-[0-9A-Za-z-]{10,}\b")
_AWS_ACCESS_KEY_RE = re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}\b")
_JWT_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"eyJhbGci[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)?"
    r"|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)?"
    r")(?![A-Za-z0-9_-])"
)

# Real email addresses (raw `@` or URL-encoded `%40`); preserves bare `@handle` mentions.
_EMAIL_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+(?:@|%40)(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)

# Local OS home paths: Windows (`C:\Users\<name>`, `C:/Users/<name>`, `C:\\Users\\<name>`, `C:\\\\Users\\\\<name>`,
# `file:///c%3A/Users/<name>`), WSL (`/mnt/c/Users/<name>`), macOS (`/Users/<name>`), Linux (`/home/<name>`).
_HOME_PATH_RE = re.compile(
    r"(?i)(?:"
    r"(?<![A-Za-z0-9_])[A-Z](?::|%3A)(?:\\{1,4}|/)Users(?:\\{1,4}|/)"
    r"|(?<![A-Za-z0-9_-])/mnt/[a-z]/Users/"
    r"|(?<![A-Za-z0-9_-])/(?:Users|home)/"
    r")"
    r"(?P<user>[^\\/\s'\"`<>|;,)\]}]+)"
    r"(?P<sep>\\{1,4}|/)?"
)

_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PROTECTED_MARKER_RE = re.compile(r"<(?:REDACTED_[A-Z0-9_]+|USER_HOME)>")
_ANGLE_PLACEHOLDER_RE = re.compile(r"^<[A-Za-z0-9_.: -]{1,48}>$")
# Strict uppercase env-var placeholder syntax (never exempts `$up3rS3cret`, `$ecret`, or `%40admin`!).
_ENV_VAR_PLACEHOLDER_RE = re.compile(
    r"^(?:\$(?:\{[A-Z_][A-Z0-9_]*\}|[A-Z_][A-Z0-9_]*|env:[A-Z_][A-Z0-9_]*)|%[A-Z_][A-Z0-9_]*%)$"
)
_WIN_DRIVE_PATH_RE = re.compile(r"^([A-Za-z]):/(.*)$")
_SEMVER_RE = re.compile(r"\b\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.]+)?\b")
_WSL_DISTROS: tuple[str, ...] = ("Ubuntu-Colab", "Ubuntu")
_WSL_PROBE_TIMEOUT_SECONDS = 15
_TRUFFLEHOG_VERSION_TIMEOUT_SECONDS = 15
_TRUFFLEHOG_SCAN_TIMEOUT_SECONDS = 300


class SecretLeakError(RuntimeError):
    """Raised when fail-closed post-redaction scanning detects a surviving secret."""

    def __init__(self, message: str, findings: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.findings = findings or []


@dataclass(frozen=True)
class _RedactionRule:
    name: str
    pattern: re.Pattern[str]
    repl: Callable[[re.Match[str]], str | None]


def _normalize_secret_key(key: str) -> str:
    s = key.strip()
    s = _CAMEL_BOUNDARY_2_RE.sub(r"\1_\2", s)
    s = _CAMEL_BOUNDARY_1_RE.sub(r"\1_\2", s)
    s = re.sub(r"[\s\-]+", "_", s).lower()
    return re.sub(r"_+", "_", s).strip("_")


def _classify_secret_key(key: str) -> str | None:
    norm = _normalize_secret_key(key)
    if not norm or norm in _BENIGN_SECRET_KEY_NORM:
        return None
    if norm in {"authorization", "proxy_authorization"}:
        return "authorization"
    if norm == "token":
        return "bare_token"
    if norm == "key":
        return "kaggle_key"
    if norm in _EXPLICIT_SECRET_KEY_ID_NORM:
        return "strict"
    if _SECRET_KEY_SUFFIX_RE.search(norm) is not None:
        return "strict"
    return None


def _is_placeholder_value(val: str) -> bool:
    stripped = val.strip().strip("'\"")
    if not stripped:
        return True
    upper = stripped.upper()
    if upper.startswith("<REDACTED") or upper in {"REDACTED", "NONE", "NULL", "TRUE", "FALSE", "EMPTY"}:
        return True
    if any(upper.startswith(f"{scheme} <REDACTED") for scheme in ("BEARER", "BASIC", "TOKEN", "APIKEY")):
        return True
    if _ENV_VAR_PLACEHOLDER_RE.match(stripped) is not None:
        return True
    return _ANGLE_PLACEHOLDER_RE.match(stripped) is not None


def _extract_cli_env_val_and_quote(match: re.Match[str]) -> tuple[str, str]:
    ev = match.group("eval")
    if ev is not None:
        return ev, f"{match.group('eq')}{match.group('eqc')}"
    dq = match.group("dqval")
    if dq is not None:
        return dq, '"'
    sq = match.group("sqval")
    if sq is not None:
        return sq, "'"
    return match.group("uval"), ""


def _is_cli_env_secret_match(match: re.Match[str]) -> bool:
    val, _ = _extract_cli_env_val_and_quote(match)
    return not _is_placeholder_value(val)


def _replace_env_secret(match: re.Match[str]) -> str | None:
    val, quote = _extract_cli_env_val_and_quote(match)
    if _is_placeholder_value(val):
        return None
    return f"{match.group('prefix')}{quote}<REDACTED_ENV_SECRET>{quote}"


def _is_json_kv_secret_match(match: re.Match[str]) -> bool:
    key = match.group("key")
    val = match.group("val")
    if _is_placeholder_value(val):
        return False
    kind = _classify_secret_key(key)
    if kind is None:
        return False
    stripped = val.strip()
    if kind == "authorization":
        return len(stripped) >= 8
    if kind == "strict":
        return len(stripped) >= 4
    if kind == "bare_token":
        return bool(_BARE_TOKEN_VAL_RE.match(stripped))
    if kind == "kaggle_key":
        if _HEX_32_RE.match(stripped) is not None:
            return True
        win_start = max(0, match.start() - 160)
        win_end = min(len(match.string), match.end() + 160)
        if _KAGGLE_USERNAME_NEAR_RE.search(match.string, win_start, win_end) is not None:
            return bool(_BARE_TOKEN_VAL_RE.match(stripped))
        return False
    return False


def _replace_json_kv_secret(match: re.Match[str]) -> str | None:
    if not _is_json_kv_secret_match(match):
        return None
    return f"{match.group('prefix')}<REDACTED_JSON_SECRET>{match.group('endq')}"


def _is_url_userinfo_secret_match(match: re.Match[str]) -> bool:
    val = match.group("val").strip()
    if _is_placeholder_value(val):
        return False
    scheme = match.group("prefix").lower().rstrip(":/")
    if ":" in val:
        user_part, pass_part = val.split(":", 1)
        pass_stripped = pass_part.strip()
        if not pass_stripped:
            return False
        pass_is_strict_ph = (
            pass_stripped.upper().startswith("<REDACTED") or _ENV_VAR_PLACEHOLDER_RE.match(pass_stripped) is not None
        )
        return not (pass_is_strict_ph and (not user_part or _is_placeholder_value(user_part)))
    low = val.lower()
    if scheme == "ssh":
        if low in _BENIGN_SSH_USERS:
            return False
        has_mixed = any(c.isdigit() for c in val) or (any(c.isupper() for c in val) and any(c.islower() for c in val))
        return len(val) >= 16 and has_mixed
    if scheme in {"http", "https", "git+http", "git+https"}:
        if low in _BENIGN_HTTP_SINGLE_USERS and len(val) < 12:
            return False
        return len(val) >= 5
    if low in _BENIGN_DB_SINGLE_USERS:
        return False
    return len(val) >= 12 and bool(_BARE_TOKEN_VAL_RE.match(val))


def _replace_url_userinfo(match: re.Match[str]) -> str | None:
    if not _is_url_userinfo_secret_match(match):
        return None
    return f"{match.group('prefix')}<REDACTED_URL_CREDENTIALS>@"


def _replace_auth_header(match: re.Match[str]) -> str | None:
    val = match.group("val").strip()
    if _is_placeholder_value(val):
        return None
    return f"{match.group('prefix')}<REDACTED_AUTH_HEADER>"


def _replace_bearer_token(match: re.Match[str]) -> str | None:
    val = match.group("val")
    if _is_placeholder_value(val):
        return None
    return f"{match.group('prefix')}<REDACTED_BEARER_TOKEN>"


def _is_url_query_secret_match(match: re.Match[str]) -> bool:
    return not _is_placeholder_value(match.group("val"))


def _replace_url_query_secret(match: re.Match[str]) -> str | None:
    if not _is_url_query_secret_match(match):
        return None
    return f"{match.group('prefix')}<REDACTED_URL_SECRET>"


def _is_non_benign_email_match(match: re.Match[str]) -> bool:
    start = match.start()
    if start >= 6 and match.string[start - 6 : start].lower() == "ssh://":
        raw = match.group(0)
        local_part = (raw.split("@", 1)[0] if "@" in raw else re.split(r"(?i)%40", raw, maxsplit=1)[0]).lower()
        if local_part in _BENIGN_SSH_USERS:
            return False
    return True


def _replace_email(match: re.Match[str]) -> str | None:
    if not _is_non_benign_email_match(match):
        return None
    return "<REDACTED_EMAIL>"


def _is_non_placeholder_home_path(match: re.Match[str]) -> bool:
    user = match.group("user")
    return not (user.startswith("<") and user.endswith(">"))


def _replace_home_path(match: re.Match[str]) -> str | None:
    if not _is_non_placeholder_home_path(match):
        return None
    return "<USER_HOME>/" if match.group("sep") else "<USER_HOME>"


def _const_repl(placeholder: str) -> Callable[[re.Match[str]], str]:
    def _fn(_match: re.Match[str]) -> str:
        return placeholder

    return _fn


_REDACTION_RULES: tuple[_RedactionRule, ...] = (
    _RedactionRule("private_key_block", _PEM_PRIVATE_KEY_RE, _const_repl("<REDACTED_PRIVATE_KEY>")),
    _RedactionRule("private_key_header", _PEM_PRIVATE_KEY_HEADER_RE, _const_repl("<REDACTED_PRIVATE_KEY>")),
    _RedactionRule("cli_env_secret", _CLI_ENV_FLAG_SECRET_RE, _replace_env_secret),
    _RedactionRule("cli_flag_secret", _CLI_FLAG_TOKEN_RE, _replace_env_secret),
    _RedactionRule("env_assign_secret", _ENV_ASSIGN_SECRET_RE, _replace_env_secret),
    _RedactionRule("json_kv_secret", _JSON_KV_ESC_DQ_RE, _replace_json_kv_secret),
    _RedactionRule("json_kv_secret", _JSON_KV_ESC_SQ_RE, _replace_json_kv_secret),
    _RedactionRule("json_kv_secret", _JSON_KV_DQ_RE, _replace_json_kv_secret),
    _RedactionRule("json_kv_secret", _JSON_KV_SQ_RE, _replace_json_kv_secret),
    _RedactionRule("url_userinfo_secret", _URL_USERINFO_RE, _replace_url_userinfo),
    _RedactionRule("authorization_header", _AUTH_HEADER_RE, _replace_auth_header),
    _RedactionRule("secret_header", _EXTRA_SECRET_HEADER_RE, _replace_auth_header),
    _RedactionRule("cookie_header", _COOKIE_HEADER_RE, _replace_auth_header),
    _RedactionRule("bearer_token", _BEARER_TOKEN_RE, _replace_bearer_token),
    _RedactionRule("url_query_secret", _URL_QUERY_SECRET_RE, _replace_url_query_secret),
    _RedactionRule("hf_oauth_token", _HF_OAUTH_TOKEN_RE, _const_repl("<REDACTED_HF_OAUTH_TOKEN>")),
    _RedactionRule("hf_token", _HF_TOKEN_RE, _const_repl("<REDACTED_HF_TOKEN>")),
    _RedactionRule("kaggle_token", _KAGGLE_KGAT_RE, _const_repl("<REDACTED_KAGGLE_TOKEN>")),
    _RedactionRule("google_oauth_access_token", _GOOGLE_OAUTH_ACCESS_RE, _const_repl("<REDACTED_GOOGLE_OAUTH_TOKEN>")),
    _RedactionRule(
        "google_oauth_refresh_token", _GOOGLE_OAUTH_REFRESH_RE, _const_repl("<REDACTED_GOOGLE_REFRESH_TOKEN>")
    ),
    _RedactionRule("modal_token_id", _MODAL_AK_RE, _const_repl("<REDACTED_MODAL_TOKEN_ID>")),
    _RedactionRule("modal_token_secret", _MODAL_AS_RE, _const_repl("<REDACTED_MODAL_TOKEN_SECRET>")),
    _RedactionRule("openai_anthropic_key", _OPENAI_ANTHROPIC_SK_RE, _const_repl("<REDACTED_API_KEY>")),
    _RedactionRule("google_api_key", _GOOGLE_API_KEY_RE, _const_repl("<REDACTED_GOOGLE_API_KEY>")),
    _RedactionRule("github_pat", _GITHUB_PAT_RE, _const_repl("<REDACTED_GITHUB_TOKEN>")),
    _RedactionRule("github_token", _GITHUB_TOKEN_RE, _const_repl("<REDACTED_GITHUB_TOKEN>")),
    _RedactionRule("slack_token", _SLACK_TOKEN_RE, _const_repl("<REDACTED_SLACK_TOKEN>")),
    _RedactionRule("aws_access_key", _AWS_ACCESS_KEY_RE, _const_repl("<REDACTED_AWS_ACCESS_KEY>")),
    _RedactionRule("jwt_token", _JWT_TOKEN_RE, _const_repl("<REDACTED_JWT>")),
    _RedactionRule("email_address", _EMAIL_RE, _replace_email),
    _RedactionRule("local_home_path", _HOME_PATH_RE, _replace_home_path),
)

# High-confidence secret detectors for fail-closed post-redaction audit (never logs raw secret).
_AUDIT_SECRET_RULES: tuple[tuple[str, re.Pattern[str], Callable[[re.Match[str]], bool] | None], ...] = (
    ("private_key_header", _PEM_PRIVATE_KEY_HEADER_RE, None),
    ("cli_env_secret", _CLI_ENV_FLAG_SECRET_RE, _is_cli_env_secret_match),
    ("cli_flag_secret", _CLI_FLAG_TOKEN_RE, _is_cli_env_secret_match),
    ("env_assign_secret", _ENV_ASSIGN_SECRET_RE, _is_cli_env_secret_match),
    ("json_kv_secret", _JSON_KV_ESC_DQ_RE, _is_json_kv_secret_match),
    ("json_kv_secret", _JSON_KV_ESC_SQ_RE, _is_json_kv_secret_match),
    ("json_kv_secret", _JSON_KV_DQ_RE, _is_json_kv_secret_match),
    ("json_kv_secret", _JSON_KV_SQ_RE, _is_json_kv_secret_match),
    ("url_userinfo_secret", _URL_USERINFO_RE, _is_url_userinfo_secret_match),
    ("authorization_header", _AUTH_HEADER_RE, lambda m: not _is_placeholder_value(m.group("val"))),
    ("secret_header", _EXTRA_SECRET_HEADER_RE, lambda m: not _is_placeholder_value(m.group("val"))),
    ("cookie_header", _COOKIE_HEADER_RE, lambda m: not _is_placeholder_value(m.group("val"))),
    ("bearer_token", _BEARER_TOKEN_RE, lambda m: not _is_placeholder_value(m.group("val"))),
    ("url_query_secret", _URL_QUERY_SECRET_RE, _is_url_query_secret_match),
    ("hf_oauth_token", _HF_OAUTH_TOKEN_RE, None),
    ("hf_token", _HF_TOKEN_RE, None),
    ("kaggle_token", _KAGGLE_KGAT_RE, None),
    ("google_oauth_access_token", _GOOGLE_OAUTH_ACCESS_RE, None),
    ("google_oauth_refresh_token", _GOOGLE_OAUTH_REFRESH_RE, None),
    ("modal_token_id", _MODAL_AK_RE, None),
    ("modal_token_secret", _MODAL_AS_RE, None),
    ("openai_anthropic_key", _OPENAI_ANTHROPIC_SK_RE, None),
    ("google_api_key", _GOOGLE_API_KEY_RE, None),
    ("github_pat", _GITHUB_PAT_RE, None),
    ("github_token", _GITHUB_TOKEN_RE, None),
    ("slack_token", _SLACK_TOKEN_RE, None),
    ("aws_access_key", _AWS_ACCESS_KEY_RE, None),
    ("jwt_token", _JWT_TOKEN_RE, None),
    ("email_address", _EMAIL_RE, _is_non_benign_email_match),
    ("local_home_path", _HOME_PATH_RE, _is_non_placeholder_home_path),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compile_extra_literal_pattern(extra_literals: Sequence[str]) -> re.Pattern[str] | None:
    """Compile case-insensitive alternation for explicit `--extra-literal-redact` entries (drops only empty)."""
    cleaned = sorted(
        {lit.strip() for lit in extra_literals if isinstance(lit, str) and lit.strip()},
        key=len,
        reverse=True,
    )
    if not cleaned:
        return None
    return re.compile("|".join(re.escape(lit) for lit in cleaned), re.IGNORECASE)


def _iter_unmasked_spans(text: str) -> list[tuple[int, int]]:
    """Return `(start, end)` spans strictly outside `<REDACTED_*>` and `<USER_HOME>` replacement markers."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for marker in _PROTECTED_MARKER_RE.finditer(text):
        if marker.start() > pos:
            spans.append((pos, marker.start()))
        pos = marker.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans


def _sub_outside_markers(text: str, pattern: re.Pattern[str], repl: Callable[[re.Match[str]], str]) -> str:
    parts: list[str] = []
    pos = 0
    for marker in _PROTECTED_MARKER_RE.finditer(text):
        if marker.start() > pos:
            parts.append(pattern.sub(repl, text[pos : marker.start()]))
        parts.append(marker.group(0))
        pos = marker.end()
    if pos < len(text):
        parts.append(pattern.sub(repl, text[pos:]))
    return "".join(parts)


def sanitize_text(
    text: str,
    *,
    counts: dict[str, int] | None = None,
    extra_literals: Sequence[str] = (),
    _extra_pattern: re.Pattern[str] | None = None,
) -> str:
    """Deterministically redact credentials, PII emails, local home paths, and optional literal strings."""
    result = text
    for rule in _REDACTION_RULES:

        def _apply(match: re.Match[str], _rule: _RedactionRule = rule) -> str:
            replacement = _rule.repl(match)
            if replacement is None:
                return match.group(0)
            if counts is not None:
                counts[_rule.name] = counts.get(_rule.name, 0) + 1
            return replacement

        result = rule.pattern.sub(_apply, result)

    lit_pat = _extra_pattern if _extra_pattern is not None else _compile_extra_literal_pattern(extra_literals)
    if lit_pat is not None:

        def _apply_lit(_match: re.Match[str]) -> str:
            if counts is not None:
                counts["extra_literal"] = counts.get("extra_literal", 0) + 1
            return "<REDACTED_LITERAL>"

        result = _sub_outside_markers(result, lit_pat, _apply_lit)
    return result


def sanitize_text_with_report(
    text: str,
    *,
    extra_literals: Sequence[str] = (),
) -> tuple[str, dict[str, int]]:
    """Return `(sanitized_text, per_rule_redaction_counts)`."""
    counts: dict[str, int] = {}
    sanitized = sanitize_text(text, counts=counts, extra_literals=extra_literals)
    return sanitized, counts


def _should_redact_dict_secret_value(key: str, val: str, *, sibling_keys: Sequence[str] = ()) -> bool:
    if _is_placeholder_value(val):
        return False
    kind = _classify_secret_key(key)
    if kind is None:
        return False
    stripped = val.strip()
    if kind == "authorization":
        return len(stripped) >= 8
    if kind == "strict":
        return len(stripped) >= 4
    if kind == "bare_token":
        return bool(_BARE_TOKEN_VAL_RE.match(stripped))
    if kind == "kaggle_key":
        if _HEX_32_RE.match(stripped) is not None:
            return True
        if any(sk.strip().lower() in {"username", "kaggle_username", "user"} for sk in sibling_keys):
            return bool(_BARE_TOKEN_VAL_RE.match(stripped))
        return False
    return False


def _sanitize_json_value(
    value: Any,
    counts: dict[str, int],
    *,
    extra_pattern: re.Pattern[str] | None = None,
) -> Any:
    if isinstance(value, str):
        return sanitize_text(value, counts=counts, _extra_pattern=extra_pattern)
    if isinstance(value, list):
        return [_sanitize_json_value(item, counts, extra_pattern=extra_pattern) for item in value]
    if isinstance(value, dict):
        sibling_keys = tuple(k for k in value if isinstance(k, str))
        out: dict[Any, Any] = {}
        for k, v in value.items():
            clean_k = sanitize_text(k, counts=counts, _extra_pattern=extra_pattern) if isinstance(k, str) else k
            if (
                isinstance(k, str)
                and isinstance(v, str)
                and _should_redact_dict_secret_value(k, v, sibling_keys=sibling_keys)
            ):
                rule_name = "json_kv_token" if _classify_secret_key(k) == "bare_token" else "json_kv_secret"
                counts[rule_name] = counts.get(rule_name, 0) + 1
                out[clean_k] = "<REDACTED_JSON_SECRET>"
            else:
                out[clean_k] = _sanitize_json_value(v, counts, extra_pattern=extra_pattern)
        return out
    return value


def scan_text_for_secrets(
    text: str,
    *,
    raise_on_finding: bool = True,
    source: str = "<text>",
    extra_literals: Sequence[str] = (),
    _extra_pattern: re.Pattern[str] | None = None,
    _line_offset: int = 0,
) -> list[dict[str, Any]]:
    """Scan text for surviving high-confidence secret patterns.

    Fail-closed by default (`raise_on_finding=True`): raises `SecretLeakError` with
    redacted rule metadata and SHA-256 fingerprint prefixes (never raw secret values).
    """
    findings: list[dict[str, Any]] = []
    for rule_name, pattern, predicate in _AUDIT_SECRET_RULES:
        for match in pattern.finditer(text):
            if predicate is not None and not predicate(match):
                continue
            line_no = _line_offset + text.count("\n", 0, match.start()) + 1
            fingerprint = _sha256_bytes(match.group(0).encode("utf-8"))[:16]
            findings.append(
                {
                    "rule": rule_name,
                    "source": source,
                    "line": line_no,
                    "match_sha256_prefix": fingerprint,
                }
            )
    lit_pat = _extra_pattern if _extra_pattern is not None else _compile_extra_literal_pattern(extra_literals)
    if lit_pat is not None:
        for span_start, span_end in _iter_unmasked_spans(text):
            for match in lit_pat.finditer(text, span_start, span_end):
                line_no = _line_offset + text.count("\n", 0, match.start()) + 1
                fingerprint = _sha256_bytes(match.group(0).encode("utf-8"))[:16]
                findings.append(
                    {
                        "rule": "extra_literal",
                        "source": source,
                        "line": line_no,
                        "match_sha256_prefix": fingerprint,
                    }
                )
    if findings and raise_on_finding:
        rule_summary = sorted({f["rule"] for f in findings})
        raise SecretLeakError(
            f"Post-redaction secret audit failed on {source}: {len(findings)} surviving finding(s) "
            f"across rules {rule_summary}",
            findings=findings,
        )
    return findings


def _scan_json_value_for_secrets(
    value: Any,
    *,
    source: str,
    extra_pattern: re.Pattern[str] | None,
    line_offset: int,
) -> None:
    """Recursively fail-closed audit decoded JSON strings (avoids wire-escape false positives like `\\n@app.cls`)."""
    if isinstance(value, str):
        scan_text_for_secrets(
            value,
            raise_on_finding=True,
            source=source,
            _extra_pattern=extra_pattern,
            _line_offset=line_offset,
        )
    elif isinstance(value, list):
        for item in value:
            _scan_json_value_for_secrets(item, source=source, extra_pattern=extra_pattern, line_offset=line_offset)
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str):
                scan_text_for_secrets(
                    k,
                    raise_on_finding=True,
                    source=source,
                    _extra_pattern=extra_pattern,
                    _line_offset=line_offset,
                )
            _scan_json_value_for_secrets(v, source=source, extra_pattern=extra_pattern, line_offset=line_offset)


def sanitize_jsonl_file(
    input_path: Path | str,
    output_path: Path | str,
    *,
    verify_post_scan: bool = True,
    extra_literals: Sequence[str] = (),
) -> dict[str, Any]:
    """Stream-sanitize a `.jsonl` trajectory file line-by-line with fail-closed post-scan."""
    src = Path(input_path)
    dst = Path(output_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input JSONL file does not exist: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    extra_pat = _compile_extra_literal_pattern(extra_literals)
    counts: dict[str, int] = {}
    line_count = 0
    json_lines = 0
    non_json_lines = 0
    blank_lines_skipped = 0
    size_bytes = 0
    hasher = hashlib.sha256()

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    tmp_dst = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_fh, src.open("r", encoding="utf-8", errors="replace") as in_fh:
            for raw_line in in_fh:
                stripped_line = raw_line.rstrip("\r\n")
                if not stripped_line.strip():
                    blank_lines_skipped += 1
                    continue
                try:
                    parsed = json.loads(stripped_line)
                except json.JSONDecodeError:
                    sanitized_line = sanitize_text(stripped_line, counts=counts, _extra_pattern=extra_pat)
                    non_json_lines += 1
                    if verify_post_scan:
                        scan_text_for_secrets(
                            sanitized_line,
                            raise_on_finding=True,
                            source=dst.name,
                            _extra_pattern=extra_pat,
                            _line_offset=line_count,
                        )
                else:
                    sanitized_obj = _sanitize_json_value(parsed, counts, extra_pattern=extra_pat)
                    if verify_post_scan:
                        _scan_json_value_for_secrets(
                            sanitized_obj,
                            source=dst.name,
                            extra_pattern=extra_pat,
                            line_offset=line_count,
                        )
                    sanitized_line = json.dumps(sanitized_obj, ensure_ascii=False)
                    json_lines += 1

                encoded = (sanitized_line + "\n").encode("utf-8")
                out_fh.write(encoded)
                hasher.update(encoded)
                size_bytes += len(encoded)
                line_count += 1
        os.replace(tmp_dst, dst)
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise

    return {
        "file_name": dst.name,
        "line_count": line_count,
        "json_lines": json_lines,
        "non_json_lines": non_json_lines,
        "blank_lines_skipped": blank_lines_skipped,
        "size_bytes": size_bytes,
        "sha256": hasher.hexdigest(),
        "redactions_by_rule": dict(sorted(counts.items())),
        "total_redactions": sum(counts.values()),
    }


def _clean_label(raw: str, *, extra_literals: Sequence[str] = ()) -> str:
    redacted = sanitize_text(raw.strip(), extra_literals=extra_literals)
    cleaned = _SAFE_LABEL_RE.sub("_", redacted).strip("._-")
    return cleaned or "session"


def _discover_jsonl_inputs(
    inputs: Sequence[Path | str],
    *,
    extra_literals: Sequence[str] = (),
) -> list[tuple[str, Path]]:
    """Discover `.jsonl` files from files or directories with unique, PII-free session labels."""
    if not inputs:
        raise ValueError("At least one input path (--inputs) is required.")

    discovered: list[tuple[str, Path]] = []
    seen_real_paths: set[Path] = set()
    used_labels: dict[str, int] = {}

    def _allocate_label(base: str) -> str:
        clean = _clean_label(base, extra_literals=extra_literals)
        idx = used_labels.get(clean, 0) + 1
        used_labels[clean] = idx
        return clean if idx == 1 else f"{clean}__{idx}"

    for raw_inp in inputs:
        p = Path(raw_inp)
        if not p.exists():
            raise FileNotFoundError(f"Trajectory input path does not exist: {p}")
        if p.is_file():
            if p.suffix.lower() != ".jsonl":
                raise ValueError(f"Expected a .jsonl file or directory, got: {p.name}")
            resolved = p.resolve()
            if resolved in seen_real_paths:
                continue
            seen_real_paths.add(resolved)
            discovered.append((_allocate_label(p.stem), resolved))
        elif p.is_dir():
            dir_files = sorted(
                (f for f in p.rglob("*.jsonl") if f.is_file()),
                key=lambda f: f.relative_to(p).as_posix(),
            )
            dir_label = _clean_label(p.name, extra_literals=extra_literals)
            for f in dir_files:
                resolved = f.resolve()
                if resolved in seen_real_paths:
                    continue
                seen_real_paths.add(resolved)
                rel = f.relative_to(p)
                if len(dir_files) == 1 and rel.name in {"transcript.jsonl", "session.jsonl", "trajectory.jsonl"}:
                    base_label = dir_label
                else:
                    rel_stem = "__".join((*rel.parts[:-1], rel.stem))
                    base_label = f"{dir_label}__{rel_stem}"
                discovered.append((_allocate_label(base_label), resolved))
        else:
            raise ValueError(f"Unsupported input path type: {p}")

    if not discovered:
        raise ValueError("No .jsonl files discovered across the provided inputs.")
    return discovered


def _win_to_wsl_path(path: Path | str, *, distro: str | None = None) -> str:
    """Translate a local Windows/POSIX path to a WSL path; normalizes `\\\\?\\` and handles UNC safely."""
    raw = str(path)
    if raw.startswith("\\\\?\\UNC\\"):
        raw = "\\\\" + raw[8:]
    elif raw.startswith("\\\\?\\"):
        raw = os.path.normpath(raw[4:])
    elif not raw.startswith("\\\\"):
        resolved = str(Path(raw).resolve())
        if resolved.startswith("\\\\?\\UNC\\"):
            raw = "\\\\" + resolved[8:]
        elif resolved.startswith("\\\\?\\"):
            raw = os.path.normpath(resolved[4:])
        else:
            raw = resolved

    if raw.startswith("\\\\"):
        if distro:
            try:
                proc = subprocess.run(
                    ["wsl", "-d", distro, "-e", "wslpath", "-a", raw],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=_WSL_PROBE_TIMEOUT_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError(f"Timed out translating UNC path via wslpath for distro {distro!r}.") from exc
            cleaned_out = (proc.stdout or "").replace("\x00", "").strip()
            translated = cleaned_out.splitlines()[0].strip() if cleaned_out else ""
            if proc.returncode == 0 and translated.startswith("/"):
                return translated
        raise ValueError(f"Unsupported Windows UNC path for WSL translation: {Path(raw).name or '<unc>'}")

    posix = raw.replace("\\", "/")
    m = _WIN_DRIVE_PATH_RE.match(posix)
    if m is not None:
        return f"/mnt/{m.group(1).lower()}/{m.group(2)}"
    if posix.startswith("/"):
        return posix
    raise ValueError("Unable to translate non-absolute path for WSL execution.")


def _redacted_trufflehog_id(kind: str, distro: str | None = None) -> str:
    """Return a path-free, host-independent identifier safe for `trajectories/manifest.json`."""
    if kind == "wsl":
        safe_distro = _SAFE_LABEL_RE.sub("_", (distro or "wsl").strip()).strip("._-") or "wsl"
        return f"wsl:{safe_distro}:trufflehog"
    return "native:trufflehog"


def resolve_trufflehog(explicit_bin: str | Path | None = None) -> dict[str, Any] | None:
    """Resolve `trufflehog` via explicit path, native `PATH`, or WSL (`Ubuntu-Colab` / `Ubuntu`).

    Returns path-redacted `display` / `redacted_id` (`native:trufflehog` or `wsl:<distro>:trufflehog`)
    so raw host filesystem paths never reach `trajectories/manifest.json`.
    """
    if explicit_bin is not None and str(explicit_bin).strip():
        raw_bin = str(explicit_bin).strip()
        if raw_bin.startswith("wsl:"):
            parts = raw_bin.split(":", 2)
            if len(parts) != 3 or not parts[1] or not parts[2]:
                raise ValueError("Invalid wsl trufflehog spec; expected 'wsl:<distro>:<path>'.")
            distro, wpath = parts[1], parts[2]
            if not shutil.which("wsl"):
                raise FileNotFoundError(f"Explicit WSL trufflehog distro {distro!r} requested, but `wsl` not on PATH.")
            rid = _redacted_trufflehog_id("wsl", distro)
            return {
                "kind": "wsl",
                "distro": distro,
                "cmd_prefix": ["wsl", "-d", distro, "-e", wpath],
                "display": rid,
                "redacted_id": rid,
            }
        cand = Path(raw_bin)
        if cand.is_file():
            rid = _redacted_trufflehog_id("native")
            return {"kind": "native", "cmd_prefix": [str(cand)], "display": rid, "redacted_id": rid}
        found_explicit = shutil.which(raw_bin)
        if found_explicit:
            rid = _redacted_trufflehog_id("native")
            return {"kind": "native", "cmd_prefix": [found_explicit], "display": rid, "redacted_id": rid}
        raise FileNotFoundError(f"Explicit --trufflehog-bin not found: {cand.name}")

    found = shutil.which("trufflehog")
    if found:
        rid = _redacted_trufflehog_id("native")
        return {"kind": "native", "cmd_prefix": [found], "display": rid, "redacted_id": rid}

    if shutil.which("wsl"):
        for distro in _WSL_DISTROS:
            try:
                chk = subprocess.run(
                    ["wsl", "-d", distro, "-e", "/bin/sh", "-c", "command -v trufflehog || true"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=_WSL_PROBE_TIMEOUT_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                continue
            cleaned_out = (chk.stdout or "").replace("\x00", "").strip()
            wpath = cleaned_out.splitlines()[0].strip() if cleaned_out else ""
            if chk.returncode == 0 and wpath:
                rid = _redacted_trufflehog_id("wsl", distro)
                return {
                    "kind": "wsl",
                    "distro": distro,
                    "cmd_prefix": ["wsl", "-d", distro, "-e", wpath],
                    "display": rid,
                    "redacted_id": rid,
                }
    return None


def _probe_trufflehog_version(resolved: dict[str, Any]) -> str | None:
    """Return strictly the semver string (e.g. `3.100.1`) or `None`; never exposes paths."""
    try:
        proc = subprocess.run(
            [*resolved["cmd_prefix"], "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TRUFFLEHOG_VERSION_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".replace("\x00", "")
    m = _SEMVER_RE.search(combined)
    return m.group(0) if m is not None else None


def _parse_trufflehog_json_findings(stdout: str, *, max_findings: int = 50) -> list[dict[str, Any]]:
    """Extract strictly redacted `{DetectorName, file, line}` tuples (never `Raw` or secret payloads)."""
    parsed_findings: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        detector = obj.get("DetectorName")
        if not detector:
            continue
        fs_meta = ((obj.get("SourceMetadata") or {}).get("Data") or {}).get("Filesystem") or {}
        raw_file = str(fs_meta.get("file") or "")
        safe_file = Path(raw_file).name if raw_file else None
        raw_line = fs_meta.get("line")
        safe_line = int(raw_line) if isinstance(raw_line, int) and not isinstance(raw_line, bool) else None
        parsed_findings.append(
            {
                "DetectorName": str(detector),
                "file": safe_file,
                "line": safe_line,
            }
        )
        if len(parsed_findings) >= max_findings:
            break
    return parsed_findings


_DETECTOR_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _normalize_exclude_detectors(detectors: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in detectors:
        for item in str(raw or "").split(","):
            tok = item.strip()
            if not tok:
                continue
            if not _DETECTOR_NAME_RE.match(tok):
                raise ValueError(f"Invalid trufflehog detector name: {tok!r}")
            if tok not in seen:
                seen.add(tok)
                cleaned.append(tok)
    return tuple(cleaned)


def _run_optional_trufflehog(
    target_dir: Path,
    *,
    trufflehog_bin: str | Path | None = None,
    require_trufflehog: bool = False,
    extra_literals: Sequence[str] = (),
    exclude_detectors: Sequence[str] = (),
    only_verified: bool = False,
) -> dict[str, Any]:
    """Run `trufflehog filesystem --json --fail` via native binary or WSL; fail closed on findings/errors/timeout."""
    norm_excluded = _normalize_exclude_detectors(exclude_detectors)
    resolved = resolve_trufflehog(trufflehog_bin)
    if resolved is None:
        if require_trufflehog:
            raise SecretLeakError(
                "trufflehog binary is required (--require-trufflehog) but was not found on PATH or WSL."
            )
        return {
            "trufflehog_requested": True,
            "trufflehog_available": False,
            "trufflehog_bin": None,
            "trufflehog_version": None,
            "trufflehog_status": "skipped_not_installed",
            "trufflehog_returncode": None,
            "trufflehog_exclude_detectors": list(norm_excluded),
            "trufflehog_only_verified": bool(only_verified),
        }

    scan_target = (
        _win_to_wsl_path(target_dir, distro=resolved.get("distro")) if resolved["kind"] == "wsl" else str(target_dir)
    )
    th_cmd = [
        *resolved["cmd_prefix"],
        "filesystem",
        "--json",
        "--no-update",
        "--only-verified" if only_verified else "--no-verification",
        "--fail",
    ]
    if norm_excluded:
        th_cmd.append(f"--exclude-detectors={','.join(norm_excluded)}")
    th_cmd.append(scan_target)
    try:
        proc = subprocess.run(
            th_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TRUFFLEHOG_SCAN_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SecretLeakError(
            f"trufflehog filesystem scan failed closed: timed out after {_TRUFFLEHOG_SCAN_TIMEOUT_SECONDS}s.",
            findings=[],
        ) from exc

    # Always parse JSON findings even when returncode == 0 (fail-closed!).
    findings = _parse_trufflehog_json_findings((proc.stdout or "").replace("\x00", ""))
    if findings:
        detectors = sorted({f["DetectorName"] for f in findings})
        raise SecretLeakError(
            f"trufflehog filesystem scan failed closed with returncode={proc.returncode} on staged trajectories "
            f"(findings={len(findings)}, detectors={detectors}).",
            findings=findings,
        )
    if proc.returncode == 183:
        raise SecretLeakError(
            "trufflehog filesystem scan failed closed with returncode=183 on staged trajectories "
            "(secret findings signaled; 0 structured JSON findings parsed).",
            findings=[],
        )
    if proc.returncode != 0:
        raw_err = (proc.stderr or "").replace("\x00", "").strip()
        safe_err = sanitize_text(raw_err, extra_literals=extra_literals) if raw_err else ""
        err_tail = re.sub(r"\s+", " ", safe_err)[-240:]
        raise SecretLeakError(
            f"trufflehog filesystem scan failed closed with tool error "
            f"(returncode={proc.returncode}, stderr_tail={err_tail!r}).",
            findings=[],
        )

    th_version = _probe_trufflehog_version(resolved)
    redacted_id = str(resolved.get("redacted_id") or _redacted_trufflehog_id(resolved["kind"], resolved.get("distro")))
    return {
        "trufflehog_requested": True,
        "trufflehog_available": True,
        "trufflehog_bin": redacted_id,
        "trufflehog_version": th_version,
        "trufflehog_status": "passed",
        "trufflehog_returncode": 0,
        "trufflehog_exclude_detectors": list(norm_excluded),
        "trufflehog_only_verified": bool(only_verified),
    }


EVENT_TYPES = frozenset({"CHECKPOINT", "ERROR_MESSAGE", "GENERIC", "PLANNER_RESPONSE", "SYSTEM_MESSAGE", "USER_INPUT"})
EVENT_STATUSES = frozenset({"DONE", "ERROR", "INVALID", "RUNNING"})


def _public_event(event: object, ordinal: int, *, require_metadata: bool = False) -> dict[str, int | str]:
    if not isinstance(event, dict):
        raise ValueError("Expected a source event object")
    event_type = event.get("type")
    status = event.get("status")
    if not isinstance(event_type, str) or event_type not in EVENT_TYPES:
        raise ValueError("Unrecognized source event type")
    if not isinstance(status, str) or status not in EVENT_STATUSES:
        raise ValueError("Unrecognized source event status")
    if set(event) == {"ordinal", "type", "status", "tool_call_count"}:
        call_count = event["tool_call_count"]
        if type(call_count) is not int or call_count < 0 or type(event["ordinal"]) is not int or event["ordinal"] != ordinal:
            raise ValueError("Invalid public event count or ordinal")
    else:
        if require_metadata:
            raise ValueError("Unexpected public event fields")
        calls = event.get("tool_calls", [])
        if not isinstance(calls, list):
            raise ValueError("Expected a source tool-call list")
        call_count = len(calls)
    return {"ordinal": ordinal, "type": event_type, "status": status, "tool_call_count": call_count}


def _write_public_session(source: BinaryIO, destination: Path) -> int:
    count = 0
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for raw_line in source:
            if not raw_line.strip():
                continue
            try:
                event = json.loads(raw_line)
            except ValueError:
                raise ValueError("Invalid JSON in source session") from None
            count += 1
            output.write(json.dumps(_public_event(event, count), separators=(",", ":")) + "\n")
    if count == 0:
        raise ValueError("Empty source session")
    return count


def _write_public_manifest(stage: Path, session_count: int, event_count: int) -> dict[str, int]:
    manifest = {"schema_version": 1, "session_count": session_count, "event_count": event_count}
    (stage / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8", newline="\n")
    return manifest


def _strip_tar_identity(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo:
    """Strip host UID/GID/username/mtime metadata for zero PII and byte-deterministic archives."""
    tarinfo.uid = 0
    tarinfo.gid = 0
    tarinfo.uname = ""
    tarinfo.gname = ""
    tarinfo.mtime = 0
    tarinfo.mode = 0o644
    return tarinfo


def _write_trajectory_tar(trajectories_dir: Path, tf: tarfile.TarFile) -> None:
    members = sorted(
        (p for p in trajectories_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(trajectories_dir).as_posix(),
    )
    for member in members:
        arcname = f"trajectories/{member.relative_to(trajectories_dir).as_posix()}"
        tf.add(member, arcname=arcname, recursive=False, filter=_strip_tar_identity)


def _write_deterministic_tar_gz(trajectories_dir: Path, output_tar: Path) -> str:
    """Pack `trajectories_dir` as deterministic `trajectories/...` (`gzip mtime=0`, per Python/zlib build)."""
    output_tar.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_tar.name}.tmp.", dir=str(output_tar.parent))
    tmp_tar = Path(tmp_name)
    try:
        with (
            os.fdopen(fd, "wb") as raw_fh,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=6, mtime=0) as gz_fh,
            tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as tf,
        ):
            _write_trajectory_tar(trajectories_dir, tf)
        os.replace(tmp_tar, output_tar)
    except BaseException:
        tmp_tar.unlink(missing_ok=True)
        raise
    return _sha256_file(output_tar)


def package_trajectories(
    inputs: Sequence[Path | str],
    output_tar: Path | str,
    *,
    run_trufflehog: bool = False,
    require_trufflehog: bool = False,
    trufflehog_bin: str | Path | None = None,
    trufflehog_exclude_detectors: Sequence[str] = (),
    trufflehog_only_verified: bool = False,
    extra_literals: Sequence[str] = (),
    dry_run: bool = False,
    private_redacted: bool = False,
) -> dict[str, Any]:
    """Export public event metadata, or explicitly request a private redacted transcript."""
    effective_run_th = bool(run_trufflehog or require_trufflehog)
    discovered = _discover_jsonl_inputs(inputs, extra_literals=extra_literals)
    out_tar_path = Path(output_tar)
    staging_root = Path(tempfile.mkdtemp(prefix="gemma_trace_traj_stage_"))

    try:
        trajectories_dir = staging_root / "trajectories"
        trajectories_dir.mkdir(parents=True, exist_ok=True)

        file_entries: list[dict[str, Any]] = []
        total_redactions_by_rule: dict[str, int] = {}
        total_lines = 0

        for ordinal, (label, src_path) in enumerate(discovered, 1):
            if not private_redacted:
                with src_path.open("rb") as source:
                    total_lines += _write_public_session(source, trajectories_dir / f"session-{ordinal:04d}.jsonl")
                continue
            dst_path = trajectories_dir / f"{label}.jsonl"
            stats = sanitize_jsonl_file(
                src_path,
                dst_path,
                verify_post_scan=True,
                extra_literals=extra_literals,
            )
            total_lines += int(stats["line_count"])
            for rule_name, rule_count in stats["redactions_by_rule"].items():
                total_redactions_by_rule[rule_name] = total_redactions_by_rule.get(rule_name, 0) + int(rule_count)
            file_entries.append(
                {
                    "session_label": label,
                    "archive_path": f"trajectories/{label}.jsonl",
                    "line_count": stats["line_count"],
                    "json_lines": stats["json_lines"],
                    "non_json_lines": stats["non_json_lines"],
                    "size_bytes": stats["size_bytes"],
                    "sha256": stats["sha256"],
                    "redactions_by_rule": stats["redactions_by_rule"],
                    "total_redactions": stats["total_redactions"],
                }
            )

        if effective_run_th:
            trufflehog_info = _run_optional_trufflehog(
                trajectories_dir,
                trufflehog_bin=trufflehog_bin,
                require_trufflehog=require_trufflehog,
                extra_literals=extra_literals,
                exclude_detectors=trufflehog_exclude_detectors,
                only_verified=trufflehog_only_verified,
            )
        else:
            # Never probe PATH/WSL or embed host binary state when trufflehog was not requested.
            trufflehog_info = {
                "trufflehog_requested": False,
                "trufflehog_available": None,
                "trufflehog_bin": None,
                "trufflehog_version": None,
                "trufflehog_status": "not_requested",
                "trufflehog_returncode": None,
            }

        manifest_path = trajectories_dir / "manifest.json"
        if private_redacted:
            manifest: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "file_count": len(file_entries),
                "total_lines": total_lines,
                "total_redactions": sum(total_redactions_by_rule.values()),
                "redactions_by_rule": dict(sorted(total_redactions_by_rule.items())),
                "post_redaction_secret_scan": "passed",
                **trufflehog_info,
                "files": file_entries,
            }

            manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
            scan_text_for_secrets(
                manifest_text,
                raise_on_finding=True,
                source="trajectories/manifest.json",
                extra_literals=extra_literals,
            )
            if _HOME_PATH_RE.search(manifest_text) is not None:
                raise SecretLeakError(
                    "Post-redaction PII audit failed on trajectories/manifest.json: local_home_path detected."
                )
            if _EMAIL_RE.search(manifest_text) is not None:
                raise SecretLeakError(
                    "Post-redaction PII audit failed on trajectories/manifest.json: email_address detected."
                )
            manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")
        else:
            manifest = _write_public_manifest(trajectories_dir, len(discovered), total_lines)

        tar_sha256: str | None = None
        tar_size_bytes: int | None = None
        if not dry_run:
            tar_sha256 = _write_deterministic_tar_gz(trajectories_dir, out_tar_path)
            tar_size_bytes = out_tar_path.stat().st_size

        return {
            **manifest,
            **trufflehog_info,
            "dry_run": bool(dry_run),
            "output_tar_name": out_tar_path.name,
            "output_tar_written": not dry_run,
            "output_tar_sha256": tar_sha256,
            "output_tar_size_bytes": tar_size_bytes,
            "manifest_sha256": _sha256_file(manifest_path),
        }
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for `sanitize_trajectories.py`."""
    parser = argparse.ArgumentParser(
        description="Package public event metadata, or explicitly produce a private redacted transcript."
    )
    parser.add_argument(
        "--private-redacted", action="store_true", help="Retain transcript content for private use."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more session directories or .jsonl trajectory files.",
    )
    parser.add_argument(
        "--output-tar",
        required=True,
        help="Destination path for the packaged trajectories.tar.gz archive.",
    )
    parser.add_argument(
        "--run-trufflehog",
        action="store_true",
        help="Run `trufflehog filesystem --json --fail` via PATH, --trufflehog-bin, or WSL fallback.",
    )
    parser.add_argument(
        "--require-trufflehog",
        action="store_true",
        help="Implies --run-trufflehog and fails closed if trufflehog cannot be resolved.",
    )
    parser.add_argument(
        "--trufflehog-bin",
        default=None,
        help="Explicit path to trufflehog executable (or 'wsl:<distro>:/path/to/trufflehog').",
    )
    parser.add_argument(
        "--trufflehog-exclude-detectors",
        action="append",
        default=[],
        help="Comma-separated or repeatable trufflehog detector names to exclude (e.g. Circle,Wit,Shortcut).",
    )
    parser.add_argument(
        "--trufflehog-only-verified",
        action="store_true",
        help="Pass --only-verified instead of --no-verification to trufflehog.",
    )
    parser.add_argument(
        "--extra-literal-redact",
        action="append",
        default=[],
        help="Repeatable literal string (e.g. bare OS username) to redact case-insensitively.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Sanitize and audit all inputs without writing --output-tar.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on clean pass or non-zero on failure."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report = package_trajectories(
            inputs=args.inputs,
            output_tar=args.output_tar,
            run_trufflehog=bool(args.run_trufflehog),
            require_trufflehog=bool(args.require_trufflehog),
            trufflehog_bin=args.trufflehog_bin,
            trufflehog_exclude_detectors=tuple(args.trufflehog_exclude_detectors or ()),
            trufflehog_only_verified=bool(args.trufflehog_only_verified),
            extra_literals=tuple(args.extra_literal_redact or ()),
            dry_run=bool(args.dry_run),
            private_redacted=bool(args.private_redacted),
        )
    except Exception as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
