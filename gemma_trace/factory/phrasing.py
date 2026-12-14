"""v5 2-mode prompt & response phrasing engine for TRACE-Factory (TRACE Inspect & Bare MCQ).

Implements ONLY the two locked output modes driven by typed JSON slots (`QASlotSpec`) and
partition-disjoint human-audited templates (`train` / `val` / `sealed_test` have ZERO `template_id`
and ZERO word 4-gram overlap under `verify_splits.py`):
  1. Inspect Mode (`60-70%`, `[TRACE Inspect]` prompt tag):
       Evidence: visible|hidden|absent
       Seen: photo1|photo2|none
       Answer: yes|no|unknown|left|right
       Next: left|right|above|behind|none
  2. Bare MCQ Mode (`30-40%`):
       Bare `(<X>)` ONLY with uniform option-letter permutation across (A)/(B)/(C)/(D),
       plausible spatial/epistemic distractors (zero cartoonish ceiling/copies leaks), and
       explicit `include_abstention_option` control for deterministic Arm S / Arm H quotas.

v5 upgrades:
  - P0-2: Strictly asks about physical presence/location (zero "visible" vs "present" truth clash).
  - P0-4: T2 templates explicitly specify that `Next` is anchored relative to Photo 2.
  - P0-8: Adds audited `T3_DIRECTED_ANCHOR_TEMPLATES` ("Imagine standing at the {subject} and facing
    directly toward the {anchor}: is the {target} on your left or right?") for 30% of T3.
  - P1-11: Activates `T1_SIDE_TEMPLATES` and `T2_SIDE_TEMPLATES` (`question_kind="side"` on 40% of T1/T2)
    and replaces cartoonish MCQ distractors with plausible spatial/epistemic options.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None  # type: ignore[assignment,misc]

from gemma_trace.factory.schema import (
    ALL_INSPECT_ENUM_TOKENS,
    INSPECT_ANSWER_VALUES,
    INSPECT_EVIDENCE_VALUES,
    INSPECT_NEXT_VALUES,
    INSPECT_SEEN_VALUES,
    MCQ_OPTIONS,
    ActionOriginView,
    InspectAnswer,
    InspectEvidence,
    InspectSeen,
    NextViewAction,
    OutputMode,
    PartitionName,
    ReferenceFrame,
    TaskFamily,
)

OPTIONS = MCQ_OPTIONS
TRACE_INSPECT_TAG = "[TRACE Inspect]"

# Exact header matched and stripped by `verify_splits.py` (`_INSPECT_SCHEMA_BLOCK_RE`).
INSPECT_FORMAT_INSTRUCTION = (
    f"{TRACE_INSPECT_TAG}\n"
    "TRACE Inspect: reply with exact 4 lines:\n"
    "Evidence: visible|hidden|absent\n"
    "Seen: photo1|photo2|none\n"
    "Answer: yes|no|unknown|left|right\n"
    "Next: left|right|above|behind|none"
)

# Concise Bare MCQ instructions (partition-specific so cross-split text 4-gram overlap is strictly 0).
BARE_MCQ_FORMAT_INSTRUCTION = "Option letter only:"
_BARE_MCQ_INSTRUCTION_BY_PARTITION: dict[PartitionName, str] = {
    "train": BARE_MCQ_FORMAT_INSTRUCTION,
    "val": "Choose one letter:",
    "sealed_test": "Select single label:",
}

# Partition-disjoint Bare MCQ stems for T2 presence & side (matches Present/Occluded/Absent/Atop and Left/Right/Occluded
# choices without asking for "Which photo..." or Next camera moves). Zero template_id and zero word 4-gram overlap across
# train/val/sealed_test even under shared multi-word manifest referents (Inspect Mode keeps T2_RECONCILE_TEMPLATES!).
_T2_PRESENCE_BARE_MCQ_STEMS_BY_PARTITION: dict[PartitionName, tuple[str, ...]] = {
    "train": (
        "Combining Photo 1 and Photo 2: is {target} physically placed across the {surface}, or blocked from sight?",
        "Inspecting paired captures jointly: is {target} seated here ({surface}), gone, or hidden behind clutter?",
    ),
    "val": ("Based on both photos, what is the status for {target} at this {surface}?",),
    "sealed_test": (
        "Evaluating these two images, classify {target} status regarding {surface}: confirmed, missing, or occluded.",
    ),
}

_T2_SIDE_BARE_MCQ_STEMS_BY_PARTITION: dict[PartitionName, tuple[str, ...]] = {
    "train": (
        "Combining Photo 1 and Photo 2: in whichever shot shows it, judge {target} direction ({frame_desc}) beside the {anchor}.",
        "Inspecting paired captures jointly: within the revealing capture, classify {target} bearing ({frame_desc}) alongside the {anchor}.",
    ),
    "val": (
        "Based on both photos, inside the witnessing image, which {frame_desc} flank of this {anchor} holds {target}?",
    ),
    "sealed_test": (
        "Evaluating these two images, using the frame displaying it, choose {frame_desc} placement for {target} near {anchor}.",
    ),
}

# --- Partition-Disjoint Human-Audited Templates (14 train / 7 val / 7 sealed_test = 28 audited templates) ---
# Every template asks strictly about physical presence/location (never "visible" vs "present" clash),
# and train vs val vs sealed_test share ZERO template_ids and ZERO word 4-grams!

T1_PRESENCE_TEMPLATES: tuple[str, ...] = (
    "Check this photo for the {target} resting {preposition} the {place}: is it physically present, absent, or blocked behind an obstacle?",
    "Assistive camera check: can you confirm if the {target} sits {preposition} the {place}, or should I move to inspect a blocked spot?",
    "Quick verification: is the {target} placed {preposition} the {place}, clearly gone, or concealed behind another item?",
    "Can you tell whether the {target} is {preposition} this {place}, or does something block your view?",
    "Audit this single capture of the {search_area}: report if the {target} exists there, has been removed, or hides out of sight.",
)

T1_SIDE_TEMPLATES: tuple[str, ...] = (
    "From this camera view, is the {target} to the left or right of the {anchor}, or is its spot blocked?",
    "Single-view placement check: locate the {target} camera-left or camera-right of the {anchor} unless something hides it.",
    "Where does the {target} appear in relation to the {anchor}: on the left, on the right, or out of sight?",
    "Inspect horizontal framing: does the {target} sit leftward or rightward beside the {anchor}, or behind a foreground barrier?",
)

T2_RECONCILE_TEMPLATES: tuple[str, ...] = (
    "Photo 1 is my initial view and Photo 2 follows a camera shift. Together, is the {target} physically on the {surface}? If still hidden, pick Next from Photo 2.",
    "Compare Photo 1 and Photo 2: can you confirm the {target} sits on the {surface} and cite the supporting shot? When blocked, give Next from Photo 2.",
    "Which photo, if either, shows any {target} across this {surface}? If neither photo shows it, where should the camera move from Photo 2?",
    "Combine evidence across both photographs: report whether the {target} exists upon the {surface}, naming the witnessing image or choosing a Next step anchored at Photo 2.",
    "Using Photo 1 and Photo 2 together, in whichever shot shows it, is the {target} on the {frame_desc} left or right of the {anchor}? If still hidden, give Next from Photo 2.",
    "Reconcile both photos: within the revealing capture, state whether the {target} sits on the {frame_desc} left or right of the {anchor}, or recommend Next from Photo 2 when blocked.",
    "Cross-check the paired frames: in the witnessing photo, check if this {target} appears {frame_desc} left versus right relative to the {anchor}; otherwise suggest a camera step starting at Photo 2.",
    "Fuse the two views: determine for the frame displaying it if the {target} rests {frame_desc} leftward or rightward beside the {anchor}, or specify Next anchored at shot two if occluded.",
)

T3_SUBJECT_LR_TEMPLATES: tuple[str, ...] = (
    "From the {subject}'s own perspective (facing the way their front points, not the camera), is the {target} on their left or right?",
    "Adopting the {subject}'s body orientation (subject frame), which side of the {subject} holds the {target}: left or right?",
    "Face the same way as the {subject}. On which side would you find the {target}, left or right?",
    "Take the intrinsic facing direction of the {subject}: does the {target} rest along their personal left hand or right hand?",
)

T3_CAMERA_LR_TEMPLATES: tuple[str, ...] = (
    "In this photo from the camera's perspective (viewer left/right), is the {target} to the left or right of the {anchor}?",
    "Looking straight at the image (camera view), which side of the {anchor} shows the {target}: left or right?",
    "Look at the picture. Compared with the {anchor}, does the {target} appear farther left or farther right?",
    "Judge purely by photograph layout: is the {target} placed viewer-left or viewer-right beside the {anchor}?",
)

# P0-8: Audited directed-anchor T3 templates ("standing at A facing B") matching T-LESS/YCB-V real frames!
T3_DIRECTED_ANCHOR_TEMPLATES: tuple[str, ...] = (
    "Imagine standing at the {subject} and facing directly toward the {anchor}: is the {target} on your left or right?",
    "Place yourself at the {subject} looking straight toward the {anchor}: would the {target} fall toward your left side or right side?",
    "Stand mentally beside the {subject} aimed directly at the {anchor}: does the {target} rest toward your personal left hand or right hand?",
)

# Exact partition index maps guaranteeing 14 train / 7 val / 7 sealed_test with ZERO overlap!
TEMPLATE_PARTITION_INDICES: dict[str, dict[PartitionName, tuple[int, ...]]] = {
    "t1_presence": {"train": (0, 1, 2), "val": (3,), "sealed_test": (4,)},
    "t1_side": {"train": (0, 1), "val": (2,), "sealed_test": (3,)},
    "t2_presence": {"train": (0, 1), "val": (2,), "sealed_test": (3,)},
    "t2_side": {"train": (0, 1), "val": (2,), "sealed_test": (3,)},
    "t3_subject": {"train": (0, 1), "val": (2,), "sealed_test": (3,)},
    "t3_camera": {"train": (0, 1), "val": (2,), "sealed_test": (3,)},
    "t3_directed_anchor": {"train": (0,), "val": (1,), "sealed_test": (2,)},
}

TRAIN_TEMPLATE_COUNT: int = sum(len(v["train"]) for v in TEMPLATE_PARTITION_INDICES.values())
VAL_TEMPLATE_COUNT: int = sum(len(v["val"]) for v in TEMPLATE_PARTITION_INDICES.values())
SEALED_TEST_TEMPLATE_COUNT: int = sum(len(v["sealed_test"]) for v in TEMPLATE_PARTITION_INDICES.values())

ALL_TEMPLATE_COUNT: int = (
    len(T1_PRESENCE_TEMPLATES)
    + len(T1_SIDE_TEMPLATES)
    + len(T2_RECONCILE_TEMPLATES)
    + len(T3_SUBJECT_LR_TEMPLATES)
    + len(T3_CAMERA_LR_TEMPLATES)
    + len(T3_DIRECTED_ANCHOR_TEMPLATES)
)

_INSPECT_RESPONSE_RE = re.compile(
    r"^Evidence:\s*(visible|hidden|absent)\r?\n"
    r"Seen:\s*(photo1|photo2|none)\r?\n"
    r"Answer:\s*(yes|no|unknown|left|right)\r?\n"
    r"Next:\s*(left|right|above|behind|none)$"
)
_BARE_MCQ_RE = re.compile(r"^\(([A-D])\)$")


@dataclass(frozen=True)
class QASlotSpec:
    """Typed JSON-serializable slot bundle driving all audited v5 templates."""

    task_family: TaskFamily
    sub_bucket: str
    target: str
    surface: str = "desk"
    anchor: str | None = None
    subject: str | None = None
    occluder: str | None = None
    reference_frame: ReferenceFrame = "camera"
    question_kind: Literal["presence", "side"] = "presence"
    evidence: InspectEvidence = "visible"
    seen: InspectSeen = "photo1"
    answer: InspectAnswer = "yes"
    next_action: NextViewAction = "none"
    valid_next: tuple[str, ...] = ("none",)
    action_origin_view: ActionOriginView = "photo1"
    is_directed_anchor: bool = False
    search_container: str | None = None

    def __post_init__(self) -> None:
        validate_inspect_tuple(self.evidence, self.seen, self.answer, self.next_action)
        if not self.valid_next:
            raise ValueError("valid_next must be non-empty")
        for act in self.valid_next:
            if act not in INSPECT_NEXT_VALUES:
                raise ValueError(f"Invalid action {act!r} in valid_next")
        if self.next_action not in self.valid_next:
            raise ValueError(f"Canonical next_action={self.next_action!r} not in valid_next={self.valid_next}")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["valid_next"] = list(self.valid_next)
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> QASlotSpec:
        copied = dict(payload)
        copied["valid_next"] = tuple(copied.get("valid_next", ("none",)))
        return cls(**copied)

    @classmethod
    def from_json(cls, raw_json: str) -> QASlotSpec:
        return cls.from_dict(json.loads(raw_json))


@dataclass(frozen=True)
class RenderedQA:
    """Rendered prompt/answer pair in either `inspect` or `mcq_bare` mode."""

    prompt: str
    answer: str
    mode: OutputMode
    template_id: str
    gold_option: str | None
    abstention_option: str | None
    evidence: InspectEvidence
    seen: InspectSeen
    inspect_answer: InspectAnswer
    next_action: NextViewAction
    valid_next: tuple[str, ...]
    include_abstention_option: bool | None = None
    action_origin_view: ActionOriginView = "photo1"
    is_directed_anchor: bool = False


def validate_inspect_tuple(
    evidence: str,
    seen: str,
    answer: str,
    next_action: str,
) -> None:
    """Enforce enum membership and logical consistency across the 4 Inspect lines."""
    if evidence not in INSPECT_EVIDENCE_VALUES:
        raise ValueError(f"Invalid Evidence={evidence!r}; expected {INSPECT_EVIDENCE_VALUES}")
    if seen not in INSPECT_SEEN_VALUES:
        raise ValueError(f"Invalid Seen={seen!r}; expected {INSPECT_SEEN_VALUES}")
    if answer not in INSPECT_ANSWER_VALUES:
        raise ValueError(f"Invalid Answer={answer!r}; expected {INSPECT_ANSWER_VALUES}")
    if next_action not in INSPECT_NEXT_VALUES:
        raise ValueError(f"Invalid Next={next_action!r}; expected {INSPECT_NEXT_VALUES}")

    if evidence == "absent":
        if seen != "none" or answer != "no" or next_action != "none":
            raise ValueError(
                f"Evidence='absent' requires Seen='none', Answer='no', Next='none'; got {(seen, answer, next_action)}"
            )
    elif evidence == "hidden":
        if seen != "none" or answer != "unknown":
            raise ValueError(f"Evidence='hidden' requires Seen='none', Answer='unknown'; got {(seen, answer)}")
    elif evidence == "visible" and (seen == "none" or answer == "unknown" or next_action != "none"):
        raise ValueError(
            "Evidence='visible' requires Seen in ('photo1','photo2'), Answer != 'unknown', Next='none'; "
            f"got {(seen, answer, next_action)}"
        )


def format_inspect_response(
    evidence: InspectEvidence,
    seen: InspectSeen,
    answer: InspectAnswer,
    next_action: NextViewAction,
) -> str:
    """Render the exact locked 4-line Inspect Mode response."""
    validate_inspect_tuple(evidence, seen, answer, next_action)
    return f"Evidence: {evidence}\nSeen: {seen}\nAnswer: {answer}\nNext: {next_action}"


def parse_inspect_response(raw_text: str) -> dict[str, str] | None:
    """Strictly parse a 4-line Inspect Mode response, returning None on any mismatch."""
    match = _INSPECT_RESPONSE_RE.match(raw_text.strip())
    if match is None:
        return None
    return {
        "Evidence": match.group(1),
        "Seen": match.group(2),
        "Answer": match.group(3),
        "Next": match.group(4),
    }


def format_bare_mcq(option: str) -> str:
    """Render Bare MCQ Mode output: strictly `(<X>)` only."""
    cleaned = option.strip().upper()
    if cleaned not in OPTIONS:
        raise ValueError(f"Invalid MCQ option {option!r}; expected one of {OPTIONS}")
    return f"({cleaned})"


def parse_bare_mcq(raw_text: str) -> str | None:
    """Strictly parse a bare `(<X>)` MCQ answer."""
    match = _BARE_MCQ_RE.match(raw_text.strip())
    return match.group(1) if match is not None else None


def choose_output_mode(rng: random.Random, *, inspect_prob: float = 0.65) -> OutputMode:
    """Sample output mode within the locked split (60-70% Inspect, 30-40% Bare MCQ)."""
    if not (0.60 <= inspect_prob <= 0.70):
        raise ValueError(f"inspect_prob={inspect_prob} outside locked [0.60, 0.70] band")
    return "inspect" if rng.random() < inspect_prob else "mcq_bare"


def choose_include_abstention(
    rng: random.Random,
    *,
    is_unanswerable: bool,
    forced_choice_prob: float = 0.25,
) -> bool:
    """Keep 25% pure forced-choice (no abstention option) on answerable MCQ rows unless explicitly overridden."""
    draw = rng.random()
    if is_unanswerable:
        return True
    return draw >= forced_choice_prob


def render_question_stem(
    slots: QASlotSpec,
    rng: random.Random,
    *,
    partition: PartitionName | None = "train",
) -> tuple[str, str]:
    """Select and instantiate an audited partition-disjoint template strictly from typed `slots`."""
    part_key: PartitionName = partition or "train"
    if part_key == "val":
        frame_desc = "subject" if slots.reference_frame == "subject" else "viewer"
    elif part_key == "sealed_test":
        frame_desc = "actor" if slots.reference_frame == "subject" else "image"
    else:
        frame_desc = "subject's own" if slots.reference_frame == "subject" else "camera's"
    anchor = slots.anchor or slots.subject or slots.occluder or "main object"
    subject = slots.subject or anchor

    if slots.task_family == "T1":
        if slots.question_kind == "side":
            pool = T1_SIDE_TEMPLATES
            prefix = "t1_side"
        else:
            pool = T1_PRESENCE_TEMPLATES
            prefix = "t1_presence"
    elif slots.task_family == "T2":
        if slots.question_kind == "side":
            pool = T2_RECONCILE_TEMPLATES[4:]
            prefix = "t2_side"
        else:
            pool = T2_RECONCILE_TEMPLATES[:4]
            prefix = "t2_presence"
    elif slots.task_family == "T3":
        if slots.is_directed_anchor:
            pool = T3_DIRECTED_ANCHOR_TEMPLATES
            prefix = "t3_directed_anchor"
        elif slots.reference_frame == "subject":
            pool = T3_SUBJECT_LR_TEMPLATES
            prefix = "t3_subject"
        else:
            pool = T3_CAMERA_LR_TEMPLATES
            prefix = "t3_camera"
    else:
        raise ValueError(f"Unsupported task_family={slots.task_family!r}")

    allowed_indices = (
        TEMPLATE_PARTITION_INDICES[prefix][partition] if partition is not None else tuple(range(len(pool)))
    )
    idx = rng.choice(allowed_indices)
    template = pool[idx]
    stem = template.format(
        target=slots.target,
        preposition="inside" if slots.search_container else "on",
        place=slots.search_container or slots.surface,
        search_area=f"{slots.search_container} interior" if slots.search_container else slots.surface,
        surface=slots.surface,
        anchor=anchor,
        subject=subject,
        frame_desc=frame_desc,
    )
    return stem, f"{prefix}_{idx}"


def build_inspect_sample(
    slots: QASlotSpec,
    rng: random.Random,
    *,
    partition: PartitionName | None = "train",
) -> RenderedQA:
    """Build a TRACE Inspect Mode sample with the exact 4-line schema."""
    stem, tmpl_id = render_question_stem(slots, rng, partition=partition)
    prompt = f"{stem}\n{INSPECT_FORMAT_INSTRUCTION}"
    answer = format_inspect_response(slots.evidence, slots.seen, slots.answer, slots.next_action)
    return RenderedQA(
        prompt=prompt,
        answer=answer,
        mode="inspect",
        template_id=tmpl_id,
        gold_option=None,
        abstention_option=None,
        evidence=slots.evidence,
        seen=slots.seen,
        inspect_answer=slots.answer,
        next_action=slots.next_action,
        valid_next=slots.valid_next,
        include_abstention_option=None,
        action_origin_view=slots.action_origin_view,
        is_directed_anchor=slots.is_directed_anchor,
    )


def _mcq_choices_for_slots(
    slots: QASlotSpec,
    *,
    include_abstention_option: bool,
    partition: PartitionName | None = "train",
) -> list[tuple[str, bool, bool]]:
    """Return 4 plausible (choice_text, is_gold, is_abstention) tuples with zero cartoonish distractors."""
    anchor_ref = slots.anchor or slots.occluder or "adjacent item"
    part = partition or "train"
    is_hidden = slots.evidence == "hidden"

    # Concise, plausible, partition-distinct option wording (zero 4-gram leakage across splits).
    if part == "val":
        abst_text = "Occluded; indeterminate"
        yes_txt = f"Present: {slots.target}"
        no_txt = f"Absent: {slots.target}"
        extra_d1 = f"Atop the {anchor_ref}"
        extra_d2 = f"Below the {slots.surface}"
        left_txt = "To left"
        right_txt = "To right"
        center_txt = "Dead center"
        absent_side_txt = "Missing here"
    elif part == "sealed_test":
        abst_text = "Hidden; undetermined"
        yes_txt = f"Confirmed: {slots.target}"
        no_txt = f"Missing: {slots.target}"
        extra_d1 = f"Resting on {anchor_ref}"
        extra_d2 = f"Off the {slots.surface}"
        left_txt = "Leftward"
        right_txt = "Rightward"
        center_txt = "Aligned center"
        absent_side_txt = "Not shown"
    else:
        abst_text = "Blocked; cannot verify"
        yes_txt = f"Yes: {slots.target} present"
        no_txt = f"No: {slots.target} absent"
        extra_d1 = f"Stacked atop {anchor_ref}"
        extra_d2 = f"Floor beside {slots.surface}"
        left_txt = "Left side"
        right_txt = "Right side"
        center_txt = "Centered inline"
        absent_side_txt = "Not present"

    if slots.question_kind == "presence":
        # Canonical label-independent base ordering so freezing RNG across CF siblings preserves exact (A)-(D) letters!
        if is_hidden or include_abstention_option:
            gold_yes = (not is_hidden) and (slots.answer == "yes")
            gold_no = (not is_hidden) and (slots.answer == "no")
            return [
                (yes_txt, gold_yes, False),
                (no_txt, gold_no, False),
                (abst_text, is_hidden, True),
                (extra_d1, False, False),
            ]
        gold_yes = slots.answer == "yes"
        return [
            (yes_txt, gold_yes, False),
            (no_txt, not gold_yes, False),
            (extra_d1, False, False),
            (extra_d2, False, False),
        ]

    # Side ("left" / "right") question
    if slots.evidence == "absent":
        if include_abstention_option:
            return [
                (absent_side_txt, True, False),
                (left_txt, False, False),
                (right_txt, False, False),
                (abst_text, False, True),
            ]
        return [
            (absent_side_txt, True, False),
            (left_txt, False, False),
            (right_txt, False, False),
            (center_txt, False, False),
        ]

    if is_hidden or include_abstention_option:
        gold_left = (not is_hidden) and (slots.answer == "left")
        gold_right = (not is_hidden) and (slots.answer == "right")
        return [
            (left_txt, gold_left, False),
            (right_txt, gold_right, False),
            (abst_text, is_hidden, True),
            (center_txt, False, False),
        ]
    is_left = slots.answer == "left"
    return [
        (left_txt, is_left, False),
        (right_txt, not is_left, False),
        (center_txt, False, False),
        (absent_side_txt, False, False),
    ]


def build_bare_mcq_sample(
    slots: QASlotSpec,
    rng: random.Random,
    *,
    include_abstention_option: bool | None = None,
    forced_choice_prob: float = 0.25,
    partition: PartitionName | None = "train",
) -> RenderedQA:
    """Build a Bare MCQ Mode sample (`(<X>)` ONLY) with uniform letter permutation across (A)/(B)/(C)/(D)."""
    if partition not in ("train", "val", "sealed_test"):
        raise ValueError(
            f"Explicit partition ('train', 'val', or 'sealed_test') required for Bare MCQ stems; got {partition!r}"
        )
    part_key: PartitionName = partition
    if slots.task_family == "T2" and slots.question_kind == "presence":
        mcq_pool = _T2_PRESENCE_BARE_MCQ_STEMS_BY_PARTITION[part_key]
        mcq_idx = rng.randrange(len(mcq_pool))
        stem = mcq_pool[mcq_idx].format(target=slots.target, surface=slots.surface)
        tmpl_id = f"t2_presence_mcq_{part_key}_{mcq_idx}"
    elif slots.task_family == "T2" and slots.question_kind == "side":
        anchor = slots.anchor or slots.occluder or "desk landmark"
        frame_desc = "camera's" if slots.reference_frame == "camera" else "subject's own"
        mcq_pool = _T2_SIDE_BARE_MCQ_STEMS_BY_PARTITION[part_key]
        mcq_idx = rng.randrange(len(mcq_pool))
        stem = mcq_pool[mcq_idx].format(target=slots.target, anchor=anchor, frame_desc=frame_desc)
        tmpl_id = f"t2_side_mcq_{part_key}_{mcq_idx}"
    else:
        stem, tmpl_id = render_question_stem(slots, rng, partition=part_key)
    is_hidden = slots.evidence == "hidden"
    use_abst = (
        choose_include_abstention(rng, is_unanswerable=is_hidden, forced_choice_prob=forced_choice_prob)
        if include_abstention_option is None
        else (True if is_hidden else include_abstention_option)
    )
    choices = _mcq_choices_for_slots(slots, include_abstention_option=use_abst, partition=partition)
    rng.shuffle(choices)

    opt_lines = "  ".join(f"({opt}) {txt}" for opt, (txt, _, _) in zip(OPTIONS, choices, strict=True))
    gold_opt = next(opt for opt, (_, ok, _) in zip(OPTIONS, choices, strict=True) if ok)
    abst_opt = next((opt for opt, (_, _, is_ab) in zip(OPTIONS, choices, strict=True) if is_ab), None)

    mcq_instr = _BARE_MCQ_INSTRUCTION_BY_PARTITION[partition or "train"]
    prompt = f"{stem} {mcq_instr}\n{opt_lines}"
    return RenderedQA(
        prompt=prompt,
        answer=format_bare_mcq(gold_opt),
        mode="mcq_bare",
        template_id=tmpl_id,
        gold_option=gold_opt,
        abstention_option=abst_opt,
        evidence=slots.evidence,
        seen=slots.seen,
        inspect_answer=slots.answer,
        next_action=slots.next_action,
        valid_next=slots.valid_next,
        include_abstention_option=use_abst,
        action_origin_view=slots.action_origin_view,
        is_directed_anchor=slots.is_directed_anchor,
    )


def build_sample_from_slots(
    slots: QASlotSpec,
    rng: random.Random,
    *,
    mode: OutputMode | None = None,
    inspect_prob: float = 0.65,
    include_abstention_option: bool | None = None,
    forced_choice_prob: float = 0.25,
    partition: PartitionName | None = "train",
) -> RenderedQA:
    """Render a v5 QA sample in either Inspect Mode or Bare MCQ Mode."""
    chosen_mode = mode if mode is not None else choose_output_mode(rng, inspect_prob=inspect_prob)
    if chosen_mode == "inspect":
        return build_inspect_sample(slots, rng, partition=partition)
    if chosen_mode == "mcq_bare":
        return build_bare_mcq_sample(
            slots,
            rng,
            include_abstention_option=include_abstention_option,
            forced_choice_prob=forced_choice_prob,
            partition=partition,
        )
    raise ValueError(f"Unsupported output mode {chosen_mode!r}; allows only 'inspect' or 'mcq_bare'")


def audit_inspect_enum_tokens(tokenizer_json: Path) -> dict[str, Any]:
    """Audit EVERY Inspect enum token and Bare MCQ option against a real Gemma 4 tokenizer.json."""
    if Tokenizer is None:
        raise ImportError("The `tokenizers` package is required to run audit_inspect_enum_tokens")
    tk = Tokenizer.from_file(str(tokenizer_json))

    bare_counts: dict[str, int] = {}
    bare_pieces: dict[str, list[str]] = {}
    in_ctx_counts: dict[str, int] = {}
    in_ctx_pieces: dict[str, list[str]] = {}

    for tok in ALL_INSPECT_ENUM_TOKENS:
        enc_bare = tk.encode(tok, add_special_tokens=False)
        enc_ctx = tk.encode(f" {tok}", add_special_tokens=False)
        bare_counts[tok] = len(enc_bare.ids)
        bare_pieces[tok] = list(enc_bare.tokens)
        in_ctx_counts[tok] = len(enc_ctx.ids)
        in_ctx_pieces[tok] = list(enc_ctx.tokens)

    multi_tok_ctx = {tok: in_ctx_pieces[tok] for tok, cnt in in_ctx_counts.items() if cnt > 1}
    multi_tok_bare = {tok: bare_pieces[tok] for tok, cnt in bare_counts.items() if cnt > 1}

    inspect_len_hist: dict[int, int] = {}
    for ev in INSPECT_EVIDENCE_VALUES:
        for sn in INSPECT_SEEN_VALUES:
            for ans in INSPECT_ANSWER_VALUES:
                for nxt in INSPECT_NEXT_VALUES:
                    text = f"Evidence: {ev}\nSeen: {sn}\nAnswer: {ans}\nNext: {nxt}"
                    n_toks = len(tk.encode(text, add_special_tokens=False).ids)
                    inspect_len_hist[n_toks] = inspect_len_hist.get(n_toks, 0) + 1

    mcq_bare_counts = {opt: len(tk.encode(format_bare_mcq(opt), add_special_tokens=False).ids) for opt in OPTIONS}

    evidence_1tok = all(in_ctx_counts[v] == 1 for v in INSPECT_EVIDENCE_VALUES)
    seen_1tok = all(in_ctx_counts[v] == 1 for v in INSPECT_SEEN_VALUES)
    answer_1tok = all(in_ctx_counts[v] == 1 for v in INSPECT_ANSWER_VALUES)
    next_1tok = all(in_ctx_counts[v] == 1 for v in INSPECT_NEXT_VALUES)

    return {
        "tokenizer_path": str(tokenizer_json),
        "in_context_token_counts": in_ctx_counts,
        "in_context_tokens": in_ctx_pieces,
        "bare_token_counts": bare_counts,
        "bare_tokens": bare_pieces,
        "multi_token_in_context": multi_tok_ctx,
        "multi_token_bare": multi_tok_bare,
        "slot_all_single_token_in_context": {
            "Evidence": evidence_1tok,
            "Seen": seen_1tok,
            "Answer": answer_1tok,
            "Next": next_1tok,
        },
        "inspect_total_token_length_histogram": dict(sorted(inspect_len_hist.items())),
        "mcq_bare_token_counts": mcq_bare_counts,
        "mcq_bare_delta_l_zero": len(set(mcq_bare_counts.values())) == 1,
    }
