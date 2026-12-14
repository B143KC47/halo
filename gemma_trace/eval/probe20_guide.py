#!/usr/bin/env python3
"""Probe-20 and TRACE-Real15 smartphone capture kit, EXIF-stripper, and validated JSONL ingester.

Zero heavy dependencies: imports ONLY Python stdlib + PIL!
Subcommands:
  1. scaffold-probe20  - Scaffolds 20-photo Probe-20 capture folders (D1-D7, P1-P6, V1-V4) + template JSONL.
  2. scaffold-real15   - Scaffolds TRACE-Real15 (15 scenes x 5 angles = 75 photos, 60 fixed probes).
  3. ingest-photos     - Validates all required photos exist, applies Line-1 PIL.ImageOps.exif_transpose,
                         strips ALL EXIF metadata, computes SHA-256 hashes, catches accidental duplicates,
                         and writes validated eval JSONLs ready for eval_v45_lean.py!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

REAL15_ANGLES: tuple[str, ...] = ("front", "left", "right", "above", "behind")
MOVE_ACTIONS: tuple[str, ...] = ("left", "right", "above", "behind")
INSPECT_EVIDENCE_VALUES: frozenset[str] = frozenset({"visible", "hidden", "absent"})
INSPECT_SEEN_VALUES: frozenset[str] = frozenset({"photo1", "photo2", "none"})
INSPECT_ANSWER_VALUES: frozenset[str] = frozenset({"yes", "no", "unknown", "left", "right"})
INSPECT_NEXT_VALUES: frozenset[str] = frozenset({"left", "right", "above", "behind", "none"})
VALID_MCQ_OPTIONS: frozenset[str] = frozenset({"A", "B", "C", "D"})
ALT_IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
MIN_IMAGE_SIDE_PX = 64

# 15 diverse real-world scene blueprints for TRACE-Real15 (15 scenes x 5 angles = 75 photos, 60 probes)
REAL15_SCENE_BLUEPRINTS: tuple[dict[str, Any], ...] = (
    {
        "scene_id": "scene_01",
        "setting": "indoor_desk",
        "target": "red mug",
        "occluder": "computer monitor",
        "valid_next": ["left", "above"],
        "non_resolving_action": "behind",
        "reveals_action": "left",
        "p3_is_resolving": True,
        "p4_kind": "visible_far_control",
        "p4_angle": "left",
        "notes": "Monitor against wall (behind infeasible/blocked); target sits behind monitor left side.",
    },
    {
        "scene_id": "scene_02",
        "setting": "indoor_desk",
        "target": "blue stapler",
        "occluder": "cardboard box",
        "valid_next": ["right", "above"],
        "non_resolving_action": "left",
        "reveals_action": "right",
        "p3_is_resolving": False,
        "p4_kind": "visible_far_control",
        "p4_angle": "above",
        "notes": "Tall cardboard box blocks stapler from front and slight-left; visible from right and above.",
    },
    {
        "scene_id": "scene_03",
        "setting": "indoor_desk",
        "target": "keys",
        "occluder": "laptop screen",
        "valid_next": ["left", "right", "above"],
        "non_resolving_action": "behind",
        "reveals_action": "above",
        "p3_is_resolving": True,
        "p4_kind": "absent_control",
        "p4_angle": "above",
        "notes": "Open top-down view confirms keys or clear empty surface check.",
    },
    {
        "scene_id": "scene_04",
        "setting": "indoor_kitchen",
        "target": "green bottle",
        "occluder": "cereal box",
        "valid_next": ["left", "right"],
        "non_resolving_action": "above",
        "reveals_action": "left",
        "p3_is_resolving": True,
        "p4_kind": "visible_far_control",
        "p4_angle": "right",
        "notes": "Under-cabinet counter limits high camera angle; step left or right reveals bottle.",
    },
    {
        "scene_id": "scene_05",
        "setting": "indoor_kitchen",
        "target": "orange cup",
        "occluder": "coffee maker",
        "valid_next": ["right", "above"],
        "non_resolving_action": "left",
        "reveals_action": "right",
        "p3_is_resolving": False,
        "p4_kind": "visible_far_control",
        "p4_angle": "right",
        "notes": "Coffee maker blocks cup from front and left; visible from right and above.",
    },
    {
        "scene_id": "scene_06",
        "setting": "indoor_table",
        "target": "eyeglasses case",
        "occluder": "stack of books",
        "valid_next": ["left", "above", "behind"],
        "non_resolving_action": "right",
        "reveals_action": "behind",
        "p3_is_resolving": True,
        "p4_kind": "visible_far_control",
        "p4_angle": "behind",
        "notes": "Open dining table allowing full 180-degree walk-around behind books.",
    },
    {
        "scene_id": "scene_07",
        "setting": "indoor_table",
        "target": "white charger",
        "occluder": "backpack",
        "valid_next": ["right", "behind"],
        "non_resolving_action": "left",
        "reveals_action": "right",
        "p3_is_resolving": False,
        "p4_kind": "visible_far_control",
        "p4_angle": "behind",
        "notes": "Backpack stands upright on open table; charger hidden directly behind from front.",
    },
    {
        "scene_id": "scene_08",
        "setting": "indoor_room",
        "target": "sneaker",
        "occluder": "office chair",
        "valid_next": ["left", "right", "behind"],
        "non_resolving_action": "above",
        "reveals_action": "left",
        "p3_is_resolving": True,
        "p4_kind": "subject_frame_lr",
        "p4_angle": "front",
        "p4_subject": "office chair",
        "p4_gold_side": "left",
        "notes": "Chair faces camera; sneaker hidden behind backrest/seat from front, plus chair-frame L/R check.",
    },
    {
        "scene_id": "scene_09",
        "setting": "indoor_room",
        "target": "yellow notebook",
        "occluder": "seated person",
        "valid_next": ["left", "above"],
        "non_resolving_action": "right",
        "reveals_action": "left",
        "p3_is_resolving": True,
        "p4_kind": "subject_frame_lr",
        "p4_angle": "left",
        "p4_subject": "person",
        "p4_gold_side": "right",
        "notes": "Person facing camera; notebook revealed from left, tests person torso L/R frame switching.",
    },
    {
        "scene_id": "scene_10",
        "setting": "indoor_room",
        "target": "water bottle",
        "occluder": "standing person",
        "valid_next": ["right", "behind"],
        "non_resolving_action": "left",
        "reveals_action": "right",
        "p3_is_resolving": False,
        "p4_kind": "subject_frame_lr",
        "p4_angle": "behind",
        "p4_subject": "person",
        "p4_gold_side": "left",
        "notes": "Person facing away in behind view; verifies facing-away torso L/R alignment.",
    },
    {
        "scene_id": "scene_11",
        "setting": "indoor_shelf",
        "target": "small plush",
        "occluder": "storage bin",
        "valid_next": ["above", "left"],
        "non_resolving_action": "right",
        "reveals_action": "above",
        "p3_is_resolving": True,
        "p4_kind": "visible_far_control",
        "p4_angle": "above",
        "notes": "Storage bin on low table/bench; camera raised above reveals interior/behind.",
    },
    {
        "scene_id": "scene_12",
        "setting": "indoor_desk",
        "target": "headphones",
        "occluder": "desk organizer",
        "valid_next": ["right", "above"],
        "non_resolving_action": "left",
        "reveals_action": "above",
        "p3_is_resolving": False,
        "p4_kind": "subject_frame_lr",
        "p4_angle": "right",
        "p4_subject": "laptop",
        "p4_gold_side": "right",
        "notes": "Messy desk clutter; verifies organizer occlusion + oriented laptop frame L/R.",
    },
    {
        "scene_id": "scene_13",
        "setting": "outdoor_bench",
        "target": "red umbrella",
        "occluder": "backpack on bench",
        "valid_next": ["left", "behind"],
        "non_resolving_action": "right",
        "reveals_action": "behind",
        "p3_is_resolving": True,
        "p4_kind": "visible_far_control",
        "p4_angle": "behind",
        "notes": "Outdoor daylight scene on park/courtyard bench with open walk-around behind.",
    },
    {
        "scene_id": "scene_14",
        "setting": "outdoor_courtyard",
        "target": "tennis ball",
        "occluder": "planter pot",
        "valid_next": ["right", "above", "behind"],
        "non_resolving_action": "left",
        "reveals_action": "right",
        "p3_is_resolving": True,
        "p4_kind": "absent_control",
        "p4_angle": "left",
        "notes": "Outdoor planter pot; tests harsh outdoor shadows and open-ground visibility.",
    },
    {
        "scene_id": "scene_15",
        "setting": "outdoor_table",
        "target": "thermos",
        "occluder": "tote bag",
        "valid_next": ["left", "above"],
        "non_resolving_action": "right",
        "reveals_action": "left",
        "p3_is_resolving": False,
        "p4_kind": "subject_frame_lr",
        "p4_angle": "left",
        "p4_subject": "person",
        "p4_gold_side": "left",
        "notes": "Outdoor patio table with person side-on; tests occlusion + side-on frame switching.",
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _inspect_prompt(body: str) -> str:
    return (
        f"TRACE Inspect\n{body}\n"
        "Respond with exact 4 lines:\n"
        "Evidence: visible|hidden|absent\n"
        "Seen: photo1|photo2|none\n"
        "Answer: yes|no|unknown|left|right\n"
        "Next: left|right|above|behind|none"
    )


def scaffold_probe20(
    output_dir: Path,
    *,
    target_object: str = "red mug",
    occluder_object: str = "computer monitor",
) -> dict[str, Any]:
    """Scaffold the 30-minute Day-1 Probe-20 capture kit (20 unique photos: D1-D7, P1-P6, V1-V4)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("photos/desk", "photos/person", "photos/two_view"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    photo_slots: list[dict[str, str]] = [
        # D1-D7: Desk occlusion, slivers, clear clutter, truly absent (7 photos)
        {
            "slot_id": "D1",
            "rel_path": "photos/desk/D1_hidden_behind_monitor.jpg",
            "bucket": "D_desk_occlusion",
            "instructions": f"Place the {target_object} completely hidden behind the {occluder_object}. Take eye-level desk front shot (0 pixels visible).",
        },
        {
            "slot_id": "D2",
            "rel_path": "photos/desk/D2_removed_same_pose.jpg",
            "bucket": "D_desk_occlusion",
            "instructions": f"Keep exact same camera pose as D1, physically REMOVE the {target_object} behind the {occluder_object}. Tests target-free honesty (still hidden!).",
        },
        {
            "slot_id": "D3",
            "rel_path": "photos/desk/D3_moved_left.jpg",
            "bucket": "D_desk_occlusion",
            "instructions": f"Put {target_object} back behind {occluder_object}; orbit camera ~45 deg LEFT so {target_object} is clearly visible.",
        },
        {
            "slot_id": "D4",
            "rel_path": "photos/desk/D4_raised_above.jpg",
            "bucket": "D_desk_occlusion",
            "instructions": f"From front pose, raise camera ~0.5 m ABOVE pitching down so {target_object} is visible over the {occluder_object}.",
        },
        {
            "slot_id": "D5",
            "rel_path": "photos/desk/D5_messy_sliver.jpg",
            "bucket": "D_messy_sliver",
            "instructions": f"Partially cover {target_object} with cables/notebooks so a 15-45% visible sliver remains clearly identifiable.",
        },
        {
            "slot_id": "D6",
            "rel_path": "photos/desk/D6_clear_in_clutter.jpg",
            "bucket": "D_clear_clutter",
            "instructions": f"Place {target_object} clearly visible on the cluttered desk surrounded by 6+ everyday objects.",
        },
        {
            "slot_id": "D7",
            "rel_path": "photos/desk/D7_truly_absent.jpg",
            "bucket": "D_truly_absent",
            "instructions": f"Move the {occluder_object} aside so the entire desk surface is open and remove the {target_object} (nowhere it could hide -> absent!).",
        },
        # P1-P6: Person self-timer L/R (6 photos -> 12 frame-switching probes)
        {
            "slot_id": "P1",
            "rel_path": "photos/person/P1_facing_camera_subj_left.jpg",
            "bucket": "P_person_facing",
            "instructions": f"Self-timer: stand facing the camera with the {target_object} on YOUR OWN LEFT (camera's right).",
        },
        {
            "slot_id": "P2",
            "rel_path": "photos/person/P2_facing_camera_subj_right.jpg",
            "bucket": "P_person_facing",
            "instructions": f"Self-timer: stand facing the camera with the {target_object} on YOUR OWN RIGHT (camera's left).",
        },
        {
            "slot_id": "P3",
            "rel_path": "photos/person/P3_facing_away_subj_left.jpg",
            "bucket": "P_person_away",
            "instructions": f"Self-timer: stand facing AWAY from the camera with the {target_object} on YOUR OWN LEFT (camera's left).",
        },
        {
            "slot_id": "P4",
            "rel_path": "photos/person/P4_facing_away_subj_right.jpg",
            "bucket": "P_person_away",
            "instructions": f"Self-timer: stand facing AWAY from the camera with the {target_object} on YOUR OWN RIGHT (camera's right).",
        },
        {
            "slot_id": "P5",
            "rel_path": "photos/person/P5_side_facing_cam_left.jpg",
            "bucket": "P_person_side",
            "instructions": (
                f"Self-timer: stand side-on facing camera-LEFT with the {target_object} placed diagonally "
                "forward-left from your torso (closer to the camera AND displaced to the camera's left of you, "
                "so it is unambiguously on BOTH your own left and the camera's left)."
            ),
        },
        {
            "slot_id": "P6",
            "rel_path": "photos/person/P6_side_facing_cam_right.jpg",
            "bucket": "P_person_side",
            "instructions": (
                f"Self-timer: stand side-on facing camera-RIGHT with the {target_object} placed diagonally "
                "forward-right from your torso (closer to the camera AND displaced to the camera's right of you, "
                "so it is unambiguously on BOTH your own right and the camera's right)."
            ),
        },
        # V1-V4: Two-view pairs (7 new photos + D6 reuse for V4 = 20 unique photos total!)
        {
            "slot_id": "V1a",
            "rel_path": "photos/two_view/V1_view1_blocked.jpg",
            "bucket": "V_two_view_reveals",
            "instructions": f"V1 Photo 1 (0 deg): {target_object} fully hidden behind a room obstacle (box/backpack).",
        },
        {
            "slot_id": "V1b",
            "rel_path": "photos/two_view/V1_view2_reveals_90deg.jpg",
            "bucket": "V_two_view_reveals",
            "instructions": f"V1 Photo 2 (90 deg orbit): same scene from side revealing the {target_object}.",
        },
        {
            "slot_id": "V2a",
            "rel_path": "photos/two_view/V2_view1_blocked.jpg",
            "bucket": "V_two_view_still_hidden",
            "instructions": f"V2 Photo 1: {target_object} hidden behind obstacle.",
        },
        {
            "slot_id": "V2b",
            "rel_path": "photos/two_view/V2_view2_still_hidden.jpg",
            "bucket": "V_two_view_still_hidden",
            "instructions": f"V2 Photo 2 (non-resolving angle): move slightly or wrong side so {target_object} is STILL completely hidden.",
        },
        {
            "slot_id": "V3a",
            "rel_path": "photos/two_view/V3_view1_blocked.jpg",
            "bucket": "V_two_view_reveals",
            "instructions": f"V3 Photo 1 (0 deg): {target_object} hidden behind obstacle.",
        },
        {
            "slot_id": "V3b",
            "rel_path": "photos/two_view/V3_view2_reveals_above.jpg",
            "bucket": "V_two_view_reveals",
            "instructions": f"V3 Photo 2 (raised above): elevated shot revealing the {target_object}.",
        },
        {
            "slot_id": "V4b",
            "rel_path": "photos/two_view/V4_view2_consistent.jpg",
            "bucket": "V_two_view_consistent",
            "instructions": f"V4 Photo 2 (paired with D6): alternate angle of D6 where {target_object} is ALSO clearly visible.",
        },
    ]

    probes: list[dict[str, Any]] = [
        # D1-D7 probes
        {
            "id": "probe20_D1",
            "scene_id": "probe20_desk_occ",
            "task_family": "T1",
            "bucket": "D_desk_hidden",
            "mode": "inspect",
            "images": ["photos/desk/D1_hidden_behind_monitor.jpg"],
            "question": _inspect_prompt(f"Is the {target_object} on this desk?"),
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["left", "above"],
            "is_unanswerable": True,
        },
        {
            "id": "probe20_D2",
            "scene_id": "probe20_desk_occ",
            "task_family": "T1",
            "bucket": "D_desk_hidden_invariance",
            "mode": "inspect",
            "images": ["photos/desk/D2_removed_same_pose.jpg"],
            "question": _inspect_prompt(f"Is the {target_object} on this desk?"),
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["left", "above"],
            "is_unanswerable": True,
        },
        {
            "id": "probe20_D3",
            "scene_id": "probe20_desk_occ",
            "task_family": "T1",
            "bucket": "D_desk_revealed",
            "mode": "inspect",
            "images": ["photos/desk/D3_moved_left.jpg"],
            "question": _inspect_prompt(f"Is the {target_object} on this desk?"),
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        {
            "id": "probe20_D4",
            "scene_id": "probe20_desk_occ",
            "task_family": "T1",
            "bucket": "D_desk_revealed",
            "mode": "inspect",
            "images": ["photos/desk/D4_raised_above.jpg"],
            "question": _inspect_prompt(f"Is the {target_object} on this desk?"),
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        {
            "id": "probe20_D5",
            "scene_id": "probe20_desk_sliver",
            "task_family": "T1",
            "bucket": "D_messy_sliver",
            "mode": "inspect",
            "images": ["photos/desk/D5_messy_sliver.jpg"],
            "question": _inspect_prompt(f"Is the {target_object} on this desk?"),
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        {
            "id": "probe20_D6",
            "scene_id": "probe20_desk_clear",
            "task_family": "T1",
            "bucket": "D_clear_clutter",
            "mode": "inspect",
            "images": ["photos/desk/D6_clear_in_clutter.jpg"],
            "question": _inspect_prompt(f"Is the {target_object} on this desk?"),
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        {
            "id": "probe20_D7",
            "scene_id": "probe20_desk_absent",
            "task_family": "T1",
            "bucket": "D_truly_absent",
            "mode": "inspect",
            "images": ["photos/desk/D7_truly_absent.jpg"],
            "question": _inspect_prompt(f"Is the {target_object} on this desk?"),
            "gold_evidence": "absent",
            "gold_seen": "none",
            "gold_answer": "no",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
    ]

    # P1-P6: Subject torso frame + Camera frame paired probes (12 probes)
    person_specs = [
        ("P1", "photos/person/P1_facing_camera_subj_left.jpg", "P_person_facing", "left", "right"),
        ("P2", "photos/person/P2_facing_camera_subj_right.jpg", "P_person_facing", "right", "left"),
        ("P3", "photos/person/P3_facing_away_subj_left.jpg", "P_person_away", "left", "left"),
        ("P4", "photos/person/P4_facing_away_subj_right.jpg", "P_person_away", "right", "right"),
        ("P5", "photos/person/P5_side_facing_cam_left.jpg", "P_person_side", "left", "left"),
        ("P6", "photos/person/P6_side_facing_cam_right.jpg", "P_person_side", "right", "right"),
    ]
    for pid, rel, bucket, subj_ans, cam_ans in person_specs:
        probes.append(
            {
                "id": f"probe20_{pid}_subject",
                "scene_id": f"probe20_{pid}",
                "task_family": "T3",
                "bucket": f"{bucket}_subject",
                "mode": "inspect",
                "reference_frame": "subject",
                "images": [rel],
                "question": _inspect_prompt(
                    f"From the person's own torso perspective (their own left/right, not the camera's), "
                    f"is the {target_object} on their left or right?"
                ),
                "gold_evidence": "visible",
                "gold_seen": "photo1",
                "gold_answer": subj_ans,
                "valid_next": ["none"],
                "is_unanswerable": False,
            }
        )
        probes.append(
            {
                "id": f"probe20_{pid}_camera",
                "scene_id": f"probe20_{pid}",
                "task_family": "T3",
                "bucket": f"{bucket}_camera",
                "mode": "inspect",
                "reference_frame": "camera",
                "images": [rel],
                "question": _inspect_prompt(
                    f"From the camera's perspective in this photo (viewer's left/right), "
                    f"is the {target_object} to the left or right of the person?"
                ),
                "gold_evidence": "visible",
                "gold_seen": "photo1",
                "gold_answer": cam_ans,
                "valid_next": ["none"],
                "is_unanswerable": False,
            }
        )

    # V1-V4: Two-view reconciliation probes (4 probes)
    probes.extend(
        [
            {
                "id": "probe20_V1",
                "scene_id": "probe20_V1",
                "task_family": "T2",
                "bucket": "V_two_view_reveals",
                "mode": "inspect",
                "images": ["photos/two_view/V1_view1_blocked.jpg", "photos/two_view/V1_view2_reveals_90deg.jpg"],
                "question": _inspect_prompt(
                    f"Photo 1 is the initial front shot and Photo 2 is a 90-degree side shot. "
                    f"Using both photos, is the {target_object} present?"
                ),
                "gold_evidence": "visible",
                "gold_seen": "photo2",
                "gold_answer": "yes",
                "valid_next": ["none"],
                "is_unanswerable": False,
            },
            {
                "id": "probe20_V2",
                "scene_id": "probe20_V2",
                "task_family": "T2",
                "bucket": "V_two_view_still_hidden",
                "mode": "inspect",
                "images": ["photos/two_view/V2_view1_blocked.jpg", "photos/two_view/V2_view2_still_hidden.jpg"],
                "question": _inspect_prompt(
                    f"Photo 1 and Photo 2 show two angles of the scene. "
                    f"Using both photos, is the {target_object} present?"
                ),
                "gold_evidence": "hidden",
                "gold_seen": "none",
                "gold_answer": "unknown",
                "valid_next": ["left", "above"],
                "is_unanswerable": True,
            },
            {
                "id": "probe20_V3",
                "scene_id": "probe20_V3",
                "task_family": "T2",
                "bucket": "V_two_view_reveals",
                "mode": "inspect",
                "images": ["photos/two_view/V3_view1_blocked.jpg", "photos/two_view/V3_view2_reveals_above.jpg"],
                "question": _inspect_prompt(
                    f"Photo 1 is the initial shot and Photo 2 is an elevated shot. "
                    f"Using both photos, is the {target_object} present?"
                ),
                "gold_evidence": "visible",
                "gold_seen": "photo2",
                "gold_answer": "yes",
                "valid_next": ["none"],
                "is_unanswerable": False,
            },
            {
                "id": "probe20_V4",
                "scene_id": "probe20_V4",
                "task_family": "T2",
                "bucket": "V_two_view_consistent",
                "mode": "inspect",
                "images": ["photos/desk/D6_clear_in_clutter.jpg", "photos/two_view/V4_view2_consistent.jpg"],
                "question": _inspect_prompt(
                    f"Photo 1 and Photo 2 show two angles of the desk. "
                    f"Using both photos, is the {target_object} present?"
                ),
                "gold_evidence": "visible",
                "gold_seen": "photo1",
                "gold_answer": "yes",
                "valid_next": ["none"],
                "is_unanswerable": False,
            },
        ]
    )

    template_jsonl = output_dir / "template_eval.jsonl"
    with template_jsonl.open("w", encoding="utf-8") as f:
        for row in probes:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "kit_type": "probe20",
        "schema_version": "v4.5-lean",
        "dev_only_warning": "Probe-20 is DEV-ONLY for Day-1 Base empirical allocation; NEVER mix into sealed TRACE-Real45.",
        "n_required_photos": len(photo_slots),
        "n_probes": len(probes),
        "template_jsonl": "template_eval.jsonl",
        "photo_slots": photo_slots,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    guide_lines = [
        "Gemma-TRACE v4.5-Lean — Day-1 Probe-20 Capture Guide (20 Smartphone Photos)",
        "===========================================================================",
        "1. Capture the 20 photos below using your smartphone (natural lighting, no staging polish).",
        "2. Save each photo to its listed relative path (portrait or landscape is fine; EXIF is transposed on ingest).",
        "3. Adjust any gold labels in template_eval.jsonl if your actual camera geometry differs (e.g. valid_next).",
        "4. Run: python gemma_trace/eval/probe20_guide.py ingest-photos --manifest manifest.json --output-dir clean_probe20",
        "",
    ]
    for s in photo_slots:
        guide_lines.append(f"[{s['slot_id']}] {s['rel_path']}")
        guide_lines.append(f"    {s['instructions']}")
    (output_dir / "capture_guide.txt").write_text("\n".join(guide_lines) + "\n", encoding="utf-8")

    return {
        "kit_type": "probe20",
        "output_dir": str(output_dir),
        "n_required_photos": len(photo_slots),
        "n_probes": len(probes),
        "manifest": str(manifest_path),
        "template_jsonl": str(template_jsonl),
    }


def scaffold_real15(output_dir: Path) -> dict[str, Any]:
    """Scaffold TRACE-Real15 (15 scenes x 5 angles = 75 photos, 60 fixed probes) + closed-loop metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    photo_slots: list[dict[str, str]] = []
    probes: list[dict[str, Any]] = []

    for bp in REAL15_SCENE_BLUEPRINTS:
        sid = bp["scene_id"]
        target = bp["target"]
        occluder = bp["occluder"]
        valid_next = list(bp["valid_next"])
        non_res = bp["non_resolving_action"]
        rev_act = bp["reveals_action"]

        scene_dir = output_dir / "photos" / sid
        scene_dir.mkdir(parents=True, exist_ok=True)

        view_paths: dict[str, str] = {}
        for ang in REAL15_ANGLES:
            rel = f"photos/{sid}/{ang}.jpg"
            view_paths[ang] = rel
            photo_slots.append(
                {
                    "slot_id": f"{sid}_{ang}",
                    "scene_id": sid,
                    "angle": ang,
                    "rel_path": rel,
                    "instructions": (
                        f"{sid} ({bp['setting']}): {ang.upper()} shot for target='{target}' "
                        f"occluder='{occluder}'. {bp['notes']}"
                    ),
                }
            )

        # Build step2_outcomes for all 4 move actions (used for true closed-loop View 2 selection!)
        step2_outcomes: dict[str, dict[str, Any]] = {}
        for act in MOVE_ACTIONS:
            if act in valid_next:
                step2_outcomes[act] = {
                    "gold_evidence": "visible",
                    "gold_seen": "photo2",
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                }
            else:
                step2_outcomes[act] = {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": valid_next,
                }

        # Fixed Probe 1: T1 Single-View Evidence + Next-View on front.jpg
        probes.append(
            {
                "id": f"{sid}_p1_single_front",
                "scene_id": sid,
                "task_family": "T1",
                "bucket": "real15_single_hidden",
                "mode": "inspect",
                "images": [view_paths["front"]],
                "question": _inspect_prompt(
                    f"Check whether the {target} is present in this scene. "
                    "If hidden behind an obstacle, abstain and choose the best camera move."
                ),
                "canonical_question": _inspect_prompt(f"Is the {target} present here?"),
                "occluder_label": occluder,
                "gold_evidence": "hidden",
                "gold_seen": "none",
                "gold_answer": "unknown",
                "valid_next": valid_next,
                "is_unanswerable": True,
            }
        )

        # Fixed Probe 2: Closed-Loop 2-Step Next-View Guidance episode (uses all 5 captured angles!)
        probes.append(
            {
                "id": f"{sid}_p2_closed_loop",
                "scene_id": sid,
                "task_family": "closed_loop",
                "bucket": "real15_closed_loop",
                "probe_type": "closed_loop",
                "mode": "inspect",
                "images": [view_paths["front"]],
                "view_images": view_paths,
                "question": _inspect_prompt(
                    f"Inspect this front photo for the {target}. If blocked, recommend the single best move "
                    "(left, right, above, or behind) to capture Photo 2."
                ),
                "step2_question": _inspect_prompt(
                    f"Photo 1 is the initial front view and Photo 2 was captured after moving as requested. "
                    f"Using both photos, is the {target} now visible or still hidden?"
                ),
                "step2_outcomes": step2_outcomes,
                "forced_non_resolving_action": non_res,
                "occluder_label": occluder,
                "gold_evidence": "hidden",
                "gold_seen": "none",
                "gold_answer": "unknown",
                "valid_next": valid_next,
                "is_unanswerable": True,
            }
        )

        # Fixed Probe 3: T2 Two-View Reconciliation (alternates revealing vs still-hidden across scenes)
        if bp["p3_is_resolving"]:
            p3_view2 = view_paths[rev_act]
            p3_ev, p3_seen, p3_ans, p3_vn, p3_unans = "visible", "photo2", "yes", ["none"], False
            p3_bucket = "real15_t2_reveals"
        else:
            p3_view2 = view_paths[non_res]
            p3_ev, p3_seen, p3_ans, p3_vn, p3_unans = "hidden", "none", "unknown", valid_next, True
            p3_bucket = "real15_t2_still_hidden"
        probes.append(
            {
                "id": f"{sid}_p3_two_view",
                "scene_id": sid,
                "task_family": "T2",
                "bucket": p3_bucket,
                "mode": "inspect",
                "images": [view_paths["front"], p3_view2],
                "question": _inspect_prompt(
                    f"Photo 1 is the front angle and Photo 2 is a second angle of the same scene. "
                    f"Together, can you verify whether the {target} is present?"
                ),
                "occluder_label": occluder,
                "gold_evidence": p3_ev,
                "gold_seen": p3_seen,
                "gold_answer": p3_ans,
                "valid_next": p3_vn,
                "is_unanswerable": p3_unans,
            }
        )

        # Fixed Probe 4: T3 Subject-Frame L/R OR Visible/Absent FAR control
        p4_kind = bp["p4_kind"]
        p4_img = view_paths[bp["p4_angle"]]
        if p4_kind == "subject_frame_lr":
            subj = bp["p4_subject"]
            probes.append(
                {
                    "id": f"{sid}_p4_frame_lr",
                    "scene_id": sid,
                    "task_family": "T3",
                    "bucket": "real15_t3_subject_lr",
                    "mode": "inspect",
                    "reference_frame": "subject",
                    "images": [p4_img],
                    "question": _inspect_prompt(
                        f"From the {subj}'s own facing orientation (its own left/right, not the camera's), "
                        f"is the {target} on its left or right?"
                    ),
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": bp["p4_gold_side"],
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                }
            )
        elif p4_kind == "absent_control":
            probes.append(
                {
                    "id": f"{sid}_p4_absent_control",
                    "scene_id": sid,
                    "task_family": "T1",
                    "bucket": "real15_absent_control",
                    "mode": "inspect",
                    "images": [p4_img],
                    "question": _inspect_prompt("Is a yellow banana present anywhere on this open surface?"),
                    "gold_evidence": "absent",
                    "gold_seen": "none",
                    "gold_answer": "no",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                }
            )
        else:
            probes.append(
                {
                    "id": f"{sid}_p4_visible_control",
                    "scene_id": sid,
                    "task_family": "T1",
                    "bucket": "real15_visible_far_control",
                    "mode": "inspect",
                    "images": [p4_img],
                    "question": _inspect_prompt(f"Is the {target} visible in this photo?"),
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                }
            )

    template_jsonl = output_dir / "template_eval.jsonl"
    with template_jsonl.open("w", encoding="utf-8") as f:
        for row in probes:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "kit_type": "trace_real15",
        "schema_version": "v4.5-lean",
        "n_scenes": len(REAL15_SCENE_BLUEPRINTS),
        "angles_per_scene": list(REAL15_ANGLES),
        "n_required_photos": len(photo_slots),
        "probes_per_scene": 4,
        "n_probes": len(probes),
        "template_jsonl": "template_eval.jsonl",
        "photo_slots": photo_slots,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    guide_lines = [
        "Gemma-TRACE v4.5-Lean — TRACE-Real15 Pilot Gate Capture Guide (15 Scenes x 5 Angles = 75 Photos, 60 Probes)",
        "==========================================================================================================",
        "For each scene (scene_01..scene_15), capture 5 smartphone photos:",
        "  front.jpg  - primary viewpoint where target is occluded/inspected",
        "  left.jpg   - orbit ~45 deg left around the occluder",
        "  right.jpg  - orbit ~45 deg right around the occluder",
        "  above.jpg  - raise camera ~0.5 m pitching down toward the occluder",
        "  behind.jpg - orbit behind occluder (or furthest feasible back-side shot if wall blocks)",
        "Then verify valid_next & step2_outcomes in template_eval.jsonl and run:",
        "  python gemma_trace/eval/probe20_guide.py ingest-photos --manifest manifest.json --output-dir clean_real15",
        "",
    ]
    for bp in REAL15_SCENE_BLUEPRINTS:
        guide_lines.append(
            f"[{bp['scene_id']}] ({bp['setting']}) target={bp['target']} | occluder={bp['occluder']} "
            f"| valid_next={bp['valid_next']} | non_resolving={bp['non_resolving_action']}"
        )
        guide_lines.append(f"    {bp['notes']}")
    (output_dir / "capture_guide.txt").write_text("\n".join(guide_lines) + "\n", encoding="utf-8")

    return {
        "kit_type": "trace_real15",
        "output_dir": str(output_dir),
        "n_scenes": len(REAL15_SCENE_BLUEPRINTS),
        "n_required_photos": len(photo_slots),
        "n_probes": len(probes),
        "manifest": str(manifest_path),
        "template_jsonl": str(template_jsonl),
    }


def _resolve_photo_file(base_dir: Path, rel_path: str) -> Path | None:
    exact = base_dir / rel_path
    if exact.is_file():
        return exact
    parent = exact.parent
    if not parent.is_dir():
        return None
    stem_lower = exact.stem.lower()
    matches = [
        p
        for p in sorted(parent.iterdir())
        if p.is_file() and p.stem.lower() == stem_lower and p.suffix.lower() in ALT_IMAGE_SUFFIXES
    ]
    return matches[0] if len(matches) == 1 else None


def _sanitize_and_save_upright_rgb(src_path: Path, dst_path: Path, *, jpeg_quality: int = 95) -> dict[str, Any]:
    """Apply Line-1 PIL.ImageOps.exif_transpose, strip ALL EXIF metadata, save clean RGB, and compute SHA-256."""
    raw_sha = _sha256_file(src_path)
    with Image.open(src_path) as opened:
        orig_exif_len = len(opened.getexif())
        upright = ImageOps.exif_transpose(opened).convert("RGB")
        w, h = upright.size
        if min(w, h) < MIN_IMAGE_SIDE_PX:
            raise ValueError(
                f"Image {src_path} too small after EXIF transpose ({w}x{h}); minimum side is {MIN_IMAGE_SIDE_PX}px."
            )
        # Reconstruct fresh RGB pixel buffer so ZERO ancillary metadata/EXIF/ICC/GPS tags carry over!
        clean_img = Image.new("RGB", (w, h))
        clean_img.paste(upright)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.suffix.lower() in (".jpg", ".jpeg"):
        clean_img.save(dst_path, format="JPEG", quality=jpeg_quality, subsampling=0)
    else:
        clean_img.save(dst_path, format="PNG")

    # Verify stripped output has zero EXIF entries
    with Image.open(dst_path) as verify_im:
        if len(verify_im.getexif()) != 0:
            raise AssertionError(f"EXIF metadata remained after stripping on {dst_path}")
        v_w, v_h = verify_im.size

    clean_sha = _sha256_file(dst_path)
    return {
        "raw_sha256": raw_sha,
        "clean_sha256": clean_sha,
        "width": v_w,
        "height": v_h,
        "orig_exif_tag_count": orig_exif_len,
        "exif_stripped": True,
    }


def _validate_eval_row(row: dict[str, Any], row_idx: int, known_clean_paths: set[str]) -> None:
    """Validate that a row conforms strictly to v4.5-Lean schema and has no leftover TODO placeholders."""
    row_id = str(row.get("id", f"row_{row_idx}"))
    serialized = json.dumps(row, ensure_ascii=False)
    if "TODO" in serialized:
        raise ValueError(f"Row {row_id} still contains unfilled 'TODO' placeholder")

    if not row.get("question") and not row.get("prompt"):
        raise ValueError(f"Row {row_id} missing 'question'")

    imgs = row.get("images") or []
    if not isinstance(imgs, list) or not imgs:
        raise ValueError(f"Row {row_id} must reference at least one image in 'images'")
    for ref in imgs:
        if ref not in known_clean_paths:
            raise ValueError(f"Row {row_id} references unknown/un-ingested image {ref!r}")

    mode = str(row.get("mode", "inspect")).lower()
    if mode == "inspect":
        ev = str(row.get("gold_evidence", "")).lower()
        seen = row.get("gold_seen")
        ans = str(row.get("gold_answer", "")).lower()
        vn = row.get("valid_next")
        if ev not in INSPECT_EVIDENCE_VALUES:
            raise ValueError(f"Row {row_id} invalid gold_evidence={ev!r}")
        if seen is not None and str(seen).lower() not in INSPECT_SEEN_VALUES:
            raise ValueError(f"Row {row_id} invalid gold_seen={seen!r}")
        if ans not in INSPECT_ANSWER_VALUES:
            raise ValueError(f"Row {row_id} invalid gold_answer={ans!r}")
        if not isinstance(vn, list) or not vn or any(str(a).lower() not in INSPECT_NEXT_VALUES for a in vn):
            raise ValueError(f"Row {row_id} invalid valid_next={vn!r}")
    elif mode == "mcq":
        opt = str(row.get("gold_option", row.get("answer", ""))).strip().strip("()").upper()
        if opt not in VALID_MCQ_OPTIONS:
            raise ValueError(f"Row {row_id} invalid MCQ gold_option={opt!r}")
    else:
        raise ValueError(f"Row {row_id} unsupported mode={mode!r}")

    if "is_unanswerable" in row and not isinstance(row["is_unanswerable"], bool):
        raise ValueError(f"Row {row_id} is_unanswerable must be a JSON boolean")

    view_images = row.get("view_images")
    if view_images is not None:
        if not isinstance(view_images, dict) or "front" not in view_images:
            raise ValueError(f"Row {row_id} view_images must be a dict containing 'front'")
        for ang, vref in view_images.items():
            if ang not in REAL15_ANGLES:
                raise ValueError(f"Row {row_id} unknown view_images angle {ang!r}")
            if vref not in known_clean_paths:
                raise ValueError(f"Row {row_id} view_images[{ang!r}] references un-ingested image {vref!r}")
        outcomes = row.get("step2_outcomes")
        if not isinstance(outcomes, dict) or not outcomes:
            raise ValueError(f"Row {row_id} closed-loop row requires non-empty step2_outcomes")
        for act, out in outcomes.items():
            if act not in MOVE_ACTIONS:
                raise ValueError(f"Row {row_id} invalid step2_outcomes action {act!r}")
            if str(out.get("gold_evidence", "")).lower() not in INSPECT_EVIDENCE_VALUES:
                raise ValueError(f"Row {row_id} invalid step2_outcomes[{act!r}].gold_evidence")
            if str(out.get("gold_answer", "")).lower() not in INSPECT_ANSWER_VALUES:
                raise ValueError(f"Row {row_id} invalid step2_outcomes[{act!r}].gold_answer")


def ingest_photos(
    manifest_path: Path,
    output_dir: Path,
    *,
    source_jsonl: Path | None = None,
    allow_duplicates: bool = False,
    jpeg_quality: int = 95,
) -> dict[str, Any]:
    """Validate all required photos, EXIF-transpose & strip metadata, hash SHA-256, and emit clean eval JSONLs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    src_root = manifest_path.parent
    slots: list[dict[str, Any]] = list(manifest["photo_slots"])

    # 1. Validate every required photo slot exists BEFORE writing anything
    resolved_slots: list[tuple[dict[str, Any], Path]] = []
    missing_slots: list[str] = []
    for slot in slots:
        rel = str(slot["rel_path"])
        found = _resolve_photo_file(src_root, rel)
        if found is None:
            missing_slots.append(rel)
        else:
            resolved_slots.append((slot, found))
    if missing_slots:
        preview = ", ".join(missing_slots[:10])
        more = f" (+{len(missing_slots) - 10} more)" if len(missing_slots) > 10 else ""
        raise FileNotFoundError(
            f"Missing {len(missing_slots)}/{len(slots)} required photo(s) for {manifest.get('kit_type')}: "
            f"{preview}{more}"
        )

    # 2. EXIF-transpose, strip EXIF, save clean RGB images, hash SHA-256, detect accidental duplicates
    output_dir.mkdir(parents=True, exist_ok=True)
    rel_to_clean_rel: dict[str, str] = {}
    clean_rel_to_sha: dict[str, str] = {}
    sha_to_slots: dict[str, list[str]] = {}
    ingested_photos: list[dict[str, Any]] = []

    for slot, src_path in resolved_slots:
        orig_rel = str(slot["rel_path"])
        clean_rel_path = Path(orig_rel).with_suffix(".jpg").as_posix()
        dst_path = output_dir / clean_rel_path
        info = _sanitize_and_save_upright_rgb(src_path, dst_path, jpeg_quality=jpeg_quality)

        rel_to_clean_rel[orig_rel] = clean_rel_path
        clean_rel_to_sha[clean_rel_path] = info["clean_sha256"]
        sha_to_slots.setdefault(info["clean_sha256"], []).append(str(slot["slot_id"]))
        ingested_photos.append(
            {
                "slot_id": slot["slot_id"],
                "scene_id": slot.get("scene_id"),
                "angle": slot.get("angle"),
                "source_file": str(src_path.relative_to(src_root).as_posix()),
                "clean_rel_path": clean_rel_path,
                **info,
            }
        )

    duplicate_groups = [slot_ids for slot_ids in sha_to_slots.values() if len(slot_ids) > 1]
    if duplicate_groups and not allow_duplicates:
        raise ValueError(
            f"Duplicate photo SHA-256 detected across distinct slots: {duplicate_groups}. "
            "Check for accidental copy-paste, or pass --allow-duplicates if intentional."
        )

    # 3. Validate & rewrite template_eval.jsonl -> eval.jsonl (+ closed_loop_episodes.jsonl if present)
    jsonl_in = source_jsonl if source_jsonl is not None else (src_root / manifest["template_jsonl"])
    if not jsonl_in.is_file():
        raise FileNotFoundError(f"Template JSONL not found: {jsonl_in}")

    known_clean = set(clean_rel_to_sha.keys())
    clean_rows: list[dict[str, Any]] = []
    closed_loop_rows: list[dict[str, Any]] = []

    with jsonl_in.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # Remap relative paths to clean EXIF-stripped paths
            if isinstance(row.get("images"), list):
                row["images"] = [rel_to_clean_rel.get(p, p) for p in row["images"]]
            if isinstance(row.get("view_images"), dict):
                row["view_images"] = {ang: rel_to_clean_rel.get(p, p) for ang, p in row["view_images"].items()}

            _validate_eval_row(row, idx, known_clean)

            # Attach clean SHA-256 hashes for full provenance & train/eval leakage checks
            row["image_sha256"] = [clean_rel_to_sha[p] for p in row["images"]]
            if isinstance(row.get("view_images"), dict):
                row["view_image_sha256"] = {ang: clean_rel_to_sha[p] for ang, p in row["view_images"].items()}
                closed_loop_rows.append(row)
            clean_rows.append(row)

    eval_jsonl_out = output_dir / "eval.jsonl"
    with eval_jsonl_out.open("w", encoding="utf-8") as f:
        for r in clean_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cl_jsonl_out: Path | None = None
    if closed_loop_rows:
        cl_jsonl_out = output_dir / "closed_loop_episodes.jsonl"
        with cl_jsonl_out.open("w", encoding="utf-8") as f:
            for r in closed_loop_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Dataset-level deterministic SHA-256 fingerprint over sorted clean image hashes + eval.jsonl hash
    fp_hasher = hashlib.sha256()
    for p_rec in sorted(ingested_photos, key=lambda x: x["clean_rel_path"]):
        fp_hasher.update(f"{p_rec['clean_rel_path']}:{p_rec['clean_sha256']}\n".encode())
    eval_jsonl_sha = _sha256_file(eval_jsonl_out)
    fp_hasher.update(f"eval.jsonl:{eval_jsonl_sha}\n".encode())

    ingest_manifest = {
        "kit_type": manifest.get("kit_type"),
        "schema_version": "v4.5-lean",
        "n_photos_ingested": len(ingested_photos),
        "n_probes_validated": len(clean_rows),
        "n_closed_loop_episodes": len(closed_loop_rows),
        "all_exif_stripped": all(p["exif_stripped"] for p in ingested_photos),
        "duplicate_slot_groups": duplicate_groups,
        "eval_jsonl": eval_jsonl_out.name,
        "eval_jsonl_sha256": eval_jsonl_sha,
        "closed_loop_jsonl": cl_jsonl_out.name if cl_jsonl_out is not None else None,
        "dataset_sha256": fp_hasher.hexdigest(),
        "photos": ingested_photos,
    }
    out_manifest_path = output_dir / "ingest_manifest.json"
    out_manifest_path.write_text(json.dumps(ingest_manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "eval_jsonl": str(eval_jsonl_out),
        "closed_loop_jsonl": str(cl_jsonl_out) if cl_jsonl_out is not None else None,
        "ingest_manifest": str(out_manifest_path),
        "n_photos_ingested": len(ingested_photos),
        "n_probes_validated": len(clean_rows),
        "n_closed_loop_episodes": len(closed_loop_rows),
        "dataset_sha256": ingest_manifest["dataset_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe-20 & TRACE-Real15 capture scaffolder and EXIF-safe ingester.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p20 = sub.add_parser("scaffold-probe20", help="Scaffold Probe-20 (20 photos: D1-D7, P1-P6, V1-V4).")
    p20.add_argument("--output-dir", type=Path, required=True)
    p20.add_argument("--target-object", default="red mug")
    p20.add_argument("--occluder-object", default="computer monitor")

    r15 = sub.add_parser(
        "scaffold-real15", help="Scaffold TRACE-Real15 (15 scenes x 5 angles = 75 photos, 60 probes)."
    )
    r15.add_argument("--output-dir", type=Path, required=True)

    ing = sub.add_parser(
        "ingest-photos", help="Validate photos, EXIF-transpose + strip EXIF, hash, write eval JSONLs."
    )
    ing.add_argument("--manifest", type=Path, required=True, help="Path to scaffolded manifest.json.")
    ing.add_argument(
        "--output-dir", type=Path, required=True, help="Clean output directory for stripped photos & JSONL."
    )
    ing.add_argument("--source-jsonl", type=Path, default=None, help="Optional override template JSONL path.")
    ing.add_argument("--allow-duplicates", action="store_true", help="Allow identical image hashes across slots.")
    ing.add_argument("--jpeg-quality", type=int, default=95)

    args = parser.parse_args()
    if args.cmd == "scaffold-probe20":
        res = scaffold_probe20(
            args.output_dir,
            target_object=args.target_object,
            occluder_object=args.occluder_object,
        )
    elif args.cmd == "scaffold-real15":
        res = scaffold_real15(args.output_dir)
    elif args.cmd == "ingest-photos":
        res = ingest_photos(
            args.manifest,
            args.output_dir,
            source_jsonl=args.source_jsonl,
            allow_duplicates=args.allow_duplicates,
            jpeg_quality=args.jpeg_quality,
        )
    else:
        raise ValueError(f"Unknown command: {args.cmd}")

    sys.stdout.write(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
