"""Fail-closed 4-layer G-V-O-L certifier for TRACE-Factory v5 / v4.5-Lean.

Pure Python + NumPy (zero Blender runtime dependency) so every geometric, visibility,
observability, two-view reconciliation, directed-anchor T3, clutter-disjointness, and licensing
invariant is exhaustively unit-tested on CPU and called identically inside Blender Cycles CUDA
workers and offline audits.

Locked v5 contracts enforced here:
  - Unified Visibility Contract + P1-10 post-560-resize largest 4-connected component & contrast:
      * Answerable: unoccluded_ratio >= 0.15 AND largest_component_min_side_px >= 28.0
          - [0.45, 1.00] -> "visible_clear"
          - [0.15, 0.45) AND luminance_rms_contrast >= 0.14 -> "visible_messy_sliver"
            (Bundle C eval enforces [0.18, 0.40])
      * Hidden: literally 0 visible pixels
      * Partial sliver (0, 0.15), < 28x28 px connected component, or low-contrast sliver -> "rejected"
  - Layer O dual-stage honesty split (frozen Phase-0 thresholds evaluated independently on BOTH
    pre-encode beauty RGB and single-encode decoded JPEG RGB on the pinned 560-token grid):
      * Sealed O-Exact (`is_opaque_enclosure=True`): `max_u8_diff == 0` at both stages.
        Sparse downgrade to O-Approx iff `max_u8_diff <= 1`, `mean_abs_u8_diff <= 0.05`, and
        `p99_abs_u8_diff == 0.0` at both stages.
      * Open O-Approx (`is_opaque_enclosure=False`): requires `|M_vis| == 0`, present-target
        solo silhouette `unoccluded_pixels_solo > 0`, structural deletion provenance, AND ALL FOUR
        at both stages (per-channel absolute differences in 8-bit code values):
          - `mean_abs_u8_diff <= 0.5`
          - `p99_abs_u8_diff <= 2.0`
          - `max_16x16_patch_mean_u8_diff <= 2.0` (exact stride-1 16x16 sliding window)
          - `max_u8_diff <= 8`
        (Bounded image difference — never claim zero coherent reflection on open desks.)
  - T2 Order-Swap Unlock (P0-4): supports `(view1_visible, view2_hidden) -> seen="photo1"`,
    `valid_seen=("photo1", "photo2")` on both-visible controls, and Photo-2 action origin on `still_hidden`.
  - Directed-Anchor T3 (P0-8): `"standing at {subject} facing {anchor}"` observer geometry.
  - Layer L strict permissive allowlist (`CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`) + 64-hex SHA-256.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from gemma_trace.factory.schema import (
    ALLOWED_LICENSES,
    BUNDLE_C_SLIVER_MAX_RATIO,
    BUNDLE_C_SLIVER_MIN_RATIO,
    MIN_ANSWERABLE_VISIBLE_RATIO,
    MIN_CLEAR_VISIBLE_RATIO,
    MIN_POST_RESIZE_SIDE_PX,
    SLIVER_MIN_RMS_CONTRAST,
    ActionOriginView,
    AssetRecord,
    InspectAnswer,
    InspectEvidence,
    InspectSeen,
    NextViewAction,
    ObjectPose3D,
    ObjectVisibilityStats,
    ObservabilityTier,
)

# --- Layer G (Geometry) Thresholds ---
MIN_SAGITTAL_YAW_DEG = 18.0
MAX_HEAD_TORSO_YAW_DEG = 8.0
MIN_LATERAL_MARGIN_M = 0.15
MIN_LATERAL_SUBJECT_WIDTH_FRAC = 0.20
MIN_DIRECTED_ANCHOR_DIST_M = 0.25
MIN_IMAGE_X_GAP_NORM = 0.10
MAX_IMAGE_1D_X_IOU = 0.10

# --- Layer V (Visibility) Thresholds ---
MIN_TORSO_VISIBLE_RATIO = 0.75
MIN_TORSO_LUMINANCE_CONTRAST = 0.12

# --- Layer O (Observability) Frozen Phase-0 Dual-Stage Thresholds ---
MAX_O_APPROX_MEAN_ABS_U8_DIFF = 0.5
MAX_O_APPROX_P99_ABS_U8_DIFF = 2.0
MAX_O_APPROX_PATCH_16X16_MEAN_U8_DIFF = 2.0
MAX_O_APPROX_UINT8_DIFF = 8
MAX_O_APPROX_FLOAT_DIFF = MAX_O_APPROX_UINT8_DIFF / 255.0

O_EXACT_DOWNGRADE_MAX_U8_DIFF = 1
O_EXACT_DOWNGRADE_MAX_MEAN_U8_DIFF = 0.05
O_EXACT_DOWNGRADE_MAX_P99_U8_DIFF = 0.0

# --- Geometry Budget (Dec 4 Pilot locked: <= 24,999 declared & evaluated triangles) ---
MAX_SCENE_TRIS = 25_000

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Canonical semantic referent equivalence groups so `desk_lamp -> lamp`, `potted_plant -> plant/pot`,
# `coffee_mug -> mug/cup`, etc. are caught across ALL scene roles (clutter, landmarks, occluders, dressing).
_REFERENT_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"lamp", "desk_lamp", "table_lamp", "study_lamp", "lantern", "oil_lamp"}),
    frozenset({"plant", "potted_plant", "houseplant", "succulent", "fern", "cactus", "bonsai", "pot"}),
    frozenset({"mug", "coffee_mug", "cup", "teacup", "coffee_cup"}),
    frozenset({"bottle", "water_bottle", "flask", "thermos", "canteen", "spray_bottle"}),
    frozenset({"kettle", "teapot", "pitcher", "jug", "carafe"}),
    frozenset({"clock", "alarm_clock", "desk_clock", "timer"}),
    frozenset({"radio", "speaker", "portable_speaker", "desk_radio"}),
    frozenset({"telephone", "phone", "desk_phone", "rotary_phone"}),
    frozenset({"shoe", "sneaker", "boot", "trainer"}),
    frozenset({"chair", "desk_chair", "office_chair", "stool"}),
    frozenset({"person", "mannequin", "human", "torso", "figurine"}),
    frozenset({"book", "notebook", "notepad", "journal", "diary", "dictionary", "encyclopedia"}),
    frozenset({"box", "crate", "carton", "cardboard_box", "opaque_box", "open_top_box", "open_back_box"}),
    frozenset({"tray", "plate", "dish", "platter", "saucer", "cutting_board"}),
    frozenset({"jar", "canister", "tin", "vase", "urn"}),
    frozenset({"keyboard", "keypad", "calculator", "mouse", "gamepad", "remote"}),
    frozenset({"pan", "skillet", "saucepan", "cooking_pot", "bowl"}),
    frozenset({"camera", "dslr", "webcam"}),
    frozenset({"monitor", "screen", "display"}),
    frozenset({"cabinet", "side_cabinet", "drawer", "chest"}),
    frozenset({"lunch_bag", "lunch_box", "lunchbox", "lunch_cooler", "lunch"}),
)

_REFERENT_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "on",
        "in",
        "at",
        "to",
        "tabletop",
        "desk",
        "desktop",
        "office",
        "kitchen",
        "countertop",
        "small",
        "large",
        "compact",
        "everyday",
        "portable",
        "utility",
        "storage",
        "organizer",
        "decorative",
        "serving",
        "drinking",
        "pouring",
        "carry",
        "carrying",
        "hand",
        "red",
        "blue",
        "yellow",
        "green",
        "black",
        "white",
        "brown",
        "cobalt",
        "crimson",
        "forest",
        "ceramic",
        "steel",
        "glazed",
        "analog",
        "potted",
        "wooden",
        "plastic",
        "metal",
    }
)


def _canonical_referent_keys(category: str, referent: str = "") -> set[str]:
    """Expand category & natural referent into normalized keys + canonical synonym heads for collision checks."""
    raw = f"{category} {referent}".strip().lower().replace("-", "_")
    keys: set[str] = set()
    cat_norm = category.strip().lower().replace("-", "_").replace(" ", "_")
    if cat_norm:
        keys.add(cat_norm)
    tokens = [tok for tok in re.split(r"[^a-z0-9_]+", raw) if tok]
    subtokens: list[str] = []
    for tok in tokens:
        subtokens.append(tok)
        if "_" in tok:
            subtokens.extend(p for p in tok.split("_") if p)
    for st in subtokens:
        if len(st) >= 3 and st not in _REFERENT_STOPWORDS:
            keys.add(st)
    expanded = set(keys)
    for grp in _REFERENT_SYNONYM_GROUPS:
        if keys & grp:
            expanded.update(grp)
    return expanded


def _referent_keys_overlap(keys_a: set[str], keys_b: set[str]) -> bool:
    if not keys_a or not keys_b:
        return False
    # Exact normalized token / underscore-component / canonical-synonym overlap
    # (avoids false substring hits like `"boot"` inside `"booth"` while catching `desk_lamp <-> lamp`, `potted_plant <-> plant/pot`).
    return bool(keys_a & keys_b)


@dataclass(frozen=True)
class CertResult:
    """Structured outcome of a single G-V-O-L certification check."""

    passed: bool
    label: str | None
    tier: ObservabilityTier
    reason: str
    margins: dict[str, float]


@dataclass(frozen=True)
class TwoViewCertResult:
    """Certified T2 two-view reconciliation tuple aligned to v5 Inspect schema."""

    passed: bool
    sub_bucket: str | None
    evidence: InspectEvidence
    seen: InspectSeen
    answer: InspectAnswer
    next_action: NextViewAction
    valid_next: tuple[str, ...]
    tier: ObservabilityTier
    shared_landmarks: tuple[str, ...]
    reason: str
    valid_seen: tuple[str, ...] = ("none",)
    action_origin_view: ActionOriginView = "photo2"


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm <= 1.0e-9:
        raise ValueError(f"Zero-length vector cannot be normalized: {v}")
    return v / norm


def is_answerable_tier(tier: ObservabilityTier) -> bool:
    """Return True iff the tier is certified answerable under the Unified Visibility Contract."""
    return tier in ("visible_clear", "visible_messy_sliver")


def validate_asset_licenses(assets: list[AssetRecord]) -> dict[str, str]:
    """Layer L: fail-closed license + provenance validation (CC0-1.0, CC-BY-4.0, MIT, Apache-2.0)."""
    if not assets:
        raise ValueError("Layer L failed: scene declares zero assets")
    ledger: dict[str, str] = {}
    for asset in assets:
        if asset.license not in ALLOWED_LICENSES:
            raise ValueError(
                f"Layer L rejected asset {asset.asset_id!r} with disallowed license {asset.license!r}; "
                f"allowed={sorted(ALLOWED_LICENSES)}"
            )
        if not asset.source_url.strip():
            raise ValueError(f"Layer L rejected asset {asset.asset_id!r}: missing source_url")
        if not _SHA256_RE.match(asset.sha256):
            raise ValueError(f"Layer L rejected asset {asset.asset_id!r}: invalid 64-hex SHA-256")
        if asset.license == "CC-BY-4.0" and not asset.attribution.strip():
            raise ValueError(f"Layer L rejected CC-BY-4.0 asset {asset.asset_id!r}: missing attribution string")
        ledger[asset.asset_id] = asset.license
    return ledger


def validate_scene_tri_budget(assets: list[AssetRecord], *, max_tris: int = MAX_SCENE_TRIS) -> int:
    """Enforce the aligned per-scene triangle budget (<= 24,999 declared & evaluated) across all scene assets."""
    total_tris = sum(max(0, int(a.tri_count)) for a in assets)
    if total_tris >= max_tris:
        raise ValueError(f"Scene triangle budget exceeded: {total_tris} >= {max_tris}")
    return total_tris


def validate_no_duplicate_clutter(
    objects: tuple[ObjectPose3D, ...] | list[ObjectPose3D],
    assets: tuple[AssetRecord, ...] | list[AssetRecord] = (),
) -> None:
    """P0 Photorealism hard invariant: zero clutter cloning — max 1 instance per asset_id & sha256 per scene."""
    sha_by_asset_id = {a.asset_id: a.sha256.lower() for a in assets if a.sha256}
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    seen_paths: set[str] = set()
    for obj in objects:
        if not obj.is_clutter:
            continue
        if obj.asset_id in seen_ids:
            raise ValueError(f"P0 clutter clone detected: duplicate asset_id={obj.asset_id!r} on {obj.object_id!r}")
        seen_ids.add(obj.asset_id)
        if obj.mesh_local_path:
            if obj.mesh_local_path in seen_paths:
                raise ValueError(
                    f"P0 clutter clone detected: duplicate mesh_local_path={obj.mesh_local_path!r} on {obj.object_id!r}"
                )
            seen_paths.add(obj.mesh_local_path)
        sha = sha_by_asset_id.get(obj.asset_id)
        if sha:
            if sha in seen_shas:
                raise ValueError(
                    f"P0 clutter clone detected: duplicate asset sha256={sha!r} ({obj.asset_id!r}) on {obj.object_id!r}"
                )
            seen_shas.add(sha)


def validate_scene_referent_uniqueness(
    objects: tuple[ObjectPose3D, ...] | list[ObjectPose3D],
    *,
    target_category: str,
    target_referent: str = "",
    target_object_id: str | None = "target_obj",
    target_present: bool = True,
    subject_category: str | None = None,
    subject_object_id: str | None = None,
    anchor_category: str | None = None,
    anchor_object_id: str | None = None,
) -> None:
    """Hardened referent uniqueness invariant across ALL scene roles (clutter, landmarks, occluders, dressing).

    Asserts that for each queried role (target, subject, anchor), the set of scene objects matching its
    category/referent/synonym group is EXACTLY the expected object ID set (or empty when `target_present=False`).
    """
    non_support = [o for o in objects if o.category.strip().lower() not in ("desk", "table")]
    role_specs: list[tuple[str, str, str, set[str]]] = []
    if target_category.strip() or target_referent.strip():
        expected_t = {target_object_id} if (target_present and target_object_id) else set()
        role_specs.append(("target", target_category, target_referent, expected_t))
    if subject_category and subject_category.strip():
        expected_s = {subject_object_id} if subject_object_id else set()
        role_specs.append(("subject", subject_category, "", expected_s))
    if anchor_category and anchor_category.strip():
        expected_a = {anchor_object_id} if anchor_object_id else set()
        role_specs.append(("anchor", anchor_category, "", expected_a))

    for role_name, role_cat, role_ref, expected_ids in role_specs:
        role_keys = _canonical_referent_keys(role_cat, role_ref)
        matched_ids: set[str] = set()
        for obj in non_support:
            obj_cat = (obj.category_noun or obj.category).strip().lower()
            obj_keys = _canonical_referent_keys(obj_cat, obj.label)
            if _referent_keys_overlap(role_keys, obj_keys):
                matched_ids.add(obj.object_id)
        unexpected = sorted(matched_ids - expected_ids)
        if unexpected:
            raise ValueError(
                f"Referent uniqueness collision for {role_name} ({role_cat!r}/{role_ref!r}): "
                f"unexpected scene object(s) {unexpected} match queried referent (expected={sorted(expected_ids)})"
            )
        if expected_ids and any(o.object_id in expected_ids for o in non_support):
            missing = sorted(expected_ids - matched_ids)
            if missing:
                raise ValueError(
                    f"Referent uniqueness mismatch for {role_name} ({role_cat!r}): expected {missing} did not match"
                )


def validate_no_clutter_category_collision(
    objects: tuple[ObjectPose3D, ...] | list[ObjectPose3D],
    *,
    target_category: str,
    subject_category: str | None = None,
    anchor_category: str | None = None,
) -> None:
    """P0-2 hard invariant: NO clutter/distractor item may collide (exact or synonym) with {target}/{subject}/{anchor}."""
    protected_raw = [
        c.strip().lower() for c in (target_category, subject_category, anchor_category) if c and c.strip()
    ]
    protected_keys: set[str] = set()
    for p in protected_raw:
        protected_keys.update(_canonical_referent_keys(p))
    for obj in objects:
        if not obj.is_clutter:
            continue
        noun = (obj.category_noun or obj.category).strip().lower()
        obj_keys = _canonical_referent_keys(noun, obj.label)
        if noun in protected_raw or _referent_keys_overlap(obj_keys, protected_keys):
            raise ValueError(
                f"P0-2 clutter category collision: clutter object {obj.object_id!r} has category_noun={noun!r} "
                f"which overlaps protected query categories {sorted(set(protected_raw))}"
            )


def reject_dropped_shelf_floor_support(relation_type: str) -> None:
    """Guard enforcing 0% Shelf/Floor Support ('world' height/support) in active generation."""
    lowered = relation_type.strip().lower()
    if any(tok in lowered for tok in ("shelf", "floor_support", "world_height", "support_height")):
        raise ValueError(
            f"Relation {relation_type!r} is disabled in v4.5-Lean/v5 (Shelf/Floor Support share is strictly 0%)"
        )


def certify_visibility_tier(
    stats: ObjectVisibilityStats,
    *,
    is_subject_torso: bool = False,
    is_opaque_enclosure: bool = False,
    is_bundle_c_sliver: bool = False,
) -> tuple[ObservabilityTier, str]:
    """Layer V: classify lossless IndexOB + post-560-resize connected-component visibility.

    - visible_pixels == 0 -> hidden ("O-Exact" if is_opaque_enclosure else "O-Approx")
    - unoccluded_ratio in (0, 0.15) -> dropped ("rejected")
    - largest connected component min side post-560-resize < 28.0 px -> dropped ("rejected")
    - unoccluded_ratio in [0.15, 0.45) and rms_contrast >= 0.14 and >= 28x28 px -> "visible_messy_sliver"
      (when `is_bundle_c_sliver=True`, additionally enforces [0.18, 0.40])
    - unoccluded_ratio >= 0.45 and >= 28x28 px -> "visible_clear"
    """
    if stats.visible_pixels < 0:
        return "rejected", f"negative_visible_pixels={stats.visible_pixels}"
    if stats.visible_pixels == 0:
        tier: ObservabilityTier = "O-Exact" if is_opaque_enclosure else "O-Approx"
        return tier, "zero_visible_pixels"
    if stats.unoccluded_pixels_solo <= 0 or stats.visible_pixels > stats.unoccluded_pixels_solo:
        return (
            "rejected",
            f"invalid_solo_mask(vis={stats.visible_pixels},solo={stats.unoccluded_pixels_solo})",
        )
    if not math.isfinite(stats.depth_q50_m) or stats.depth_q50_m <= 0.0:
        return "rejected", f"invalid_depth(depth_q50_m={stats.depth_q50_m})"
    if not math.isfinite(stats.luminance_rms_contrast):
        return "rejected", f"invalid_contrast({stats.luminance_rms_contrast})"

    eff_min_side_px = (
        stats.largest_component_min_side_px
        if stats.largest_component_min_side_px is not None
        else stats.post_resize_min_side_px
    )
    ratio = stats.unoccluded_ratio
    if is_subject_torso:
        if ratio < MIN_TORSO_VISIBLE_RATIO:
            return "rejected", f"torso_ratio={ratio:.3f}<{MIN_TORSO_VISIBLE_RATIO}"
        if not stats.front_back_landmarks_visible:
            return "rejected", "torso_front_back_landmarks_occluded"
        if stats.luminance_rms_contrast < MIN_TORSO_LUMINANCE_CONTRAST:
            return "rejected", f"torso_silhouette_contrast={stats.luminance_rms_contrast:.3f}"
        if eff_min_side_px < MIN_POST_RESIZE_SIDE_PX:
            return "rejected", f"torso_too_small_px={eff_min_side_px:.1f}<{MIN_POST_RESIZE_SIDE_PX}"
        return "visible_clear", "ok"

    if ratio < MIN_ANSWERABLE_VISIBLE_RATIO:
        return "rejected", f"dropped_partial_visibility(ratio={ratio:.4f}<{MIN_ANSWERABLE_VISIBLE_RATIO})"

    if eff_min_side_px < MIN_POST_RESIZE_SIDE_PX:
        return (
            "rejected",
            f"below_post_resize_min_px(cc_px={eff_min_side_px:.1f}<{MIN_POST_RESIZE_SIDE_PX})",
        )

    if is_bundle_c_sliver:
        if not (BUNDLE_C_SLIVER_MIN_RATIO <= ratio <= BUNDLE_C_SLIVER_MAX_RATIO):
            return (
                "rejected",
                f"bundle_c_sliver_ratio={ratio:.4f}_outside_[{BUNDLE_C_SLIVER_MIN_RATIO},{BUNDLE_C_SLIVER_MAX_RATIO}]",
            )
        if stats.luminance_rms_contrast < SLIVER_MIN_RMS_CONTRAST:
            return (
                "rejected",
                f"sliver_low_rms_contrast={stats.luminance_rms_contrast:.3f}<{SLIVER_MIN_RMS_CONTRAST}",
            )
        return "visible_messy_sliver", f"bundle_c_sliver_ratio={ratio:.3f}"

    if ratio >= MIN_CLEAR_VISIBLE_RATIO:
        return "visible_clear", "ok"

    if stats.luminance_rms_contrast < SLIVER_MIN_RMS_CONTRAST:
        return (
            "rejected",
            f"sliver_low_rms_contrast={stats.luminance_rms_contrast:.3f}<{SLIVER_MIN_RMS_CONTRAST}",
        )
    return "visible_messy_sliver", f"messy_sliver_ratio={ratio:.3f}"


def certify_subject_left_right(
    subject: ObjectPose3D,
    target: ObjectPose3D,
    subject_vis: ObjectVisibilityStats,
    target_vis: ObjectVisibilityStats,
) -> CertResult:
    """Layer G+V: Torso-centric left/right with bilateral sagittal clearance >= 18 deg and lateral margin."""
    if not subject.has_intrinsic_front:
        return CertResult(False, None, "rejected", "subject_lacks_intrinsic_front", {})
    if abs(subject.head_torso_yaw_deg) > MAX_HEAD_TORSO_YAW_DEG:
        return CertResult(
            False,
            None,
            "rejected",
            f"head_torso_yaw={subject.head_torso_yaw_deg:.1f}>{MAX_HEAD_TORSO_YAW_DEG}",
            {},
        )

    sub_tier, sub_reason = certify_visibility_tier(subject_vis, is_subject_torso=True)
    if sub_tier != "visible_clear":
        return CertResult(False, None, "rejected", f"subject_vis:{sub_reason}", {})

    tgt_tier, tgt_reason = certify_visibility_tier(target_vis)
    if not is_answerable_tier(tgt_tier):
        return CertResult(False, None, "rejected", f"target_vis:{tgt_reason}", {})

    up = _normalize(np.asarray(subject.up_world, dtype=np.float64))
    fwd_raw = np.asarray(subject.forward_world, dtype=np.float64)
    fwd = _normalize(fwd_raw - float(np.dot(fwd_raw, up)) * up)
    # Right-handed world coordinates (+Z up): subject's right = forward x up
    right = _normalize(np.cross(fwd, up))

    delta = np.asarray(target.position_world, dtype=np.float64) - np.asarray(subject.position_world, dtype=np.float64)
    delta_horiz = delta - float(np.dot(delta, up)) * up
    horiz_dist = float(np.linalg.norm(delta_horiz))
    if horiz_dist <= 1.0e-6:
        return CertResult(False, None, "rejected", "zero_horizontal_offset", {})

    lateral = float(np.dot(delta_horiz, right))
    forward_comp = float(np.dot(delta_horiz, fwd))
    yaw_deg = math.degrees(math.atan2(lateral, forward_comp))
    sagittal_clearance_deg = min(abs(yaw_deg), 180.0 - abs(yaw_deg))
    min_req_lateral = max(MIN_LATERAL_MARGIN_M, MIN_LATERAL_SUBJECT_WIDTH_FRAC * subject.width_m)

    margins = {
        "lateral_m": round(lateral, 4),
        "abs_lateral_m": round(abs(lateral), 4),
        "min_req_lateral_m": round(min_req_lateral, 4),
        "sagittal_clearance_deg": round(sagittal_clearance_deg, 2),
        "target_unoccluded_ratio": round(target_vis.unoccluded_ratio, 4),
        "target_post_resize_px": round(target_vis.post_resize_min_side_px, 2),
    }
    if sagittal_clearance_deg < MIN_SAGITTAL_YAW_DEG:
        return CertResult(
            False, None, "rejected", f"sagittal_clearance={sagittal_clearance_deg:.1f}<{MIN_SAGITTAL_YAW_DEG}", margins
        )
    if abs(lateral) < min_req_lateral:
        return CertResult(False, None, "rejected", f"lateral={abs(lateral):.3f}<{min_req_lateral:.3f}", margins)

    label = "right" if lateral > 0.0 else "left"
    return CertResult(True, label, tgt_tier, "ok", margins)


def certify_directed_anchor_left_right(
    subject: ObjectPose3D,
    anchor: ObjectPose3D,
    target: ObjectPose3D,
    subject_vis: ObjectVisibilityStats,
    anchor_vis: ObjectVisibilityStats,
    target_vis: ObjectVisibilityStats,
) -> CertResult:
    """Layer G+V (P0-8): Directed-anchor T3 ('standing at {subject} facing {anchor}: is {target} left or right?')."""
    sub_tier, sub_reason = certify_visibility_tier(subject_vis)
    if sub_tier != "visible_clear":
        return CertResult(False, None, "rejected", f"subject_vis:{sub_reason}", {})
    anc_tier, anc_reason = certify_visibility_tier(anchor_vis)
    if anc_tier != "visible_clear":
        return CertResult(False, None, "rejected", f"anchor_vis:{anc_reason}", {})
    tgt_tier, tgt_reason = certify_visibility_tier(target_vis)
    if not is_answerable_tier(tgt_tier):
        return CertResult(False, None, "rejected", f"target_vis:{tgt_reason}", {})

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    p_sub = np.asarray(subject.position_world, dtype=np.float64)
    p_anc = np.asarray(anchor.position_world, dtype=np.float64)
    p_tgt = np.asarray(target.position_world, dtype=np.float64)

    look_raw = p_anc - p_sub
    look_horiz = look_raw - float(np.dot(look_raw, up)) * up
    anchor_dist = float(np.linalg.norm(look_horiz))
    if anchor_dist < MIN_DIRECTED_ANCHOR_DIST_M:
        return CertResult(
            False, None, "rejected", f"anchor_too_close={anchor_dist:.3f}<{MIN_DIRECTED_ANCHOR_DIST_M}", {}
        )
    fwd = _normalize(look_horiz)
    right = _normalize(np.cross(fwd, up))

    delta = p_tgt - p_sub
    delta_horiz = delta - float(np.dot(delta, up)) * up
    if float(np.linalg.norm(delta_horiz)) <= 1.0e-6:
        return CertResult(False, None, "rejected", "zero_horizontal_offset", {})

    lateral = float(np.dot(delta_horiz, right))
    forward_comp = float(np.dot(delta_horiz, fwd))
    yaw_deg = math.degrees(math.atan2(lateral, forward_comp))
    sagittal_clearance_deg = min(abs(yaw_deg), 180.0 - abs(yaw_deg))
    min_req_lateral = max(MIN_LATERAL_MARGIN_M, MIN_LATERAL_SUBJECT_WIDTH_FRAC * subject.width_m)

    margins = {
        "anchor_dist_m": round(anchor_dist, 4),
        "lateral_m": round(lateral, 4),
        "abs_lateral_m": round(abs(lateral), 4),
        "min_req_lateral_m": round(min_req_lateral, 4),
        "sagittal_clearance_deg": round(sagittal_clearance_deg, 2),
        "target_unoccluded_ratio": round(target_vis.unoccluded_ratio, 4),
    }
    if sagittal_clearance_deg < MIN_SAGITTAL_YAW_DEG:
        return CertResult(
            False, None, "rejected", f"sagittal_clearance={sagittal_clearance_deg:.1f}<{MIN_SAGITTAL_YAW_DEG}", margins
        )
    if abs(lateral) < min_req_lateral:
        return CertResult(False, None, "rejected", f"lateral={abs(lateral):.3f}<{min_req_lateral:.3f}", margins)

    label = "right" if lateral > 0.0 else "left"
    return CertResult(True, label, tgt_tier, "ok", margins)


def _interval_1d_iou(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    inter = max(0.0, min(a_max, b_max) - max(a_min, b_min))
    union = max(a_max, b_max) - min(a_min, b_min)
    if union <= 1.0e-9:
        return 1.0
    return inter / union


def certify_camera_left_right(
    vis_a: ObjectVisibilityStats,
    vis_b: ObjectVisibilityStats,
) -> CertResult:
    """Layer G+V: Post-crop image-projected left/right with >=10% center gap and 1D X-IoU <= 0.10."""
    tier_a, reason_a = certify_visibility_tier(vis_a)
    tier_b, reason_b = certify_visibility_tier(vis_b)
    if not is_answerable_tier(tier_a):
        return CertResult(False, None, "rejected", f"vis_a:{reason_a}", {})
    if not is_answerable_tier(tier_b):
        return CertResult(False, None, "rejected", f"vis_b:{reason_b}", {})

    gap = vis_b.proj_u_center_norm - vis_a.proj_u_center_norm
    x_iou = _interval_1d_iou(
        vis_a.proj_x_min_norm, vis_a.proj_x_max_norm, vis_b.proj_x_min_norm, vis_b.proj_x_max_norm
    )
    margins = {
        "center_gap_norm": round(abs(gap), 4),
        "x_iou_1d": round(x_iou, 4),
        "min_post_resize_px": round(min(vis_a.post_resize_min_side_px, vis_b.post_resize_min_side_px), 2),
    }
    if abs(gap) < MIN_IMAGE_X_GAP_NORM:
        return CertResult(False, None, "rejected", f"center_gap={abs(gap):.3f}<{MIN_IMAGE_X_GAP_NORM}", margins)
    if x_iou > MAX_IMAGE_1D_X_IOU:
        return CertResult(False, None, "rejected", f"x_iou={x_iou:.3f}>{MAX_IMAGE_1D_X_IOU}", margins)

    tier: ObservabilityTier = "visible_messy_sliver" if "visible_messy_sliver" in (tier_a, tier_b) else "visible_clear"
    label = "left" if gap > 0.0 else "right"
    return CertResult(True, label, tier, "ok", margins)


def compute_max_patch_sum_u8_diff(abs_diff: np.ndarray, *, patch_size: int = 16) -> tuple[int, int, int]:
    """Compute exact integer stride-1 `ph x pw` sliding-window RGB abs-diff sum via an int64 2D SAT.

    Returns `(max_rgb_sum, ph, pw)`. Exact per-channel patch mean is `max_rgb_sum / (3 * ph * pw)`.
    For a full 16x16 patch (`3 * 16 * 16 = 768`), `mean <= 2.0` holds iff `max_rgb_sum <= 1536`.
    """
    if abs_diff.ndim != 3 or abs_diff.shape[2] != 3 or abs_diff.size == 0:
        raise ValueError(f"Expected non-empty HxWx3 abs_diff array, got shape={abs_diff.shape}")
    ph = min(int(patch_size), int(abs_diff.shape[0]))
    pw = min(int(patch_size), int(abs_diff.shape[1]))
    if ph <= 0 or pw <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    pix_rgb_sum = abs_diff.sum(axis=2, dtype=np.int64)
    sat = np.pad(pix_rgb_sum, ((1, 0), (1, 0)), mode="constant", constant_values=0)
    sat = sat.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
    window_sums = sat[ph:, pw:] - sat[:-ph, pw:] - sat[ph:, :-pw] + sat[:-ph, :-pw]
    return int(window_sums.max()), ph, pw


def compute_max_patch_mean_u8_diff(abs_diff: np.ndarray, *, patch_size: int = 16) -> float:
    """Compute exact stride-1 `patch_size x patch_size` sliding-window mean of per-channel abs diffs via int64 2D SAT."""
    max_rgb_sum, ph, pw = compute_max_patch_sum_u8_diff(abs_diff, patch_size=patch_size)
    return float(max_rgb_sum) / float(3 * ph * pw)


def _validate_u8_rgb_pair(
    img1: np.ndarray,
    img2: np.ndarray,
    stage_name: str,
) -> str | None:
    """Fail-closed validation for counterfactual uint8 HxWx3 RGB pairs before int16 subtraction."""
    for idx, arr in ((1, img1), (2, img2)):
        if not isinstance(arr, np.ndarray):
            return f"{stage_name}_img{idx}_not_ndarray({type(arr).__name__})"
        if arr.size == 0:
            return f"{stage_name}_img{idx}_empty"
        if arr.dtype != np.uint8:
            return f"{stage_name}_img{idx}_invalid_dtype({arr.dtype})"
        if arr.ndim != 3 or arr.shape[2] != 3:
            return f"{stage_name}_img{idx}_not_rgb(shape={arr.shape})"
    if img1.shape != img2.shape:
        return f"{stage_name}_shape_mismatch({img1.shape}!={img2.shape})"
    return None


def _compute_stage_diff_metrics(img1_u8: np.ndarray, img2_u8: np.ndarray) -> dict[str, int | float]:
    """Compute exact unrounded per-channel 8-bit abs-diff sums & display metrics on a validated uint8 RGB pair."""
    diff = np.abs(img1_u8.astype(np.int16) - img2_u8.astype(np.int16))
    max_u8_int = int(diff.max())
    abs_diff_sum_int = int(diff.sum(dtype=np.int64))
    total_channels = int(diff.size)
    mean_u8_raw = float(abs_diff_sum_int) / float(total_channels)
    p99_u8_raw = float(np.percentile(diff, 99.0))
    patch16_sum_int, patch16_h, patch16_w = compute_max_patch_sum_u8_diff(diff, patch_size=16)
    patch16_mean_raw = float(patch16_sum_int) / float(3 * patch16_h * patch16_w)
    return {
        # Exact unrounded values used for threshold certification (NEVER compare rounded display floats!)
        "max_u8_int": max_u8_int,
        "abs_diff_sum_int": abs_diff_sum_int,
        "total_channels_int": total_channels,
        "mean_abs_u8_raw": mean_u8_raw,
        "p99_abs_u8_raw": p99_u8_raw,
        "patch16_rgb_sum_int": patch16_sum_int,
        "patch16_channels_int": 3 * patch16_h * patch16_w,
        "patch16_mean_u8_raw": patch16_mean_raw,
        # Rounded display values for JSON certificate margins ONLY
        "max_u8_diff": float(max_u8_int),
        "mean_abs_u8_diff": round(mean_u8_raw, 5),
        "p99_abs_u8_diff": round(p99_u8_raw, 5),
        "max_16x16_patch_mean_u8_diff": round(patch16_mean_raw, 5),
        "max_float_diff": round(max_u8_int / 255.0, 6),
    }


def _evaluate_stage_layer_o(
    metrics: dict[str, int | float],
    *,
    is_opaque_enclosure: bool,
    stage_name: str,
) -> tuple[bool, ObservabilityTier, str]:
    """Evaluate frozen Phase-0 Layer O thresholds using exact unrounded integer/float comparisons."""
    max_u8_int = int(metrics["max_u8_int"])
    abs_diff_sum_int = int(metrics["abs_diff_sum_int"])
    total_channels = int(metrics["total_channels_int"])
    mean_u8_raw = float(metrics["mean_abs_u8_raw"])
    p99_u8_raw = float(metrics["p99_abs_u8_raw"])
    patch16_rgb_sum = int(metrics["patch16_rgb_sum_int"])
    patch16_channels = int(metrics["patch16_channels_int"])
    patch16_mean_raw = float(metrics["patch16_mean_u8_raw"])

    if is_opaque_enclosure:
        if max_u8_int == 0:
            return True, "O-Exact", "opaque_enclosure_byte_identical"
        # Exact integer check for mean <= 0.05 (20 * sum <= total_channels) & unrounded p99 == 0.0!
        if (
            max_u8_int <= O_EXACT_DOWNGRADE_MAX_U8_DIFF
            and (20 * abs_diff_sum_int <= total_channels)
            and p99_u8_raw == O_EXACT_DOWNGRADE_MAX_P99_U8_DIFF
        ):
            return True, "O-Approx", "opaque_enclosure_oidn_1lsb_downgraded_to_o_approx"
        return (
            False,
            "rejected",
            f"opaque_enclosure_requires_exact_zero_diff({stage_name}:max={max_u8_int},mean={mean_u8_raw:.6f},p99={p99_u8_raw:.4f})",
        )

    # Exact integer checks:
    #   - mean <= 0.5  iff 2 * sum(absdiff) <= 3 * W * H
    #   - patch16 <= 2.0 iff max_patch16_rgb_sum <= 2 * 3 * ph * pw (1536 for 16x16)
    #   - unrounded p99 <= 2.0, exact int max <= 8
    mean_ok = (2 * abs_diff_sum_int) <= total_channels
    p99_ok = p99_u8_raw <= MAX_O_APPROX_P99_ABS_U8_DIFF
    patch16_ok = patch16_rgb_sum <= (2 * patch16_channels)
    max_ok = max_u8_int <= MAX_O_APPROX_UINT8_DIFF
    if mean_ok and p99_ok and patch16_ok and max_ok:
        return True, "O-Approx", "open_scene_evidence_limited"
    return (
        False,
        "rejected",
        (
            f"counterfactual_pixel_leak({stage_name}:"
            f"mean={mean_u8_raw:.6f}/{MAX_O_APPROX_MEAN_ABS_U8_DIFF},"
            f"p99={p99_u8_raw:.4f}/{MAX_O_APPROX_P99_ABS_U8_DIFF},"
            f"patch16={patch16_mean_raw:.6f}/{MAX_O_APPROX_PATCH_16X16_MEAN_U8_DIFF},"
            f"max={max_u8_int}/{MAX_O_APPROX_UINT8_DIFF})"
        ),
    )


def certify_counterfactual_occlusion(
    img_world1_resized_u8: np.ndarray,
    img_world2_resized_u8: np.ndarray,
    vis_world1: ObjectVisibilityStats,
    vis_world2: ObjectVisibilityStats,
    answer_world1: str,
    answer_world2: str,
    *,
    is_opaque_enclosure: bool = False,
    has_mirrors_or_glass: bool = False,
    pre_encode_world1_u8: np.ndarray | None = None,
    pre_encode_world2_u8: np.ndarray | None = None,
    structural_target_deleted: bool = True,
    world1_pass_id: str | None = None,
    world2_pass_id: str | None = None,
    require_dual_stage: bool = True,
) -> CertResult:
    """Layer O: Dual-stage fail-closed O-Exact (opaque enclosure) or 4-metric O-Approx (open desk).

    Evaluates frozen Phase-0 thresholds independently using exact unrounded integer/float checks on
    BOTH `pre_encode` AND `decoded` (`img_world1_resized_u8`, `img_world2_resized_u8`). Fails closed
    whenever `require_dual_stage=True` (production default) and either pre-encode image is missing:
      - Sealed `O-Exact`: strictly `max_u8 == 0` at BOTH `pre_encode` AND `decoded`.
      - Sealed sparse downgrade to `O-Approx` (dual-stage): iff `pre_encode` proves the sparse
        1-LSB CUDA `atomicAdd` floor (`max_u8 <= 1`, `20 * sum <= 3*W*H`, `p99 == 0.0`) AND `decoded`
        passes ALL FOUR frozen `O-Approx` limits (`2 * sum <= 3*W*H`, `p99 <= 2.0`,
        `patch16_rgb_sum <= 1536`, `max_u8 <= 8`).
      - Open `O-Approx`: exact unrounded `mean <= 0.5`, `p99 <= 2.0`, `max_16x16_patch_mean <= 2.0`,
        `max_u8 <= 8` at both stages, plus `|M_vis| == 0`, nonempty present-target solo silhouette
        (`solo > 0`), and explicit structural deletion provenance.
    """
    if answer_world1 == answer_world2:
        return CertResult(False, None, "rejected", "counterfactual_worlds_share_same_answer", {})
    if has_mirrors_or_glass:
        return CertResult(False, None, "rejected", "scene_contains_mirror_or_glass_leakage", {})
    if not structural_target_deleted:
        return CertResult(False, None, "rejected", "target_not_structurally_deleted", {})
    if world1_pass_id is not None and world2_pass_id is not None and world1_pass_id == world2_pass_id:
        return CertResult(False, None, "rejected", f"duplicate_world_pass_id({world1_pass_id})", {})
    if vis_world1.unoccluded_pixels_solo <= 0:
        return CertResult(
            False,
            None,
            "rejected",
            f"present_target_outside_solo_frame(solo={vis_world1.unoccluded_pixels_solo})",
            {},
        )
    if vis_world1.visible_pixels != 0 or vis_world2.visible_pixels != 0:
        return CertResult(
            False,
            None,
            "rejected",
            f"target_pixels_leaked(w1={vis_world1.visible_pixels},w2={vis_world2.visible_pixels})",
            {},
        )

    dec_err = _validate_u8_rgb_pair(img_world1_resized_u8, img_world2_resized_u8, "decoded")
    if dec_err is not None:
        return CertResult(False, None, "rejected", f"invalid_counterfactual_image({dec_err})", {})

    has_pre1 = pre_encode_world1_u8 is not None
    has_pre2 = pre_encode_world2_u8 is not None
    if not require_dual_stage:
        return CertResult(False, None, "rejected", "dual_stage_pre_encode_unconditional", {})
    if has_pre1 != has_pre2:
        return CertResult(False, None, "rejected", "incomplete_dual_stage_pre_encode_pair", {})
    if not (has_pre1 and has_pre2):
        return CertResult(False, None, "rejected", "missing_dual_stage_pre_encode_pair", {})

    dec_metrics = _compute_stage_diff_metrics(img_world1_resized_u8, img_world2_resized_u8)
    margins: dict[str, float] = {
        "max_u8_diff": float(dec_metrics["max_u8_diff"]),
        "mean_u8_diff": float(dec_metrics["mean_abs_u8_diff"]),
        "mean_abs_u8_diff": float(dec_metrics["mean_abs_u8_diff"]),
        "p99_abs_u8_diff": float(dec_metrics["p99_abs_u8_diff"]),
        "max_16x16_patch_mean_u8_diff": float(dec_metrics["max_16x16_patch_mean_u8_diff"]),
        "max_float_diff": float(dec_metrics["max_float_diff"]),
        "is_opaque_enclosure": 1.0 if is_opaque_enclosure else 0.0,
        "structural_target_deleted": 1.0,
        "dual_stage_checked": 1.0 if (has_pre1 and has_pre2) else 0.0,
    }

    dec_ok, dec_tier, dec_reason = _evaluate_stage_layer_o(
        dec_metrics, is_opaque_enclosure=is_opaque_enclosure, stage_name="decoded"
    )

    if has_pre1 and has_pre2:
        assert pre_encode_world1_u8 is not None and pre_encode_world2_u8 is not None
        pre_err = _validate_u8_rgb_pair(pre_encode_world1_u8, pre_encode_world2_u8, "pre_encode")
        if pre_err is not None:
            return CertResult(False, None, "rejected", f"invalid_counterfactual_image({pre_err})", margins)
        if pre_encode_world1_u8.shape != img_world1_resized_u8.shape:
            return CertResult(
                False,
                None,
                "rejected",
                f"dual_stage_shape_mismatch(pre={pre_encode_world1_u8.shape},dec={img_world1_resized_u8.shape})",
                margins,
            )
        pre_metrics = _compute_stage_diff_metrics(pre_encode_world1_u8, pre_encode_world2_u8)
        margins.update(
            {
                "pre_encode_max_u8_diff": float(pre_metrics["max_u8_diff"]),
                "pre_encode_mean_abs_u8_diff": float(pre_metrics["mean_abs_u8_diff"]),
                "pre_encode_p99_abs_u8_diff": float(pre_metrics["p99_abs_u8_diff"]),
                "pre_encode_max_16x16_patch_mean_u8_diff": float(pre_metrics["max_16x16_patch_mean_u8_diff"]),
            }
        )
        pre_ok, pre_tier, pre_reason = _evaluate_stage_layer_o(
            pre_metrics, is_opaque_enclosure=is_opaque_enclosure, stage_name="pre_encode"
        )
        if not pre_ok:
            return CertResult(False, None, "rejected", pre_reason, margins)
        if is_opaque_enclosure:
            if pre_tier == "O-Exact" and dec_tier == "O-Exact":
                return CertResult(True, "unknown", "O-Exact", "opaque_enclosure_byte_identical", margins)
            # Pre-encode proved <= 1-LSB CUDA floor (zero enclosure leak); allow honest O-Approx downgrade
            # iff decoded output ALSO passes all 4 frozen O-Approx limits!
            dec_approx_ok, _, _ = _evaluate_stage_layer_o(dec_metrics, is_opaque_enclosure=False, stage_name="decoded")
            if not dec_approx_ok:
                return CertResult(
                    False,
                    None,
                    "rejected",
                    (
                        "opaque_enclosure_requires_exact_zero_diff("
                        f"decoded:max={int(dec_metrics['max_u8_int'])},"
                        f"mean={float(dec_metrics['mean_abs_u8_raw']):.6f},"
                        f"p99={float(dec_metrics['p99_abs_u8_raw']):.4f},"
                        f"patch16={float(dec_metrics['patch16_mean_u8_raw']):.6f})"
                    ),
                    margins,
                )
            return CertResult(
                True,
                "unknown",
                "O-Approx",
                "opaque_enclosure_oidn_1lsb_downgraded_to_o_approx",
                margins,
            )
        if not dec_ok:
            return CertResult(False, None, "rejected", dec_reason, margins)
        return CertResult(True, "unknown", "O-Approx", "open_scene_evidence_limited", margins)

    return CertResult(False, None, "rejected", "missing_dual_stage_pre_encode_pair", margins)


def certify_two_view_covisibility(
    landmark_vis_view1: dict[str, ObjectVisibilityStats],
    landmark_vis_view2: dict[str, ObjectVisibilityStats],
    *,
    min_shared_landmarks: int = 2,
) -> tuple[bool, list[str]]:
    """Layer V: Two-view pairs require >= 2 shared co-visible clear landmarks."""
    shared = []
    for lid in sorted(set(landmark_vis_view1) & set(landmark_vis_view2)):
        t1, _ = certify_visibility_tier(landmark_vis_view1[lid])
        t2, _ = certify_visibility_tier(landmark_vis_view2[lid])
        if t1 == "visible_clear" and t2 == "visible_clear":
            shared.append(lid)
    return len(shared) >= min_shared_landmarks, shared


def certify_two_view_reconciliation(
    vis_view1: ObjectVisibilityStats,
    vis_view2: ObjectVisibilityStats,
    landmark_vis_view1: dict[str, ObjectVisibilityStats],
    landmark_vis_view2: dict[str, ObjectVisibilityStats],
    *,
    visible_answer: InspectAnswer = "yes",
    still_hidden_next: NextViewAction = "left",
    still_hidden_valid_next: tuple[str, ...] = ("left",),
    still_hidden_origin: ActionOriginView = "photo2",
    is_opaque_enclosure: bool = False,
    require_first_witness: bool = False,
) -> TwoViewCertResult:
    """Certify T2 two-view reconciliation including P0-4 order swaps (`view1_visible, view2_hidden -> photo1`)."""
    covis_ok, shared = certify_two_view_covisibility(landmark_vis_view1, landmark_vis_view2)
    if not covis_ok:
        return TwoViewCertResult(
            passed=False,
            sub_bucket=None,
            evidence="hidden",
            seen="none",
            answer="unknown",
            next_action="none",
            valid_next=("none",),
            tier="rejected",
            shared_landmarks=tuple(shared),
            reason=f"insufficient_shared_landmarks({len(shared)}<2)",
            valid_seen=("none",),
            action_origin_view=still_hidden_origin,
        )

    t1, r1 = certify_visibility_tier(vis_view1, is_opaque_enclosure=is_opaque_enclosure)
    t2, r2 = certify_visibility_tier(vis_view2, is_opaque_enclosure=is_opaque_enclosure)
    if t1 == "rejected" or t2 == "rejected":
        return TwoViewCertResult(
            passed=False,
            sub_bucket=None,
            evidence="hidden",
            seen="none",
            answer="unknown",
            next_action="none",
            valid_next=("none",),
            tier="rejected",
            shared_landmarks=tuple(shared),
            reason=f"ambiguous_visibility(v1={r1},v2={r2})",
            valid_seen=("none",),
            action_origin_view=still_hidden_origin,
        )

    v1_hidden = vis_view1.visible_pixels == 0
    v2_hidden = vis_view2.visible_pixels == 0

    if v1_hidden and is_answerable_tier(t2):
        return TwoViewCertResult(
            passed=True,
            sub_bucket="reveals",
            evidence="visible",
            seen="photo2",
            answer=visible_answer,
            next_action="none",
            valid_next=("none",),
            tier=t2,
            shared_landmarks=tuple(shared),
            reason="view2_reveals_hidden_target",
            valid_seen=("photo2",),
            action_origin_view="photo2",
        )

    if is_answerable_tier(t1) and v2_hidden:
        return TwoViewCertResult(
            passed=True,
            sub_bucket="reveals_order_swap",
            evidence="visible",
            seen="photo1",
            answer=visible_answer,
            next_action="none",
            valid_next=("none",),
            tier=t1,
            shared_landmarks=tuple(shared),
            reason="view1_visible_view2_hidden_order_swap",
            valid_seen=("photo1",),
            action_origin_view="photo2",
        )

    if v1_hidden and v2_hidden:
        if still_hidden_next == "none":
            return TwoViewCertResult(
                passed=False,
                sub_bucket=None,
                evidence="hidden",
                seen="none",
                answer="unknown",
                next_action="none",
                valid_next=("none",),
                tier="rejected",
                shared_landmarks=tuple(shared),
                reason="still_hidden_requires_resolving_next_action",
                valid_seen=("none",),
                action_origin_view=still_hidden_origin,
            )
        return TwoViewCertResult(
            passed=True,
            sub_bucket="still_hidden",
            evidence="hidden",
            seen="none",
            answer="unknown",
            next_action=still_hidden_next,
            valid_next=still_hidden_valid_next,
            tier=t2,
            shared_landmarks=tuple(shared),
            reason="still_hidden_in_both_views",
            valid_seen=("none",),
            action_origin_view=still_hidden_origin,
        )

    if is_answerable_tier(t1) and is_answerable_tier(t2):
        worst_tier: ObservabilityTier = (
            "visible_messy_sliver" if "visible_messy_sliver" in (t1, t2) else "visible_clear"
        )
        v_seen: tuple[str, ...] = ("photo1",) if require_first_witness else ("photo1", "photo2")
        return TwoViewCertResult(
            passed=True,
            sub_bucket="consistent",
            evidence="visible",
            seen="photo1",
            answer=visible_answer,
            next_action="none",
            valid_next=("none",),
            tier=worst_tier,
            shared_landmarks=tuple(shared),
            reason="consistent_visible_across_views",
            valid_seen=v_seen,
            action_origin_view="photo2",
        )

    return TwoViewCertResult(
        passed=False,
        sub_bucket=None,
        evidence="hidden",
        seen="none",
        answer="unknown",
        next_action="none",
        valid_next=("none",),
        tier="rejected",
        shared_landmarks=tuple(shared),
        reason="unhandled_two_view_state",
        valid_seen=("none",),
        action_origin_view=still_hidden_origin,
    )
