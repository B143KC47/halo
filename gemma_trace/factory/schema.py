"""Typed schemas for TRACE-Factory v5 / v4.5-Lean 3D scenes, G-V-O-L certificates, bundles, and licensing."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ALLOWED_LICENSES = frozenset({"CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0"})
PINNED_PROCESSOR_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"

# Active reference frames (Shelf/Floor Support "world" dropped to 0%).
ReferenceFrame = Literal["subject", "camera"]
EnvironmentKind = Literal["indoor", "outdoor"]
TaskFamily = Literal["T1", "T2", "T3"]
OutputMode = Literal["inspect", "mcq_bare"]
PartitionName = Literal["train", "val", "sealed_test"]
BundleType = Literal["bundle_A_occ", "bundle_B_frame", "bundle_C_sliver", "bundle_D_twoview"]
ActionOriginView = Literal["photo1", "photo2"]

ObservabilityTier = Literal[
    "visible_clear",
    "visible_messy_sliver",
    "O-Exact",
    "O-Approx",
    "absent",
    "rejected",
]

InterventionKind = Literal[
    "camera_orbit",
    "subject_rotation",
    "object_swap",
    "occluder_insert",
    "occluder_remove",
    "target_absent",
    "non_resolving_view2",
    "order_swap",
    "sliver_nudge",
]

# Locked 5 single-token Inspect Next-View actions & 4-line enum spaces.
NextViewAction = Literal["left", "right", "above", "behind", "none"]
InspectEvidence = Literal["visible", "hidden", "absent"]
InspectSeen = Literal["photo1", "photo2", "none"]
InspectAnswer = Literal["yes", "no", "unknown", "left", "right"]

MOVE_NEXT_VIEW_ACTIONS: tuple[str, ...] = ("left", "right", "above", "behind")
ALL_NEXT_VIEW_ACTIONS: tuple[str, ...] = ("left", "right", "above", "behind", "none")

INSPECT_EVIDENCE_VALUES: tuple[str, ...] = ("visible", "hidden", "absent")
INSPECT_SEEN_VALUES: tuple[str, ...] = ("photo1", "photo2", "none")
INSPECT_ANSWER_VALUES: tuple[str, ...] = ("yes", "no", "unknown", "left", "right")
INSPECT_NEXT_VALUES: tuple[str, ...] = ALL_NEXT_VIEW_ACTIONS

ALL_INSPECT_ENUM_TOKENS: tuple[str, ...] = (
    "visible",
    "hidden",
    "absent",
    "photo1",
    "photo2",
    "none",
    "yes",
    "no",
    "unknown",
    "left",
    "right",
    "above",
    "behind",
)

MCQ_OPTIONS: tuple[str, ...] = ("A", "B", "C", "D")

# Locked v5 generation mixes (Shelf/Floor Support explicitly 0%).
SHELF_FLOOR_SUPPORT_SHARE: float = 0.0
ACTIVE_ENVIRONMENT_MIX: dict[str, float] = {"indoor": 0.80, "outdoor": 0.20}
ACTIVE_TASK_MIX: dict[str, float] = {"T1": 0.40, "T2": 0.25, "T3": 0.35}
T1_SUB_BUCKET_MIX: dict[str, float] = {
    "hidden": 0.40,
    "messy_visible": 0.25,
    "clear_visible": 0.20,
    "absent": 0.15,
}
T2_SUB_BUCKET_MIX: dict[str, float] = {
    "reveals": 0.60,
    "still_hidden": 0.25,
    "consistent": 0.15,
}
T3_SUB_BUCKET_MIX: dict[str, float] = {
    "facing_camera": 0.50,
    "facing_away": 0.30,
    "side_on": 0.20,
}
T3_FRAME_MIX: dict[str, float] = {"subject": 0.60, "camera": 0.40}
T3_DIRECTED_ANCHOR_SHARE: float = 0.30
T1_T2_SIDE_QUESTION_SHARE: float = 0.40
OUTPUT_MODE_MIX: dict[str, float] = {"inspect": 0.65, "mcq_bare": 0.35}
NEXT_VIEW_TARGET_QUOTAS: dict[str, float] = {
    "left": 0.30,
    "right": 0.30,
    "above": 0.25,
    "behind": 0.15,
}

# Unified Visibility Contract & P1-10 connected-component / sliver contrast constants.
MIN_ANSWERABLE_VISIBLE_RATIO: float = 0.15
MIN_CLEAR_VISIBLE_RATIO: float = 0.45
MIN_POST_RESIZE_SIDE_PX: float = 28.0
SLIVER_MIN_RMS_CONTRAST: float = 0.14
BUNDLE_C_SLIVER_MIN_RATIO: float = 0.18
BUNDLE_C_SLIVER_MAX_RATIO: float = 0.40

# Pinned Phase-0 single-encode lossless PNG export constants (zero double-encode, zero DCT ringing; matches BOP .png).
CERTIFIED_IMAGE_FORMAT: str = "PNG"
CERTIFIED_IMAGE_EXT: str = ".png"
PNG_COMPRESS_LEVEL: int = 6
JPEG_EXPORT_QUALITY: int = 95
JPEG_EXPORT_SUBSAMPLING: int = 0  # 4:4:4 (legacy compatibility)

# Dedicated non-zero Object Index pass ID for finite room architecture (walls/floor/ceiling/baseboards),
# strictly distinct from background `0` and foreground tabletop objects `1..100`.
ROOM_ARCH_PASS_INDEX: int = 900

# Fixed category-level tabletop target size prior for target-free next-view search (P0-3).
FIXED_CATEGORY_SIZE_PRIOR_M: tuple[float, float, float] = (0.11, 0.11, 0.12)


@dataclass(frozen=True)
class AABB3D:
    """Axis-aligned 3D bounding box in world meters."""

    x_min: float
    y_min: float
    z_min: float
    x_max: float
    y_max: float
    z_max: float

    def __post_init__(self) -> None:
        if self.x_min > self.x_max or self.y_min > self.y_max or self.z_min > self.z_max:
            raise ValueError(f"Invalid inverted AABB3D: {self}")

    @classmethod
    def from_center_extents(
        cls,
        center: tuple[float, float, float],
        extents: tuple[float, float, float],
    ) -> AABB3D:
        """Construct an AABB3D from center coordinates and full (dx, dy, dz) extents."""
        cx, cy, cz = center
        dx, dy, dz = extents
        if dx < 0.0 or dy < 0.0 or dz < 0.0:
            raise ValueError(f"AABB extents must be non-negative: {extents}")
        return cls(
            x_min=cx - 0.5 * dx,
            y_min=cy - 0.5 * dy,
            z_min=cz - 0.5 * dz,
            x_max=cx + 0.5 * dx,
            y_max=cy + 0.5 * dy,
            z_max=cz + 0.5 * dz,
        )

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.x_min + self.x_max),
            0.5 * (self.y_min + self.y_max),
            0.5 * (self.z_min + self.z_max),
        )

    @property
    def extents(self) -> tuple[float, float, float]:
        return (self.x_max - self.x_min, self.y_max - self.y_min, self.z_max - self.z_min)

    def contains_point(self, point: tuple[float, float, float], *, margin: float = 0.0) -> bool:
        """Return True iff point lies inside this AABB inset by `margin` on every face."""
        x, y, z = point
        return (
            (self.x_min + margin) <= x <= (self.x_max - margin)
            and (self.y_min + margin) <= y <= (self.y_max - margin)
            and (self.z_min + margin) <= z <= (self.z_max - margin)
        )

    def expanded(self, margin: float) -> AABB3D:
        """Return a new AABB expanded outward by `margin` on all 6 faces."""
        return AABB3D(
            self.x_min - margin,
            self.y_min - margin,
            self.z_min - margin,
            self.x_max + margin,
            self.y_max + margin,
            self.z_max + margin,
        )

    def intersects(self, other: AABB3D, *, eps: float = 1.0e-5) -> bool:
        """Return True iff the interiors of the two AABBs overlap by more than `eps`."""
        return (
            self.x_min < other.x_max - eps
            and self.x_max > other.x_min + eps
            and self.y_min < other.y_max - eps
            and self.y_max > other.y_min + eps
            and self.z_min < other.z_max - eps
            and self.z_max > other.z_min + eps
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class SupportSurface:
    """Horizontal support surface (desk, table, bench) where candidate objects may rest."""

    surface_id: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_surface: float
    region_tag: str = "desk"

    def __post_init__(self) -> None:
        if self.x_min > self.x_max or self.y_min > self.y_max:
            raise ValueError(f"Invalid SupportSurface bounds: {self}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SceneScaffold:
    """Target-deleted 3D scene geometry (s_empty = s \\ {target}) for target-free next-view labeling.

    Contains ONLY the room bounds, horizontal support surfaces, occluder, visible walls, and
    non-target distractors. The hidden target is structurally absent from this type.
    """

    scene_id: str
    family_id: str
    environment: EnvironmentKind
    room_bounds: AABB3D
    support_surfaces: tuple[SupportSurface, ...]
    obstacles: tuple[AABB3D, ...]
    occluder_id: str
    occluder_box: AABB3D
    is_opaque_enclosure: bool = False
    visible_walls: tuple[AABB3D, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuerySpec:
    """Target-free query specification passed to next_view_label(scaffold, cam1, q).

    Encodes ONLY the category-level size prior and image-identifiable queried region—never the actual target pose.
    """

    target_category: str
    target_size_prior: tuple[float, float, float]
    region: AABB3D | None = None
    region_tag: str | None = None
    occluder_centroid: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        dx, dy, dz = self.target_size_prior
        if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
            raise ValueError(f"target_size_prior must be strictly positive: {self.target_size_prior}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AssetRecord:
    """Layer-L licensing and geometric provenance record for a single 3D or texture asset."""

    asset_id: str
    category: str
    license: str
    source_url: str
    sha256: str
    has_intrinsic_front: bool = False
    local_forward_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    bbox_extents_m: tuple[float, float, float] = (0.2, 0.2, 0.2)
    attribution: str = ""
    tri_count: int = 0
    is_enclosure: bool = False
    local_path: str | None = None
    requires_decimation: bool = False
    partition: PartitionName | None = None
    is_hidden_cert_safe: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObjectPose3D:
    """World-space SE(3) placement of an asset in a scene."""

    object_id: str
    pass_index: int
    asset_id: str
    label: str
    category: str
    position_world: tuple[float, float, float]
    forward_world: tuple[float, float, float]
    up_world: tuple[float, float, float] = (0.0, 0.0, 1.0)
    width_m: float = 0.2
    height_m: float = 0.2
    depth_m: float = 0.2
    head_torso_yaw_deg: float = 0.0
    has_intrinsic_front: bool = False
    is_occluder: bool = False
    is_clutter: bool = False
    is_target: bool = False
    color_rgb: tuple[float, float, float] = (0.6, 0.6, 0.6)
    category_noun: str | None = None
    mesh_local_path: str | None = None
    requires_decimation: bool = False
    decimate_target_tris: int | None = None
    local_forward_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    support_surface_z: float | None = None

    def aabb(self) -> AABB3D:
        """Return a yaw-aware axis-aligned world-space bounding box centered at position_world."""
        fx, fy = float(self.forward_world[0]), float(self.forward_world[1])
        norm = math.hypot(fx, fy)
        if norm > 1.0e-9:
            cos_y = abs(fy / norm)
            sin_y = abs(fx / norm)
            eff_w = self.width_m * cos_y + self.depth_m * sin_y
            eff_d = self.width_m * sin_y + self.depth_m * cos_y
        else:
            eff_w, eff_d = self.width_m, self.depth_m
        return AABB3D.from_center_extents(
            self.position_world,
            (eff_w, eff_d, self.height_m),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraSpec:
    """Calibrated smartphone camera intrinsics and world-to-camera extrinsics."""

    view_id: str
    position_world: tuple[float, float, float]
    look_at_world: tuple[float, float, float]
    up_world: tuple[float, float, float] = (0.0, 0.0, 1.0)
    focal_length_mm_eq: float = 35.0
    pitch_deg: float = -15.0
    roll_deg: float = 0.0
    width_px: int = 1344
    height_px: int = 960
    crop_box_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    action_from_primary: NextViewAction | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObjectVisibilityStats:
    """Lossless Cycles IndexOB + Z-depth + post-560-resize connected-component statistics for one object."""

    object_id: str
    pass_index: int
    visible_pixels: int
    unoccluded_pixels_solo: int
    frame_area_fraction: float
    post_resize_min_side_px: float
    proj_u_center_norm: float
    proj_x_min_norm: float
    proj_x_max_norm: float
    depth_q05_m: float
    depth_q50_m: float
    depth_q95_m: float
    euclid_q05_m: float
    euclid_q95_m: float
    luminance_rms_contrast: float = 0.20
    front_back_landmarks_visible: bool = False
    largest_component_pixels: int | None = None
    largest_component_min_side_px: float | None = None

    @property
    def unoccluded_ratio(self) -> float:
        if self.unoccluded_pixels_solo <= 0:
            return 0.0
        return min(1.0, self.visible_pixels / float(self.unoccluded_pixels_solo))

    def to_dict(self) -> dict[str, float | int | bool | str | None]:
        data = asdict(self)
        data["unoccluded_ratio"] = round(self.unoccluded_ratio, 6)
        return data


@dataclass(frozen=True)
class GVOLCertificate:
    """Fail-closed machine-readable G-V-O-L provenance certificate exported with every training/eval row."""

    family_id: str
    scene_id: str
    counterfactual_id: str
    task_family: TaskFamily
    sub_bucket: str
    intervention: InterventionKind
    environment: EnvironmentKind
    reference_frame: ReferenceFrame
    relation_type: str
    subject_id: str | None
    target_a_id: str
    target_b_id: str | None
    occluder_id: str | None
    evidence: InspectEvidence
    seen: InspectSeen
    label: str
    next_action: NextViewAction
    is_unanswerable: bool
    observability_tier: ObservabilityTier
    valid_next: tuple[str, ...]
    geometry_margins: dict[str, float]
    visibility_stats: dict[str, dict[str, float | int | bool | str | None]]
    observability_stats: dict[str, float | int | bool | str]
    asset_ids: tuple[str, ...]
    asset_licenses: dict[str, str]
    camera_views: tuple[str, ...]
    image_sha256: tuple[str, ...]
    processor_revision: str = PINNED_PROCESSOR_REVISION
    clutter_count: int = 0
    is_opaque_enclosure: bool = False
    tri_count: int = 0
    partition: PartitionName = "train"
    hdri_id: str | None = None
    bundle_id: str | None = None
    bundle_type: BundleType | None = None
    cell_id: str | None = None
    action_origin_view: ActionOriginView = "photo1"
    include_abstention_option: bool | None = None
    is_directed_anchor: bool = False
    valid_seen: tuple[str, ...] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FactorySampleRecord:
    """Canonical exported sample record shared across factory -> train -> eval."""

    id: str
    family_id: str
    scene_id: str
    task_family: TaskFamily
    sub_bucket: str
    mode: OutputMode
    environment: EnvironmentKind
    reference_frame: ReferenceFrame
    images: tuple[str, ...]
    question: str
    answer: str
    evidence: InspectEvidence
    seen: InspectSeen
    inspect_answer: InspectAnswer
    next_action: NextViewAction
    valid_next: tuple[str, ...]
    gold_option: str | None
    abstention_option: str | None
    is_unanswerable: bool
    observability_tier: ObservabilityTier
    probe_type: str
    group_id: str
    certificate: GVOLCertificate
    partition: PartitionName = "train"
    hdri_id: str | None = None
    bundle_id: str | None = None
    bundle_type: BundleType | None = None
    cell_id: str | None = None
    action_origin_view: ActionOriginView = "photo1"
    include_abstention_option: bool | None = None
    is_directed_anchor: bool = False
    valid_seen: tuple[str, ...] | None = None
    template_id: str = ""

    def to_messages(self) -> list[dict[str, Any]]:
        """Build Halo 1.3.0 multimodal chat messages matching images_field='images'."""
        user_content: list[dict[str, Any]] = [{"type": "image"} for _ in self.images]
        user_content.append({"type": "text", "text": self.question})
        return [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": self.answer}]},
        ]

    def to_dict(self) -> dict[str, Any]:
        resolved_template = self.template_id or str(self.certificate.extra.get("template_id", ""))
        resolved_valid_seen = list(self.valid_seen) if self.valid_seen is not None else [self.seen]
        return {
            "id": self.id,
            "family_id": self.family_id,
            "scene_id": self.scene_id,
            "partition": self.partition,
            "hdri_id": self.hdri_id,
            "bundle_id": self.bundle_id,
            "bundle_type": self.bundle_type,
            "cell_id": self.cell_id,
            "cell_role": self.cell_id,
            "task_family": self.task_family,
            "sub_bucket": self.sub_bucket,
            "mode": self.mode,
            "environment": self.environment,
            "reference_frame": self.reference_frame,
            "action_origin_view": self.action_origin_view,
            "include_abstention_option": self.include_abstention_option,
            "is_directed_anchor": self.is_directed_anchor,
            "template_id": resolved_template,
            "asset_ids": list(self.certificate.asset_ids),
            "images": list(self.images),
            "question": self.question,
            "answer": self.answer,
            "evidence": self.evidence,
            "seen": self.seen,
            "valid_seen": resolved_valid_seen,
            "inspect_answer": self.inspect_answer,
            "semantic_answer": self.inspect_answer,
            "next_action": self.next_action,
            "gold_evidence": self.evidence,
            "gold_seen": self.seen,
            "gold_answer": self.inspect_answer,
            "gold_next": self.next_action,
            "valid_next": list(self.valid_next),
            "gold_option": self.gold_option,
            "abstention_option": self.abstention_option,
            "is_unanswerable": self.is_unanswerable,
            "observability_tier": self.observability_tier,
            "probe_type": self.probe_type,
            "group_id": self.group_id,
            "messages": self.to_messages(),
            "certificate": self.certificate.to_dict(),
        }
