"""Target-free Next-View Labeling for TRACE-Factory v5 / v4.5-Lean (Zero Contradiction by Construction).

Implements `next_view_label(scaffold, cam1, q)` with NO `target` parameter in its signature.
Because the hidden target is structurally absent from `SceneScaffold` (s_empty = s \\ {target})
and from `QuerySpec` (which carries only the category-level size prior and fixed image-identifiable
search region), moving or deleting the hidden target anywhere inside the occluded region H is
mathematically guaranteed to yield 100% identical outputs.

Supports:
  - Single-view (`T1`) target-free search on H(cam1).
  - Joint multi-view (`T2 still_hidden`, P0-4) via `prior_cams=(cam1,)` anchored at Photo 2 (`cam2`),
    intersecting hidden grids H_joint = H(cam1) ∩ H(cam2) and proposing moves strictly from Photo 2.
  - Both 6-walled sealed opaque enclosures (`O-Exact`) and 5-sided open-top / open-back enclosures
    (`Bundle A` & stratified `above` / `behind` quotas).
  - Deterministic target-free tie-breaking across equal-cost `left`/`right` actions to eliminate
    systematic `"left"` collapse.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Literal

import numpy as np

from gemma_trace.factory.schema import (
    AABB3D,
    CameraSpec,
    EnvironmentKind,
    NextViewAction,
    ObjectPose3D,
    QuerySpec,
    SceneScaffold,
    SupportSurface,
)

ACTION_ORDER: tuple[str, ...] = ("left", "right", "above", "behind")
ACTION_COST: dict[str, float] = {
    "left": 1.0,
    "right": 1.0,
    "above": 1.5,
    "behind": 3.0,
}

DEFAULT_GRID_STEP_M = 0.02
DEFAULT_REVEAL_THRESHOLD = 0.80
DEFAULT_MARGIN_GAP = 0.25
DEFAULT_VIS_POINT_THRESHOLD = 0.50
DEFAULT_CLEARANCE_M = 0.30
DEFAULT_ORBIT_DEG = 42.5
DEFAULT_RAISE_DELTA_M = 0.50
DEFAULT_MAX_CAM_Z_M = 1.90
DEFAULT_MIN_ABSENT_FRUSTUM_COVERAGE = 0.75

# 3x3x3 deterministic interior-inset sample grid inside a unit [0, 1]^3 bounding box.
_UNIT_SAMPLE_FRACS: np.ndarray = np.array(
    [(fx, fy, fz) for fx in (0.12, 0.50, 0.88) for fy in (0.12, 0.50, 0.88) for fz in (0.12, 0.50, 0.88)],
    dtype=np.float64,
)


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1.0e-9:
        raise ValueError(f"Zero-length vector cannot be normalized: {vec}")
    return vec / norm


def camera_pitch_deg(
    position_world: tuple[float, float, float],
    look_at_world: tuple[float, float, float],
) -> float:
    """Return signed camera elevation pitch angle in degrees (< 0 means looking downward)."""
    dx = float(look_at_world[0]) - float(position_world[0])
    dy = float(look_at_world[1]) - float(position_world[1])
    dz = float(look_at_world[2]) - float(position_world[2])
    horiz = max(math.hypot(dx, dy), 1.0e-6)
    return round(math.degrees(math.atan2(dz, horiz)), 2)


def _enclosure_wall_boxes(
    outer_box: AABB3D,
    *,
    has_lid: bool,
    has_back: bool,
    wall_thickness: float = 0.02,
) -> tuple[AABB3D, ...]:
    """Return strictly non-overlapping butt-jointed enclosure wall slabs (zero coplanar Z-fighting or corner gaps)."""
    t = float(wall_thickness)
    dx, dy, dz = outer_box.extents
    if dx <= 2.0 * t or dy <= 2.0 * t or dz <= 2.0 * t:
        raise ValueError(f"Enclosure outer_box {outer_box} too small for wall_thickness={t}")
    x0, y0, z0 = outer_box.x_min, outer_box.y_min, outer_box.z_min
    x1, y1, z1 = outer_box.x_max, outer_box.y_max, outer_box.z_max

    z_bot = z0 + t
    z_top = (z1 - t) if has_lid else z1
    y_front = y0 + t
    y_back = (y1 - t) if has_back else y1

    walls: list[AABB3D] = [AABB3D(x0, y0, z0, x1, y1, z0 + t)]  # floor
    if has_lid:
        walls.append(AABB3D(x0, y0, z1 - t, x1, y1, z1))  # lid
    walls.append(AABB3D(x0, y0, z_bot, x1, y0 + t, z_top))  # front (-Y)
    if has_back:
        walls.append(AABB3D(x0, y1 - t, z_bot, x1, y1, z_top))  # back (+Y)
    walls.append(AABB3D(x0, y_front, z_bot, x0 + t, y_back, z_top))  # left (-X)
    walls.append(AABB3D(x1 - t, y_front, z_bot, x1, y_back, z_top))  # right (+X)
    return tuple(walls)


def sealed_enclosure_wall_boxes(outer_box: AABB3D, wall_thickness: float = 0.02) -> tuple[AABB3D, ...]:
    """Return the 6 butt-jointed solid wall AABBs (floor, lid, front, back, left, right) of a sealed enclosure."""
    return _enclosure_wall_boxes(outer_box, has_lid=True, has_back=True, wall_thickness=wall_thickness)


def open_enclosure_wall_boxes(
    outer_box: AABB3D,
    *,
    open_face: Literal["top", "back"] = "top",
    wall_thickness: float = 0.02,
) -> tuple[AABB3D, ...]:
    """Return 5 butt-jointed solid wall AABBs for an open-top or open-back enclosure (zero Z-fighting)."""
    if open_face == "top":
        return _enclosure_wall_boxes(outer_box, has_lid=False, has_back=True, wall_thickness=wall_thickness)
    if open_face == "back":
        return _enclosure_wall_boxes(outer_box, has_lid=True, has_back=False, wall_thickness=wall_thickness)
    raise ValueError(f"Unsupported open_face={open_face!r}; expected 'top' or 'back'")


def camera_basis(cam: CameraSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (eye, fwd, right, up, tan_half_hfov, tan_half_vfov) in world coordinates."""
    eye = np.asarray(cam.position_world, dtype=np.float64)
    look = np.asarray(cam.look_at_world, dtype=np.float64)
    up_hint = _normalize(np.asarray(cam.up_world, dtype=np.float64))

    fwd = _normalize(look - eye)
    right_raw = np.cross(fwd, up_hint)
    if float(np.linalg.norm(right_raw)) <= 1.0e-6:
        fallback_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right_raw = np.cross(fwd, fallback_up)
    right = _normalize(right_raw)
    up = _normalize(np.cross(right, fwd))

    if abs(cam.roll_deg) > 1.0e-6:
        rad = math.radians(cam.roll_deg)
        c, s = math.cos(rad), math.sin(rad)
        right_rot = c * right + s * up
        up_rot = -s * right + c * up
        right, up = _normalize(right_rot), _normalize(up_rot)

    focal = max(float(cam.focal_length_mm_eq), 1.0)
    aspect = float(cam.height_px) / max(float(cam.width_px), 1.0)
    # 35 mm full-frame equivalent sensor width = 36 mm
    tan_half_hfov = 18.0 / focal
    tan_half_vfov = tan_half_hfov * aspect
    return eye, fwd, right, up, tan_half_hfov, tan_half_vfov


def bbox_at_support_point(size_prior: tuple[float, float, float], point: tuple[float, float, float]) -> AABB3D:
    """Build candidate target AABB resting on horizontal support at `point = (px, py, z_surface)`."""
    dx, dy, dz = size_prior
    px, py, pz = point
    return AABB3D(
        x_min=px - 0.5 * dx,
        y_min=py - 0.5 * dy,
        z_min=pz,
        x_max=px + 0.5 * dx,
        y_max=py + 0.5 * dy,
        z_max=pz + dz,
    )


def build_target_deleted_scaffold(
    *,
    scene_id: str,
    family_id: str,
    environment: EnvironmentKind,
    room_bounds: AABB3D,
    support_surfaces: tuple[SupportSurface, ...],
    scene_objects: tuple[ObjectPose3D, ...] | list[ObjectPose3D],
    occluder_id: str,
    occluder_box: AABB3D | None = None,
    is_opaque_enclosure: bool = False,
    visible_walls: tuple[AABB3D, ...] = (),
    extra_obstacles: tuple[AABB3D, ...] = (),
) -> SceneScaffold:
    """Construct target-deleted scaffold s_empty = s \\ {target} by stripping every is_target=True object."""
    obstacles: list[AABB3D] = list(extra_obstacles)
    resolved_occluder_box = occluder_box
    for obj in scene_objects:
        if obj.is_target:
            continue
        box = obj.aabb()
        obstacles.append(box)
        if obj.object_id == occluder_id and resolved_occluder_box is None:
            resolved_occluder_box = box

    if resolved_occluder_box is None:
        raise ValueError(f"Occluder {occluder_id!r} not found in non-target scene_objects and occluder_box is None")

    return SceneScaffold(
        scene_id=scene_id,
        family_id=family_id,
        environment=environment,
        room_bounds=room_bounds,
        support_surfaces=support_surfaces,
        obstacles=tuple(obstacles),
        occluder_id=occluder_id,
        occluder_box=resolved_occluder_box,
        is_opaque_enclosure=is_opaque_enclosure,
        visible_walls=visible_walls,
    )


def _aabbs_to_array(boxes: tuple[AABB3D, ...]) -> np.ndarray:
    if not boxes:
        return np.zeros((0, 6), dtype=np.float64)
    return np.array(
        [[b.x_min, b.y_min, b.z_min, b.x_max, b.y_max, b.z_max] for b in boxes],
        dtype=np.float64,
    )


def _points_in_frustum(points: np.ndarray, cam: CameraSpec) -> np.ndarray:
    """Return boolean mask (N,) indicating which 3D points project inside cam's post-crop frustum."""
    eye, fwd, right, up, tan_h, tan_v = camera_basis(cam)
    rel = points - eye[None, :]
    z_cam = rel @ fwd
    x_cam = rel @ right
    y_cam = rel @ up

    valid_z = z_cam > 0.05
    safe_z = np.where(valid_z, z_cam, 1.0)
    u_norm = 0.5 + 0.5 * (x_cam / (safe_z * tan_h))
    v_norm = 0.5 - 0.5 * (y_cam / (safe_z * tan_v))

    x0, y0, x1, y1 = cam.crop_box_norm
    return valid_z & (u_norm >= x0) & (u_norm <= x1) & (v_norm >= y0) & (v_norm <= y1)


def _rays_blocked_by_aabbs(
    origin: np.ndarray,
    targets: np.ndarray,
    aabb_arr: np.ndarray,
    *,
    t_min_eps: float = 1.0e-4,
    t_max_eps: float = 1.0e-4,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Vectorized slab ray-AABB occlusion test for segments origin -> targets[i].

    Returns boolean mask (N,) where True means at least one AABB blocks the open segment (0, 1).
    """
    n_rays = targets.shape[0]
    if n_rays == 0 or aabb_arr.shape[0] == 0:
        return np.zeros(n_rays, dtype=bool)

    b_min = aabb_arr[:, :3]  # (M, 3)
    b_max = aabb_arr[:, 3:]  # (M, 3)
    blocked = np.zeros(n_rays, dtype=bool)

    for start in range(0, n_rays, chunk_size):
        end = min(start + chunk_size, n_rays)
        dirs = targets[start:end] - origin[None, :]  # (C, 3)

        parallel = np.abs(dirs) < 1.0e-12
        inv_dir = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, dirs))

        t0 = (b_min[None, :, :] - origin[None, None, :]) * inv_dir[:, None, :]
        t1 = (b_max[None, :, :] - origin[None, None, :]) * inv_dir[:, None, :]

        orig_in = (origin[None, None, :] >= b_min[None, :, :]) & (origin[None, None, :] <= b_max[None, :, :])
        par_3d = parallel[:, None, :]
        t_low = np.where(par_3d, np.where(orig_in, -np.inf, np.inf), np.minimum(t0, t1))
        t_high = np.where(par_3d, np.where(orig_in, np.inf, -np.inf), np.maximum(t0, t1))

        t_enter = np.max(t_low, axis=2)  # (C, M)
        t_exit = np.min(t_high, axis=2)  # (C, M)

        hit = (t_exit >= np.maximum(t_enter, t_min_eps)) & (t_enter <= (1.0 - t_max_eps)) & (t_exit >= t_min_eps)
        blocked[start:end] = np.any(hit, axis=1)

    return blocked


def _sample_points_for_boxes(centers_xy_zbase: np.ndarray, size_prior: tuple[float, float, float]) -> np.ndarray:
    """Return (P, K, 3) sample points for P candidate boxes resting at z_base."""
    dx, dy, dz = size_prior
    offsets = np.empty_like(_UNIT_SAMPLE_FRACS)
    offsets[:, 0] = (_UNIT_SAMPLE_FRACS[:, 0] - 0.5) * dx
    offsets[:, 1] = (_UNIT_SAMPLE_FRACS[:, 1] - 0.5) * dy
    offsets[:, 2] = _UNIT_SAMPLE_FRACS[:, 2] * dz
    return centers_xy_zbase[:, None, :] + offsets[None, :, :]


def vis_frac(box: AABB3D, cam: CameraSpec, scaffold: SceneScaffold) -> float:
    """Return fraction of candidate target sample points visible (in frustum & unblocked) from `cam`."""
    ext = box.extents
    base = np.array([[0.5 * (box.x_min + box.x_max), 0.5 * (box.y_min + box.y_max), box.z_min]], dtype=np.float64)
    pts = _sample_points_for_boxes(base, ext).reshape(-1, 3)
    in_frust = _points_in_frustum(pts, cam)
    if not np.any(in_frust):
        return 0.0
    all_obs = _aabbs_to_array(scaffold.obstacles + scaffold.visible_walls)
    eye = np.asarray(cam.position_world, dtype=np.float64)
    blocked = _rays_blocked_by_aabbs(eye, pts, all_obs)
    visible = in_frust & (~blocked)
    return float(np.mean(visible))


def fully_occluded(box: AABB3D, cam1: CameraSpec, scaffold: SceneScaffold) -> bool:
    """Return True iff box projects into cam1's frustum AND has literally zero visible sample rays."""
    center = np.array([box.center], dtype=np.float64)
    if not bool(_points_in_frustum(center, cam1)[0]):
        return False
    return vis_frac(box, cam1, scaffold) == 0.0


def canonical_pose(
    action: str,
    cam1: CameraSpec,
    occluder_centroid: tuple[float, float, float],
    *,
    orbit_deg: float = DEFAULT_ORBIT_DEG,
    raise_delta_m: float = DEFAULT_RAISE_DELTA_M,
    max_cam_z_m: float = DEFAULT_MAX_CAM_Z_M,
    roll_deg: float = 0.0,
) -> CameraSpec:
    """Compute one of the 4 canonical exploratory camera poses around `occluder_centroid`.

    - left / right: orbit +-orbit_deg (35..45 deg) about occluder centroid c_o around +Z
      (signed so left moves along -cam1_right and right moves along +cam1_right).
    - above: raise camera (+0.5 m, clamped to max 1.9 m) pitching toward c_o.
    - behind: orbit 180 deg about c_o.
    """
    if action not in ACTION_ORDER:
        raise ValueError(f"Unknown canonical action {action!r}; expected one of {ACTION_ORDER}")

    c_o = np.asarray(occluder_centroid, dtype=np.float64)
    eye = np.asarray(cam1.position_world, dtype=np.float64)
    offset = eye - c_o

    if action in ("left", "right"):
        rad = math.radians(-orbit_deg if action == "left" else orbit_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        nx = c_o[0] + offset[0] * cos_a - offset[1] * sin_a
        ny = c_o[1] + offset[0] * sin_a + offset[1] * cos_a
        new_pos = (float(nx), float(ny), float(eye[2]))
    elif action == "above":
        new_z = min(float(eye[2]) + raise_delta_m, max_cam_z_m)
        new_pos = (float(eye[0]), float(eye[1]), float(new_z))
    else:  # "behind"
        new_pos = (float(c_o[0] - offset[0]), float(c_o[1] - offset[1]), float(eye[2]))

    look_vec = c_o - np.asarray(new_pos, dtype=np.float64)
    horiz_dist = max(float(math.hypot(look_vec[0], look_vec[1])), 1.0e-6)
    pitch_deg = math.degrees(math.atan2(float(look_vec[2]), horiz_dist))
    next_act: NextViewAction = action  # type: ignore[assignment]
    return CameraSpec(
        view_id=f"{cam1.view_id}_{action}",
        position_world=new_pos,
        look_at_world=(float(c_o[0]), float(c_o[1]), float(c_o[2])),
        up_world=cam1.up_world,
        focal_length_mm_eq=cam1.focal_length_mm_eq,
        pitch_deg=round(pitch_deg, 2),
        roll_deg=round(float(roll_deg), 2),
        width_px=cam1.width_px,
        height_px=cam1.height_px,
        crop_box_norm=cam1.crop_box_norm,
        action_from_primary=next_act,
    )


def feasible(
    cam: CameraSpec,
    scaffold: SceneScaffold,
    *,
    clearance_m: float = DEFAULT_CLEARANCE_M,
) -> bool:
    """Return True iff `cam` lies inside room bounds with >= clearance_m from room walls & obstacles."""
    pos = cam.position_world
    if not scaffold.room_bounds.contains_point(pos, margin=clearance_m):
        return False

    for obs in scaffold.obstacles:
        if obs.expanded(clearance_m).contains_point(pos):
            return False

    for wall in scaffold.visible_walls:
        if wall.expanded(clearance_m).contains_point(pos):
            return False

    # Reject poses positioned on the opposite side of a visible-in-frame wall relative to look_at.
    if scaffold.visible_walls:
        wall_arr = _aabbs_to_array(scaffold.visible_walls)
        eye = np.asarray(pos, dtype=np.float64)
        look = np.asarray([cam.look_at_world], dtype=np.float64)
        if bool(_rays_blocked_by_aabbs(eye, look, wall_arr)[0]):
            return False

    return True


def _enumerate_free_support_candidates(
    scaffold: SceneScaffold,
    q: QuerySpec,
    grid_step_m: float,
) -> list[tuple[float, float, float]]:
    """Enumerate all obstacle-free candidate support points on the queried region (before frustum filtering)."""
    if grid_step_m <= 0.0:
        raise ValueError(f"grid_step_m must be strictly positive, got {grid_step_m}")

    dx, dy, _ = q.target_size_prior
    half_x, half_y = 0.5 * dx, 0.5 * dy
    all_obstacles = scaffold.obstacles + scaffold.visible_walls

    candidates: list[tuple[float, float, float]] = []
    for surf in scaffold.support_surfaces:
        if q.region_tag is not None and surf.region_tag != q.region_tag:
            continue
        x_lo = surf.x_min + half_x
        x_hi = surf.x_max - half_x
        y_lo = surf.y_min + half_y
        y_hi = surf.y_max - half_y
        if q.region is not None:
            if surf.z_surface < q.region.z_min - 1.0e-5 or surf.z_surface > q.region.z_max + 1.0e-5:
                continue
            x_lo = max(x_lo, q.region.x_min + half_x)
            x_hi = min(x_hi, q.region.x_max - half_x)
            y_lo = max(y_lo, q.region.y_min + half_y)
            y_hi = min(y_hi, q.region.y_max - half_y)
        if x_lo > x_hi + 1.0e-9 or y_lo > y_hi + 1.0e-9:
            continue

        xs = np.arange(x_lo, x_hi + 1.0e-9, grid_step_m, dtype=np.float64)
        ys = np.arange(y_lo, y_hi + 1.0e-9, grid_step_m, dtype=np.float64)
        for px in xs:
            for py in ys:
                box = bbox_at_support_point(q.target_size_prior, (float(px), float(py), surf.z_surface))
                if not scaffold.room_bounds.contains_point(box.center):
                    continue
                if any(box.intersects(obs, eps=1.0e-4) for obs in all_obstacles):
                    continue
                candidates.append((float(px), float(py), float(surf.z_surface)))
    return candidates


def query_region_frustum_coverage(
    scaffold: SceneScaffold,
    cam1: CameraSpec,
    q: QuerySpec,
    *,
    prior_cams: tuple[CameraSpec, ...] = (),
    grid_step_m: float = DEFAULT_GRID_STEP_M,
) -> tuple[int, int, float]:
    """Measure fraction of free support-surface query points in frustum with unblocked sightlines to the surface.

    Prevents an out-of-frame or wall-blocked query region from ever being mislabeled `Evidence='absent'`.
    Returns `(n_visible_surface_pts, n_total_free_pts, coverage_ratio)`.
    """
    candidates = _enumerate_free_support_candidates(scaffold, q, grid_step_m)
    if not candidates:
        return 0, 0, 0.0

    cand_arr = np.asarray(candidates, dtype=np.float64)
    # Test surface contact plane slightly above the support surface (+5 mm) so rays aren't self-blocked by the table.
    surf_pts = cand_arr.copy()
    surf_pts[:, 2] += 0.005

    all_obstacles = scaffold.obstacles + scaffold.visible_walls
    obs_arr = _aabbs_to_array(all_obstacles)
    all_views = (cam1, *prior_cams)
    covered = np.zeros(cand_arr.shape[0], dtype=bool)
    for view_cam in all_views:
        in_f = _points_in_frustum(surf_pts, view_cam)
        if not np.any(in_f):
            continue
        eye = np.asarray(view_cam.position_world, dtype=np.float64)
        blocked = _rays_blocked_by_aabbs(eye, surf_pts, obs_arr)
        covered |= in_f & (~blocked)

    n_vis = int(covered.sum())
    n_tot = int(cand_arr.shape[0])
    return n_vis, n_tot, float(n_vis) / float(n_tot)


def compute_hidden_grid(
    scaffold: SceneScaffold,
    cam1: CameraSpec,
    q: QuerySpec,
    *,
    prior_cams: tuple[CameraSpec, ...] = (),
    grid_step_m: float = DEFAULT_GRID_STEP_M,
) -> list[tuple[float, float, float]]:
    """Compute target-free hidden placement grid H (step 0.02 m) on target-deleted scaffold s_empty.

    When `prior_cams` is provided (e.g. `(photo1_cam,)` while `cam1=photo2_cam`), computes the exact
    joint unresolved grid `H_joint = H(cam1) ∩ ⋂_{c in prior_cams} H(c)` where a candidate placement
    is hidden across ALL supplied views.
    """
    candidates = _enumerate_free_support_candidates(scaffold, q, grid_step_m)
    if not candidates:
        return []

    _, _, dz = q.target_size_prior
    all_obstacles = scaffold.obstacles + scaffold.visible_walls
    cand_arr = np.asarray(candidates, dtype=np.float64)
    centers = cand_arr.copy()
    centers[:, 2] += 0.5 * dz

    # Candidate must project into the frustum of at least one supplied view (and primary view cam1)
    all_views = (cam1, *prior_cams)
    in_any_frust = np.zeros(cand_arr.shape[0], dtype=bool)
    for view_cam in all_views:
        in_any_frust |= _points_in_frustum(centers, view_cam)
    if not np.any(in_any_frust):
        return []

    cand_in = cand_arr[in_any_frust]
    sample_pts = _sample_points_for_boxes(cand_in, q.target_size_prior)  # (P, K, 3)
    n_pts, n_samples, _ = sample_pts.shape
    flat_pts = sample_pts.reshape(-1, 3)
    obs_arr = _aabbs_to_array(all_obstacles)

    # A placement is unresolved (hidden) iff ZERO sample rays are visible in EVERY supplied view.
    joint_hidden_mask = np.ones(n_pts, dtype=bool)
    for view_cam in all_views:
        in_f = _points_in_frustum(flat_pts, view_cam)
        eye = np.asarray(view_cam.position_world, dtype=np.float64)
        blocked = _rays_blocked_by_aabbs(eye, flat_pts, obs_arr)
        visible = (in_f & (~blocked)).reshape(n_pts, n_samples)
        joint_hidden_mask &= ~np.any(visible, axis=1)

    hidden_pts = cand_in[joint_hidden_mask]
    return [(round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)) for p in hidden_pts]


def _batch_vis_frac(
    hidden_pts: np.ndarray,
    size_prior: tuple[float, float, float],
    cam: CameraSpec,
    obs_arr: np.ndarray,
) -> np.ndarray:
    """Compute visibility fraction in [0, 1] for each grid point in `hidden_pts` from `cam`."""
    sample_pts = _sample_points_for_boxes(hidden_pts, size_prior)
    n_pts, n_samples, _ = sample_pts.shape
    flat_pts = sample_pts.reshape(-1, 3)
    in_f = _points_in_frustum(flat_pts, cam)
    eye = np.asarray(cam.position_world, dtype=np.float64)
    blocked = _rays_blocked_by_aabbs(eye, flat_pts, obs_arr)
    visible = (in_f & (~blocked)).reshape(n_pts, n_samples)
    return np.mean(visible, axis=1)


def _deterministic_scene_tie_order(scene_id: str) -> dict[str, int]:
    """Deterministic target-free left/right parity tie-breaker breaking systematic `'left'` collapse."""
    parity = int(hashlib.sha256(scene_id.encode("utf-8")).hexdigest()[:8], 16) % 2
    if parity == 0:
        return {"left": 0, "right": 1, "above": 2, "behind": 3}
    return {"right": 0, "left": 1, "above": 2, "behind": 3}


def next_view_label(
    scaffold: SceneScaffold,
    cam1: CameraSpec,
    q: QuerySpec,
    *,
    prior_cams: tuple[CameraSpec, ...] = (),
    grid_step_m: float = DEFAULT_GRID_STEP_M,
    reveal_threshold: float = DEFAULT_REVEAL_THRESHOLD,
    margin_gap: float = DEFAULT_MARGIN_GAP,
    vis_point_threshold: float = DEFAULT_VIS_POINT_THRESHOLD,
    clearance_m: float = DEFAULT_CLEARANCE_M,
    orbit_deg: float = DEFAULT_ORBIT_DEG,
    raise_delta_m: float = DEFAULT_RAISE_DELTA_M,
    max_cam_z_m: float = DEFAULT_MAX_CAM_Z_M,
    min_absent_frustum_coverage: float = DEFAULT_MIN_ABSENT_FRUSTUM_COVERAGE,
) -> dict[str, Any] | None:
    """Compute target-free v5 next-view label (NO target parameter allowed!).

    Algorithm:
      1. Compute hidden placement grid H (step 0.02 m) on target-deleted scaffold s_empty
         (intersected across `prior_cams` when evaluating joint multi-view evidence from Photo 2).
      2. If H is empty -> require query-region frustum visibility coverage >= `min_absent_frustum_coverage`
         (default 0.75) with unblocked sightlines to the support surface before returning
         Evidence="absent", Answer="no", Next="none", valid_next=["none"]; otherwise return None.
      3. Evaluate the 4 canonical feasible poses anchored at `cam1` (`left`, `right`, `above`, `behind`;
         >= 0.3 m clearance, inside room) and compute reveal fraction R[a] over H.
      4. Valid set V = {a in R | R[a] >= reveal_threshold}; reject ambiguous near-ties whose
         margin to invalid actions is < margin_gap (default 0.25).
      5. Select canonical min-cost label (`left:1, right:1, above:1.5, behind:3`) with deterministic
         target-free scene-hash parity tie-breaking between equal-cost `left`/`right`.
    """
    hidden_grid = compute_hidden_grid(scaffold, cam1, q, prior_cams=prior_cams, grid_step_m=grid_step_m)
    if not hidden_grid:
        n_vis, n_tot, coverage = query_region_frustum_coverage(
            scaffold, cam1, q, prior_cams=prior_cams, grid_step_m=grid_step_m
        )
        if n_tot == 0 or coverage < min_absent_frustum_coverage:
            return None
        return {
            "Evidence": "absent",
            "Seen": "none",
            "Answer": "no",
            "Next": "none",
            "valid_next": ["none"],
            "R": {},
            "hidden_grid_count": 0,
            "query_region_coverage": round(coverage, 4),
            "query_region_visible_pts": n_vis,
            "query_region_total_pts": n_tot,
        }

    c_o = q.occluder_centroid if q.occluder_centroid is not None else scaffold.occluder_box.center
    hidden_arr = np.asarray(hidden_grid, dtype=np.float64)
    obs_arr = _aabbs_to_array(scaffold.obstacles + scaffold.visible_walls)

    reveal_scores: dict[str, float] = {}
    for action in ACTION_ORDER:
        pose = canonical_pose(
            action,
            cam1,
            c_o,
            orbit_deg=orbit_deg,
            raise_delta_m=raise_delta_m,
            max_cam_z_m=max_cam_z_m,
        )
        if feasible(pose, scaffold, clearance_m=clearance_m):
            vis_fracs = _batch_vis_frac(hidden_arr, q.target_size_prior, pose, obs_arr)
            reveal_scores[action] = float(np.mean(vis_fracs >= vis_point_threshold))

    valid_set = {act for act, score in reveal_scores.items() if score >= reveal_threshold}
    if not valid_set:
        if scaffold.is_opaque_enclosure and max(reveal_scores.values(), default=0.0) == 0.0:
            return {
                "Evidence": "hidden",
                "Seen": "none",
                "Answer": "unknown",
                "Next": "none",
                "valid_next": ["none"],
                "R": {act: round(reveal_scores[act], 4) for act in ACTION_ORDER if act in reveal_scores},
                "hidden_grid_count": len(hidden_grid),
            }
        return None

    invalid_scores = [score for act, score in reveal_scores.items() if act not in valid_set]
    best_invalid = max(invalid_scores) if invalid_scores else 0.0
    min_valid = min(reveal_scores[act] for act in valid_set)
    if (min_valid - best_invalid) < margin_gap:
        return None

    tie_order = _deterministic_scene_tie_order(scaffold.scene_id)
    label = min(valid_set, key=lambda act: (ACTION_COST[act], -round(reveal_scores[act], 4), tie_order[act]))
    return {
        "Evidence": "hidden",
        "Seen": "none",
        "Answer": "unknown",
        "Next": label,
        "valid_next": sorted(valid_set, key=ACTION_ORDER.index),
        "R": {act: round(reveal_scores[act], 4) for act in ACTION_ORDER if act in reveal_scores},
        "hidden_grid_count": len(hidden_grid),
    }


def filter_shortlisted_actions_with_visibility(
    valid_actions: tuple[str, ...] | list[str],
    rendered_vis_by_action: dict[str, float],
    *,
    min_rendered_reveal_ratio: float = 0.15,
) -> list[str]:
    """Optional mesh-render check pruning shortlisted actions whose rendered mesh visibility fails."""
    kept = [
        act
        for act in valid_actions
        if act == "none" or rendered_vis_by_action.get(act, 0.0) >= min_rendered_reveal_ratio
    ]
    return kept
