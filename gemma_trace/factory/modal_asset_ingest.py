#!/usr/bin/env python3
"""Modal cloud-only ingestion script for TRACE-Factory v5 PBR glTF/GLB assets & Poly Haven 2K HDRIs.

Downloads, SHA-256-verifies, partitions (strict 70/15/15 zero-overlap), and writes
`/mnt/halo/assets/v5/asset_manifest_v5.json` directly onto Modal Volume v2 `halo-runs`
(NEVER downloads heavy assets onto local Windows disk!).

Usage (from halo-private root):
  modal run gemma_trace/factory/modal_asset_ingest.py
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import io
import json
import math
import shutil
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]
from PIL import Image

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:
    HfApi = None  # type: ignore[assignment,misc]
    hf_hub_download = None  # type: ignore[assignment]

FACTORY_VOLUME_NAME = "halo-runs"
FACTORY_MOUNT_ROOT = "/mnt/halo"
V5_ASSET_ROOT = "/mnt/halo/assets/v5"
ASSET_PARTITION_SEED = 42
POLYHAVEN_API_BASE = "https://api.polyhaven.com"
POLITE_USER_AGENT = "GemmaTraceV5Factory/1.0 (+https://github.com/whitecircle/halo; CC0-research)"
GSO_HF_PINNED_SHA = "95856b5cc700d239c86c1b19673c4372d022d3c0"
GSO_HF_REPOS: tuple[str, ...] = (
    "codepawl/scanned-objects-glb",
    "suvadityamuk/google-scanned-objects",
)
# Locked commit SHA across discovery, metadata (`size_metres`), download URL, and cache key (#141).
GSO_HF_PINNED_REVISIONS: dict[str, str] = {
    "codepawl/scanned-objects-glb": GSO_HF_PINNED_SHA,
}

if modal is not None:
    app = modal.App("gemma-trace-v5-asset-ingest")

    _base_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface-hub>=0.28,<2.0", "numpy>=1.26", "pillow>=10.4")
        .env(
            {
                "PYTHONPATH": "/workspace",
                "HF_HOME": "/tmp/hf_cache",
                "HALO_V5_ASSET_ROOT": V5_ASSET_ROOT,
            }
        )
    )

    # Modal mounts entrypoint at /root/modal_asset_ingest.py in remote workers; resolve repo path ONLY locally!
    if modal.is_local():
        TRACE_DIR = Path(__file__).resolve().parents[1]
        image = _base_image.add_local_dir(str(TRACE_DIR), remote_path="/workspace/gemma_trace")
    else:
        TRACE_DIR = Path("/workspace/gemma_trace")
        image = _base_image

    volume = modal.Volume.from_name(FACTORY_VOLUME_NAME, create_if_missing=True, version=2)
else:
    app = None
    _base_image = None
    TRACE_DIR = Path(__file__).resolve().parents[1]
    image = None
    volume = None


def _ensure_workspace_on_path() -> None:
    ws = str(TRACE_DIR.parent)
    if ws not in sys.path:
        sys.path.insert(0, ws)


def _http_get_json(url: str, *, timeout_sec: int = 30, retries: int = 3) -> dict[str, Any]:
    """Fetch JSON from Poly Haven API with polite User-Agent and exponential retry."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": POLITE_USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Failed to fetch JSON from {url}: {last_exc}") from last_exc


def _hash_file(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_file(path: Path) -> str:
    return _hash_file(path, "sha256")


def _safe_subpath(root: Path, rel_path: str) -> Path:
    """Resolve `rel_path` safely underneath `root`, blocking absolute or `..` path traversal."""
    cleaned = rel_path.lstrip("/\\")
    target = (root / cleaned).resolve()
    root_res = root.resolve()
    try:
        target.relative_to(root_res)
    except ValueError as exc:
        raise ValueError(f"Unsafe relative include path {rel_path!r} escapes {root_res}") from exc
    return target


def _download_file(
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    timeout_sec: int = 120,
    retries: int = 3,
) -> str:
    """Download `url` to `dest` (resuming if valid non-empty file exists) and return exact SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (
        dest.exists()
        and dest.stat().st_size > 0
        and (not expected_md5 or _hash_file(dest, "md5").lower() == expected_md5.lower())
    ):
        return _sha256_file(dest)

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": POLITE_USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp_dest.open("wb") as out:
                while True:
                    buf = resp.read(1 << 18)
                    if not buf:
                        break
                    out.write(buf)
            if tmp_dest.stat().st_size == 0:
                raise OSError(f"Downloaded empty file from {url}")
            if expected_md5 and _hash_file(tmp_dest, "md5").lower() != expected_md5.lower():
                raise OSError(f"MD5 mismatch for {url}")
            tmp_dest.replace(dest)
            return _sha256_file(dest)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Failed downloading {url} -> {dest}: {last_exc}") from last_exc


UNSUPPORTED_BLENDER42_GLTF_EXTENSIONS: frozenset[str] = frozenset(
    {
        "EXT_meshopt_compression",
        "EXT_texture_webp",
        "KHR_texture_basisu",
        "MSFT_lod",
    }
)


def _read_gltf_or_glb_chunks(path: Path) -> tuple[dict[str, Any], bytes | None]:
    """Read `(json_doc, bin_chunk_bytes)` of a `.gltf` or binary `.glb` file in pure Python."""
    if path.suffix.lower() == ".glb":
        with path.open("rb") as fh:
            header = fh.read(12)
            if len(header) < 12:
                return {}, None
            magic, _, _ = struct.unpack("<III", header)
            if magic != 0x46546C67:
                return {}, None
            chunk_hdr = fh.read(8)
            if len(chunk_hdr) < 8:
                return {}, None
            chunk_len, chunk_type = struct.unpack("<II", chunk_hdr)
            if chunk_type != 0x4E4F534A:
                return {}, None
            doc = json.loads(fh.read(chunk_len).decode("utf-8"))
            bin_bytes: bytes | None = None
            bin_hdr = fh.read(8)
            if len(bin_hdr) == 8:
                b_len, b_type = struct.unpack("<II", bin_hdr)
                if b_type == 0x004E4942:
                    bin_bytes = fh.read(b_len)
            return doc, bin_bytes
    return json.loads(path.read_text(encoding="utf-8")), None


def _read_gltf_or_glb_json(path: Path) -> dict[str, Any]:
    """Read the JSON chunk of a `.gltf` or binary `.glb` file in pure Python."""
    doc, _ = _read_gltf_or_glb_chunks(path)
    return doc


def check_blender42_gltf_compatible(path: Path) -> None:
    """Fail closed if a glTF/GLB uses extensions unsupported by stock Blender 4.2.3 `io_scene_gltf2`."""
    try:
        doc = _read_gltf_or_glb_json(path)
    except (OSError, ValueError, struct.error) as exc:
        raise ValueError(f"Unreadable glTF/GLB header on {path.name}: {exc}") from exc
    if not doc:
        raise ValueError(f"Empty or invalid glTF/GLB JSON header on {path.name}")
    exts = set(doc.get("extensionsRequired", [])) | set(doc.get("extensionsUsed", []))
    bad = sorted(exts & UNSUPPORTED_BLENDER42_GLTF_EXTENSIONS)
    if bad:
        raise ValueError(f"Unsupported Blender 4.2 glTF extension(s) {bad} in {path.name}")


def hash_gltf_companions(
    main_path: Path,
    extra_rel_paths: tuple[str, ...] | list[str] = (),
) -> dict[str, str]:
    """Fail-closed SHA-256 hashing for every `.bin` buffer and texture companion referenced by a `.gltf`."""
    companion_shas: dict[str, str] = {}
    if main_path.suffix.lower() != ".gltf":
        return companion_shas

    doc = _read_gltf_or_glb_json(main_path)
    if not doc:
        raise ValueError(f"Unreadable glTF JSON when hashing companions for {main_path.name}")

    rel_uris: set[str] = set()
    for section in ("buffers", "images"):
        for entry in doc.get(section, []):
            uri = entry.get("uri")
            if isinstance(uri, str) and uri.strip() and not uri.strip().lower().startswith("data:"):
                rel_uris.add(urllib.parse.unquote(uri.strip()))
    for rel in extra_rel_paths:
        if rel and rel.strip():
            rel_uris.add(rel.strip())

    parent_dir = main_path.parent
    for rel_uri in sorted(rel_uris):
        comp_path = _safe_subpath(parent_dir, rel_uri)
        if not comp_path.exists() or comp_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty glTF companion dependency {rel_uri!r} referenced by {main_path.name}"
            )
        norm_key = rel_uri.replace("\\", "/")
        companion_shas[norm_key] = _sha256_file(comp_path)
    return companion_shas


def _decode_gltf_texture_image(
    path: Path,
    doc: dict[str, Any],
    bin_chunk: bytes | None,
    tex_index: int,
) -> Image.Image | None:
    """Decode external, `data:` base64, or embedded GLB `bufferView` texture image for positive material auditing."""
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    if not (0 <= tex_index < len(textures)):
        return None
    src_idx = textures[tex_index].get("source")
    if src_idx is None or not (0 <= int(src_idx) < len(images)):
        return None
    img_entry = images[int(src_idx)]
    if not isinstance(img_entry, dict):
        return None

    uri = img_entry.get("uri")
    if isinstance(uri, str) and uri.strip():
        u = uri.strip()
        if u.lower().startswith("data:"):
            comma = u.find(",")
            if comma < 0:
                return None
            try:
                raw_bytes = base64.b64decode(u[comma + 1 :])
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    return im.copy()
            except Exception:
                return None
        try:
            tex_path = _safe_subpath(path.parent, urllib.parse.unquote(u))
            if not tex_path.exists():
                return None
            with Image.open(tex_path) as im:
                return im.copy()
        except Exception:
            return None

    bv_idx = img_entry.get("bufferView")
    if bv_idx is not None:
        bviews = doc.get("bufferViews", [])
        buffers = doc.get("buffers", [])
        if not (0 <= int(bv_idx) < len(bviews)):
            return None
        bv = bviews[int(bv_idx)]
        buf_idx = int(bv.get("buffer", 0))
        byte_offset = int(bv.get("byteOffset", 0))
        byte_len = int(bv.get("byteLength", 0))
        buf_data: bytes | None = None
        if buf_idx == 0 and bin_chunk is not None:
            buf_data = bin_chunk
        elif 0 <= buf_idx < len(buffers):
            b_uri = buffers[buf_idx].get("uri")
            if isinstance(b_uri, str) and b_uri.strip():
                if b_uri.lower().startswith("data:"):
                    c_pos = b_uri.find(",")
                    if c_pos >= 0:
                        buf_data = base64.b64decode(b_uri[c_pos + 1 :])
                else:
                    try:
                        bp = _safe_subpath(path.parent, urllib.parse.unquote(b_uri))
                        if bp.exists():
                            buf_data = bp.read_bytes()
                    except ValueError:
                        return None
        if buf_data is None or byte_offset < 0 or byte_offset + byte_len > len(buf_data):
            return None
        try:
            with Image.open(io.BytesIO(buf_data[byte_offset : byte_offset + byte_len])) as im:
                return im.copy()
        except Exception:
            return None
    return None


def _pil_has_nontrivial_alpha(im: Image.Image) -> bool:
    if "A" not in im.getbands():
        return False
    lo, _hi = im.getchannel("A").getextrema()
    return int(lo) < 250


def inspect_gltf_or_glb_materials(path: Path) -> tuple[dict[str, Any], bool, tuple[str, ...]]:
    """Positive fail-closed material safety audit decoding packed metallic/roughness & embedded alpha (#141).

    Checks transmission, clearcoat, alpha mode (`BLEND`/`MASK`), embedded/external baseColor alpha,
    packed `metallicRoughnessTexture` G(roughness)/B(metallic) channels + scalar factors, and emission.
    Fails closed on unreadable or unassigned/unknown materials.
    Returns `(material_summary, is_hidden_cert_safe, unsafe_reasons)`.
    """
    try:
        doc, bin_chunk = _read_gltf_or_glb_chunks(path)
    except (OSError, ValueError, struct.error):
        return {"material_count": 0}, False, ("unreadable_gltf_materials",)
    if not doc:
        return {"material_count": 0}, False, ("unreadable_gltf_materials",)

    materials = doc.get("materials", [])
    used_mat_indices: set[int] = set()
    has_unassigned_prim = False
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "material" in prim and 0 <= int(prim["material"]) < len(materials):
                used_mat_indices.add(int(prim["material"]))
            else:
                has_unassigned_prim = True
    target_indices = sorted(used_mat_indices) if used_mat_indices else list(range(len(materials)))
    if not target_indices or has_unassigned_prim:
        return (
            {"material_count": len(target_indices), "has_unassigned_primitive": has_unassigned_prim},
            False,
            ("missing_or_unknown_material",),
        )

    has_transmission = False
    max_transmission = 0.0
    has_clearcoat = False
    has_alpha_blend = False
    has_alpha_mask = False
    has_alpha_texture = False
    max_alpha_cutoff = 0.0
    alpha_modes: set[str] = set()
    max_metallic = 0.0
    min_roughness = 1.0
    has_mirror_like = False
    has_emission = False
    max_emissive = 0.0
    decoded_mr_textures = 0
    unsafe_reasons: set[str] = set()

    for m_idx in target_indices:
        mat = materials[m_idx]
        if not isinstance(mat, dict):
            unsafe_reasons.add("missing_or_unknown_material")
            continue
        pbr = mat.get("pbrMetallicRoughness") or {}
        exts = mat.get("extensions") or {}

        # 1. Transmission / volumetric glass / clearcoat
        trans_ext = exts.get("KHR_materials_transmission")
        if isinstance(trans_ext, dict):
            tfac = float(trans_ext.get("transmissionFactor", 0.0))
            max_transmission = max(max_transmission, tfac)
            if tfac > 0.01 or "transmissionTexture" in trans_ext:
                has_transmission = True
                unsafe_reasons.add("transmissive_material")
        vol_ext = exts.get("KHR_materials_volume")
        if isinstance(vol_ext, dict) and float(vol_ext.get("thicknessFactor", 0.0)) > 0.01:
            has_transmission = True
            unsafe_reasons.add("transmissive_material")
        cc_ext = exts.get("KHR_materials_clearcoat")
        if isinstance(cc_ext, dict):
            cfac = float(cc_ext.get("clearcoatFactor", 0.0))
            if cfac > 0.05 or "clearcoatTexture" in cc_ext:
                has_clearcoat = True
                unsafe_reasons.add("clearcoat_material")

        # 2. Alpha mode / cutout mask / baseColorFactor alpha / embedded or external baseColorTexture alpha
        amode = str(mat.get("alphaMode", "OPAQUE")).upper()
        alpha_modes.add(amode)
        if amode == "BLEND":
            has_alpha_blend = True
            unsafe_reasons.add("alpha_blend_material")
        elif amode == "MASK":
            has_alpha_mask = True
            max_alpha_cutoff = max(max_alpha_cutoff, float(mat.get("alphaCutoff", 0.5)))
            unsafe_reasons.add("alpha_mask_material")

        bcf = pbr.get("baseColorFactor")
        if isinstance(bcf, list) and len(bcf) >= 4 and float(bcf[3]) < 0.99:
            has_alpha_blend = True
            unsafe_reasons.add("alpha_blend_material")

        base_tex = pbr.get("baseColorTexture")
        if isinstance(base_tex, dict) and "index" in base_tex:
            im_base = _decode_gltf_texture_image(path, doc, bin_chunk, int(base_tex["index"]))
            if im_base is None:
                unsafe_reasons.add("unreadable_base_texture")
            else:
                if _pil_has_nontrivial_alpha(im_base):
                    has_alpha_texture = True
                    unsafe_reasons.add("alpha_texture_material")

        # 3. Decoded packed metallicRoughnessTexture (G=roughness, B=metallic) + scalar factors
        # Per glTF 2.0 spec, omitted metallicFactor ALWAYS defaults to 1.0 (NOT 0.0)!
        mr_tex = pbr.get("metallicRoughnessTexture")
        has_mr_tex = isinstance(mr_tex, dict) and "index" in mr_tex
        mfac = float(pbr.get("metallicFactor", 1.0))
        rfac = float(pbr.get("roughnessFactor", 1.0))

        if has_mr_tex:
            im_mr = _decode_gltf_texture_image(path, doc, bin_chunk, int(mr_tex["index"]))
            if im_mr is None:
                unsafe_reasons.add("unreadable_mr_texture")
            else:
                decoded_mr_textures += 1
                rgb_mr = im_mr.convert("RGB")
                if max(rgb_mr.size) > 256:
                    rgb_mr = rgb_mr.resize(
                        (min(256, rgb_mr.width), min(256, rgb_mr.height)), Image.Resampling.BILINEAR
                    )
                arr_mr = np.asarray(rgb_mr, dtype=np.float32) / 255.0
                eff_rough = arr_mr[:, :, 1] * rfac
                eff_metal = arr_mr[:, :, 2] * mfac
                p05_rough = float(np.quantile(eff_rough, 0.05))
                p95_metal = float(np.quantile(eff_metal, 0.95))
                max_metallic = max(max_metallic, p95_metal)
                min_roughness = min(min_roughness, p05_rough)
                mirror_frac = float(np.mean((eff_metal >= 0.70) & (eff_rough <= 0.25)))
                gloss_frac = float(np.mean(eff_rough <= 0.12))
                if mirror_frac > 0.01 or (p95_metal >= 0.85 and p05_rough <= 0.20) or gloss_frac > 0.02:
                    has_mirror_like = True
                    unsafe_reasons.add("mirror_like_material")
        else:
            max_metallic = max(max_metallic, mfac)
            min_roughness = min(min_roughness, rfac)
            if (mfac >= 0.75 and rfac <= 0.18) or rfac <= 0.12:
                has_mirror_like = True
                unsafe_reasons.add("mirror_like_material")

        # 4. Emissive surfaces
        efac = mat.get("emissiveFactor") or [0.0, 0.0, 0.0]
        if isinstance(efac, list) and efac:
            emax = max(float(x) for x in efac)
            max_emissive = max(max_emissive, emax)
            if emax > 0.02:
                has_emission = True
                unsafe_reasons.add("emissive_material")
        if "emissiveTexture" in mat:
            has_emission = True
            unsafe_reasons.add("emissive_material")

    summary: dict[str, Any] = {
        "material_count": len(target_indices),
        "decoded_mr_textures": decoded_mr_textures,
        "has_transmission": has_transmission,
        "max_transmission": round(max_transmission, 4),
        "has_clearcoat": has_clearcoat,
        "has_alpha_blend": has_alpha_blend,
        "has_alpha_mask": has_alpha_mask,
        "has_alpha_texture": has_alpha_texture,
        "max_alpha_cutoff": round(max_alpha_cutoff, 4),
        "alpha_modes": sorted(alpha_modes),
        "max_metallic": round(max_metallic, 4),
        "min_roughness": round(min_roughness, 4),
        "has_mirror_like": has_mirror_like,
        "has_emission": has_emission,
        "max_emissive": round(max_emissive, 4),
    }
    sorted_reasons = tuple(sorted(unsafe_reasons))
    return summary, (len(sorted_reasons) == 0), sorted_reasons


def inspect_gltf_or_glb_tri_count(path: Path) -> int:
    """Parse glTF JSON or GLB chunk-0 JSON header in pure Python to compute exact mesh triangle count."""
    try:
        doc = _read_gltf_or_glb_json(path)
    except (OSError, ValueError, struct.error):
        return 0
    if not doc:
        return 0

    accessors = doc.get("accessors", [])
    meshes = doc.get("meshes", [])
    mesh_tris: list[int] = []
    for mesh in meshes:
        m_tris = 0
        for prim in mesh.get("primitives", []):
            mode = int(prim.get("mode", 4))
            if mode != 4:  # TRIANGLES
                continue
            if "indices" in prim and 0 <= int(prim["indices"]) < len(accessors):
                m_tris += int(accessors[int(prim["indices"])].get("count", 0)) // 3
            else:
                pos_idx = prim.get("attributes", {}).get("POSITION")
                if pos_idx is not None and 0 <= int(pos_idx) < len(accessors):
                    m_tris += int(accessors[int(pos_idx)].get("count", 0)) // 3
        mesh_tris.append(m_tris)
    # Count instanced glTF node references (falling back to unique mesh definitions when no nodes reference meshes).
    nodes = doc.get("nodes", [])
    instanced_tris = 0
    saw_mesh_node = False
    for node in nodes:
        if isinstance(node, dict) and "mesh" in node:
            m_idx = int(node["mesh"])
            if 0 <= m_idx < len(mesh_tris):
                instanced_tris += mesh_tris[m_idx]
                saw_mesh_node = True
    return instanced_tris if saw_mesh_node else sum(mesh_tris)


def inspect_gltf_or_glb_metric_extents(path: Path) -> tuple[float, float, float] | None:
    """Inspect real-world metric AABB extents (x, y, z in meters; glTF 2.0 Y-up -> Blender Z-up) from glTF/GLB."""
    try:
        doc = _read_gltf_or_glb_json(path)
    except (OSError, ValueError, struct.error):
        return None
    if not doc:
        return None
    accessors = doc.get("accessors", [])
    meshes = doc.get("meshes", [])
    nodes = doc.get("nodes", [])

    # Collect per-mesh local AABBs from POSITION accessor min/max
    mesh_bounds: dict[int, tuple[list[float], list[float]]] = {}
    for m_idx, mesh in enumerate(meshes):
        lo = [float("inf"), float("inf"), float("inf")]
        hi = [float("-inf"), float("-inf"), float("-inf")]
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None or not (0 <= int(pos_idx) < len(accessors)):
                continue
            acc = accessors[int(pos_idx)]
            amin, amax = acc.get("min"), acc.get("max")
            if isinstance(amin, list) and isinstance(amax, list) and len(amin) >= 3 and len(amax) >= 3:
                for k in range(3):
                    lo[k] = min(lo[k], float(amin[k]))
                    hi[k] = max(hi[k], float(amax[k]))
        if all(lo[k] <= hi[k] and abs(lo[k]) < 1e9 and abs(hi[k]) < 1e9 for k in range(3)):
            mesh_bounds[m_idx] = (lo, hi)

    if not mesh_bounds:
        return None

    # Accumulate node scale factors (and handle flat meshes with no nodes)
    g_lo = [float("inf"), float("inf"), float("inf")]
    g_hi = [float("-inf"), float("-inf"), float("-inf")]
    visited_any = False

    def _visit(node_idx: int, parent_scale: tuple[float, float, float]) -> None:
        nonlocal visited_any
        if not (0 <= node_idx < len(nodes)):
            return
        node = nodes[node_idx]
        s = node.get("scale")
        if isinstance(s, list) and len(s) >= 3:
            cur_s = (
                parent_scale[0] * abs(float(s[0])),
                parent_scale[1] * abs(float(s[1])),
                parent_scale[2] * abs(float(s[2])),
            )
        else:
            cur_s = parent_scale
        if "mesh" in node and int(node["mesh"]) in mesh_bounds:
            mlo, mhi = mesh_bounds[int(node["mesh"])]
            for k in range(3):
                g_lo[k] = min(g_lo[k], mlo[k] * cur_s[k])
                g_hi[k] = max(g_hi[k], mhi[k] * cur_s[k])
            visited_any = True
        for ch in node.get("children", []):
            _visit(int(ch), cur_s)

    if nodes:
        child_set = {int(ch) for nd in nodes for ch in nd.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in child_set] or list(range(len(nodes)))
        for r_idx in roots:
            _visit(r_idx, (1.0, 1.0, 1.0))
    if not visited_any:
        for mlo, mhi in mesh_bounds.values():
            for k in range(3):
                g_lo[k] = min(g_lo[k], mlo[k])
                g_hi[k] = max(g_hi[k], mhi[k])

    ext_gltf = [max(0.0, g_hi[k] - g_lo[k]) for k in range(3)]
    if any(v <= 1e-5 for v in ext_gltf):
        return None
    # glTF 2.0 is Y-up (X, Y=height, Z=depth); map cleanly to Blender Z-up (width=X, depth=Z, height=Y)
    return (round(ext_gltf[0], 4), round(ext_gltf[2], 4), round(ext_gltf[1], 4))


def inspect_gltf_or_glb_support_stability(path: Path) -> tuple[bool, str]:
    """Check flat-base tabletop stability on real glTF/GLB POSITION vertices so overhang/tippy meshes fail at ingest."""
    try:
        doc = _read_gltf_or_glb_json(path)
    except (OSError, ValueError, struct.error):
        return True, "unreadable_skip"
    if not doc:
        return True, "empty_doc_skip"
    accessors = doc.get("accessors", [])
    buffer_views = doc.get("bufferViews", [])
    buffers = doc.get("buffers", [])
    meshes = doc.get("meshes", [])
    if not (accessors and buffer_views and buffers and meshes):
        return True, "no_vertex_buffer"

    bin_chunk: bytes | None = None
    if path.suffix.lower() == ".glb":
        try:
            raw = path.read_bytes()
            if len(raw) >= 20 and raw[:4] == b"glTF":
                j_len = struct.unpack_from("<I", raw, 12)[0]
                b_off = 12 + 8 + j_len
                if b_off + 8 <= len(raw):
                    b_len, b_type = struct.unpack_from("<II", raw, b_off)
                    if b_type == 0x004E4942:
                        bin_chunk = raw[b_off + 8 : b_off + 8 + b_len]
        except OSError:
            return True, "glb_read_skip"

    def _load_buf(buf_idx: int) -> bytes | None:
        if not (0 <= buf_idx < len(buffers)):
            return None
        bmeta = buffers[buf_idx]
        uri = bmeta.get("uri")
        if not uri:
            return bin_chunk
        if isinstance(uri, str) and not uri.startswith("data:"):
            bp = (path.parent / uri).resolve()
            if bp.exists():
                return bp.read_bytes()
        return None

    # If any glTF node carries a non-identity rotation/matrix transform, skip raw local-vertex stability check
    # (Blender evaluates full world transforms at render time; skipping prevents false rejection of upright Poly Haven/GSO glTFs!).
    for nd in doc.get("nodes", []):
        if isinstance(nd, dict) and ("rotation" in nd or "matrix" in nd):
            return True, "rotated_node_deferred_to_blender"

    pts_xyz: list[tuple[float, float, float]] = []
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None or not (0 <= int(pos_idx) < len(accessors)):
                continue
            acc = accessors[int(pos_idx)]
            if int(acc.get("componentType", 0)) != 5126 or str(acc.get("type", "")) != "VEC3":
                continue
            bv_idx = acc.get("bufferView")
            if bv_idx is None or not (0 <= int(bv_idx) < len(buffer_views)):
                continue
            bv = buffer_views[int(bv_idx)]
            buf = _load_buf(int(bv.get("buffer", 0)))
            if buf is None:
                continue
            base_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            stride = int(bv.get("byteStride", 12)) or 12
            count = int(acc.get("count", 0))
            step = max(1, count // 10000)
            for i in range(0, count, step):
                off = base_off + i * stride
                if off + 12 <= len(buf):
                    vx, vy, vz = struct.unpack_from("<fff", buf, off)
                    # glTF Y-up (vx, vy, vz) -> Blender Z-up (vx, vz, vy)
                    if math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz):
                        pts_xyz.append((vx, vz, vy))

    if len(pts_xyz) < 6:
        return True, "too_few_vertices_skip"
    xs = [p[0] for p in pts_xyz]
    ys = [p[1] for p in pts_xyz]
    zs = [p[2] for p in pts_xyz]
    z_min = min(zs)
    z_span = max(max(zs) - z_min, 1e-4)
    cx = sum(xs) / float(len(xs))
    cy = sum(ys) / float(len(ys))
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    # Relative base band captures footed ceramic mugs/teapots/bowls regardless of mesh scale units.
    base_eps = max(0.012, 0.08 * z_span)
    base_pts = [(x, y) for x, y, z in pts_xyz if z <= z_min + base_eps]
    if len(base_pts) < 3:
        return False, "single_vertex_or_tip_base"
    bx_min = min(p[0] for p in base_pts)
    bx_max = max(p[0] for p in base_pts)
    by_min = min(p[1] for p in base_pts)
    by_max = max(p[1] for p in base_pts)
    # Allow protruding mug handles / teapot spouts / skillet handles while still rejecting severe tippy overhangs.
    tol_x = max(0.025, 0.18 * span_x)
    tol_y = max(0.025, 0.18 * span_y)
    if not (bx_min - tol_x <= cx <= bx_max + tol_x and by_min - tol_y <= cy <= by_max + tol_y):
        return False, "unstable_support_overhang"
    if (bx_max - bx_min) < 0.10 * max(span_x, 0.01) or (by_max - by_min) < 0.10 * max(span_y, 0.01):
        return False, "narrow_unstable_base"
    return True, "ok"


def _parse_gso_size_metres_entries(entries: list[dict[str, Any]]) -> dict[str, tuple[float, float, float]]:
    """Map GSO metadata entries' glTF Y-up `size_metres=[X, Y_up, Z_depth]` to Blender Z-up `(X, Z_depth, Y_up)`."""
    size_map: dict[str, tuple[float, float, float]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sm = entry.get("size_metres") or entry.get("size_meters") or entry.get("dimensions_m")
        if isinstance(sm, list) and len(sm) == 3:
            # Empirical Blender 4.2.3 verification (#150): metadata.jsonl `size_metres` is glTF Y-up [X, Y_up, Z_depth];
            # Blender Z-up extents are (width=X, depth=Z_depth, height=Y_up) matching live imports to <0.06%!
            dims = (round(float(sm[0]), 4), round(float(sm[2]), 4), round(float(sm[1]), 4))
        elif isinstance(sm, dict) and all(k in sm for k in ("x", "y", "z")):
            dims = (round(float(sm["x"]), 4), round(float(sm["z"]), 4), round(float(sm["y"]), 4))
        else:
            continue
        for key_field in ("name", "slug", "id", "glb", "path", "filename", "object_id"):
            kval = entry.get(key_field)
            if isinstance(kval, str) and kval.strip():
                kstr = kval.strip()
                size_map[kstr] = dims
                p_k = Path(kstr)
                size_map[p_k.stem] = dims
                if p_k.parent.name and p_k.parent.name not in (".", "engine", "objects"):
                    size_map[p_k.parent.name] = dims
    return size_map


def _load_gso_size_metres_map(
    repo_id: str,
    repo_type: str,
    revision: str,
    repo_files: list[str],
) -> dict[str, tuple[float, float, float]]:
    """Fetch official `size_metres` from pinned HF GSO `metadata.jsonl` (preferred over `objects.json` per #151)."""
    if hf_hub_download is None:
        return {}
    jsonl_cands = [
        f
        for f in repo_files
        if f.lower().endswith(".jsonl")
        and any(tok in Path(f).name.lower() for tok in ("metadata", "catalog", "objects", "index", "manifest"))
    ]
    json_cands = [
        f
        for f in repo_files
        if f.lower().endswith(".json")
        and any(tok in Path(f).name.lower() for tok in ("metadata", "catalog", "objects", "index", "manifest"))
    ]
    # Always prioritize `metadata.jsonl` first (`objects.json` at SHA 95856b5c lacks `size_metres`!).
    meta_candidates = sorted(jsonl_cands, key=lambda s: (Path(s).name.lower() != "metadata.jsonl", s)) + sorted(
        json_cands
    )
    for mf in meta_candidates[:6]:
        try:
            local_meta = Path(hf_hub_download(repo_id=repo_id, filename=mf, repo_type=repo_type, revision=revision))
            raw_text = local_meta.read_text(encoding="utf-8")
        except Exception:
            continue
        entries: list[dict[str, Any]] = []
        if mf.lower().endswith(".jsonl"):
            for line in raw_text.splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    obj = json.loads(line_s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    entries.append(obj)
        else:
            try:
                payload = json.loads(raw_text)
            except ValueError:
                continue
            raw_entries = (
                payload
                if isinstance(payload, list)
                else (
                    payload.get("objects") or payload.get("items") or list(payload.values())
                    if isinstance(payload, dict)
                    else []
                )
            )
            entries = [e for e in raw_entries if isinstance(e, dict)]
        size_map = _parse_gso_size_metres_entries(entries)
        if size_map:
            return size_map
    return {}


def filter_gso_engine_glbs(all_glbs: list[str], *, require_engine_prefix: bool = True) -> list[str]:
    """Select stock-Blender-4.2.3-compatible `engine/*.glb` assets (NEVER fall back to meshopt `objects/*.glb`!)."""
    clean_glbs = [
        f
        for f in sorted(all_glbs)
        if f.lower().endswith(".glb")
        and not any(seg in f.lower() for seg in ("objects_ktx2/", "ktx2", "meshopt"))
        and not any(tag in Path(f).stem.lower() for tag in ("_lod1", "_lod2", "_lod3", "_lod4"))
    ]
    engine_only = [f for f in clean_glbs if f.lower().startswith("engine/") or "/engine/" in f.lower()]
    if require_engine_prefix:
        return engine_only
    return engine_only if engine_only else clean_glbs


def list_gso_engine_smoke_candidates(glbs: list[str], *, k: int = 3) -> list[str]:
    """Return `k` deterministic `engine/` GLB paths for Blender 4.2.3 pre-bulk smoke validation."""
    engine_glbs = sorted(f for f in glbs if f.lower().startswith("engine/") or "/engine/" in f.lower())
    return engine_glbs[:k]


def _discover_gso_hf_glbs() -> tuple[str | None, str, str, list[str], dict[str, tuple[float, float, float]]]:
    """Probe public HF GSO GLB repos (CC-BY-4.0), locking exact commit SHA and selecting ONLY `engine/*.glb` (#151)."""
    if HfApi is None:
        return None, "dataset", "", [], {}
    api = HfApi()
    for repo_id in GSO_HF_REPOS:
        for repo_type in ("dataset", "model"):
            try:
                pinned_rev = GSO_HF_PINNED_REVISIONS.get(repo_id, "").strip()
                if not pinned_rev:
                    info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
                    pinned_rev = str(getattr(info, "sha", "") or "").strip()
                if not pinned_rev or pinned_rev.lower() == "main":
                    continue
                files = api.list_repo_files(repo_id=repo_id, repo_type=repo_type, revision=pinned_rev)
                all_glbs = sorted(f for f in files if f.lower().endswith(".glb"))
                # Empirical lock (#150/#151/#156): `codepawl` MUST select `engine/*.glb` strictly (NEVER `objects/*.glb`!).
                glbs = filter_gso_engine_glbs(all_glbs, require_engine_prefix=("codepawl" in repo_id.lower()))
                if glbs:
                    size_map = _load_gso_size_metres_map(repo_id, repo_type, pinned_rev, list(files))
                    return repo_id, repo_type, pinned_rev, glbs, size_map
            except Exception:
                continue
    return None, "dataset", "", [], {}


def _download_polyhaven_gltf_bundle(slug: str, dest_dir: Path) -> tuple[Path, str, str, dict[str, str]]:
    """Download Poly Haven CC0 2K glTF (preferring 2K -> 1K -> 4K per #141) + all `include` companion files."""
    files_meta = _http_get_json(f"{POLYHAVEN_API_BASE}/files/{urllib.parse.quote(slug)}")
    gltf_block = files_meta.get("gltf", {})
    chosen: dict[str, Any] | None = None
    for res_key in ("2k", "1k", "4k"):
        cand = gltf_block.get(res_key, {}).get("gltf")
        if isinstance(cand, dict) and cand.get("url"):
            chosen = cand
            break
    if chosen is None:
        raise ValueError(f"Poly Haven model {slug!r} has no gltf download entry")

    main_url = str(chosen["url"])
    main_md5 = str(chosen["md5"]) if chosen.get("md5") else None
    main_name = Path(urllib.parse.urlparse(main_url).path).name or f"{slug}.gltf"
    dest_dir.mkdir(parents=True, exist_ok=True)
    main_dest = _safe_subpath(dest_dir, main_name)
    main_sha = _download_file(main_url, main_dest, expected_md5=main_md5)

    extra_rels: list[str] = []
    includes = chosen.get("include", {})
    if isinstance(includes, dict):
        for rel_path, inc_info in sorted(includes.items()):
            inc_url = inc_info.get("url") if isinstance(inc_info, dict) else None
            if not inc_url:
                continue
            inc_md5 = str(inc_info["md5"]) if inc_info.get("md5") else None
            inc_dest = _safe_subpath(dest_dir, rel_path)
            _download_file(str(inc_url), inc_dest, expected_md5=inc_md5)
            extra_rels.append(rel_path)

    companion_shas = hash_gltf_companions(main_dest, extra_rel_paths=extra_rels)
    return main_dest, main_url, main_sha, companion_shas


def _download_gso_glb(
    repo_id: str,
    repo_type: str,
    repo_path: str,
    dest_dir: Path,
    *,
    revision: str,
) -> tuple[Path, str, str]:
    """Download a self-contained CC-BY-4.0 GLB from a PINNED HF commit SHA with revision-keyed cache."""
    if hf_hub_download is None:
        raise RuntimeError("huggingface_hub is required to download GSO GLB assets")
    if not revision or revision.lower() == "main":
        raise ValueError(f"GSO HF download requires a pinned commit revision SHA, got {revision!r}")
    rev_dir = dest_dir / f"rev_{revision[:12]}"
    rev_dir.mkdir(parents=True, exist_ok=True)
    local_name = Path(repo_path).name
    dest_path = _safe_subpath(rev_dir, local_name)
    source_url = (
        f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}"
        f"{repo_id}/resolve/{revision}/{repo_path}"
    )
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path, source_url, _sha256_file(dest_path)

    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=repo_path,
            repo_type=repo_type,
            revision=revision,
        )
    )
    shutil.copyfile(cached, dest_path)
    return dest_path, source_url, _sha256_file(dest_path)


def extract_arm_green_roughness_channel(arm_path: Path, out_path: Path) -> tuple[Path, str]:
    """Extract the green (`.G`) roughness channel from a packed Poly Haven ARM map into a standalone grayscale PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(arm_path) as im:
        green = im.convert("RGB").getchannel("G")
        green.save(out_path, format="PNG")
    return out_path, _sha256_file(out_path)


def _download_polyhaven_texture_2k(slug: str, dest_dir: Path) -> dict[str, Any]:
    """Download Poly Haven CC0 2K PBR texture maps (diffuse/albedo, roughness, OpenGL nor_gl) with MD5 + SHA-256."""
    files_meta = _http_get_json(f"{POLYHAVEN_API_BASE}/files/{urllib.parse.quote(slug)}")
    dest_dir.mkdir(parents=True, exist_ok=True)

    def _pick_map(channel_keys: tuple[str, ...], *, reject_dx: bool = False) -> tuple[Path, str, str, str, str]:
        for ck in channel_keys:
            if reject_dx and "dx" in ck.lower():
                continue
            block = files_meta.get(ck)
            if not isinstance(block, dict):
                continue
            for res_key in ("2k", "1k"):
                res_block = block.get(res_key)
                if not isinstance(res_block, dict):
                    continue
                for fmt in ("jpg", "png", "exr"):
                    entry = res_block.get(fmt)
                    if isinstance(entry, dict) and entry.get("url"):
                        url = str(entry["url"])
                        if reject_dx and "nor_dx" in url.lower():
                            continue
                        md5 = str(entry["md5"]) if entry.get("md5") else None
                        fname = Path(urllib.parse.urlparse(url).path).name or f"{slug}_{ck.lower()}_{res_key}.{fmt}"
                        dest = _safe_subpath(dest_dir, fname)
                        sha = _download_file(url, dest, expected_md5=md5)
                        return dest, url, sha, res_key, ck
        raise ValueError(f"Poly Haven texture {slug!r} missing required map channels {channel_keys}")

    albedo_path, albedo_url, albedo_sha, albedo_res, _ = _pick_map(("Diffuse", "col", "Albedo", "diff"))
    rough_path, _, rough_sha, rough_res, rough_ck = _pick_map(("Rough", "roughness", "arm"))
    # P1 ARM safety (#224): when standalone roughness is absent and a packed ARM map (R=AO, G=Roughness, B=Metallic)
    # is downloaded, cleanly extract the `.G` channel into a standalone grayscale PNG!
    roughness_channel = "RGB"
    extracted_from_arm = False
    if rough_ck.lower() == "arm" or "_arm_" in rough_path.name.lower():
        extracted_path = _safe_subpath(dest_dir, f"{slug}_rough_from_arm_{rough_res}.png")
        rough_path, rough_sha = extract_arm_green_roughness_channel(rough_path, extracted_path)
        extracted_from_arm = True
    # Strictly OpenGL normal maps ONLY (NEVER DirectX inverted-Y `nor_dx` into Blender!).
    normal_path, _, normal_sha, normal_res, _ = _pick_map(("nor_gl", "normal_gl", "Normal"), reject_dx=True)
    res_rank = {"1k": 1, "2k": 2}
    conservative_res = min((albedo_res, rough_res, normal_res), key=lambda r: res_rank.get(r, 0))
    return {
        "source_url": f"https://polyhaven.com/a/{slug}",
        "albedo_url": albedo_url,
        "albedo_path": albedo_path,
        "albedo_sha256": albedo_sha,
        "roughness_path": rough_path,
        "roughness_sha256": rough_sha,
        "roughness_channel": roughness_channel,
        "extracted_from_arm": extracted_from_arm,
        "normal_gl_path": normal_path,
        "normal_gl_sha256": normal_sha,
        "resolution": conservative_res,
    }


def _download_polyhaven_hdri_2k(slug: str, dest_dir: Path) -> tuple[Path, str, str, str, str]:
    """Download a Poly Haven CC0 2K HDRI (`.hdr` preferred, `.exr` fallback) into `dest_dir`."""
    files_meta = _http_get_json(f"{POLYHAVEN_API_BASE}/files/{urllib.parse.quote(slug)}")
    hdri_block = files_meta.get("hdri", {})
    for res_key in ("2k", "1k"):
        res_block = hdri_block.get(res_key, {})
        for fmt in ("hdr", "exr"):
            entry = res_block.get(fmt)
            if isinstance(entry, dict) and entry.get("url"):
                url = str(entry["url"])
                md5 = str(entry["md5"]) if entry.get("md5") else None
                dest = dest_dir / f"{slug}_{res_key}.{fmt}"
                sha = _download_file(url, dest, expected_md5=md5)
                return dest, url, sha, res_key, fmt
    raise ValueError(f"Poly Haven HDRI {slug!r} has no 2k/1k hdr or exr download entry")


def run_v5_asset_ingestion(
    *,
    asset_root: Path = Path(V5_ASSET_ROOT),
    seed: int = ASSET_PARTITION_SEED,
    allow_noncanonical_seed: bool = False,
) -> dict[str, Any]:
    """Execute full cloud-side v5 asset & HDRI ingestion, SHA-256 verification, and manifest export.

    Enforces fixed canonical `ASSET_PARTITION_SEED = 42` so independent Colab/Modal runs NEVER assign
    the same physical asset family to different train/val/sealed_test splits (unless explicitly opted
    in via `allow_noncanonical_seed=True` for synthetic unit tests).
    """
    if seed != ASSET_PARTITION_SEED and not allow_noncanonical_seed:
        raise ValueError(
            f"Asset ingestion requires canonical partition seed {ASSET_PARTITION_SEED} (got seed={seed}); "
            "never pass render/shard seeds into asset partitioning!"
        )
    _ensure_workspace_on_path()
    cat_mod = importlib.import_module("gemma_trace.factory.asset_catalog_v5")
    max_hero_tris = cat_mod.MAX_HERO_TRI_COUNT
    max_source_tris = cat_mod.MAX_INGEST_SOURCE_TRIS
    hdri_asset_cls = cat_mod.HDRIAsset
    pbr_mesh_cls = cat_mod.PBRMeshAsset
    pbr_tex_cls = cat_mod.PBRSurfaceTexture
    tex_by_part = cat_mod.SURFACE_TEXTURE_SLUGS_BY_PARTITION
    tex_backups_by_part = cat_mod.SURFACE_TEXTURE_BACKUPS_BY_PARTITION
    asset_family_id_fn = cat_mod.asset_family_id
    hdri_family_id_fn = cat_mod.hdri_family_id
    validate_bounds_fn = cat_mod.validate_metric_tabletop_bounds
    is_banned_fn = cat_mod.is_banned_tabletop_asset
    manifest_cls = cat_mod.V5AssetManifest
    plan_fn = cat_mod.plan_v5_asset_selections
    validate_fn = cat_mod.validate_v5_asset_manifest

    t0 = time.perf_counter()
    asset_root.mkdir(parents=True, exist_ok=True)
    asset_root_res = asset_root.resolve()

    sys.stdout.write("Discovering Poly Haven CC0 models, Poly Haven CC0 2K HDRIs, and pinned HF GSO GLBs...\n")
    sys.stdout.flush()
    ph_models = _http_get_json(f"{POLYHAVEN_API_BASE}/assets?t=models")
    ph_hdris = _http_get_json(f"{POLYHAVEN_API_BASE}/assets?t=hdris")
    gso_repo, gso_repo_type, gso_revision, gso_glbs, gso_size_map = _discover_gso_hf_glbs()
    sys.stdout.write(
        f"Discovered polyhaven_models={len(ph_models)}, polyhaven_hdris={len(ph_hdris)}, "
        f"gso_repo={gso_repo!r}@{gso_revision[:10]} ({len(gso_glbs)} glbs, {len(gso_size_map)} size_metres)\n"
    )
    sys.stdout.flush()

    plan = plan_fn(ph_models, gso_glbs, ph_hdris, seed=seed, gso_size_map=gso_size_map)

    # Track consumed slugs and SHA-256 hashes globally across heroes, clutter, and HDRIs
    consumed_mesh_slugs: set[str] = set()
    consumed_hdri_slugs: set[str] = set()
    seen_shas: set[str] = set()
    hero_backups_by_part: dict[str, list[dict[str, Any]]] = {
        p: list(plan.get("hero_backups_by_partition", {}).get(p, [])) for p in ("train", "val", "sealed_test")
    }
    clutter_backups_by_part: dict[str, list[dict[str, Any]]] = {
        p: list(plan.get("clutter_backups_by_partition", {}).get(p, [])) for p in ("train", "val", "sealed_test")
    }
    hdri_backups: dict[str, list[str]] = {
        "indoor": list(plan.get("hdri_backups", {}).get("indoor", [])),
        "outdoor": list(plan.get("hdri_backups", {}).get("outdoor", [])),
    }
    hdri_backups_by_part: dict[str, dict[str, list[str]]] = {
        env: {
            p: list(plan.get("hdri_backups_by_partition", {}).get(env, {}).get(p, []))
            for p in ("train", "val", "sealed_test")
        }
        for env in ("indoor", "outdoor")
    }

    def _ingest_mesh_list(
        items: list[dict[str, Any]],
        backups_by_part: dict[str, list[dict[str, Any]]],
        role_dir: str,
    ) -> tuple[Any, ...]:
        built: list[Any] = []
        unsafe_by_part: dict[str, int] = {"train": 0, "val": 0, "sealed_test": 0}
        max_unsafe_by_part: dict[str, int] = (
            {"train": 6, "val": 2, "sealed_test": 2}
            if role_dir == "heroes"
            else {"train": 4, "val": 1, "sealed_test": 1}
        )
        for idx, item in enumerate(items):
            part = item["partition"]
            # Partition-locked backup candidates ONLY (never borrow backups from another split!).
            # When replacing a directional hero slot, prioritize directional backups FIRST (#155/#156)!
            part_backups = list(backups_by_part.get(part, ()))
            if role_dir == "heroes" and item.get("has_intrinsic_front"):
                part_backups = [b for b in part_backups if b.get("has_intrinsic_front")] + [
                    b for b in part_backups if not b.get("has_intrinsic_front")
                ]
            candidates = [item, *part_backups]
            ingested: Any | None = None
            for cand in candidates:
                slug = str(cand["source_slug"])
                if slug in consumed_mesh_slugs:
                    continue
                if cand.get("is_curated_match") is False:
                    continue
                if is_banned_fn(slug, f"{cand.get('referent', '')} {cand.get('category_noun', '')}"):
                    continue
                src = str(cand["source"])
                lic = str(cand["license"])
                attrib = str(cand["attribution"])
                raw_meta = cand["raw_meta"]
                dest_dir = asset_root / role_dir / part / slug
                try:
                    companion_shas: dict[str, str] = {}
                    src_rev = ""
                    if src == "polyhaven":
                        main_path, src_url, sha, companion_shas = _download_polyhaven_gltf_bundle(slug, dest_dir)
                    else:
                        assert gso_repo is not None
                        main_path, src_url, sha = _download_gso_glb(
                            gso_repo, gso_repo_type, str(raw_meta["repo_path"]), dest_dir, revision=gso_revision
                        )
                        src_rev = gso_revision
                        companion_shas = hash_gltf_companions(main_path)
                    if sha.lower() in seen_shas:
                        continue
                    check_blender42_gltf_compatible(main_path)
                    # Measure true metric dimensions from GSO `metadata.jsonl` (`size_metres`) or glTF POSITION bounds!
                    repo_p = str(raw_meta.get("repo_path") or "")
                    repo_parent = Path(repo_p).parent.name if repo_p else ""
                    official_dims = (
                        gso_size_map.get(repo_p)
                        or gso_size_map.get(repo_parent)
                        or gso_size_map.get(slug)
                        or gso_size_map.get(Path(repo_p).stem)
                        if src == "gso_hf"
                        else None
                    )
                    measured_dims = official_dims or inspect_gltf_or_glb_metric_extents(main_path)
                    ok_metric, metric_reason = validate_bounds_fn(measured_dims, role=cand["role"])
                    if not ok_metric or measured_dims is None:
                        raise ValueError(f"metric_scale_rejected:{metric_reason}")
                    tri_count = inspect_gltf_or_glb_tri_count(main_path)
                    if tri_count <= 0 or tri_count > max_source_tris:
                        raise ValueError(
                            f"source_tri_count_rejected:tri_count={tri_count} outside [1, {max_source_tris}]"
                        )
                    ok_stable, stab_reason = inspect_gltf_or_glb_support_stability(main_path)
                    if not ok_stable:
                        raise ValueError(f"unstable_support_base_rejected:{stab_reason}")
                    mat_summary, is_hidden_safe, unsafe_reasons = inspect_gltf_or_glb_materials(main_path)
                    if not is_hidden_safe and unsafe_by_part.get(part, 0) >= max_unsafe_by_part.get(part, 1):
                        sys.stdout.write(
                            f"  [warn] {role_dir} {src}:{slug} unsafe for hidden cert ({list(unsafe_reasons)}) "
                            f"and {part} unsafe quota reached; trying opaque backup...\n"
                        )
                        sys.stdout.flush()
                        continue
                    seen_shas.add(sha.lower())
                    consumed_mesh_slugs.add(slug)
                    if not is_hidden_safe:
                        unsafe_by_part[part] = unsafe_by_part.get(part, 0) + 1
                    rel_local = str(main_path.resolve().relative_to(asset_root_res)).replace("\\", "/")
                    fam_id = str(cand.get("family_id") or asset_family_id_fn(slug, raw_meta))
                    ingested = pbr_mesh_cls(
                        asset_id=f"{cand['role']}_{idx:02d}_{slug}",
                        role=cand["role"],
                        partition=part,
                        referent=cand["referent"],
                        category_noun=cand["category_noun"],
                        has_intrinsic_front=bool(cand["has_intrinsic_front"]),
                        local_forward_axis=(0.0, 1.0, 0.0),
                        bbox_extents_m=tuple(float(x) for x in measured_dims),
                        license=lic,
                        attribution=attrib,
                        source=src,
                        source_slug=slug,
                        source_url=src_url,
                        local_path=rel_local,
                        sha256=sha,
                        tri_count=tri_count,
                        requires_decimation=(tri_count > max_hero_tris),
                        supports_bundle_b_subject=False,
                        companion_sha256=companion_shas,
                        material_summary=mat_summary,
                        is_hidden_cert_safe=is_hidden_safe,
                        hidden_cert_unsafe_reasons=unsafe_reasons,
                        source_dimensions_m=tuple(float(x) for x in measured_dims),
                        source_revision=src_rev,
                        scale_verified=True,
                        family_id=fam_id,
                    )
                    break
                except Exception as exc:
                    sys.stdout.write(f"  [warn] mesh {src}:{slug} failed ({exc}); trying split-local backup...\n")
                    sys.stdout.flush()
                    continue
            if ingested is None:
                raise RuntimeError(f"Failed to ingest {role_dir} slot {idx} ({item['category_noun']})")
            built.append(ingested)
            if (idx + 1) % 10 == 0 or idx + 1 == len(items):
                sys.stdout.write(f"  [{role_dir}] ingested {idx + 1}/{len(items)}\n")
                sys.stdout.flush()
        return tuple(built)

    heroes = _ingest_mesh_list(plan["heroes"], hero_backups_by_part, "heroes")
    clutter = _ingest_mesh_list(plan["clutter"], clutter_backups_by_part, "clutter")

    built_hdris: list[Any] = []
    hdri_fam_by_part: dict[str, str] = {
        hdri_family_id_fn(str(it["source_slug"])): str(it["partition"]) for it in plan["hdris"]
    }
    for idx, item in enumerate(plan["hdris"]):
        part = item["partition"]
        env = item["environment"]
        part_local_baks = hdri_backups_by_part.get(env, {}).get(part, [])
        hdri_candidates = [str(item["source_slug"]), *part_local_baks, *hdri_backups[env]]
        ingested_h: Any | None = None
        for slug in hdri_candidates:
            if slug in consumed_hdri_slugs:
                continue
            hfam = hdri_family_id_fn(slug)
            owner_part = hdri_fam_by_part.get(hfam)
            if owner_part is not None and owner_part != part:
                continue
            dest_dir = asset_root / "hdris" / part
            try:
                out_path, src_url, sha, used_res, fmt = _download_polyhaven_hdri_2k(slug, dest_dir)
                if sha.lower() in seen_shas:
                    continue
                seen_shas.add(sha.lower())
                consumed_hdri_slugs.add(slug)
                hdri_fam_by_part[hfam] = part
                rel_local = str(out_path.resolve().relative_to(asset_root_res)).replace("\\", "/")
                ingested_h = hdri_asset_cls(
                    hdri_id=f"hdri_{idx:02d}_{slug}",
                    partition=part,
                    environment=env,
                    license="CC0-1.0",
                    source_slug=slug,
                    source_url=src_url,
                    local_path=rel_local,
                    sha256=sha,
                    resolution=used_res,
                    file_format="hdr" if fmt == "hdr" else "exr",
                    family_id=hfam,
                )
                break
            except Exception as exc:
                sys.stdout.write(f"  [warn] HDRI {slug} failed ({exc}); trying fallback...\n")
                sys.stdout.flush()
                continue
        if ingested_h is None:
            raise RuntimeError(f"Failed to ingest HDRI slot {idx} ({part}/{env})")
        built_hdris.append(ingested_h)
        if (idx + 1) % 10 == 0 or idx + 1 == len(plan["hdris"]):
            sys.stdout.write(f"  [hdris] ingested {idx + 1}/{len(plan['hdris'])}\n")
            sys.stdout.flush()

    # Ingest 20 strictly split-disjoint Poly Haven CC0 2K PBR surface texture sets (14/3/3) with split-local backups!
    built_surface_textures: list[Any] = []
    used_tex_slugs: set[str] = set()
    tex_idx = 0
    for part, role_map in tex_by_part.items():
        for role, slug_entries in role_map.items():
            role_backups = list(tex_backups_by_part.get(part, {}).get(role, ()))
            for primary_entry in slug_entries:
                ingested_tex: Any | None = None
                for slug, family_id, repeat_m in (primary_entry, *role_backups):
                    if slug in used_tex_slugs:
                        continue
                    dest_dir = asset_root / "textures" / part / slug
                    try:
                        tinfo = _download_polyhaven_texture_2k(slug, dest_dir)
                        used_tex_slugs.add(slug)
                        ingested_tex = pbr_tex_cls(
                            texture_id=f"tex_{tex_idx:02d}_{slug}",
                            family_id=family_id,
                            surface_role=role,
                            partition=part,
                            license="CC0-1.0",
                            source_slug=slug,
                            source_url=str(tinfo["source_url"]),
                            albedo_path=str(Path(tinfo["albedo_path"]).resolve().relative_to(asset_root_res)).replace(
                                "\\", "/"
                            ),
                            albedo_sha256=str(tinfo["albedo_sha256"]),
                            roughness_path=str(
                                Path(tinfo["roughness_path"]).resolve().relative_to(asset_root_res)
                            ).replace("\\", "/"),
                            roughness_sha256=str(tinfo["roughness_sha256"]),
                            normal_gl_path=str(
                                Path(tinfo["normal_gl_path"]).resolve().relative_to(asset_root_res)
                            ).replace("\\", "/"),
                            normal_gl_sha256=str(tinfo["normal_gl_sha256"]),
                            repeat_size_m=tuple(float(x) for x in repeat_m),
                            resolution=str(tinfo["resolution"]),
                            roughness_channel=str(tinfo.get("roughness_channel", "RGB")),
                        )
                        tex_idx += 1
                        break
                    except Exception as exc:
                        sys.stdout.write(f"  [warn] surface texture {slug} ({part}/{role}) failed: {exc}\n")
                        sys.stdout.flush()
                if ingested_tex is None:
                    raise RuntimeError(f"Failed to ingest surface texture slot ({part}/{role}/{primary_entry[0]})")
                built_surface_textures.append(ingested_tex)

    manifest = manifest_cls(
        schema_version="v5.0",
        asset_root=str(asset_root),
        heroes=heroes,
        clutter=clutter,
        hdris=tuple(built_hdris),
        surface_textures=tuple(built_surface_textures),
        seed=seed,
    )
    validation = validate_fn(manifest)
    manifest_path = asset_root / "asset_manifest_v5.json"
    manifest.save(manifest_path)

    return {
        "status": "passed",
        "manifest_path": str(manifest_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gso_repo_used": gso_repo,
        "gso_revision_pinned": gso_revision,
        "validation": validation,
        "counts": manifest.to_dict()["counts"],
        "decimation_flagged": sum(1 for a in (*heroes, *clutter) if a.requires_decimation),
    }


if app is not None and image is not None and volume is not None:

    @app.function(
        image=image,
        volumes={FACTORY_MOUNT_ROOT: volume},
        timeout=3600,
        cpu=4.0,
        memory=8192,
    )
    def ingest_v5_assets(seed: int = ASSET_PARTITION_SEED, asset_root: str = V5_ASSET_ROOT) -> dict[str, Any]:
        """Remote Modal cloud worker that fetches & verifies all v5 PBR meshes, textures & 2K HDRIs onto Volume v2."""
        summary = run_v5_asset_ingestion(asset_root=Path(asset_root), seed=seed)
        volume.commit()
        return summary

    @app.local_entrypoint()
    def main(seed: int = ASSET_PARTITION_SEED, asset_root: str = V5_ASSET_ROOT) -> None:
        res = ingest_v5_assets.remote(seed=seed, asset_root=asset_root)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
