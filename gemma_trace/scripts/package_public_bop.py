"""Build the public privacy-filtered training or evaluation archive from a reviewed BOP source."""

import argparse
import gzip
import hashlib
import io
import json
import re
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

from gemma_trace.bop.bop_importer import compute_image_pixel_sha256, summarize_bop_bundle_licenses

# Each digest identifies an entire source that was reviewed, including its original pixels.
# The two v2 inputs differ only in the portable provenance paths in their manifest.
_V2 = "hb_lm_train_v2_true2view"
_V3B = "hb_lm_train_v3b_scale_bonus"
_KINECT = "hb_kinect_occ_bonus"
_TLESS = "tless_real_val"
# Half-open native-pixel rectangles, outward-rounded at the camera border.
# Minimum clearance to an annotated visible object is 93 px for Kinect and 29 px for T-LESS.
_BACKGROUND_BOXES = {
    _KINECT: {
        f"images/hb_kinect_000002_{frame:06d}.jpg": (1536, 0, 1920, 756)
        for frame in (0, 24, 41, 47, 53, 93, 131, 137, 233, 239, 245, 285, 330, 339)
    },
    _TLESS: {
        "images/tless_000005_000288.jpg": (446, 0, 720, 157),
        "images/tless_000005_000315.jpg": (576, 0, 720, 222),
    },
}
_AUDITED_INPUTS = {
    "648b0cf3ac46ee419b68c4247bc334ba4a9ef3b76128a60e383f519d45b1a773": _V2,
    "7250a0007e192c5e7ee69cd82dbd245ca2efddf283d8caf326f75c279a444e4c": _V2,
    "98ec533792b768fdc1821fc93b112c6949ac41f922d9940aef3cf99d2bfee68a": _V3B,
    "78a9d6a336d564fe72ee0a70ad62435066d2933ced824761c15247c6cb35b252": _KINECT,
    "d0f69b39a4e94a32d345609565c826da2146b04f754c57c7ec0521100b6cce73": _TLESS,
}
_INDICES = {
    _V2: ("records.jsonl", "records_arm_h_t2_t3.jsonl", "records_t1_open_abstain.jsonl"),
    _V3B: (
        "records.jsonl",
        "records_arm_h_no_inspect.jsonl",
        "records_t2_t3_inspect.jsonl",
        "records_t3_industrial_hb.jsonl",
    ),
}
_HB_IMAGE = re.compile(r"images/hb_[0-9]{6}_[0-9]{6}\.jpg")
_REVIEWED_IMAGE_CHECKSUM_FILES = {
    _V2: "d0b1db90747a7eed563f175e0e570c80232a5874557918a30cfcbd3db2a5f38a",
    _V3B: "3d0b19db5ef4b91d8dc1e99028213eba9d39c4364200f1e108159d1cdf3931bb",
}


def _source_fingerprint(raw):
    """Identify the reviewed source without publishing retired Hub object identifiers."""
    digest = hashlib.file_digest(raw, "sha256").digest()
    return hashlib.sha256(b"public-bop-source-v1\0" + digest).hexdigest()


def _json(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def _counts(values):
    return dict(sorted(Counter(values).items()))


def _retained_rows(data):
    rows, kept = [], []
    for line in data.splitlines(keepends=True):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["dataset"] == "lm":
            continue
        if row["dataset"] != "hb" or row["source"] != "bop_hb" or row["license"] != "CC0-1.0":
            raise ValueError("Unexpected public BOP row provenance")
        if row["attribution"]["dataset"] != "hb" or row["certificate"].get("bop_dataset") not in {None, "hb"}:
            raise ValueError("Inconsistent HomebrewedDB attribution")
        if not row["images"] or not all(_HB_IMAGE.fullmatch(p) for p in row["images"]):
            raise ValueError("A public HomebrewedDB row references an unexpected image")
        rows.append(row)
        kept.append(line)
    return rows, b"".join(kept)


def _manifest(root, rows, counts, n_images):
    groups = defaultdict(list)
    for row in rows:
        if row.get("pair_group_id"):
            groups[row["pair_group_id"]].append(row)
    for members in groups.values():
        if len(members) != 2:
            raise ValueError("Incomplete source pair in retained HomebrewedDB rows")
        first, second = members
        if first["pair_partner_id"] != second["id"] or second["pair_partner_id"] != first["id"]:
            raise ValueError("Inconsistent source pair in retained HomebrewedDB rows")
    t2_pairs = [pair for pair in groups.values() if pair[0]["task_family"] == "T2"]
    identical_prompts = sum(a["question"] == b["question"] for a, b in t2_pairs)
    scenes = sorted({r["real_scene_id"] for r in rows})
    licenses = summarize_bop_bundle_licenses(rows)
    manifest = {
        "schema_version": "v5-bop-hb-public-" + ("v2" if root == _V2 else "v3b"),
        "partition": rows[0]["partition"],
        "release_scope": "HomebrewedDB rows and their referenced photographs. Original row order and image bytes are preserved.",
        "records_jsonl": "records.jsonl",
        "image_file_checksums": "images.sha256",
        "image_checksum_scope": "images.sha256 covers the released JPEG files. Row-level image_sha256 describes the original RGB pixels before JPEG encoding.",
        "datasets_present": ["hb"],
        "dataset_row_counts": {"hb": len(rows)},
        "licenses": licenses["component_spdx_licenses"],
        "component_licenses": licenses,
        "n_records": len(rows),
        "n_unique_exported_images": n_images,
        "n_distinct_real_scenes": len(scenes),
        "distinct_real_scenes": scenes,
        "n_pair_groups": len(groups),
        "subset_jsonl_counts": counts,
        "task_counts": _counts(r["task_family"] for r in rows),
        "sub_bucket_counts": _counts(r["sub_bucket"] for r in rows),
        "mode_counts": _counts(r["mode"] for r in rows),
        "semantic_answer_counts": _counts(r["semantic_answer"] for r in rows),
        "gold_option_counts": _counts(r["gold_option"] for r in rows if r.get("gold_option")),
        "mode_answer_crosstab": _counts("|".join([r["mode"], r["sub_bucket"], r["semantic_answer"]]) for r in rows),
        "release_checks": {
            "reciprocal_pair_groups": len(groups),
            "identical_question_t2_pair_groups": identical_prompts,
            "total_t2_pair_groups": len(t2_pairs),
            "all_referenced_image_sha256_verified": True,
            "unreferenced_images": 0,
            "o_exact_labels": sum(r.get("observability_tier") == "O-Exact" for r in rows),
            "historical_statistical_audits": "The historical mixture's statistical audits were not rerun for this subset.",
        },
    }
    if root == _V2:
        manifest["census_json"] = "census.json"
    return manifest


def _public_members(source, root):
    prefix = PurePosixPath(root)
    archive = {str(PurePosixPath(m.name)): m for m in source.getmembers() if m.isfile()}

    def read(name):
        return source.extractfile(archive[str(prefix / name)]).read()

    files, counts = {}, {}
    rows, files["records.jsonl"] = _retained_rows(read("records.jsonl"))
    canonical = {r["id"]: r for r in rows}
    if not rows or len(canonical) != len(rows):
        raise ValueError("Expected distinct, nonempty public BOP rows")
    counts["records.jsonl"] = len(rows)
    for name in _INDICES[root][1:]:
        subset, files[name] = _retained_rows(read(name))
        if any(canonical.get(r["id"]) != r for r in subset):
            raise ValueError("An auxiliary index disagrees with its source record")
        counts[name] = len(subset)
    recorded_source_pixels = {}
    for row in rows:
        for name, expected in zip(row["images"], row["image_sha256"], strict=True):
            if recorded_source_pixels.setdefault(name, expected) != expected:
                raise ValueError("A referenced image has inconsistent source pixel checksums")
    names = sorted(recorded_source_pixels)
    for name in sorted(names, key=lambda name: archive[str(prefix / name)].offset):
        files[name] = read(name)
    checksums = "".join(f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in names).encode()
    if hashlib.sha256(checksums).hexdigest() != _REVIEWED_IMAGE_CHECKSUM_FILES[root]:
        raise ValueError("Public images differ from the reviewed HomebrewedDB JPEGs")
    files["images.sha256"] = checksums
    if root == _V2:
        hb = json.loads(read("census.json"))["hb"]
        if hb["dataset"] != "hb":
            raise ValueError("Unexpected census provenance")
        files["census.json"] = _json({"hb": hb})
    files["manifest.json"] = _json(_manifest(root, rows, counts, len(names)))
    return files


def _mask_background(source_bytes, rect):
    with Image.open(io.BytesIO(source_bytes)) as source_image:
        image = source_image.convert("RGB")
    left, top, right, bottom = rect
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("Invalid privacy rectangle for the reviewed frame")
    image.paste((0, 0, 0), (left, top, right, bottom))
    # Start with a fresh image so embedded source metadata is never copied into the release.
    pixels = Image.frombytes("RGB", image.size, image.tobytes())
    output = io.BytesIO()
    pixels.save(output, format="PNG", compress_level=9)
    return output.getvalue(), compute_image_pixel_sha256(pixels)


def _masked_members(source, root):
    files = {}
    for member in source.getmembers():
        if member.isfile():
            name = str(PurePosixPath(member.name).relative_to(root))
            files[name] = source.extractfile(member).read()
    plan = _BACKGROUND_BOXES[root]
    replacements = {}
    for old_name, rect in plan.items():
        new_name = str(PurePosixPath(old_name).with_suffix(".png"))
        if new_name in files:
            raise ValueError("Privacy-mask output would replace another member")
        files[new_name], pixel_sha = _mask_background(files.pop(old_name), rect)
        replacements[old_name] = (new_name, pixel_sha)

    affected_ids, old_hashes = set(), set()
    reported = {}
    for name in sorted(files):
        if not name.endswith(".jsonl"):
            continue
        lines, changed = [], 0
        for line in files[name].splitlines(keepends=True):
            row = json.loads(line)
            adjusted = [index for index, path in enumerate(row["images"]) if path in replacements]
            for index in adjusted:
                new_name, pixel_sha = replacements[row["images"][index]]
                old_hashes.add(row["image_sha256"][index])
                row["images"][index] = new_name
                row["image_sha256"][index] = pixel_sha
            if adjusted:
                changed += 1
                affected_ids.add(row["id"])
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            lines.append(line)
        reported[name] = changed
        files[name] = b"".join(lines)
    if not reported.get("records.jsonl") or len(old_hashes) != len(plan):
        raise ValueError("Privacy-mask references disagree with the approved source plan")
    if "contact_sheet.html" in files:
        tile_ids = set(re.findall(rb"<img [^>]*alt='([^']+)'", files["contact_sheet.html"]))
        if not tile_ids or any(key.encode() in tile_ids for key in affected_ids):
            raise ValueError("Affected images require a newly reviewed contact sheet")
    manifest = json.loads(files["manifest.json"])
    for field in ("records_jsonl", "real_val_qualification_json", "contact_sheet_png", "contact_sheet_html"):
        if field in manifest:
            manifest[field] = PurePosixPath(manifest[field].replace("\\", "/")).name
    manifest.pop("nuisance_audit", None)
    manifest.pop("overlap_vs_primesense_v2", None)
    manifest["image_file_checksums"] = "images.sha256"
    manifest["privacy_masks"] = {
        "n_images": len(plan),
        "n_records": reported["records.jsonl"],
        "changed_rows_by_index": reported,
        "method": "Opaque background rectangles applied to decoded RGB. Lossless PNG preserves every pixel outside the rectangles.",
        "image_hashes": "For masked files, the row image_sha256 is the released RGB digest. Unchanged rows retain the source pixel digests. images.sha256 covers all released image files.",
        "evaluation": "The spatial annotations and row order are preserved. Historical benchmarks and statistical audits were measured on the original pixels.",
    }
    files["manifest.json"] = _json(manifest)
    files["images.sha256"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
        if PurePosixPath(name).suffix.lower() in (".jpg", ".png", ".jpeg")
    ).encode()
    stale = {s.encode() for s in (*plan, *old_hashes)}
    for name, raw in files.items():
        if name.endswith((".json", ".jsonl", ".html", ".sha256")) and any(s in raw for s in stale):
            raise ValueError("A public index still references an unmasked frame")
    return files


def package_public_bop(source: Path, destination: Path) -> None:
    """Write the reviewed public BOP training or validation archive."""
    with source.open("rb") as raw:
        root = _AUDITED_INPUTS.get(_source_fingerprint(raw))
        if root is None:
            raise ValueError("The input BOP archive has not been reviewed for public release")
        raw.seek(0)
        with tarfile.open(fileobj=raw, mode="r:gz") as tar:
            files = _public_members(tar, root) if root in _INDICES else _masked_members(tar, root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        tmp_path = Path(staging) / "release.tar.gz"
        with (
            tmp_path.open("wb") as tmp,
            gzip.GzipFile(filename="", mode="wb", fileobj=tmp, mtime=0) as compressed,
            tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as tar,
        ):
            for name, content in sorted(files.items()):
                member = tarfile.TarInfo(str(PurePosixPath(root) / name))
                member.size = len(content)
                tar.addfile(member, io.BytesIO(content))
        tmp_path.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package_public_bop(args.source, args.destination)
