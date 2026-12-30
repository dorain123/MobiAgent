"""Prepare a volume-matched grounding reference from pinned OS-Genesis data."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
from pathlib import Path, PurePosixPath
import random
import re
import struct
import sys
import time
import zipfile
import zlib

from PIL import Image

from collect.grounding_dataset import file_hash, screenshot_hash, write_json

LOG = logging.getLogger(__name__)
DATASET = "OS-Copilot/OS-Genesis-mobile-data"
REVISION = "872b66a76210a43fca7c15c2b160c31829e9dc52"
ANNOTATIONS = "os_genesis_ac_training_data.jsonl"
ARCHIVE = "os_genesis_mobile_screenshots.zip"


def click_candidate(record, line_number):
    """Use the published low-level thought, excluding action JSON from the input."""
    conversations = record.get("conversations", [])
    answers = [item["value"] for item in conversations if item.get("from") == "gpt"]
    if len(answers) != 1:
        return None, "ambiguous_answer"
    match = re.fullmatch(r"\s*Low-level thought:\s*(.*?)\s*action:\s*(\{.*\})\s*",
                         answers[0], flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None, "unsupported_answer_format"
    try:
        action = json.loads(match.group(2))
    except json.JSONDecodeError:
        return None, "invalid_action_json"
    if action.get("action_type") != "click":
        return None, "non_click"
    point = [action.get("x"), action.get("y")]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in point):
        return None, "invalid_coordinates"
    instruction = match.group(1).strip()
    if not instruction:
        return None, "empty_instruction"
    if not isinstance(record.get("image"), str):
        return None, "missing_image"
    return {"source_line": line_number, "source_id": str(record.get("id", "")),
            "image_name": PurePosixPath(record["image"].replace("\\", "/")).name,
            "instruction": instruction, "point_pixels": point}, None


def read_member(stream, entry):
    """Read one ZIP member by range; validate length and CRC before using it."""
    stream.seek(entry["header_offset"])
    header = stream.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    flags, compression = struct.unpack_from("<HH", header, 6)
    if flags & 1 or compression != entry["compression"] or compression not in (0, 8):
        raise ValueError("Unsupported ZIP member encoding")
    name_length, extra_length = struct.unpack_from("<HH", header, 26)
    name = stream.read(name_length).decode("utf-8" if flags & 0x800 else "cp437")
    if name != entry["filename"]:
        raise ValueError("ZIP index points to a different member")
    stream.seek(entry["header_offset"] + 30 + name_length + extra_length)
    compressed = stream.read(entry["compressed_size"])
    if len(compressed) != entry["compressed_size"]:
        raise ValueError("Truncated ZIP member")
    content = compressed if compression == 0 else zlib.decompress(compressed, -15)
    if len(content) != entry["size"] or zlib.crc32(content) != entry["crc32"]:
        raise ValueError("ZIP member checksum differs")
    return content


def convert_candidate(candidate, image_path, excluded):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    digest = screenshot_hash(image)
    if digest in excluded:
        return None, "excluded_evaluation_screenshot"
    if not all(0 <= value < bound for value, bound in zip(candidate["point_pixels"], image.size)):
        return None, "click_outside_image"
    return {"id": f"osgenesis-ac-line-{candidate['source_line']}",
            "image": str(image_path.resolve()), "image_sha256": digest,
            "instruction": candidate["instruction"], "point_pixels": candidate["point_pixels"],
            "point": [round(v / size * 1000) for v, size in zip(candidate["point_pixels"], image.size)],
            "image_size": [width, height], "source_dataset": DATASET, "source_revision": REVISION,
            "source_line": candidate["source_line"], "source_id": candidate["source_id"],
            "label_source": "published_synthetic_click", "instruction_origin": "published_low_level_thought",
            "semantic_completion": "unverified"}, None


def prepare(args):
    from aiohttp import ClientError, ClientTimeout
    import fsspec
    from huggingface_hub import HfApi, hf_hub_download

    output, assets = Path(args.output), Path(args.assets)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh baseline output directory")
    info = HfApi().dataset_info(DATASET, revision=REVISION, files_metadata=True)
    metadata = {entry.rfilename: entry for entry in info.siblings}
    cache = str(assets / "hub")
    annotation = Path(hf_hub_download(DATASET, ANNOTATIONS, repo_type="dataset", revision=REVISION, cache_dir=cache))
    expected_hash = metadata[ANNOTATIONS].lfs.sha256
    if file_hash(annotation) != expected_hash:
        raise ValueError("Annotation checksum differs from pinned official metadata")
    counts, candidates = Counter(), []
    for number, line in enumerate(annotation.read_text(encoding="utf-8").splitlines(), 1):
        counts["source_records"] += 1
        candidate, reason = click_candidate(json.loads(line), number)
        if reason:
            counts[reason] += 1
        else:
            candidates.append(candidate)
    random.Random(args.seed).shuffle(candidates)
    excluded = set()
    for path in args.exclude:
        excluded.update(row["image_sha256"] for row in json.loads(Path(path).read_text(encoding="utf-8")))
    archive_metadata = metadata[ARCHIVE]
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{ARCHIVE}"
    filesystem = fsspec.filesystem("http", client_kwargs={"timeout": ClientTimeout(total=90, connect=30, sock_read=45)})
    index_path = assets / "osgenesis_zip_index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if (index["revision"] != REVISION or index["archive_size"] != archive_metadata.size
                or index["archive_sha256"] != archive_metadata.lfs.sha256):
            raise ValueError("Cached ZIP index is for a different source revision")
    else:
        with filesystem.open(url, "rb", block_size=65536, cache_type="none", size=archive_metadata.size) as stream:
            with zipfile.ZipFile(stream) as archive:
                entries = [{"filename": x.filename, "size": x.file_size, "compressed_size": x.compress_size,
                            "header_offset": x.header_offset, "crc32": x.CRC, "compression": x.compress_type}
                           for x in archive.infolist()]
        index = {"revision": REVISION, "archive_size": archive_metadata.size,
                 "archive_sha256": archive_metadata.lfs.sha256, "entries": entries}
        write_json(index_path, index)
    members = {}
    for entry in index["entries"]:
        if "__MACOSX" in entry["filename"] or not entry["filename"].lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        name = PurePosixPath(entry["filename"]).name
        if name in members:
            raise ValueError("Ambiguous image basenames in public archive")
        members[name] = entry
    images = assets / "osgenesis_images"
    images.mkdir(parents=True, exist_ok=True)

    def download(candidate):
        name = candidate["image_name"]
        entry = members.get(name)
        if entry is None:
            return None
        path = images / name
        if path.exists():
            content = path.read_bytes()
            if len(content) != entry["size"] or zlib.crc32(content) != entry["crc32"]:
                raise ValueError("Cached public image checksum differs")
        else:
            for attempt in range(3):
                try:
                    with filesystem.open(url, "rb", block_size=65536, cache_type="none", size=archive_metadata.size) as stream:
                        content = read_member(stream, entry)
                    break
                except (OSError, TimeoutError, ClientError) as error:
                    LOG.warning("Public image download attempt %d failed (%s)", attempt + 1, type(error).__name__)
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            pending = path.with_suffix(path.suffix + ".partial")
            pending.write_bytes(content)
            pending.replace(path)
        return path

    rows, seen = [], set()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for start in range(0, len(candidates), 32):
            batch = candidates[start:start + 32]
            # Different labels may use one image; only one worker may publish its cache entry.
            unique = {candidate["image_name"]: candidate for candidate in batch}
            by_name = dict(zip(unique, executor.map(download, unique.values())))
            downloaded = [by_name[candidate["image_name"]] for candidate in batch]
            counts["fetched_or_verified_candidates"] += len(batch)
            for candidate, path in zip(batch, downloaded):
                if len(rows) == args.count:
                    break
                if path is None:
                    counts["missing_archive_member"] += 1
                    continue
                row, reason = convert_candidate(candidate, path, excluded)
                if reason:
                    counts[reason] += 1
                    continue
                key = row["image_sha256"], row["instruction"], tuple(row["point_pixels"])
                if key in seen:
                    counts["duplicate_supervision"] += 1
                    continue
                seen.add(key)
                rows.append(row)
            LOG.info("Prepared %d/%d matched-reference examples", len(rows), args.count)
            if len(rows) == args.count:
                break
    if len(rows) != args.count:
        raise ValueError("Public source cannot supply the registered example count")
    write_json(output / "train.json", rows)
    write_json(output / "manifest.json", {
        "dataset": DATASET, "revision": REVISION, "annotation_sha256": expected_hash,
        "archive_sha256_declared_by_provider": archive_metadata.lfs.sha256,
        "archive_integrity_check": "sparse HTTP ranges; per-member CRC32 and decoded image SHA256; full archive not hashed",
        "dataset_card_license": "mit", "sampling_seed": args.seed, "examples": len(rows),
        "unique_screenshots": len({row["image_sha256"] for row in rows}), "counts": dict(counts),
        "train_sha256": file_hash(output / "train.json"),
        "excluded_manifests": [{"sha256": file_hash(path), "path": str(path)} for path in args.exclude],
        "limitations": ["Grounding-only conversion, not a reproduction of the OS-Genesis agent policy.",
                        "Supervision-volume matched; collection cost, application and language distributions are not matched.",
                        "Published low-level thoughts and clicks have not been independently human-validated."],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.count <= 0 or args.workers <= 0:
        parser.error("count and workers must be positive")
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    prepare(args)


if __name__ == "__main__":
    main()
