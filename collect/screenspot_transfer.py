"""Export complete pinned ScreenSpot-v2 desktop/web transfer endpoints."""

import argparse
import json
from pathlib import Path
import random
import zipfile

from PIL import Image

from collect.grounding_dataset import file_hash, screenshot_hash, write_json, xywh_box

REVISION = "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c"


def prepare(args):
    from huggingface_hub import HfApi, hf_hub_download

    source, output = Path(args.source), Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh benchmark output directory")
    metadata = {item.rfilename: item for item in HfApi().dataset_info(
        "os-copilot/ScreenSpot-v2", revision=REVISION, files_metadata=True).siblings}
    archive_path = source / "screenspotv2_image.zip"
    if file_hash(archive_path) != metadata[archive_path.name].lfs.sha256:
        raise ValueError("ScreenSpot image archive differs from pinned provider metadata")
    with zipfile.ZipFile(archive_path) as archive:
        names = {}
        for name in archive.namelist():
            if not name.endswith("/"):
                basename = Path(name).name
                if basename in names:
                    raise ValueError("Ambiguous benchmark image basename")
                names[basename] = name
        for split in ["desktop", "web"]:
            annotation_name = f"screenspot_{split}_v2.json"
            annotation = Path(hf_hub_download("os-copilot/ScreenSpot-v2", annotation_name,
                repo_type="dataset", revision=REVISION, cache_dir=str(output / "provider_cache")))
            rows, items = [], json.loads(annotation.read_text(encoding="utf-8"))
            indices = list(range(len(items)))
            random.Random(42).shuffle(indices)
            for index in indices:
                item = items[index]
                destination = output / split / "images" / item["img_filename"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(names[item["img_filename"]]))
                with Image.open(destination) as raw:
                    image = raw.convert("RGB")
                x, y, w, h = item["bbox"]
                rows.append({"id": f"screenspot-v2-{split}-{index}", "image": str(destination.resolve()),
                    "image_sha256": screenshot_hash(image), "instruction": item["instruction"],
                    "bbox": xywh_box(item["bbox"], *image.size), "source_bbox_xywh": item["bbox"],
                    "bbox_clipped_to_image": x + w > image.width or y + h > image.height,
                    "platform": item["data_source"], "element_type": item["data_type"]})
            write_json(output / split / "test.json", rows)
            write_json(output / split / "manifest.json", {
                "dataset": "os-copilot/ScreenSpot-v2", "revision": REVISION, "split": split,
                "annotation_sha256": file_hash(annotation), "count": len(rows), "all_examples": True,
                "test_sha256": file_hash(output / split / "test.json"),
                "screenshots": len({row["image_sha256"] for row in rows}),
                "clipped_one_pixel_boxes": sum(row["bbox_clipped_to_image"] for row in rows),
                "metric": "point in normalized xywh-derived ground truth box; invalid outputs incorrect",
            })
            print(json.dumps({"split": split, "count": len(rows)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
