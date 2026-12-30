"""Compare decoded screenshot hashes across explicitly supplied Python environments."""

import argparse
import json
from pathlib import Path
import subprocess

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_study import read_json


PROBE = """
import hashlib, json, sys
from PIL import Image, features, __version__
rows = json.loads(sys.stdin.read())
result = {"pillow": __version__, "jpeg": features.version("jpg"),
          "libjpeg_turbo": features.version_feature("libjpeg_turbo") if features.check_feature("libjpeg_turbo") else None,
          "cohorts": {}}
for name, row in rows.items():
    with Image.open(row["image"]) as source:
        image = source.convert("RGB")
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    result["cohorts"][name] = {"decoded_sha256": digest, "matches_frozen": digest == row["image_sha256"]}
print(json.dumps(result))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--python", action="append", required=True, help="public_label=python_executable")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Keep decoder audits versioned")
    root = Path(args.matrix)
    names = ["train_target", "train_osgenesis", "eval_internal", "eval_mobile", "eval_desktop", "eval_web"]
    rows = {name: read_json(root / f"{name}.json")[0] for name in names}
    report = {"scope": "First ordered screenshot in each of six fixed cohorts; this comparison does not count all decoder discrepancies",
        "script_sha256": file_hash(__file__),
        "method": "Same source files, RGB conversion, sha256(str(image.size).encode() + image.tobytes()) in isolated Python processes",
        "sources": {name: {"cohort_sha256": file_hash(root / f"{name}.json"),
                           "source_image_file_sha256": file_hash(row["image"]), "frozen_decoded_sha256": row["image_sha256"]}
                    for name, row in rows.items()}, "environments": {},
        "interpretation": "Decoded-pixel identity depends on the image decoding implementation. Different hashes here do not demonstrate a source-file change. No training or evaluation records are modified."}
    for entry in args.python:
        label, executable = entry.split("=", 1)
        if label in report["environments"]:
            raise ValueError("Duplicate environment label")
        completed = subprocess.run([executable, "-c", PROBE], input=json.dumps(rows), text=True,
            encoding="utf-8", capture_output=True, check=True)
        report["environments"][label] = json.loads(completed.stdout)
    write_json(output, report)
    print("Recorded decoder identities and frozen-hash agreement; original experiments unchanged")


if __name__ == "__main__":
    main()
