"""Check a targeted control-state repair on real Android views with a frozen baseline."""

import argparse
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import sys

from research.acl.scripts.recovery_probe import Probe, REPOSITORY
from auto_explore.core import fingerprints
from collect.grounding_dataset import file_hash, write_json

LOG = logging.getLogger(__name__)


def evaluate(probe, baseline_root):
    probe.assert_owned()
    plan_path = REPOSITORY / "research/acl/stateful_probe_v2.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    baseline_source = baseline_root / "frozen_code/fingerprints.py"
    baseline_provenance = json.loads((baseline_root / "provenance.json").read_text(encoding="utf-8"))
    if file_hash(baseline_source) != baseline_provenance["source_sha256"]["fingerprints.py"]:
        raise ValueError("Frozen baseline differs from the completed original probe")
    spec = importlib.util.spec_from_file_location("frozen_parent_verifier", baseline_source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    destination = probe.root / "probe_v2"
    if destination.exists():
        raise FileExistsError("Never overwrite control-state probe results")
    destination.mkdir()
    frozen = destination / "frozen_code"
    frozen.mkdir()
    shutil.copyfile(REPOSITORY / "auto_explore/src/auto_explore/core/fingerprints.py", frozen / "fingerprints.py")
    shutil.copyfile(Path(__file__), frozen / "stateful_probe.py")
    probe.adb("install", "-r", str(probe.build_root / "fixture.apk"))
    write_json(destination / "provenance.json", {"plan": plan, "plan_sha256": file_hash(plan_path),
        "before_source_sha256": file_hash(baseline_source),
        "after_source_sha256": file_hash(REPOSITORY / "auto_explore/src/auto_explore/core/fingerprints.py"),
        "driver_sha256": file_hash(Path(__file__)),
        "fixture_build": json.loads((probe.build_root / "provenance.json").read_text(encoding="utf-8"))})
    rows = []
    with (destination / "pairs.jsonl").open("x", encoding="utf-8") as stream:
        for variant in plan["content_variants"]:
            parent, image, truth = probe.snapshot("exact", variant, destination / f"variant_{variant}/parent")
            _, structure, dhash = fingerprints.compute_fingerprints(parent, str(image), concurrent_mode=False)
            for condition in plan["conditions"]:
                hierarchy, candidate, oracle = probe.snapshot(condition, variant, destination / f"variant_{variant}/{condition}")
                equal = truth == oracle
                if equal != (condition in plan["positive_conditions"]):
                    raise ValueError("Actual Android controls disagree with registered condition")
                row = {"variant": variant, "condition": condition, "oracle_equal": equal}
                for name, verifier in [("before_control_guard", baseline), ("after_control_guard", fingerprints)]:
                    row[name] = verifier._relaxed_verify(parent, structure, dhash, hierarchy, str(candidate), concurrent_mode=False)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                rows.append(row)
                LOG.info("Completed control regression pair %d/30", len(rows))
    summary = {"status": "completed", "pairs": len(rows), "positive_pairs": sum(row["oracle_equal"] for row in rows),
               "negative_pairs": sum(not row["oracle_equal"] for row in rows), "verifiers": {}}
    for name in plan["verifiers"]:
        summary["verifiers"][name] = {"false_accepts": sum(row[name] and not row["oracle_equal"] for row in rows),
            "false_rejects": sum(not row[name] and row["oracle_equal"] for row in rows),
            "condition_accepts": {condition: sum(row[name] for row in rows if row["condition"] == condition)
                                  for condition in plan["conditions"]}}
    write_json(destination / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "evaluate"])
    for name in ["sdk", "output", "baseline-root", "signing-key"]:
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    probe = Probe(args)
    probe.source = REPOSITORY / "research/acl/stateful_fixture"
    if args.action == "build":
        probe.build_root.mkdir(parents=True, exist_ok=True)
        key = probe.build_root / "local-fixture.jks"
        if not key.exists():
            shutil.copyfile(args.signing_key, key)
        probe.build()
    else:
        evaluate(probe, Path(args.baseline_root).resolve())


if __name__ == "__main__":
    main()
