"""Wait for the registered GPU queue, verify the human cohort, and run all seeds."""

import argparse
import logging
from pathlib import Path
import sys
import time

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_study import read_json, run
from collect.summarize_grounding_study import verified_study_metadata


def verify_human_cohort(plan_path):
    plan = read_json(plan_path)
    if plan["study_type"] != "exploratory_human_demonstration_reference" or plan["reuse_completed_pilot_seed_42"]:
        raise ValueError("Human reference must train fresh models under its own protocol")
    path = Path(plan["train_manifest"])
    manifest = read_json(path.parent / "manifest.json")
    if (manifest["status"] != "completed" or manifest["plan_sha256"] != file_hash(plan_path)
            or manifest["train_sha256"] != file_hash(path)):
        raise ValueError("Prepared human supervision does not match its registered source")
    rows = read_json(path)
    if len(rows) != plan["training_examples"] or len({row["image_sha256"] for row in rows}) != len(rows):
        raise ValueError("Human cohort must have exactly the registered number of unique screenshots")
    if any(row["instruction_origin"] != "published_human_step_instruction"
           or row["label_source"] != "published_human_click" for row in rows):
        raise ValueError("Human reference contains another label origin")
    excluded = {row["image_sha256"] for name in plan["human_source"]["exclude_manifests"] for row in read_json(name)}
    if excluded & {row["image_sha256"] for row in rows}:
        raise ValueError("Human reference overlaps an evaluation screenshot")
    return plan, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "runtime", "output", "after-study"]:
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--plan", default="research/acl/experiments_v4.json")
    parser.add_argument("--pilot-root", default="auto_explore/results/local_training")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != repository:
        raise ValueError("Run the registered workflow from the source root")
    queue_path = Path(args.output).parent / "human_reference_queue.json"
    if queue_path.exists():
        raise FileExistsError("Inspect the existing human-reference queue before starting another")
    queue = {"status": "waiting_for_negative_control", "plan_sha256": file_hash(args.plan),
             "driver_sha256": file_hash(__file__), "after_study": str(args.after_study), "output": str(args.output)}
    write_json(queue_path, queue)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    try:
        deadline = time.monotonic() + 24 * 60 * 60
        while time.monotonic() < deadline:
            state_path = Path(args.after_study) / "study_state.json"
            if state_path.exists():
                state = read_json(state_path)
                if state["status"] == "completed":
                    state, preceding_plan, _ = verified_study_metadata(args.after_study)
                    if preceding_plan["study_type"] != "exploratory_fixed_permutation_negative_control":
                        raise ValueError("This reference was queued after the fixed negative-control study")
                    break
                if state["status"] != "running":
                    raise RuntimeError("Preceding GPU study failed or was interrupted")
            preceding_queue = Path(args.after_study).parent / "negative_control_queue.json"
            if preceding_queue.exists() and read_json(preceding_queue)["status"] == "failed_or_interrupted":
                raise RuntimeError("Preceding GPU queue failed or was interrupted")
            time.sleep(30)
        else:
            raise TimeoutError("Preceding GPU queue exceeded the human-reference deadline")
        if file_hash(args.plan) != queue["plan_sha256"]:
            raise ValueError("Human-reference protocol changed while waiting")
        plan, manifest = verify_human_cohort(args.plan)
        for name, digest in plan["trainer_sha256"].items():
            if file_hash(repository / "collect" / name) != digest or state["code_sha256"][name] != digest:
                raise ValueError("Reference and preceding trainer sources differ")
        snapshot = read_json(repository / "research/acl/model_snapshot.json")
        for name, digest in snapshot["files_sha256"].items():
            if file_hash(Path(args.model) / name) != digest:
                raise ValueError("Human-reference base weights differ from the fixed model")
        queue.update({"status": "running", "train_sha256": manifest["train_sha256"]})
        write_json(queue_path, queue)
        run(args)
        queue["status"] = "completed"
        write_json(queue_path, queue)
    except (Exception, KeyboardInterrupt):
        queue["status"] = "failed_or_interrupted"
        write_json(queue_path, queue)
        raise


if __name__ == "__main__":
    main()
