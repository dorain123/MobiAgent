"""Bind a prespecified matrix to datasets and verified completed replication files."""

import argparse
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_matrix import check_reuse, validate_cohorts
from collect.run_grounding_study import logical_cohort_hash, read_json


def register(args):
    repository = Path(__file__).resolve().parents[1]
    study = repository / "auto_explore/results/acl_study"
    pilot = repository / "auto_explore/results/local_training"
    replication = study / "replication_v1"
    registration = read_json(repository / "research/acl/experiments_v2.json")
    code = {name: file_hash(repository / "collect" / name)
            for name in ["grounding_dataset.py", "grounding_experiment.py"]}
    if not args.fresh:
        state = read_json(replication / "study_state.json")
        if state["status"] != "completed":
            raise ValueError("Finish the registered replication before scheduling another GPU matrix")
        if code != state["code_sha256"]:
            raise ValueError("Replication and matrix trainers differ")
        legacy_protocol = read_json(pilot / "native_protocol.json")
        if {Path(name).name: value for name, value in legacy_protocol["code_sha256"].items()} != code:
            raise ValueError("Legacy pilot trainer protocol differs")
    training_paths = {
        "target": pilot / "autosearch_native_data/train.json",
        "template": study / "datasets/template_v1/train.json",
        "intent": study / "datasets/intent_v1/train.json",
        "osgenesis": study / "datasets/osgenesis_v1/train.json",
    }
    evaluation_paths = {
        "mobile": pilot / "screenspot_mobile_full/test.json",
        "internal": pilot / "autosearch_native_data/validation.json",
        "desktop": study / "datasets/screenspot_transfer_v1/desktop/test.json",
        "web": study / "datasets/screenspot_transfer_v1/web/test.json",
    }
    if args.cohorts:
        supplied = read_json(args.cohorts)
        training_paths = {key: Path(path).resolve() for key, path in supplied["training"].items()}
        evaluation_paths = {key: Path(path).resolve() for key, path in supplied["evaluation"].items()}
    if set(evaluation_paths) != {"mobile", "internal", "desktop", "web"}:
        raise ValueError("All four registered evaluation endpoints are required")
    def portable_path(path):
        return path.relative_to(repository).as_posix() if path.is_relative_to(repository) else str(path)
    training = {key: read_json(path) for key, path in training_paths.items()}
    evaluation = {key: read_json(path) for key, path in evaluation_paths.items()}
    validate_cohorts(training, evaluation, registration["training_examples_per_condition"])
    hashes = {"train": {key: file_hash(path) for key, path in training_paths.items()},
              "eval": {key: file_hash(path) for key, path in evaluation_paths.items()}}
    plan = {"registration": "research/acl/experiments_v2.json", "trainer_sha256": code,
        "registration_sha256": file_hash(repository / "research/acl/experiments_v2.json"),
        "condition_order": ["target", "intent", "template", "osgenesis"],
        "training": {key: portable_path(path) for key, path in training_paths.items()},
        "evaluation": {key: portable_path(path) for key, path in evaluation_paths.items()},
        "evaluation_counts": {key: len(rows) for key, rows in evaluation.items()},
        "dataset_sha256": hashes, "base_reuse": {}, "target_reuse": {}, "reuse_evidence": {}}
    plan["logical_cohort_sha256"] = {"train": {key: logical_cohort_hash(rows) for key, rows in training.items()},
                                     "eval": {key: logical_cohort_hash(rows) for key, rows in evaluation.items()}}
    published = repository / "research/acl/evidence/study_cohort_hashes.json"
    if published.exists() and plan["logical_cohort_sha256"] != read_json(published)["logical_cohort_sha256"]:
        raise ValueError("Manifest contents differ from the published study cohorts; path relocation alone is allowed")
    model_snapshot = read_json(repository / "research/acl/model_snapshot.json")
    if model_snapshot["repository"] != registration["model_id"] or model_snapshot["revision"] != registration["model_revision"]:
        raise ValueError("Pinned model record differs from the experiment registration")
    plan["model_files_sha256"] = model_snapshot["files_sha256"]
    if len(plan["model_files_sha256"]) != 2:
        raise ValueError("Missing the two independently verified official model shard hashes")
    if args.fresh:
        destination = Path(args.output)
        if destination.exists():
            raise FileExistsError("Never overwrite a frozen matrix plan")
        write_json(destination, plan)
        print(f"Fresh matrix frozen without result reuse; plan SHA256={file_hash(destination)}")
        return

    def bind(split, canonical, generated, adapter):
        adapter_hash = file_hash(adapter / "adapter_model.safetensors") if adapter else None
        evidence = {key: {"path": str(path), "sha256": file_hash(path)} for key, path in [
            ("summary", generated / "summary.json"), ("raw_predictions", generated / "predictions.jsonl"),
            ("predictions", canonical / "predictions.jsonl")]}
        evidence.update({"adapter_sha256": adapter_hash, "trainer_sha256": code})
        check_reuse(canonical, evaluation[split], evidence, {
            "model_id": registration["model_id"], "revision": registration["model_revision"],
            "max_pixels": registration["max_pixels"], "coordinate_space": registration["coordinate_space"],
            "data_sha256": hashes["eval"][split], "adapter": str(adapter) if adapter else None}, adapter_hash)
        plan["reuse_evidence"][str(canonical)] = evidence

    for split, canonical, generated in [
        ("mobile", pilot / "base_native_scored", pilot / "base_native_screenspot"),
        ("internal", pilot / "base_native_internal", pilot / "base_native_internal")]:
        bind(split, canonical, generated, None)
        plan["base_reuse"][split] = str(canonical)
    for seed in registration["seeds"]:
        train = pilot / "autosearch_native_lora" if seed == 42 else replication / f"seed_{seed}/train"
        if seed == 42:
            locations = {"mobile": (pilot / "lora_native_scored", pilot / "lora_native_screenspot"),
                         "internal": (pilot / "lora_native_internal", pilot / "lora_native_internal")}
        else:
            locations = {split: (replication / f"seed_{seed}" / old, replication / f"seed_{seed}" / old)
                         for split, old in [("mobile", "public"), ("internal", "internal")]}
        reuse = {"train": str(train), "adapter_sha256": file_hash(train / "adapter/adapter_model.safetensors"),
                 "predictions": {}}
        for split, (canonical, generated) in locations.items():
            bind(split, canonical, generated, train / "adapter")
            reuse["predictions"][split] = str(canonical)
        plan["target_reuse"][str(seed)] = reuse
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError("Never overwrite a frozen matrix plan")
    write_json(destination, plan)
    print(f"Frozen matrix: 4 conditions x 3 seeds x 4 endpoints; plan SHA256={file_hash(destination)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fresh", action="store_true", help="Train all conditions/seeds from scratch without legacy pilot files")
    parser.add_argument("--cohorts", help="JSON with training/evaluation manifest paths; useful for authorized external asset libraries")
    register(parser.parse_args())


if __name__ == "__main__":
    main()
