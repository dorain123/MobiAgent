"""Collect complete queued studies into auditable evidence; never declare submission readiness."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from collect.audit_training_health import audit_training
from collect.grounding_dataset import file_hash, write_json
from collect.run_grounding_study import read_json
from collect.summarize_grounding_study import summarize_human_reference, summarize_matrix, summarize_negative_control, write_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--negative-control", required=True)
    parser.add_argument("--human-reference", required=True)
    parser.add_argument("--evidence", default="research/acl/evidence")
    parser.add_argument("--public-output", required=True)
    parser.add_argument("--state", required=True)
    args = parser.parse_args()
    state_path = Path(args.state)
    if state_path.exists():
        raise FileExistsError("Inspect an existing evidence queue before starting another")
    names = ["grounding_dataset", "grounding_experiment", "run_grounding_study", "run_grounding_matrix",
             "summarize_grounding_study", "audit_training_health", "export_public_grounding_points", "score_released_points"]
    code = {name: file_hash(Path("collect") / f"{name}.py") for name in names}
    state = {"status": "waiting_for_complete_studies", "driver_sha256": file_hash(__file__),
             "analysis_code_sha256": code, "submission_ready": False}
    write_json(state_path, state)
    roots = {"matrix_v2": Path(args.matrix), "negative_control_v3": Path(args.negative_control),
             "human_reference_v4": Path(args.human_reference)}
    try:
        deadline = time.monotonic() + 24 * 60 * 60
        while time.monotonic() < deadline:
            statuses = {}
            for name, root in roots.items():
                path = root / ("matrix_state.json" if name == "matrix_v2" else "study_state.json")
                statuses[name] = read_json(path)["status"] if path.exists() else "not_started"
                if statuses[name] not in {"completed", "running", "not_started"}:
                    raise RuntimeError("A registered study did not complete; partial evidence is retained")
            for name in ["negative_control_queue.json", "human_reference_queue.json"]:
                path = Path(args.state).parent / name
                if path.exists() and read_json(path)["status"] == "failed_or_interrupted":
                    raise RuntimeError("A registered GPU queue failed or was interrupted")
            state["studies"] = statuses
            write_json(state_path, state)
            if all(value == "completed" for value in statuses.values()):
                break
            time.sleep(30)
        else:
            raise TimeoutError("Evidence queue exceeded its fixed waiting limit")
        if any(file_hash(Path("collect") / f"{name}.py") != digest for name, digest in code.items()):
            raise ValueError("Analysis source changed while waiting; inspect before starting a new evidence version")
        import torch

        torch.set_num_threads(2)
        health_path = Path(args.evidence) / "queued_training_health_v1.json"
        if health_path.exists() or any((Path(args.evidence) / name).exists() for name in roots):
            raise FileExistsError("Preserve existing evidence versions before collecting new results")
        matrix_state = read_json(roots["matrix_v2"] / "matrix_state.json")
        health = {}
        for name, cell in matrix_state["cells"].items():
            if "train" in cell:
                checked = audit_training(cell["train"], 128, 512)
                if checked["adapter_sha256"] != cell["adapter_sha256"]:
                    raise ValueError("Saved matrix adapter changed after generation")
                health[f"matrix/{name}"] = checked
        for name in ["negative_control_v3", "human_reference_v4"]:
            plan = read_json(roots[name] / "registered_plan.json")
            for seed in plan["seeds"]:
                health[f"{name}/seed_{seed}"] = audit_training(roots[name] / f"seed_{seed}/train", 128, 512)
        write_json(health_path, {"training": health, "analysis_code_sha256": code})
        reports = {"matrix_v2": summarize_matrix(roots["matrix_v2"]),
            "negative_control_v3": summarize_negative_control(roots["negative_control_v3"], roots["matrix_v2"]),
            "human_reference_v4": summarize_human_reference(roots["human_reference_v4"], roots["matrix_v2"])}
        for name, report in reports.items():
            output = Path(args.evidence) / name
            if output.exists() and any(output.iterdir()):
                raise FileExistsError("A result summary already exists; preserve it rather than overwrite")
            write_json(output / "results.json", report)
            write_tables(report, output)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
        for name, root in roots.items():
            release = Path(args.public_output) / name
            flag = "--matrix" if name == "matrix_v2" else "--additional-study"
            subprocess.run([sys.executable, "-m", "collect.export_public_grounding_points", flag, str(root), "--output", str(release)],
                           env=environment, check=True)
            subprocess.run([sys.executable, "-m", "collect.score_released_points", "--release", str(release),
                            "--output", str(Path(args.evidence) / f"public_metric_recomputation_{name}.json")], env=environment, check=True)
        state.update({"status": "completed_evidence_requires_scientific_review", "complete_training_models_audited": len(health),
                      "submission_ready": False})
        write_json(state_path, state)
        print("Complete evidence collected; paper interpretation and final integrity review still required", flush=True)
    except (Exception, KeyboardInterrupt):
        state["status"] = "failed_or_interrupted"
        write_json(state_path, state)
        raise


if __name__ == "__main__":
    main()
