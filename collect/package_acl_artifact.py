"""Build a history-free, allowlisted working artifact without private trajectories."""

import argparse
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import subprocess
import zipfile

from collect.run_grounding_study import read_json

REPOSITORY = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {"__pycache__", ".tmp", ".git", ".pytest_cache", "results", "data", "log"}


def source_files():
    files = {}
    for folder, extensions in [
        ("auto_explore/src", {".py"}), ("auto_explore/tests", {".py"}),
        ("auto_explore/prompts", {".md"}), ("auto_explore/comparison", {".py"}),
        ("prompts", {".py", ".md"}), ("random_explore", {".py"}),
        ("collect/tests", {".py"}), ("research/acl/fixture", {".java", ".xml"}),
        ("research/acl/stateful_fixture", {".java", ".xml"}), ("research/acl/baselines", {".py"}),
        ("research/acl/scripts", {".py"}),
    ]:
        for path in (REPOSITORY / folder).rglob("*"):
            relative = path.relative_to(REPOSITORY)
            if path.is_file() and path.suffix in extensions and not EXCLUDED_PARTS.intersection(relative.parts):
                files[relative.as_posix()] = path.read_bytes()
    modules = ["grounding_dataset", "grounding_experiment", "grounding_variants", "osgenesis_grounding",
        "screenspot_transfer", "run_grounding_study", "run_grounding_matrix", "register_grounding_matrix",
        "summarize_grounding_study", "plot_grounding_results", "audit_grounding_tokens", "audit_grounding_overlap",
        "prepare_grounding_annotation", "run_negative_control", "export_public_grounding_points",
        "androidcontrol_grounding", "run_human_reference", "score_released_points", "audit_training_health", "finalize_grounding_evidence",
        "audit_public_instruction_contrasts", "compare_instruction_contrasts", "analyze_grounding_subgroups",
        "audit_grounding_response_validity",
        "prepare_language_fidelity_audit", "summarize_language_fidelity",
        "package_acl_artifact", "construct_sft"]
    explicit = ["LICENSE", ".gitattributes", "utils/__init__.py", "utils/mobile_device.py", "utils/screen_capture.py", "utils/parse_xml.py", "utils/load_md_prompt.py",
        "runner/mobiagent/mobiagent.py", "collect/manual/device.py",
        "runner/mobiagent/config/apps_android.json", "runner/mobiagent/config/apps_harmony.json",
        "auto_explore/configs/simulators.example.json", "auto_explore/eval/legacy_text_system_prompt.md",
        "auto_explore/eval/legacy_text_user_prompt.md", "auto_explore/eval/path_multimodal_system_prompt.md",
        "auto_explore/eval/path_multimodal_user_prompt.md", "research/acl/experiments_v1.json",
        "research/acl/experiments_v2.json", "research/acl/experiments_v3.json", "research/acl/experiments_v4.json",
        "research/acl/model_snapshot.json", "research/acl/negative_control_v3_binding.json",
        "research/acl/recovery_probe_v1.json", "research/acl/stateful_probe_v2.json",
        "research/acl/human_validation_v1.md", "research/acl/RESPONSIBLE_RESEARCH_DRAFT.md", "research/acl/requirements-experiments.txt", "research/acl/requirements-development-observed.txt",
        "research/acl/visual_overlap_v1.json", "research/acl/data_source_clarifications.json", "research/acl/instruction_contrast_v1.json",
        "research/acl/instruction_contrast_paired_v1.json",
        "research/acl/grounding_subgroups_v1.json",
        "research/acl/language_fidelity_v2.json", "research/acl/language_fidelity_v2.md", "research/acl/language_fidelity_v2_binding.json"]
    explicit.extend(f"collect/{name}.py" for name in modules)
    for name in ["run_single.sh", "run_parallel.sh", "run_single.bat", "run_eval.bat", "run_ablation.bat",
                 "run_ablation_experiment.bat", "run_ablation_all.bat", "test_ablation_scripts.py", "test_ablation_scripts.bat"]:
        explicit.append(f"auto_explore/scripts/{name}")
    for name in explicit:
        files[name] = (REPOSITORY / name).read_bytes()
    # Replace repository-specific overview prose; preserve executable source exactly.
    guide = (REPOSITORY / "research/acl/ARTIFACT_README.md").read_bytes()
    for name in ["README.md", "auto_explore/README.md", "auto_explore/eval/README.md", "docs/auto-search.md"]:
        files[name] = guide
    for path in (REPOSITORY / "paper/acl").glob("*"):
        if path.name == "acl.sty":
            continue
        if path.is_file() and path.suffix in {".tex", ".bib", ".sty", ".bst", ".json", ".md"}:
            files[path.relative_to(REPOSITORY).as_posix()] = path.read_bytes()
    for path in (REPOSITORY / "paper/acl/tables").glob("*.tex"):
        files[path.relative_to(REPOSITORY).as_posix()] = path.read_bytes()
    for name in ["paper/acl/generated/matrix_v2b/matrix.pdf", "paper/acl/generated/matrix_v2b/matrix_plot_provenance.json", "paper/acl/main.pdf"]:
        files[name] = (REPOSITORY / name).read_bytes()
    evidence = REPOSITORY / "research/acl/evidence"
    for name in ["token_audit_v1.json", "runtime_versions.json", "study_cohort_hashes.json", "state_probe_replay_v1.json",
                 "visual_overlap_v1b.json", "decoder_consistency_v1.json", "bibliography_sources_v1.json",
                 "public_metric_recomputation_v1.json", "training_health_v1.json", "human_reference_cohort_v1.json", "token_audit_human_v1.json",
                 "language_fidelity_ui_qa_v1.json"]:
        files[f"research/acl/evidence/{name}"] = (evidence / name).read_bytes()
    for pattern in ["public_metric_recomputation_*.json", "public_matrix_recomputation_*.json", "queued_training_health_*.json", "artifact_cold_verification_*.json", "artifact_partition_verification_*.json",
                    "instruction_contrasts_*.json", "instruction_contrast_paired_*.json", "grounding_subgroups_*.json",
                    "bibliography_sources_v2.json", "bibliography_sources_v3.json", "bibliography_sources_v4.json", "artifact_terms_sources_v1.json", "compute_inventory_*.json", "matrix_response_validity_v1.json", "paper_pdf_verification_*.json",
                    "language_benchmark_feasibility_sources_v1.json", "gui_perturbed_source_audit_v1.json", "registered_matrix_contrasts_v1.json",
                    "matrix_v2_completed_v1.json", "negative_control_v3_completed_v1.json", "training_health_negative_control_v1.json", "canonical_report_consistency_*.json", "complete_cohort_overlap_v1.json"]:
        for path in evidence.glob(pattern):
            files[path.relative_to(REPOSITORY).as_posix()] = path.read_bytes()
    for folder in ["replication_v1", "matrix_v2", "negative_control_v3", "human_reference_v4"]:
        for path in (evidence / folder).glob("*"):
            if path.suffix in {".json", ".md", ".tex"}:
                files[path.relative_to(REPOSITORY).as_posix()] = path.read_bytes()
    return files


def identity_markers():
    if not (REPOSITORY / ".git").exists():
        return []
    result = subprocess.run(["git", "remote", "get-url", "origin"], cwd=REPOSITORY,
                            capture_output=True, text=True, check=False)
    match = re.search(r"github\.com[:/]([^/]+)/", result.stdout)
    return [match.group(1).lower()] if match else []


def check_text(name, data, markers):
    text = data.decode("utf-8", errors="replace")
    reasons = []
    if any(marker in text.lower() for marker in markers):
        reasons.append("development_repository_owner")
    if re.search(r"[A-Za-z]:[/\\]Users[/\\][A-Za-z0-9_.-]+[/\\]|/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/", text):
        reasons.append("local_user_home")
    if re.search(r'''["'](?:sk-|hf_)[A-Za-z0-9_-]{20,}["']|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----''', text):
        reasons.append("credential_pattern")
    address_lines = text.splitlines()
    for line in address_lines:
        # A complete pinned requirement is a version, not a network destination.
        if name.startswith("research/acl/requirements-") and name.endswith(".txt") and re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][A-Za-z0-9.+!-]*", line):
            continue
        addresses = re.findall(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", line)
        if any(nonlocal_address(address) for address in addresses):
            reasons.append("literal_nonlocal_network_address_or_version_needs_review")
            break
    return {"file": name, "reasons": reasons} if reasons else None


def nonlocal_address(address):
    try:
        value = ipaddress.ip_address(address)
    except ValueError:
        return False
    return not value.is_loopback and not value.is_unspecified and not any(value in ipaddress.ip_network(net)
            for net in ["192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24"])


def sanitize_test_addresses(files):
    """Only mocked test-fixture addresses are mapped; experiment source is untouched."""
    name = "auto_explore/tests/test_parallel_runner.py"
    original = files[name]
    text = original.decode("utf-8")
    addresses = set(re.findall(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", text))
    selected = []
    for address in sorted(addresses):
        value = ipaddress.ip_address(address)
        if not value.is_loopback and not value.is_unspecified:
            selected.append(address)
    mapping = {address: f"192.0.2.{index + 1}" for index, address in enumerate(selected)}
    text = re.sub(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
                  lambda match: mapping.get(match.group(), match.group()), text)
    files[name] = text.encode("utf-8")
    return {"file": name, "source_sha256": hashlib.sha256(original).hexdigest(),
            "released_sha256": hashlib.sha256(files[name]).hexdigest(), "address_count": len(mapping),
            "rule": "Mocked nonlocal IPv4 fixtures mapped consistently to RFC 5737 TEST-NET-1; no production code/config rewriting"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--submission-candidate", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Never overwrite an artifact version")
    readiness = read_json(REPOSITORY / "research/acl/readiness.json")
    if args.submission_candidate and not readiness["submission_ready"]:
        raise ValueError("Scientific and integrity gates remain open; a working draft cannot be called submission ready")
    files = source_files()
    for source, target in [
        ("auto_explore/results/acl_study/recovery_fixture/probe_v1", "state_probe_results/probe_v1"),
        ("auto_explore/results/acl_study/recovery_controls/probe_v2", "state_probe_results/probe_v2"),
        ("auto_explore/results/acl_study/release_points/replication_v1", "public_predictions/replication_v1"),
        ("auto_explore/results/acl_study/release_points/matrix_v2", "public_predictions/matrix_v2"),
        ("auto_explore/results/acl_study/release_points/negative_control_v3", "public_predictions/negative_control_v3"),
        ("auto_explore/results/acl_study/release_points/human_reference_v4", "public_predictions/human_reference_v4"),
    ]:
        for path in (REPOSITORY / source).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".json", ".jsonl", ".xml", ".png"}:
                files[f"{target}/{path.relative_to(REPOSITORY / source).as_posix()}"] = path.read_bytes()
    test_transformation = sanitize_test_addresses(files)
    markers, issues = identity_markers(), []
    for name, content in files.items():
        if name.endswith((".png", ".pdf")):
            continue
        issue = check_text(name, content, markers)
        if issue:
            issues.append(issue)
    if issues:
        # Report file/reason only; never print a credential or identifying matched value.
        print(json.dumps({"artifact_not_created": True, "review_required": issues}, ensure_ascii=True))
        raise SystemExit(1)
    manifest = {"status": "submission_candidate" if args.submission_candidate else "working_draft_incomplete_research",
        "source_scope": "Allowlisted collector/study source, paper, completed aggregate evidence, owned synthetic Android observations and public benchmark points",
        "excluded": ["Git history", "private legacy screenshots", "private internal predictions", "human rating files", "credentials", "logs", "SDK binaries", "signing keys", "model weights", "confidential peer-review reports", "acl.sty source; obtain the pinned official dependency separately"],
        "documentation_replacements": ["README.md", "auto_explore/README.md", "auto_explore/eval/README.md", "docs/auto-search.md"],
        "test_fixture_transformation": test_transformation,
        "automatic_checks": "Credential, development-owner, local-home and literal-address scans; does not replace manual scientific/privacy review",
        "files_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in sorted(files.items())}}
    files["artifact_manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, content in sorted(files.items()):
            entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, content)
    print(json.dumps({"artifact_created": True, "files": len(files), "bytes": output.stat().st_size,
                      "status": manifest["status"]}))


if __name__ == "__main__":
    main()
