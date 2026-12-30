"""Count saved artifacts without interpreting controller stops as task success."""

import argparse
from collections import Counter
import hashlib
import json
import logging
import os
from pathlib import Path
import sys

LOG = logging.getLogger(__name__)


def audit_corpus(input_path):
    root = Path(input_path).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    counters = {key: Counter() for key in [
        "collection_group", "trace_role", "trace_meta_status", "semantic_completion_label",
        "done_label_source", "action_type", "terminal_label",
    ]}
    errors = []
    seen = set()
    traces = duplicates = missing_meta = legacy_success_stops = 0
    def walk_error(error):
        errors.append({"directory": Path(error.filename).relative_to(root).as_posix(),
                       "error_type": type(error).__name__})

    for directory, subdirectories, files in os.walk(root, onerror=walk_error):
        subdirectories[:] = sorted(name for name in subdirectories
                                   if not name.startswith(".") and name not in
                                   {"local_training", "run_logs", "logs", "figures", "__pycache__"})
        if "actions.json" not in files or "react.json" not in files:
            continue
        path = Path(directory)
        relative = path.relative_to(root)
        try:
            action_bytes = (path / "actions.json").read_bytes()
            react_bytes = (path / "react.json").read_bytes()
            payload = json.loads(action_bytes)
            reacts = json.loads(react_bytes)
            if not isinstance(payload, dict) or not isinstance(payload.get("actions"), list) or not isinstance(reacts, list):
                raise ValueError("Invalid trace schema")
            meta_path = path / "trace_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            if not isinstance(meta, dict):
                raise ValueError("Invalid trace metadata")
        except (OSError, ValueError, UnicodeError) as exc:
            errors.append({"trace": relative.as_posix(), "error_type": type(exc).__name__})
            continue
        traces += 1
        digest = hashlib.sha256(action_bytes + b"\0" + react_bytes).digest()
        duplicates += digest in seen
        seen.add(digest)
        counters["collection_group"][relative.parts[0] if len(relative.parts) > 1 else "root"] += 1
        if meta.get("derived_from") or payload.get("derived_from") or "postprocess" in relative.parts:
            role = "derived"
        elif "partial_paths" in relative.parts:
            role = "partial"
        elif "steps" in relative.parts:
            role = "step"
        elif "paths" in relative.parts:
            role = "path_leaf"
        else:
            role = "other"
        counters["trace_role"][role] += 1
        counters["trace_meta_status"][str(meta.get("status", "missing"))] += 1
        counters["semantic_completion_label"][str(meta.get("semantic_completion", "missing"))] += 1
        counters["done_label_source"][str(meta.get("done_label_source", "missing"))] += 1
        missing_meta += not meta_path.exists()
        actions = [item for item in payload["actions"] if isinstance(item, dict)]
        for action in actions:
            counters["action_type"][str(action.get("type", "missing"))] += 1
        terminal = actions[-1] if actions else {}
        label = str(terminal.get("status", "missing")) if terminal.get("type") == "done" else "no_done"
        counters["terminal_label"][label] += 1
        if payload.get("task_type") == "auto_search" and label == "success" and not meta_path.exists():
            legacy_success_stops += 1
        if traces % 5000 == 0:
            LOG.info("Audited %d traces", traces)
    return {
        "status": "completed_with_errors" if errors else "completed",
        "measurement_scope": "Artifact accounting; labels are not independently verified task outcomes",
        "trace_count": traces, "exact_duplicate_action_react_files": duplicates,
        "traces_without_trace_meta": missing_meta,
        "legacy_autosearch_success_stops_without_trace_meta": legacy_success_stops,
        "counts": {key: dict(sorted(value.items())) for key, value in counters.items()},
        "parse_error_count": len(errors), "errors": errors,
        "limitations": [
            "Collection groups include copies and different experimental arms; do not sum them as a unique corpus.",
            "Exact file duplicates do not identify all renamed, rewritten, prefix or screenshot duplicates.",
            "Semantic completion values are observed metadata labels, not independent proof of success.",
            "Screenshots and action/react alignment are not verified by this inventory.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Use a fresh audit output file")
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    result = audit_corpus(args.input_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("Audited %d traces; parse errors=%d", result["trace_count"], result["parse_error_count"])
    if result["parse_error_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
