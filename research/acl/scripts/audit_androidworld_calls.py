"""Replay local collector response adapters and count distinct model responses."""

import argparse
from collections import Counter, defaultdict
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from auto_explore.adapters.device import robust_json_loads
from auto_explore.core.decider import sanitize_decider_response
from auto_explore.core.explorer import _parse_explorer_response_content
from collect.androidworld_native_grounder import native_grounder_point, semantic_click_target
from collect.androidworld_point_adapter import POINT_CONTRACT, canonicalize_point_action
from collect.grounding_dataset import file_hash, screenshot_hash


def response_object(raw):
    return SimpleNamespace(grounding=raw.get("grounding"), choices=[SimpleNamespace(
        message=SimpleNamespace(content=raw["choices"][0]["message"]["content"]))])


def rejected_click_shape(body):
    """Describe the original answer only. A two-item box has no implied coordinate space."""
    if isinstance(body, dict) and body.get("action") in ("click", "click_input"):
        parameters = body.get("parameters")
        if isinstance(parameters, dict):
            if "bbox" not in parameters:
                return "missing_bbox"
            value = parameters["bbox"]
            if isinstance(value, list) and len(value) == 2:
                return "two_item_bbox"
    return "other"


def audit(episodes, teacher):
    completed = json.loads((episodes / "completed.json").read_text(encoding="utf-8"))
    progress = json.loads((episodes / "progress.json").read_text(encoding="utf-8"))
    if completed["attempts"] != progress["attempted"] or completed["status"] != "all_planned_attempts_terminal":
        raise ValueError("Collection attempts are not all terminal")
    counts, roles, adapters, ids = Counter(), defaultdict(Counter), Counter(), set()
    failures = []
    for path in sorted(episodes.glob("episode_*/calls/model_call_*.json")):
        call = json.loads(path.read_text(encoding="utf-8"))
        role = call["role"]
        counts["client_call_records"] += 1
        roles[role]["client_status_" + call["status"]] += 1
        if not call.get("server_request_id"):
            roles[role]["without_recorded_model_response"] += 1
            continue
        response_id = call["server_request_id"]
        if response_id in ids:
            raise ValueError("One model response is counted more than once")
        ids.add(response_id)
        index = int(response_id.rsplit("-", 1)[-1])
        result = json.loads((teacher / f"request_{index:06d}.response.json").read_text(encoding="utf-8"))
        raw = result["response"]
        if raw["id"] != response_id:
            raise ValueError("Server response ID mismatch")
        roles[role]["received_model_response"] += 1
        roles[role]["generation_seconds"] += result["elapsed_seconds"]
        roles[role]["output_tokens"] += raw["usage"]["completion_tokens"]
        roles[role]["finish_" + raw["choices"][0]["finish_reason"]] += 1
        text = raw["choices"][0]["message"]["content"]
        if role == "grounder":
            try:
                native_grounder_point(response_object(raw))
            except (ValueError, TypeError, KeyError):
                roles[role]["native_pixel_point_rejected"] += 1
            else:
                roles[role]["native_pixel_point_parsed"] += 1
            continue
        if role == "decider" and call.get("coordinate_contract") == POINT_CONTRACT:
            state = call.get("point_adapter_status", "missing")
            adapters[state] += 1
            if state != "accepted":
                continue
            normalized_path = path.parent / "normalized" / path.name
            if file_hash(normalized_path) != call["normalized_response_sha256"]:
                raise ValueError("Normalized response changed")
            body = robust_json_loads(text)
            if call.get("native_grounder") and body.get("action") in {"click", "click_input"}:
                target = semantic_click_target(body)
                child_path = path.parent / f"model_call_{call['grounder_call_index']:03d}.json"
                child = json.loads(child_path.read_text(encoding="utf-8"))
                if child["parent_call_index"] != call["call_index"] or child["server_request_id"] != call["grounder_server_request_id"]:
                    raise ValueError("Grounder parent-child binding mismatch")
                child_index = int(child["server_request_id"].rsplit("-", 1)[-1])
                child_result = json.loads((teacher / f"request_{child_index:06d}.response.json").read_text(encoding="utf-8"))["response"]
                request = json.loads((teacher / f"request_{child_index:06d}.json").read_text(encoding="utf-8"))
                if request["grounding"]["instruction"] != target:
                    raise ValueError("Grounder target changed after Decider output")
                point, _ = native_grounder_point(response_object(child_result))
                frame = path.parent / call["grounder_frame_file"]
                if file_hash(frame) != call["grounder_frame_sha256"]:
                    raise ValueError("Grounder frame changed")
                with Image.open(frame) as image:
                    digest = screenshot_hash(image.convert("RGB"))
                if digest != child_result["grounding"]["source_image_sha256"]:
                    raise ValueError("Client and server Grounder pixels differ")
                parameters = {key: value for key, value in body["parameters"].items()
                              if key not in {"point", "coordinate", "bbox", "bbox_2d"}}
                parameters["point"] = point
                body = {**body, "parameters": parameters}
            hierarchy = ""
            if call.get("point_hierarchy_file"):
                xml_path = path.parent / call["point_hierarchy_file"]
                if file_hash(xml_path) != call["point_hierarchy_sha256"]:
                    raise ValueError("Point hierarchy changed")
                hierarchy = xml_path.read_bytes().decode("utf-8")
            replayed, _ = canonicalize_point_action(body, hierarchy, call["point_adapter_image_size"])
            normalized = json.loads(normalized_path.read_text(encoding="utf-8"))
            if replayed != normalized:
                raise ValueError("Point normalization is not reproducible")
            sanitize_decider_response(normalized)
            adapters["accepted_normalization_replayed"] += 1
            continue
        body = None
        try:
            if role == "decider":
                body = robust_json_loads(text)
                sanitize_decider_response(body)
            else:
                _parse_explorer_response_content(text, finish_reason=raw["choices"][0]["finish_reason"], attempt=1)
        except (ValueError, TypeError, KeyError, RuntimeError) as error:
            roles[role]["legacy_parser_rejected"] += 1
            if role == "decider":
                roles[role]["rejected_" + rejected_click_shape(body)] += 1
            failures.append({"episode": path.parents[1].name, "call": call["call_index"], "error_type": type(error).__name__})
        else:
            roles[role]["legacy_parser_accepted"] += 1
    counts["distinct_model_responses"] = len(ids)
    return {"counts": dict(counts), "roles": {key: dict(value) for key, value in roles.items()},
            "point_adapters": dict(adapters), "legacy_schema_failures": failures,
            "limits": ["Schema and adapter replay are not semantic or benchmark accuracy scores.",
                       "Client failures can include an adapter rejection after a successful model response.",
                       "Use per-server generation seconds; parent client elapsed time can include a nested Grounder call."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    logging.disable(logging.CRITICAL)
    report = audit(args.episodes, args.teacher)
    report["auditor_sha256"] = file_hash(__file__)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ["counts", "roles", "point_adapters"]}))
