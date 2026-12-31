"""Check prompt literals at the teacher and replay optional navigation guards."""

import argparse
from collections import Counter
import json
from pathlib import Path
from string import Formatter

from auto_explore.core.prompting import EXPLORER_PROMPT_TEMPLATE, PROMPT_ROOT
from collect.androidworld_ui_rules import check_ui_action
from collect.grounding_dataset import file_hash, write_json
from collect.run_androidworld_collection import _EXAMPLES_PREFIX, frozen_explorer_template


def read(path):
    return json.loads(path.read_bytes())


def check_prompt(template, prompt, examples):
    """Check all fixed text in order. Dynamic history is not reconstructed."""
    parts = [""]
    for literal, field, _, _ in Formatter().parse(template):
        parts[-1] += literal
        if field is not None:
            parts.append("")
    if (not prompt.startswith(parts[0].lstrip()) or not prompt.endswith(parts[-1].rstrip())
            or prompt.count(_EXAMPLES_PREFIX.strip()) != int(examples)):
        raise ValueError("Explorer frame or example count differs from manifest")
    offset = 0
    for part in parts:
        literal = part.strip()
        index = prompt.find(literal, offset)
        if index < 0:
            raise ValueError("Explorer prompt lost a fixed template block")
        offset = index + len(literal)


def check_click(folder, row, enabled):
    if not enabled:
        if "ui_rule" in row or row["status"] == "rejected_by_ui_rule":
            raise ValueError("Unplanned UI intervention")
        return "disabled"
    if row["status"] == "failed" and "ui_rule" not in row:
        return "failed_without_check"
    rule = row["ui_rule"]
    xml = folder / "ui_rule.xml"
    if rule["hierarchy_file"] != xml.name or file_hash(xml) != rule["hierarchy_sha256"]:
        raise ValueError("UI evidence changed")
    allowed, reason = check_ui_action(xml.read_bytes().decode("utf-8"), row["action"])
    if (rule["allowed"] is not allowed or reason != rule["reason"]
            or (row["status"] == "rejected_by_ui_rule") == allowed):
        raise ValueError("UI rule result cannot be reproduced")
    return reason


def audit(manifest, episodes, teacher):
    plan = read(manifest)
    template = frozen_explorer_template(plan)
    binding = read(episodes / "input_binding.json")
    default = PROMPT_ROOT / EXPLORER_PROMPT_TEMPLATE
    if template is None:
        if file_hash(default) != binding["source_sha256"]["auto_explore/prompts/" + default.name]:
            raise ValueError("Default Explorer template has changed")
        template = default.read_text(encoding="utf-8").strip()
    config = read(teacher / "configuration.json")
    if (file_hash(manifest) != binding["manifest_sha256"] or config["model_id"] != plan["model"]
            or read(episodes / "completed.json")["attempts"] != len(plan["episodes"])):
        raise ValueError("Batch or teacher mismatch")
    counts, guards, requests = Counter(), Counter(), set()
    for instance in plan["episodes"]:
        folder = episodes / instance["episode_id"]
        receipt = read(folder / "episode.json")
        calls = sorted((folder / "calls").glob("model_call_*.json"))
        actions = sorted((folder / "observed_actions").glob("action_*/action.json"))
        if (receipt["model_calls"] != len(calls) or receipt["observed_action_records"] != len(actions)
                or receipt.get("ui_rules_enabled", False) != plan.get("ui_rules", False)
                or receipt.get("explorer_prompt_sha256") != plan.get("explorer_prompt_sha256")):
            raise ValueError("Episode evidence missing or condition changed")
        for path in calls:
            call = read(path)
            if not call.get("server_request_id"):
                counts["no_response_id"] += 1
                continue
            index = int(call["server_request_id"].rsplit("-", 1)[-1])
            query = read(teacher / f"request_{index:06d}.json")
            response = read(teacher / f"request_{index:06d}.response.json")["response"]
            if (index in requests or query["model"] != plan["model"] or response["model"] != plan["model"]
                    or response["id"] != call["server_request_id"]):
                raise ValueError("Request identity mismatch")
            requests.add(index)
            texts = []
            for message in query["messages"]:
                content = message["content"]
                if isinstance(content, str):
                    texts.append(content)
                else:
                    texts.extend(block["text"] for block in content if block["type"] == "text")
            counts["hidden_goal_string_hits"] += any(instance["hidden_task_goal"] in text for text in texts)
            if call["role"] == "explorer":
                if query["temperature"] != 0.2 or len(texts) != 1:
                    raise ValueError("Unexpected Explorer request")
                check_prompt(template, texts[0], bool(plan.get("collection_examples_text")))
                counts["explorer_prompts_checked"] += 1
            for k in ("prompt_tokens", "completion_tokens"):
                counts[k] += response["usage"][k]
        for path in actions:
            row = read(path)
            if row["action"]["action_type"] == "click":
                guards[check_click(path.parent, row, plan.get("ui_rules", False))] += 1
    return dict(counts, checked_requests=len(requests), clicks=dict(guards),
                teacher_responses=len(list(teacher.glob("request_*.response.json"))),
                manifest_sha256=file_hash(manifest), auditor_sha256=file_hash(__file__),
                scope="Literal template blocks and full hidden goal string only. No semantic leakage rating.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "episodes", "teacher", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh summary")
    result = audit(args.manifest, args.episodes, args.teacher)
    write_json(args.output, result)
    print(json.dumps(result))
