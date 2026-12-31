"""Run a frozen, bounded AutoSearch exploration pilot in AndroidWorld."""

import argparse
import base64
import hashlib
import json
import logging
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace
import time

from collect.androidworld_point_adapter import POINT_CONTRACT, point_decider_prompt


LOG = logging.getLogger(__name__)
BBOX_CONTRACT = "normalized_bbox4_explicit_example_and_actual_validator_action_whitelist"
_EXAMPLES_PREFIX = "\n\nManually authored development examples, not observed outcomes:\n"


def pilot_decider_prompt(coordinate_contract=None, native_grounder=False):
    if native_grounder:
        from collect.androidworld_native_grounder import semantic_decider_prompt

        if coordinate_contract != POINT_CONTRACT:
            raise ValueError("Native Grounder requires the observed-UI point interface")
        return semantic_decider_prompt()
    if coordinate_contract == POINT_CONTRACT:
        return point_decider_prompt()
    if coordinate_contract not in {None, BBOX_CONTRACT}:
        raise ValueError("Unknown decider coordinate contract")
    from auto_explore.core.decider import _DECIDER_ALLOWED_ACTIONS

    allowed = ", ".join(sorted(_DECIDER_ALLOWED_ACTIONS))
    return (
        "Execute one screenshot-grounded Android UI step. Return only one compact JSON object.\n"
        f"Allowed action names: {allowed}.\n"
        "Required keys: reasoning (one brief sentence), action, parameters.\n"
        "For click and click_input, bbox MUST be FOUR integers [left, top, right, bottom], "
        "with 0 <= left < right <= 1000 and 0 <= top < bottom <= 1000. "
        "These are normalized screenshot coordinates, not native pixels. A two-number point is INVALID as bbox.\n"
        "Include target_element for a click. click_input also requires text. input requires text. "
        "For swipe, use direction UP/DOWN/LEFT/RIGHT, optionally two-number start_coords and end_coords. "
        "Use wait if no supported visible action can be determined. Never invent invisible controls.\n"
        'Valid click example: {"reasoning":"Select the visible target.","action":"click",'
        '"parameters":{"target_element":"Add","bbox":[100,200,300,400]}}'
    )


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def task_types():
    from android_world.task_evals.single import clock, contacts, markor

    return {item.__name__: item for item in [clock.ClockStopWatchRunning, contacts.ContactsAddContact, markor.MarkorCreateNote]}


def frozen_explorer_template(configuration):
    from auto_explore.core.prompting import validate_explorer_prompt_template

    if not isinstance(configuration.get("record_frontiers", False), bool):
        raise ValueError("record_frontiers must be a boolean")
    template = configuration.get("explorer_prompt_template")
    if configuration.get("protocol_revision") == 7:
        required = configuration.get("explorer_prompt_required")
        if (configuration.get("ui_rules") is not True or not isinstance(required, bool)
                or required != (template is not None)):
            raise ValueError("Protocol revision 7 requires an explicit frozen template-presence declaration")
    elif configuration.get("ui_rules", False) is not False:
        raise ValueError("UI rules require protocol revision 7")
    if configuration.get("protocol_revision") == 6 and template is None:
        raise ValueError("Protocol revision 6 requires its frozen Explorer template")
    if template is not None:
        validate_explorer_prompt_template(template)
        if hashlib.sha256(template.encode("utf-8")).hexdigest() != configuration.get("explorer_prompt_sha256"):
            raise ValueError("Frozen Explorer template hash does not match its content")
    elif configuration.get("explorer_prompt_sha256") is not None:
        raise ValueError("Frozen Explorer template content is missing")
    if "collection_examples_sha256" in configuration or "collection_examples_text" in configuration:
        examples = configuration.get("collection_examples_text")
        if (not isinstance(examples, str) or not examples.strip() or template is None
                or hashlib.sha256(examples.encode("utf-8")).hexdigest() != configuration.get("collection_examples_sha256")
                or not template.endswith(_EXAMPLES_PREFIX + examples.replace("{", "{{").replace("}", "}}"))):
            raise ValueError("Frozen example source does not match the executed Explorer template")
    return template


def prepare(path, profile_dir=None, point_interface=False, native_grounder=False, explorer_prompt=None,
            seed_start=20261231, collection_examples=None, ui_rules=False, record_frontiers=False):
    if path.exists():
        raise FileExistsError("Frozen episode manifest already exists")
    if type(seed_start) is not int or not 0 <= seed_start <= 2**32 - 21:
        raise ValueError("seed_start must leave room for twenty valid task seeds")
    if collection_examples is not None and explorer_prompt is None:
        raise ValueError("Collection examples require an explicit Explorer template")
    if not isinstance(ui_rules, bool):
        raise ValueError("ui_rules must be a boolean")
    if not isinstance(record_frontiers, bool):
        raise ValueError("record_frontiers must be a boolean")
    point_interface = point_interface or native_grounder
    names = ["ClockStopWatchRunning"] * 4 + ["ContactsAddContact"] * 8 + ["MarkorCreateNote"] * 8
    random.Random(20261231).shuffle(names)
    registry = task_types()
    profiles = {app: (profile_dir / f"{app}.md").read_text(encoding="utf-8").strip()
                for app in ["clock", "contacts", "markor"]} if profile_dir is not None else {}
    if any(not content for content in profiles.values()):
        raise ValueError("App profiles must not be empty")
    guidance = {}
    if explorer_prompt is not None:
        template = explorer_prompt.read_text(encoding="utf-8").strip()
        if collection_examples is not None:
            examples = collection_examples.read_text(encoding="utf-8").strip()
            if not examples:
                raise ValueError("Collection examples must be non-empty")
            guidance["collection_examples_sha256"] = hashlib.sha256(examples.encode("utf-8")).hexdigest()
            guidance["collection_examples_text"] = examples
            template += _EXAMPLES_PREFIX + examples.replace("{", "{{").replace("}", "}}")
        guidance.update(explorer_prompt_template=template,
                        explorer_prompt_sha256=hashlib.sha256(template.encode("utf-8")).hexdigest())
        frozen_explorer_template(guidance)
    episodes = []
    for index, name in enumerate(names, 1):
        seed = seed_start + index
        random.seed(seed)
        parameters = registry[name].generate_random_params()
        parameters["seed"] = seed
        episodes.append({"episode_id": f"episode_{index:03d}", "task": name, "seed": seed,
                         "parameters": parameters, "app": registry[name].app_names[0],
                         "hidden_task_goal": registry[name](dict(parameters)).goal})
    write_json(path, {"status": "frozen_technical_pilot_not_final_evaluation", "androidworld_revision": "2482603679e6e0f021b71885a39cd22fb4676550",
                     "mode": "A_free_exploration_task_goal_not_given_to_collector", "episodes": episodes, "seed_start": seed_start,
                     "protocol_revision": 7 if ui_rules else (6 if guidance else (5 if native_grounder else (4 if point_interface else (3 if profiles else 2)))), "app_profiles": profiles,
                     **({"ui_rules": True, "explorer_prompt_required": bool(guidance)} if ui_rules else {}),
                     **({"record_frontiers": True} if record_frontiers else {}),
                     **guidance,
                     "native_grounder": native_grounder,
                     "grounding_recipe_sha256": file_hash(Path(__file__).parent / "grounding_experiment.py") if native_grounder else None,
                     "observation_backend": "upstream_UIAUTOMATOR_with_uiautomator2_fresh_xml",
                     "budget": {"depth": 2, "breadth": 2, "seconds": 240, "model_calls": 16, "physical_actions": 16},
                     "model": "autosearch-local-qwen3b", "decider_coordinate_contract": POINT_CONTRACT if point_interface else BBOX_CONTRACT,
                     "limits": ["Four repetitions of the same unparameterized clock goal are collection repeats, not four distinct task goals.",
                                "Oracle success is incidental for free exploration, not task-conditioned agent performance.",
                                "Pilot observations must not enter future final evaluation splits."]})


def budgeted_client(client, budget, folder, role, *, coordinate_contract=None, device=None, native_grounder=False, parent_call_index=None):
    from auto_explore.adapters.androidworld import PilotBudgetExceeded

    def create(**kwargs):
        budget.take_model_call()
        call_index = budget.model_calls
        if role == "decider":
            kwargs["messages"] = [dict(item) for item in kwargs["messages"]]
            kwargs["messages"][0]["content"] = pilot_decider_prompt(coordinate_contract, native_grounder)
        kwargs["max_tokens"] = min(kwargs.get("max_tokens", 1024), 1024)
        record = {"call_index": call_index, "role": role, "status": "pending", "requested_max_tokens": kwargs["max_tokens"],
                  "started_unix_ns": time.time_ns(), "coordinate_contract": coordinate_contract,
                  "native_grounder": native_grounder, "parent_call_index": parent_call_index}
        path = folder / f"model_call_{call_index:03d}.json"
        write_json(path, record)
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(**kwargs)
            record.update(status="completed", server_request_id=response.id,
                          finish_reason=response.choices[0].finish_reason, model_response_received=True)
            if role == "grounder":
                record["grounding"] = getattr(response, "grounding", None)
            if role == "decider" and coordinate_contract == POINT_CONTRACT:
                from auto_explore.adapters.device import robust_json_loads
                from collect.androidworld_point_adapter import canonicalize_point_action

                record["point_adapter_status"] = "started"
                if device is None:
                    raise ValueError("Point interface requires an observed device")
                body = robust_json_loads(response.choices[0].message.content)
                if native_grounder and isinstance(body, dict) and body.get("action") in {"click", "click_input"}:
                    from collect.androidworld_native_grounder import native_grounder_point, semantic_click_target

                    target = semantic_click_target(body)
                    frames = folder / "grounder_frames"
                    frames.mkdir(exist_ok=True)
                    frame = frames / f"model_call_{call_index:03d}.png"
                    record["grounder_capture_started_unix_ns"] = time.time_ns()
                    device.screenshot(str(frame))
                    record["grounder_capture_finished_unix_ns"] = time.time_ns()
                    record["grounder_frame_sha256"] = file_hash(frame)
                    record["grounder_frame_file"] = str(frame.relative_to(folder)).replace("\\", "/")
                    child_index = budget.model_calls + 1
                    record["requested_grounder_call_index"] = child_index
                    grounder = budgeted_client(client, budget, folder, "grounder", parent_call_index=call_index)
                    grounded = grounder.chat.completions.create(
                        model=kwargs["model"], temperature=0, max_tokens=96,
                        messages=[{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(frame.read_bytes()).decode("ascii")}},
                            {"type": "text", "text": target}]}],
                        extra_body={"grounding": {"instruction": target}})
                    record.update(grounder_call_index=child_index, grounder_server_request_id=grounded.id,
                                  elapsed_includes_nested_grounder=True)
                    point, native_evidence = native_grounder_point(grounded)
                    record["native_grounder_evidence"] = native_evidence
                    parameters = dict(body["parameters"])
                    ignored = [key for key in ["point", "coordinate", "bbox", "bbox_2d"] if key in parameters]
                    for key in ignored:
                        parameters.pop(key)
                    parameters["point"] = point
                    body = {**body, "parameters": parameters}
                    record.update(coordinate_origin="native_grounder", decider_coordinate_fields_ignored=ignored)
                hierarchy = ""
                if isinstance(body, dict) and body.get("action") in {"click", "click_input"}:
                    hierarchy = device.dump_hierarchy()
                    evidence_dir = folder / "point_evidence"
                    evidence_dir.mkdir(exist_ok=True)
                    hierarchy_path = evidence_dir / f"model_call_{call_index:03d}.xml"
                    hierarchy_path.write_bytes(hierarchy.encode("utf-8"))
                    record["point_hierarchy_file"] = str(hierarchy_path.relative_to(folder)).replace("\\", "/")
                    record["point_hierarchy_sha256"] = file_hash(hierarchy_path)
                size = device.window_size()
                record["point_adapter_image_size"] = list(size)
                normalized, evidence = canonicalize_point_action(body, hierarchy, size)
                normalized_dir = folder / "normalized"
                normalized_dir.mkdir(exist_ok=True)
                normalized_path = normalized_dir / path.name
                write_json(normalized_path, normalized)
                record.update(point_adapter_status="accepted", point_adapter=evidence,
                              normalized_response_sha256=file_hash(normalized_path))
                response.choices[0].message.content = json.dumps(normalized, ensure_ascii=False)
            return response
        except PilotBudgetExceeded:
            record.update(status="budget_exhausted", point_adapter_status="budget_exhausted")
            raise
        except Exception as error:
            record.update(status="failed", error_type=type(error).__name__)
            if record.get("point_adapter_status") == "started":
                record["point_adapter_status"] = "rejected" if isinstance(error, (ValueError, TypeError)) else "failed"
                if isinstance(error, ValueError):
                    record["point_adapter_error"] = str(error)
            raise
        finally:
            record["finished_unix_ns"] = time.time_ns()
            record["elapsed_seconds"] = time.perf_counter() - started
            write_json(path, record)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def collect_episode(env, episode, folder, client, sdk, configuration):
    template = frozen_explorer_template(configuration)
    from auto_explore.core.prompting import explorer_prompt_template
    from android_world.env import adb_utils
    from collect.androidworld_compat import launch_pilot_app
    from auto_explore.adapters.androidworld import AndroidWorldDevice, PilotBudget, PilotBudgetExceeded
    from auto_explore.core.artifacts import artifact_session
    from auto_explore.core.dfs import explore_dfs
    from auto_explore.core.runtime import FeatureFlags, MetricsCollector, RuntimeContext
    from utils.screen_capture import capture_session

    folder.mkdir()
    record = {**episode, "status": "initializing", "mode": configuration["mode"], "oracle_success": None}
    profile = configuration.get("app_profiles", {}).get(episode["app"])
    record["app_profile_sha256"] = hashlib.sha256(profile.encode("utf-8")).hexdigest() if profile else None
    record["explorer_prompt_sha256"] = configuration.get("explorer_prompt_sha256")
    record["ui_rules_enabled"] = configuration.get("ui_rules", False)
    record["record_frontiers"] = configuration.get("record_frontiers", False)
    record_path = folder / "episode.json"
    write_json(record_path, record)
    task = task_types()[episode["task"]](dict(episode["parameters"]))
    initialized = False
    started = time.perf_counter()
    try:
        random.seed(episode["seed"])
        task.initialize_task(env)
        initialized = True
        launch_pilot_app(episode["app"], env.controller)
        adb_utils.issue_generic_request("shell settings put system pointer_location 0", env.controller)
        adb_utils.issue_generic_request("shell settings put system show_touches 0", env.controller)
        initial_oracle = task.is_successful(env)
        record["initial_oracle"] = initial_oracle
        if initial_oracle != 0:
            raise RuntimeError("Initial task is already successful; reset is invalid")
        for name in ["steps", "paths", "partial_paths", "ui_pages", "calls"]:
            (folder / name).mkdir()
        limits = configuration["budget"]
        budget = PilotBudget(seconds=limits["seconds"], model_calls=limits["model_calls"], actions=limits["physical_actions"])
        device = AndroidWorldDevice(env, adb_path=sdk / "platform-tools/adb.exe", output=folder / "observed_actions",
                                    app_name=episode["app"], budget=budget, ui_rules=configuration.get("ui_rules", False))
        if configuration.get("record_frontiers") is True:
            from collect.androidworld_frontier import FrontierRecorder

            device.frontier_recorder = FrontierRecorder(device.output)
        device.wait_for_interactive_state()
        initial = folder / "initial"
        initial.mkdir()
        record["initial_observation"] = device._observe(initial, "initial")
        metrics = MetricsCollector()
        features = FeatureFlags()
        runtime = RuntimeContext(features=features, metrics=metrics)
        step_counter, path_counter, partial_counter = [0], [0], [0]
        record["status"] = "collecting"
        write_json(record_path, record)
        try:
            with capture_session(folder), artifact_session(), explorer_prompt_template(template):
                explore_dfs(
                    app_name=episode["app"], depth_limit=limits["depth"], breadth=limits["breadth"], current_depth=0,
                    decider_client=budgeted_client(client, budget, folder / "calls", "decider",
                                                  coordinate_contract=configuration.get("decider_coordinate_contract"), device=device,
                                                  native_grounder=configuration.get("native_grounder", False)), decider_model=configuration["model"],
                    explorer_client=budgeted_client(client, budget, folder / "calls", "explorer"), explorer_model=configuration["model"],
                    device=device, device_type="Android", use_qwen3=True, allow_hierarchy_text_decider=True,
                    data_dir=str(folder), actions=[], reacts=[], step_counter=step_counter, path_counter=path_counter,
                    partial_path_counter=partial_counter, page_counter=[1], steps_dir=str(folder / "steps"),
                    paths_dir=str(folder / "paths"), partial_paths_dir=str(folder / "partial_paths"),
                    enable_ui_semantic_collect=False, ui_pages_dir=str(folder / "ui_pages"), page_registry={},
                    app_profile_content=profile,
                    collect_queue=None, queue_lock=None, index_lock=None, index_path=None, ui_collect_async=False,
                    ui_collect_queue_size=1, runtime=runtime, collect_number=0,
                )
            record["status"] = "collector_returned"
        except PilotBudgetExceeded as error:
            record.update(status="budget_exhausted", termination_reason=str(error))
        except Exception as error:
            LOG.exception("Collector failed in %s", episode["episode_id"])
            record.update(status="collector_error", error_type=type(error).__name__, error=str(error))
        finally:
            write_json(folder / "metrics.json", metrics.snapshot())
            record.update(model_calls=budget.model_calls, physical_action_attempts=budget.actions,
                          observed_action_records=device.action_count, complete_paths=path_counter[0], partial_paths=partial_counter[0])
        try:
            record["oracle_success"] = float(task.is_successful(env))
        except Exception as error:
            record["oracle_error"] = type(error).__name__
    except Exception as error:
        LOG.exception("Task lifecycle failed in %s", episode["episode_id"])
        record.update(status="initialization_error", error_type=type(error).__name__, error=str(error))
    finally:
        if initialized:
            try:
                task.tear_down(env)
                record["teardown"] = "completed"
            except Exception as error:
                record["teardown"] = "failed"
                record["teardown_error"] = type(error).__name__
        record["elapsed_seconds"] = time.perf_counter() - started
        write_json(record_path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--profile-dir", type=Path, help="Embed generic app profiles when preparing a new manifest")
    parser.add_argument("--point-interface", action="store_true", help="Prepare the explicit point/UI-bounds coordinate contract")
    parser.add_argument("--native-grounder", action="store_true", help="Use a separate local native-pixel Grounder for semantic clicks")
    parser.add_argument("--explorer-prompt", type=Path, help="Freeze a complete Explorer template when preparing a manifest")
    parser.add_argument("--collection-examples", type=Path, help="Append literal development examples to the frozen Explorer template")
    parser.add_argument("--seed-start", type=int, help="Explicit new task-parameter seed offset for manifest preparation")
    parser.add_argument("--ui-rules", action="store_true", help="Freeze the optional pre-execution UI rule policy")
    parser.add_argument("--record-frontiers", action="store_true", help="Freeze logging of eligible post-filter candidates")
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-proof", type=Path)
    parser.add_argument("--warmup", action="store_true")
    args = parser.parse_args()
    if (args.profile_dir or args.point_interface or args.native_grounder or args.explorer_prompt
            or args.collection_examples or args.seed_start is not None or args.ui_rules or args.record_frontiers) and not args.prepare:
        parser.error("Profile and coordinate options are only valid with --prepare; execution uses the frozen manifest")
    from collect.androidworld_compat import load_pilot_env, prepare_local_androidworld

    prepare_local_androidworld()
    if args.prepare:
        prepare(args.manifest, profile_dir=args.profile_dir, point_interface=args.point_interface, native_grounder=args.native_grounder,
                explorer_prompt=args.explorer_prompt, collection_examples=args.collection_examples,
                seed_start=20261231 if args.seed_start is None else args.seed_start, ui_rules=args.ui_rules,
                record_frontiers=args.record_frontiers)
        print("Frozen twenty-episode pilot manifest created")
        return
    if not args.sdk or not args.output or not args.smoke_proof:
        parser.error("Execution requires sdk, output and smoke-proof")
    proof = json.loads(args.smoke_proof.read_text(encoding="utf-8"))
    repeated = proof.get("continuous_reset_readiness_checks", [])
    if (proof["status"] != "all_three_task_oracle_and_reset_checks_passed"
            or proof.get("observation_backend") != "upstream_UIAUTOMATOR_with_uiautomator2_fresh_xml"
            or len(repeated) != 6 or any(item.get("initial_oracle") != 0 for item in repeated)):
        raise RuntimeError("Required real environment smoke checks have not passed")
    if args.output.exists():
        raise FileExistsError("Preserve original collection attempts")
    args.output.mkdir(parents=True)
    configuration = json.loads(args.manifest.read_text(encoding="utf-8"))
    frozen_explorer_template(configuration)
    if not isinstance(configuration.get("ui_rules", False), bool):
        raise RuntimeError("ui_rules must be a boolean")
    if configuration.get("decider_coordinate_contract") not in {None, BBOX_CONTRACT, POINT_CONTRACT}:
        raise RuntimeError("Unsupported frozen decider coordinate contract")
    if not isinstance(configuration.get("native_grounder", False), bool):
        raise RuntimeError("native_grounder must be a boolean")
    repository = Path(__file__).resolve().parents[1]
    source_files = sorted({*repository.joinpath("auto_explore/src").rglob("*.py"),
                           *repository.joinpath("utils").rglob("*.py"),
                           *repository.joinpath("prompts").rglob("*.py"),
                           *repository.joinpath("auto_explore/prompts").rglob("*.md"),
                           *repository.joinpath("collect").glob("*androidworld*.py"),
                           repository / "collect/serve_local_teacher.py", repository / "collect/grounding_experiment.py",
                           repository / "collect/grounding_dataset.py"})
    write_json(args.output / "input_binding.json", {"manifest_sha256": file_hash(args.manifest), "smoke_proof_sha256": file_hash(args.smoke_proof),
                                                   "runner_sha256": file_hash(__file__), "warmup": args.warmup,
                                                   "source_sha256": {str(path.relative_to(repository)).replace("\\", "/"): file_hash(path)
                                                                     for path in source_files}})
    from android_world.env import env_launcher
    from openai import DefaultHttpxClient, OpenAI

    upstream = Path(env_launcher.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != configuration["androidworld_revision"]:
        raise RuntimeError("AndroidWorld source revision differs from frozen manifest")
    env = load_pilot_env(args.sdk / "platform-tools/adb.exe")
    transport = DefaultHttpxClient(trust_env=False)
    client = OpenAI(base_url="http://127.0.0.1:8126/v1", api_key="local", max_retries=0, timeout=180, http_client=transport)
    if configuration.get("native_grounder"):
        health = transport.get("http://127.0.0.1:8126/health", timeout=10)
        health.raise_for_status()
        capabilities = health.json()
        if (not capabilities.get("native_grounding_supported")
                or capabilities.get("grounding_recipe_sha256") != configuration.get("grounding_recipe_sha256")):
            raise RuntimeError("Local teacher lacks the required frozen native grounding recipe")
    episodes = configuration["episodes"]
    if args.warmup:
        episodes = [{"episode_id": "warmup_clock", "task": "ClockStopWatchRunning", "parameters": {}, "app": "clock", "seed": 7}]
    records = []
    for episode in episodes:
        LOG.info("Starting %s task=%s", episode["episode_id"], episode["task"])
        records.append(collect_episode(env, episode, args.output / episode["episode_id"], client, args.sdk, configuration))
        write_json(args.output / "progress.json", {"attempted": len(records), "planned": len(episodes), "records": records})
        print(json.dumps({"episode_id": episode["episode_id"], "status": records[-1]["status"],
                          "oracle_success": records[-1]["oracle_success"], "actions": records[-1].get("observed_action_records", 0)}), flush=True)
        if records[-1].get("teardown") == "failed":
            raise RuntimeError("Task teardown failed; stop before contaminating the next episode")
    write_json(args.output / "completed.json", {"status": "all_planned_attempts_terminal", "attempts": len(records), "warmup": args.warmup,
                                               "note": "Not all attempts necessarily produced useful data or achieved the hidden task goal."})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
