"""Validate actual returned rating files and summarize the fixed stratified audit."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from collect.grounding_dataset import file_hash, write_json
from collect.grounding_experiment import inside
from collect.run_grounding_study import read_json


def material_fingerprints(root):
    root = Path(root)
    manifest = read_json(root / "preparation_manifest.json")
    result = {"preparation_manifest_sha256": file_hash(root / "preparation_manifest.json"),
              "assignment_key_sha256": file_hash(root / "assignment_key_private.json"), "viewing_packets": {}}
    for slot in range(1, manifest["planned_rater_slots"] + 1):
        packet = root / f"rater_slot_{slot}"
        images = {path.relative_to(packet).as_posix(): file_hash(path) for path in sorted((packet / "images").rglob("*")) if path.is_file()}
        result["viewing_packets"][str(slot)] = {"html_sha256": file_hash(packet / "index.html"),
            "image_files": len(images), "image_tree_sha256": hashlib.sha256(json.dumps(images, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    return result


def verify_material_binding(root, protocol, binding):
    if binding["protocol_sha256"] != file_hash(protocol) or binding["material_fingerprints"] != material_fingerprints(root):
        raise ValueError("Annotation materials changed after the pre-rating freeze")


def read_rater(path, assignments):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["item_id"] for row in rows]
    if not rows or len(set(ids)) != len(rows):
        raise ValueError("Empty or duplicated rating items")
    by_slot = defaultdict(set)
    for item in assignments:
        by_slot[item["slot"]].add(item["item_id"])
    matching = [slot for slot, expected in by_slot.items() if set(ids) == expected]
    if len(matching) != 1:
        raise ValueError("Returned items do not exactly match one complete assigned rater slot")
    identities = {row["rater_id"].strip() for row in rows}
    authors = {row["rater_is_author"] for row in rows}
    if (len(identities) != 1 or "" in identities or "TEST_AUTOMATION_NOT_HUMAN" in identities
            or len(authors) != 1 or not authors <= {"yes", "no", "undisclosed"}):
        raise ValueError("Missing, inconsistent or explicitly synthetic participant metadata")
    evidence = {row["item_id"]: row for row in assignments}
    result = {}
    for row in rows:
        if row["supported"] not in {"yes", "no", "uncertain"} or row["unique"] not in {"yes", "no", "uncertain"}:
            raise ValueError("Unfinished categorical judgments; no complete-study metrics were produced")
        item = evidence[row["item_id"]]
        x, y = row["human_x"], row["human_y"]
        if bool(x) != bool(y):
            raise ValueError("Incomplete human target coordinates")
        point = [float(x), float(y)] if x else None
        if point is not None and not all(0 <= value < bound for value, bound in zip(point, item["image_size"])):
            raise ValueError("Invalid human target coordinates")
        normalized = [value / bound for value, bound in zip(point, item["image_size"])] if point is not None else None
        hit = inside(normalized, item["source_bbox"])
        result[(item["source_id"], item["condition"])] = {
            "supported": row["supported"], "unique": row["unique"], "point_provided": point is not None,
            "point_in_source_box": hit, "confirmed": row["supported"] == row["unique"] == "yes" and hit}
    return {"slot": matching[0], "private_rater_id": next(iter(identities)), "self_reported_author": next(iter(authors)),
            "items": result, "file_sha256": file_hash(path)}


def nominal_agreement(first, second):
    if not first or len(first) != len(second):
        raise ValueError("Agreement requires the same nonempty items")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    a, b = Counter(first), Counter(second)
    expected = sum(a[key] * b[key] for key in a.keys() | b.keys()) / n**2
    return {"n": n, "observed_agreement": observed,
            "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
            "scope": "Descriptive agreement on the sampled cases; not a population interval or adjudicated truth"}


def summarize(assignments, strata, raters):
    if len(raters) != 2 or len({r["slot"] for r in raters}) != 2 or len({r["private_rater_id"] for r in raters}) != 2:
        raise ValueError("Two distinct complete rater slots and participant identifiers are required")
    cases = {item["source_id"]: item["stratum"] for item in assignments}
    allocation = {item["stratum"]: item for item in strata}
    total = sum(item["population"] for item in strata)
    report = {"status": "complete_returned_files_require_author_verification", "sampled_cases": len(cases),
        "population_cases": total, "rater_files": len(raters), "conditions": {},
        "participants": [{"slot": r["slot"], "self_reported_author": r["self_reported_author"],
                          "file_sha256": r["file_sha256"]} for r in raters],
        "limits": ["Software cannot authenticate that distinct IDs are independent actual people; authors must verify recruitment and declarations.",
                   "Unconfirmed includes uncertainty and missing target points and does not mean semantically wrong.",
                   "Source-box agreement does not verify historical authoring time or downstream task success.",
                   "No IID confidence interval over repeated rater judgments is reported."]}
    for condition in ["target", "intent"]:
        counts = {name: {"sample_cases": 0, "two_rater_confirmed": 0} for name in allocation}
        ordered = sorted(cases)
        for case in ordered:
            counts[cases[case]]["sample_cases"] += 1
            counts[cases[case]]["two_rater_confirmed"] += all(r["items"][(case, condition)]["confirmed"] for r in raters)
        if any(counts[name]["sample_cases"] != allocation[name]["sample"] for name in allocation):
            raise ValueError("Returned source cases differ from the registered stratum allocation")
        weighted = sum(allocation[name]["population"] / total * value["two_rater_confirmed"] / value["sample_cases"]
                       for name, value in counts.items())
        report["conditions"][condition] = {"strata": counts, "population_weighted_two_rater_confirmation": weighted,
            "unweighted_sample_two_rater_confirmation": sum(v["two_rater_confirmed"] for v in counts.values()) / len(cases),
            "individual_raters": [{"slot": r["slot"],
                "supported": dict(Counter(r["items"][(c, condition)]["supported"] for c in ordered)),
                "unique": dict(Counter(r["items"][(c, condition)]["unique"] for c in ordered)),
                "points_provided": sum(r["items"][(c, condition)]["point_provided"] for c in ordered),
                "points_in_source_box": sum(r["items"][(c, condition)]["point_in_source_box"] for c in ordered)} for r in raters],
            "agreement": {field: nominal_agreement([raters[0]["items"][(c, condition)][field] for c in ordered],
                                                  [raters[1]["items"][(c, condition)][field] for c in ordered])
                          for field in ["supported", "unique"]}}
    report["paired_weighted_intent_minus_target"] = (report["conditions"]["intent"]["population_weighted_two_rater_confirmation"]
        - report["conditions"]["target"]["population_weighted_two_rater_confirmation"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materials", required=True)
    parser.add_argument("--ratings", action="append", required=True)
    parser.add_argument("--protocol", default="research/acl/language_fidelity_v2.json")
    parser.add_argument("--binding", default="research/acl/language_fidelity_v2_binding.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Keep human-data analyses versioned")
    root = Path(args.materials)
    binding = read_json(args.binding)
    verify_material_binding(root, args.protocol, binding)
    manifest, protocol = read_json(root / "preparation_manifest.json"), read_json(args.protocol)
    if manifest["protocol_sha256"] != file_hash(args.protocol) or manifest["cases"] != protocol["sample_size_cases"]:
        raise ValueError("Human audit protocol or sample changed")
    assignments = read_json(root / "assignment_key_private.json")
    report = summarize(assignments, manifest["strata"], [read_rater(path, assignments) for path in args.ratings])
    report.update({"protocol_sha256": file_hash(args.protocol), "preparation_manifest_sha256": file_hash(root / "preparation_manifest.json"),
                   "binding_sha256": file_hash(args.binding), "scorer_sha256": file_hash(__file__), "study": protocol["study"]})
    write_json(args.output, report)
    print("Validated complete returned files; verify actual people, author declarations and consent before research use")


if __name__ == "__main__":
    main()
