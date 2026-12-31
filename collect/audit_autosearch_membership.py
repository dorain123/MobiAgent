"""Cross-check frozen local click cohorts against a private inventory without reading screenshots."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath

from collect.grounding_dataset import file_hash, write_json


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def membership(inventory, data, overlap):
    summary = json.loads((inventory / "summary.json").read_bytes())
    ledger = inventory / "private_hashes.jsonl"
    check(file_hash(ledger) == summary["ledger_sha256"], "Ledger hash mismatch")
    session_names = {s["folder_sha256"]: s["session"] for s in summary["sessions"]}
    frozen = json.loads(overlap.read_bytes())["cohorts"]
    cohorts, expected = {}, set()
    for split, key in (("train", "train_target"), ("validation", "eval_internal")):
        path = data / (split + ".json")
        check(file_hash(path) == frozen[key]["manifest_sha256"], "Cohort hash mismatch")
        rows = json.loads(path.read_bytes())
        cohort = {}
        for row in rows:
            cid, rgb = row["id"], row["image_sha256"]
            x, y = row["point_pixels"]
            check(sha(f"{rgb}:{row['instruction']}:{x}:{y}") == cid, "Cannot reconstruct frozen supervision ID")
            folder = row["session"]
            session = session_names[sha(folder)]
            source = PurePosixPath(row["source"].replace("\\", "/"))
            check(source.parent.parts[-len(PurePosixPath(folder).parts):] == PurePosixPath(folder).parts,
                  "Source path does not end in recorded session")
            expected.add((session, sha(folder + "/" + source.name), row["step"], cid, rgb))
            cohort[cid] = (session, rgb)
        check(len(cohort) == len(rows) == frozen[key]["rows"]
              and len({v[1] for v in cohort.values()}) == frozen[key]["unique_recorded_pixel_hashes"],
              "Unexpected cohort size or duplicates")
        cohorts[split] = cohort

    images, id_sessions, pixel_sessions = {}, defaultdict(set), defaultdict(set)
    with ledger.open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            session = entry["session"]
            for click in entry["clicks"]:
                cid, rgb = click["id"], click["rgb"]
                check(images.setdefault(cid, rgb) == rgb, "Conflicting candidate pixels")
                id_sessions[cid].add(session)
                pixel_sessions[rgb].add(session)
                expected.discard((session, entry["path_sha256"], click["step"], cid, rgb))
    check(not expected, "Frozen row lacks matching session, path, step, candidate ID or pixels")
    totals = summary["groups"]["all"]["unique"]
    check((len(images), len(pixel_sessions)) == (totals["id"], totals["rgb"]), "Inventory size mismatch")

    splits = {k: {v[0] for v in c.values()} for k, c in cohorts.items()}
    train, val = splits["train"], splits["validation"]
    train_pixels, val_pixels = ({rgb for _, rgb in cohorts[k].values()} for k in ("train", "validation"))
    selected_overlap = dict(sessions=len(train & val), ids=len(cohorts["train"].keys() & cohorts["validation"].keys()),
                            pixels=len(train_pixels & val_pixels))
    check(not any(selected_overlap.values()), "Selected cohorts overlap")
    details = {}
    for name, other in (("train", val), ("validation", train)):
        c = cohorts[name]
        details[name] = dict(matched=len(c), recorded_sessions=Counter(s for s, _ in c.values()),
                             ids_also_in_opposite_folders=sum(bool(id_sessions[k] & other) for k in c),
                             rows_with_pixels_in_opposite_folders=sum(bool(pixel_sessions[rgb] & other)
                                                                     for _, rgb in c.values()))

    def size(pool):
        return dict(ids=len(pool), pixels=len({images[k] for k in pool}))

    # An ID from a retained directory may also occur in an excluded one.
    outside = {k for k, ss in id_sessions.items() if ss - val}
    clean = {k for k in outside if not pixel_sessions[images[k]] & val}
    linked = set().union(*(ss for ss in pixel_sessions.values() if ss & val)) - val
    unlinked = {k for k in clean if not id_sessions[k] & linked}

    def shared_sets(members):
        return Counter(",".join(sorted(ss)) for ss in members.values() if len(ss) > 1)

    return dict(ledger_sha256=summary["ledger_sha256"], overlap_sha256=file_hash(overlap),
                script_sha256=file_hash(__file__), matched=details, selected_overlap=selected_overlap,
                shared_id_sets=shared_sets(id_sessions), shared_pixel_sets=shared_sets(pixel_sessions),
                linked_nonvalidation_folders=sorted(linked), outside_validation_folders=size(outside),
                exclude_validation_folder_pixels=size(clean), exclude_directly_linked_folders=size(unlinked),
                additional_ids=size(clean - cohorts["train"].keys()),
                additional_unseen_pixels=size({k for k in clean if images[k] not in train_pixels}),
                additional_unlinked_unseen_pixels=size({k for k in unlinked if images[k] not in train_pixels}),
                scope="Inventory only. No new split, training, semantic acceptance or near-duplicate checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = membership(args.inventory, args.data, args.overlap)
    args.output.mkdir(parents=True)
    write_json(args.output / "summary.json", result)
