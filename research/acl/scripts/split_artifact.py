"""Split a verified combined working artifact into software and data ZIP files."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


DATA_PREFIXES = ("public_predictions/", "state_probe_results/")
DATA_GUIDE = b"""# Data companion

Extract the matching software and data ZIP files into the same empty directory.
Their paths are disjoint. Each component manifest records the same source archive
hash; this identifies a pair, not a new scientific or privacy approval.

Follow README.md in the software ZIP for CPU point scoring, registered matrix
contrasts, exploratory diagnostics and controlled Android observation replay.
Public points do not regenerate model predictions. Withheld raw responses cannot
be parser-replayed. Owned synthetic Android observations are not real-app tasks.
Provider images, private trajectories, human ratings and model weights are absent.
Provider terms and unresolved permissions remain described by the software guide.

Working-draft status is preserved. Splitting does not make a study submission ready.
"""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_combined(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP members would make extraction ambiguous")
        for name in names:
            parts = PurePosixPath(name).parts
            if not parts or name != PurePosixPath(name).as_posix() or name.startswith("/") or "\\" in name or ":" in name or ".." in parts or name.endswith("/"):
                raise ValueError("Expected canonical relative artifact file paths")
        raw_manifest = archive.read("artifact_manifest.json")
        manifest = json.loads(raw_manifest)
        if manifest["status"] not in {"working_draft_incomplete_research", "submission_candidate"}:
            raise ValueError("Unknown research status must not be promoted by packaging")
        expected = manifest["files_sha256"]
        if set(names) != set(expected) | {"artifact_manifest.json"}:
            raise ValueError("Combined archive differs from its complete manifest")
        files = {name: archive.read(name) for name in expected}
        if any(sha256(data) != expected[name] for name, data in files.items()):
            raise ValueError("Combined archive member differs from its recorded hash")
    return files, manifest, sha256(raw_manifest)


def partition(files):
    software = {name: data for name, data in files.items() if not name.startswith(DATA_PREFIXES)}
    data = {name: content for name, content in files.items() if name.startswith(DATA_PREFIXES)}
    reserved = {"software_manifest.json", "data_manifest.json", "DATA_README.md"}
    if reserved.intersection(files):
        raise ValueError("Component metadata would overwrite existing artifact content")
    if not software or not data:
        raise ValueError("Both software and data content are required")
    data["DATA_README.md"] = DATA_GUIDE
    return software, data


def write_component(path, files, component, origin):
    manifest = {**origin, "package_component": component,
                "files_sha256": {name: sha256(data) for name, data in sorted(files.items())}}
    manifest_name = f"{component}_manifest.json"
    contents = {**files, manifest_name: (json.dumps(manifest, indent=2) + "\n").encode("utf-8")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(contents.items()):
            entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, data)
    return {"files": len(contents), "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes())}


def split_archive(source, software, data):
    paths = [Path(path).resolve() for path in [source, software, data]]
    if len(set(paths)) != 3:
        raise ValueError("Input and both outputs must have distinct paths")
    if any(path.exists() for path in paths[1:]):
        raise FileExistsError("Preserve previous archive versions; neither output may already exist")
    files, manifest, manifest_hash = read_combined(paths[0])
    software_files, data_files = partition(files)
    origin = {"status": manifest["status"], "combined_archive_sha256": sha256(paths[0].read_bytes()),
              "combined_manifest_sha256": manifest_hash, "excluded": manifest["excluded"],
              "scope_note": "Byte-preserving partition of an allowlisted archive, not a new scientific, anonymity, licensing or privacy approval"}
    return {"status": manifest["status"],
            "software": write_component(paths[1], software_files, "software", origin),
            "data": write_component(paths[2], data_files, "data", origin)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Verified combined artifact ZIP")
    parser.add_argument("--software", required=True)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    print(json.dumps(split_archive(args.input, args.software, args.data), indent=2))


if __name__ == "__main__":
    main()
