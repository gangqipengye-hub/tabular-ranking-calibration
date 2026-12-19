"""Check the recorded source and stage a corrected runner for an independent fit.

Uses only Python's standard library. No data downloads, training or changes to the
archived source. For replay of the published scores, use the analysis README.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
RECORD = EVIDENCE / "BINARY_V1"
MODULES = ("run.py", "scoring.py", "trainers.py", "data_pipeline.py")


def checked(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return payload


def shard_config(code):
    """Read literal assignments without importing any training dependencies."""
    assignments = {
        node.targets[0].id: node.value for node in ast.parse(code).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    return (ast.literal_eval(assignments["_HF_REV"]),
            list(ast.literal_eval(assignments["_SHARDS"]).items()))


def training_files():
    protocol = json.loads(checked(
        RECORD / "protocol.json",
        "56b45f04dc21a81c187fd3437d9ff23774e1c024c44044f757b53121da0d3140",
    ))
    files = {name: checked(RECORD / "source" / name, protocol["files"][name])
             for name in MODULES}
    info = json.loads(checked(
        RECORD / "higgs_resolution.json",
        "5bd675d6eaa94554804706926d1ffef2e552ae932d504e3a0179ddbd1eb559a9",
    ))
    original = files["data_pipeline.py"]
    corrected = (EVIDENCE / "corrected_data_pipeline.py").read_bytes()
    rev, old = shard_config(original)
    new_rev, new = shard_config(corrected)
    mapping = info["requested_to_resolved"]
    # Preserve original shard order, independent of JSON key ordering.
    expected = [(mapping[name], digest) for name, digest in old]
    if not (rev == new_rev == info["revision"] and len(new) == 6
            and new == expected and dict(new) == info["resolved_shard_sha256"]):
        raise ValueError("Unexpected HIGGS revision, shard order, filenames or hashes")
    # Keep the transformation identical apart from the two path corrections.
    edits = [i for i in range(6) if old[i][0] != new[i][0]]
    if edits != [2, 3]:
        raise ValueError("Expected filename corrections for shards 00002 and 00003")
    for i in edits:
        original = original.replace(old[i][0].encode(), new[i][0].encode(), 1)
    if corrected != original:
        raise ValueError("The corrected loader contains additional changes")
    files["data_pipeline.py"] = corrected
    files["versions.json"] = (RECORD / "versions.json").read_bytes()
    with ZipFile(EVIDENCE / "A100_source.zip") as z:
        files["requirements.txt"] = z.read("experiments/a100_followup/requirements.txt")
    print("Checked four source modules and six HIGGS filename/hash records.")
    print(f"jxie/higgs revision {rev}. No dataset files downloaded or read.")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path,
                        help="A new directory for the independent training code.")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate the source and shard metadata without writing files.")
    args = parser.parse_args()
    if args.check_only == (args.destination is not None):
        parser.error("Specify either a new destination or --check-only.")
    files = training_files()
    if args.check_only:
        return
    dest = args.destination.expanduser().resolve()
    if dest.is_relative_to(ROOT) and not dest.is_relative_to(ROOT / "qa"):
        parser.error("Choose a directory outside the analysis tree or under qa/.")
    if dest.exists():
        parser.error(f"Destination already exists: {dest}. Choose a new directory.")
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        with (dest / name).open("xb") as stream:
            stream.write(data)
        if (dest / name).read_bytes() != data:
            raise OSError(f"Write verification failed for {name}")
    print(f"Independent runner: {dest / 'run.py'}")
    print("Use fresh cache and output directories. No model was fitted.")


if __name__ == "__main__":
    main()
