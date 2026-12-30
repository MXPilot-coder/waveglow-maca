"""Offline evidence check and optional isolated-source C550 replay. Python 3.10+."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read(path):
    return json.loads((ROOT / path).read_bytes())


def verify():
    manifest = read("mxpilot-manifest.json")
    for item in manifest["files"]:
        path = ROOT / item["path"]
        require(path.resolve().is_relative_to(ROOT) and not path.is_symlink(), "Invalid path")
        require(path.stat().st_size == item["size_bytes"] and digest(path) == item["sha256"],
                "Changed file: " + item["path"])
    suite, result = read("test-suite.json"), read("results.json")
    require(manifest["source"] == suite["source"] == result["source"], "Source mismatch")
    cases = {case["id"]: case for case in suite["cases"]}
    require(len(cases) == len(suite["cases"]) and set(cases) == set(result["checks"]), "Case mismatch")
    for name, case in cases.items():
        record = read("records/" + name + ".json")
        require(record["id"] == name and record["rc"] == result["checks"][name]["rc"], name)
        require(record["variant"] == case["variant"] and record["seed"] == case["seed"], name)
        if case["required"]:
            require(result["checks"][name]["passed"], name + " did not meet its criterion")
            if case["variant"] == "candidate":
                require(record["rc"] == 0 and record["comparisons"], name)
                for row in record["comparisons"]:
                    require(row["count"] > 0 and row["over"] == 0 and row["max_abs"] >= 0, name)
            else:
                require(record["rc"] != 0, "Expected the recorded baseline gap")
        else:
            print("Optional:", name, "exit", record["rc"])
    print("VERIFIED", result["source"]["repository_url"], sum(c["required"] for c in cases.values()),
          "required records. Offline check only.")
    return suite


def materialize(archive, folder, suite, variant):
    require(digest(archive) == suite["archive_sha256"], "Archive hash differs from the recorded input")
    folder.mkdir()
    with tarfile.open(archive, "r|gz") as files:
        for item in files:
            if not item.isfile():
                continue
            parts = Path(item.name).parts
            require(len(parts) > 1 and parts[0].endswith("-" + suite["source"]["commit"])
                    and ".." not in parts and not item.name.startswith("/"), "Unexpected archive layout")
            dest = folder.joinpath(*parts[1:])
            dest.parent.mkdir(exist_ok=True, parents=True)
            with files.extractfile(item) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
    for key, value in suite.get("frames", {}).items():
        require(digest(folder / key) == value, "Upstream fixture changed")
    if variant != "stock":
        patch = ROOT / (variant + ".diff")
        for flag in (["--check"], []):
            subprocess.run(["git", "apply", "--whitespace=nowarn", *flag, str(patch)],
                           cwd=folder, check=True, env={**os.environ, "GIT_CEILING_DIRECTORIES": str(folder.parent)})
    for name, expected in suite["after"][variant].items():
        require(digest(folder / name) == expected, "Source mismatch: " + name)
        compile((folder / name).read_bytes(), name, "exec")


def run_case(suite, case, archive):
    require(os.getuid() != 0 and sys.prefix != sys.base_prefix,
            "Use a non-root Linux account and a project virtual environment")
    with tempfile.TemporaryDirectory(prefix="c550-") as base:
        work = Path(base)
        materialize(archive, work / "src", suite, case["variant"])
        for path in (ROOT / "tests").glob("*.py"):
            shutil.copyfile(path, work / path.name)
        (work / "mode").write_text(case["driver"])
        (work / "project").write_text(suite["project"])
        env = dict(os.environ, PROBE_SEED=str(case["seed"]), MXP_VENV=sys.prefix, HF_HUB_OFFLINE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TMPDIR=base)
        print("Running", case["id"], "in", case["variant"], "mode", flush=True)
        proc = subprocess.run([sys.executable, "-IB", suite["entry"]], cwd=work, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        log = proc.stdout.decode(errors="replace")
        print(log, end="")
        if case["variant"] == "candidate":
            require(proc.returncode == 0 and log.strip().endswith(suite["marker"]), "Candidate failed")
            if case["driver"] == "holdout":
                events = [json.loads(line[9:]) for line in log.splitlines() if line.startswith("EVIDENCE ")]
                require(set(case["reject"]) <= {r["label"] for r in events if r["event"] == "rejected"},
                        "Missing negative controls")
        else:
            require(proc.returncode == case["expected_rc"] and case["failure_contains"]
                    and all(text in log for text in case["failure_contains"]), "Original gap not reproduced")
            if case.get("require_over"):
                require(any(json.loads(line[9:]).get("over", 0) > 0 for line in log.splitlines()
                            if line.startswith("EVIDENCE ")), "Expected numerical discrepancy missing")
        print("REPLAY_OK", case["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="check saved records (default)")
    mode.add_argument("--check-patch", action="store_true", help="verify all patch variants in a temp directory")
    mode.add_argument("--export", type=Path, help="write a patched tree to a new directory")
    mode.add_argument("--run", action="store_true", help="run candidate checks on a single C550")
    parser.add_argument("--archive", type=Path, help="pinned upstream tar.gz file")
    parser.add_argument("--case", help="run one case by ID, including optional cases or controls")
    args = parser.parse_args()
    require(not args.case or args.run, "--case requires --run")
    suite = verify()
    if not (args.check_patch or args.export or args.run):
        return
    require(args.archive and args.archive.is_file(), "Provide --archive upstream.tar.gz")
    if args.export:
        require(not args.export.exists(), "Choose a new output directory")
        materialize(args.archive, args.export, suite, "candidate")
        print("EXPORTED", args.export)
    elif args.check_patch:
        for variant in suite["after"]:
            with tempfile.TemporaryDirectory() as base:
                materialize(args.archive, Path(base) / "src", suite, variant)
                print("SOURCE_OK", variant)
    else:
        tasks = [c for c in suite["cases"] if (c["id"] == args.case if args.case else
                                               c["variant"] == "candidate" and c["required"])]
        require(tasks, "Unknown case ID")
        for task in tasks:
            run_case(suite, task, args.archive)


if __name__ == "__main__":
    main()
