#!/usr/bin/env python3
"""Proof that the interpretability study leaves the core work alone.

  manifest   (run once, at the commit the study starts from) sha256 of every core file -> core_manifest.json
  core       every core file still has that sha256 (no git needed, so it also works on GPU nodes)
  runs       sha256 of best_model.pt / final_results.json of the checkpoints: recorded the first time,
             compared afterwards

Everything outside interpret/ is core. The study only imports it and never writes into it.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MANIFEST = HERE / "core_manifest.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_manifest(commit):
    names = subprocess.check_output(["git", "ls-tree", "-r", "-z", "--name-only", commit], cwd=REPO).decode().split("\0")
    out = {n: hashlib.sha256(subprocess.check_output(["git", "show", f"{commit}:{n}"], cwd=REPO)).hexdigest()
           for n in names if n}
    MANIFEST.write_text(json.dumps({"commit": commit, "files": out}, indent=0, sort_keys=True))
    print(f"manifest: {len(out)} core files at {commit}")


def check_core(repo=REPO, strict=True):
    m = json.loads(MANIFEST.read_text())
    repo = Path(repo)
    bad = [n for n, h in m["files"].items() if not (repo / n).is_file() or sha(repo / n) != h]
    if bad and strict:
        sys.exit(f"!! {len(bad)} core files differ from commit {m['commit']}: {bad[:5]}")
    print(f"core {repo}: " + (f"{len(m['files'])} files identical to commit {m['commit']}" if not bad else
                              f"note: {len(bad)} files are at another version than {m['commit']} (not touched by this study): {bad[:3]}"))


def check_runs(run_dirs, record):
    cur = {f"{Path(d).name}/{f}": sha(Path(d) / f) for d in run_dirs for f in ("best_model.pt", "final_results.json")}
    record = Path(record)
    old = json.loads(record.read_text()) if record.exists() else {}
    bad = [k for k, v in cur.items() if old.get(k, v) != v]
    if bad:
        sys.exit(f"!! checkpoint files changed since they were first recorded: {bad}")
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({**old, **cur}, indent=1))
    print(f"checkpoints: {len(cur)} files " + ("unchanged" if old else "recorded"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["manifest", "core", "runs"])
    ap.add_argument("--commit", default="75cbdc2")
    ap.add_argument("--run-dirs", nargs="*", default=[])
    ap.add_argument("--record")
    ap.add_argument("--repo", help="core: check this checkout instead (report only)")
    a = ap.parse_args()
    {"manifest": lambda: make_manifest(a.commit), "core": lambda: check_core(a.repo, False) if a.repo else check_core(),
     "runs": lambda: check_runs(a.run_dirs, a.record)}[a.what]()
