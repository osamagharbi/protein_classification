#!/usr/bin/env python3
"""Write the official ModelNet40 train / test label files from the archive's folder layout.

ModelNet40.zip (https://modelnet.cs.princeton.edu/ModelNet40.zip, 2,039,180,837 bytes) stores each
mesh as ModelNet40/<class>/<train|test>/<class>_<nnnn>.off: 12,311 meshes, 40 classes, 9,843 train
and 2,468 test (the split every ModelNet40 paper uses). Class ids follow the alphabetical order of
the class names (airplane = 0 ... xbox = 39), as in PointNet's shape_names.txt. There is no
validation file: the runs train on the whole training set for a fixed number of epochs (--no-val).

The files are committed under data_labels/modelnet40/official. jeanzay/build_modelnet40.slurm runs
--check: it regenerates them from the downloaded archive in memory and stops if they differ from the
committed ones (content compared line by line, nothing written, no git needed on the compute node).

  python tools/offmesh/modelnet40_split.py --zip $SCRATCH/offmesh_src/ModelNet40.zip           # write
  python tools/offmesh/modelnet40_split.py --zip $SCRATCH/offmesh_src/ModelNet40.zip --check   # verify
"""
import argparse
import csv
import importlib.util
import io
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data_labels" / "modelnet40" / "official"
EXPECT = {"train": 9843, "test": 2468, "classes": 40}


def _members(names):
    # prepare_off_hierarchy.modelnet40_members, loaded without running the module as a script
    spec = importlib.util.spec_from_file_location("_poh", REPO / "prepare_off_hierarchy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.modelnet40_members(names)


def split_texts(names):
    """{split: csv text} and the counts, from the archive's member names."""
    members = _members(names)
    classes = sorted({c for c, _, _ in members.values()})
    texts, counts = {}, {}
    for split in ("train", "test"):
        rows = sorted(((g, classes.index(c), c) for g, (c, s, _) in members.items() if s == split),
                      key=lambda r: (r[1], r[0]))
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["protein_id", "class_id", "class_name"])
        w.writerows(rows)
        texts[split], counts[split] = buf.getvalue(), len(rows)
    counts["classes"] = len(classes)
    return texts, counts


def _first_difference(have, want):
    a, b = have.splitlines(), want.splitlines()
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    line = lambda ls: repr(ls[i]) if i < len(ls) else "<end of file>"
    return f"{len(a)} committed lines vs {len(b)} from the archive; line {i + 1}: {line(a)} vs {line(b)}"


def write_split(names, out=OUT, check=False):
    texts, counts = split_texts(names)
    print(f"modelnet40 official split: train {counts['train']} test {counts['test']} classes {counts['classes']}")
    if counts != EXPECT:
        raise SystemExit(f"!! expected {EXPECT}, got {counts}")
    if check:   # compare contents line by line (line endings ignored); writes nothing
        bad = []
        for split, text in texts.items():
            f = out / f"{split}.csv"
            have = open(f, newline="").read() if f.exists() else ""
            if have.splitlines() != text.splitlines():
                bad.append(f"{f}: {_first_difference(have, text)}")
        if bad:
            raise SystemExit("!! split differs from the committed files:\n  " + "\n  ".join(bad))
        print(f"  VERIFIED: identical to the committed files in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        for split, text in texts.items():
            with open(out / f"{split}.csv", "w", newline="") as f:
                f.write(text)
        print(f"  written to {out}")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="the official ModelNet40.zip")
    ap.add_argument("--check", action="store_true", help="verify the committed files instead of writing them")
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as zf:
        write_split(zf.namelist(), check=a.check)


if __name__ == "__main__":
    main()
