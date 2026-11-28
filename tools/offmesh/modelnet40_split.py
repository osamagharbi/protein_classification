#!/usr/bin/env python3
"""Write the official ModelNet40 train / test label files from the archive's folder layout.

ModelNet40.zip (https://modelnet.cs.princeton.edu/ModelNet40.zip, 2,039,180,837 bytes) stores each
mesh as ModelNet40/<class>/<train|test>/<class>_<nnnn>.off: 12,311 meshes, 40 classes, 9,843 train
and 2,468 test (the split every ModelNet40 paper uses). Class ids follow the alphabetical order of
the class names (airplane = 0 ... xbox = 39), as in PointNet's shape_names.txt. There is no
validation file: the runs train on the whole training set for a fixed number of epochs (--no-val).

The files are committed under data_labels/modelnet40/official; jeanzay/build_modelnet40.slurm
regenerates them from the downloaded archive and stops if they differ.

  python tools/offmesh/modelnet40_split.py --zip $SCRATCH/offmesh_src/ModelNet40.zip
"""
import argparse
import csv
import importlib.util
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


def write_split(names, out=OUT):
    members = _members(names)
    classes = sorted({c for c, _, _ in members.values()})
    counts = {}
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        rows = sorted(((g, classes.index(c), c) for g, (c, s, _) in members.items() if s == split),
                      key=lambda r: (r[1], r[0]))
        with (out / f"{split}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["protein_id", "class_id", "class_name"])
            w.writerows(rows)
        counts[split] = len(rows)
    counts["classes"] = len(classes)
    print(f"modelnet40 official split: train {counts['train']} test {counts['test']} classes {counts['classes']}"
          f" -> {out.relative_to(REPO)}")
    if counts != EXPECT:
        raise SystemExit(f"!! expected {EXPECT}, got {counts}")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="the official ModelNet40.zip")
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as zf:
        write_split(zf.namelist())


if __name__ == "__main__":
    main()
