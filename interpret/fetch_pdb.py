#!/usr/bin/env python3
"""Download the public PDB data the study needs (Jean-Zay: prepost node, the only nodes with internet).

  names       test_set_final.csv of the organisers: anonymous test id -> PDB entry, entity, chain
              (checked against the committed test labels)
  entities    sequence, name, UniProt accession + residue offsets of every protein (RCSB GraphQL, 100 per request)
  select      which surfaces get a structure: per class up to 20 training surfaces (distinct proteins first)
              and up to 25 test surfaces (unseen PDB entries first, then distinct proteins)
  structures  the chain's atoms and every residue within 5 A of it (RCSB model server), stored as small .npz

Only public PDB ids are sent. Resumable: existing files are kept. 4 parallel requests, with retries.
"""
import argparse
import csv
import io
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[1]
NAMES_URL = "https://shrec2025.drugdesign.fr/files/test_set_final.csv"
GQL = "https://data.rcsb.org/graphql"
MODEL = "https://models.rcsb.org/v1/{pdb}/residueInteraction?label_asym_id={asym}&radius=5&model_nums={model}&encoding=cif&copy_all_categories=false"
NUC = {"A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DU", "DI"}
WATER = {"HOH", "DOD", "WAT"}


def get(url, data=None, tries=4):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
            return urllib.request.urlopen(req, timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                raise
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        time.sleep(3 * 2 ** t)
    raise err


def surfaces(out, labels):
    """[(split, graph id, original name, class)] of every surface."""
    import common as K
    names = K.test_names(Path(out) / "test_names.csv")
    S = [("train", g, g, c) for g, c in K.labels_of("train", labels).items()]
    return S + [("test", g, names[g], c) for g, c in K.labels_of("test", labels).items()]


def cmd_names(a):
    import common as K
    f = Path(a.out) / "test_names.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_bytes(get(NAMES_URL))
    rows = list(csv.DictReader(open(f)))
    mine, theirs = K.labels_of("test"), {r["protein_id"]: int(r["class_id"]) for r in rows}
    if mine != theirs:
        f.rename(f.with_suffix(".bad"))
        sys.exit(f"!! test_set_final.csv ({len(theirs)} rows) does not match the committed test labels ({len(mine)})")
    print(f"names: {len(rows)} test surfaces, labels identical to the committed ones")


def cmd_entities(a):
    import common as K
    f = Path(a.out) / "entities.json"
    ent = json.loads(f.read_text()) if f.exists() else {}
    want = sorted({"{0}_{1}".format(*K.parse_name(n)[:2]) for _, _, n, _ in surfaces(a.out, a.labels)} - set(ent))
    print(f"entities: {len(ent)} cached, {len(want)} to fetch", flush=True)
    q = ("{polymer_entities(entity_ids:%s){rcsb_id entity_poly{pdbx_seq_one_letter_code_can} rcsb_polymer_entity{pdbx_description} "
         "rcsb_polymer_entity_container_identifiers{uniprot_ids} rcsb_polymer_entity_align{reference_database_accession "
         "reference_database_name aligned_regions{entity_beg_seq_id ref_beg_seq_id length}}}}")
    for i in range(0, len(want), 100):
        chunk = want[i:i + 100]
        ids = [e.split("_")[0].upper() + "_" + e.split("_")[1] for e in chunk]
        d = json.loads(get(GQL, json.dumps({"query": q % json.dumps(ids)}).encode()))
        got = {}
        for r in (d.get("data") or {}).get("polymer_entities") or []:
            p, e = r["rcsb_id"].split("_")
            aligns = [x for x in r["rcsb_polymer_entity_align"] or [] if x["reference_database_name"] == "UniProt"]
            got[f"{p.lower()}_{e}"] = {
                "name": r["rcsb_polymer_entity"]["pdbx_description"],
                "seq": (r["entity_poly"]["pdbx_seq_one_letter_code_can"] or "").replace("\n", ""),
                "uniprot": r["rcsb_polymer_entity_container_identifiers"]["uniprot_ids"] or [],
                "align": {x["reference_database_accession"]: [[y["entity_beg_seq_id"], y["ref_beg_seq_id"], y["length"]]
                                                              for y in x["aligned_regions"]] for x in aligns}}
        for e in chunk:
            ent[e] = got.get(e)              # None = entry obsolete / renamed
        if (i // 100) % 10 == 9:
            f.write_text(json.dumps(ent))
            print(f"  {i + len(chunk)}/{len(want)}", flush=True)
    f.write_text(json.dumps(ent))
    print(f"entities: {len(ent)}, missing (obsolete entries): {sum(v is None for v in ent.values())}, "
          f"with UniProt: {sum(bool(v and v['uniprot']) for v in ent.values())}")
    names = defaultdict(Counter)
    for _, _, n, c in surfaces(a.out, a.labels):
        v = ent.get("{0}_{1}".format(*K.parse_name(n)[:2]))
        names[c][v["name"] if v else "(missing)"] += 1
    tab = [{"class_id": c, "surfaces": sum(v.values()), "top_names": " | ".join(f"{k} ({m})" for k, m in v.most_common(3))}
           for c, v in sorted(names.items())]
    with open(Path(a.out) / "class_names.csv", "w", newline="") as g:
        w = csv.DictWriter(g, list(tab[0]))
        w.writeheader()
        w.writerows(tab)


def protein_key(ent, name):
    import common as K
    p, e, *_ = K.parse_name(name)
    v = ent.get(f"{p}_{e}")
    return v["uniprot"][0] if v and v["uniprot"] else (v["seq"] if v else f"{p}_{e}")


def cmd_select(a):
    import common as K
    ent = json.loads((Path(a.out) / "entities.json").read_text())
    S = surfaces(a.out, a.labels)
    train_pdb = {K.parse_name(n)[0] for sp, _, n, _ in S if sp == "train"}
    rng = np.random.default_rng(0)
    by = defaultdict(list)
    for j in rng.permutation(len(S)):
        by[S[j][0], S[j][3]].append(S[j])
    sel = []
    for (sp, c), items in sorted(by.items()):
        cap, seen = (a.n_train if sp == "train" else a.n_test), Counter()
        order = []
        for it in items:                                   # r-th copy of the same protein comes after every (r-1)-th
            k = protein_key(ent, it[2])
            order.append((sp == "test" and K.parse_name(it[2])[0] in train_pdb, seen[k], len(order), it, k))
            seen[k] += 1
        order.sort(key=lambda t: (t[1], t[0], t[2]))
        sel += [{"split": sp, "id": t[3][1], "name": t[3][2], "class_id": c, "protein": t[4], "unseen_pdb": int(sp == "test" and not t[0])}
                for t in order[:cap]]
    with open(Path(a.out) / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    n = Counter(s["split"] for s in sel)
    print(f"selection: {n['train']} training and {n['test']} test surfaces, "
          f"{len({s['protein'] for s in sel})} distinct proteins, {sum(s['unseen_pdb'] for s in sel)} test surfaces from unseen PDB entries")


def parse_cif(text, asym):
    """Atoms of the chain and contact class of its residues (cutoff 4.5 A, other chains of the same
    asymmetric unit only: crystal neighbours are ignored)."""
    cols, rows, on = [], [], False
    for l in io.StringIO(text):
        if l.startswith("_atom_site."):
            cols.append(l.strip().split(".")[1])
            on = True
        elif on and l.startswith(("ATOM", "HETATM")):
            rows.append(l.split())
        elif on and l.startswith("#"):
            break
    ix = {c: i for i, c in enumerate(cols)}
    rows = [r for r in rows if len(r) == len(cols)]
    unit = lambda r: r[ix["label_asym_id"]].split("-")[-1] if "-" in r[ix["label_asym_id"]] else "1_555"
    rows = [r for r in rows if unit(r) == "1_555"]
    base = lambda r: r[ix["label_asym_id"]].split("-")[0]
    xyz = lambda R: np.array([[float(r[ix[c]]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")] for r in R]).reshape(-1, 3)
    mine = [r for r in rows if base(r) == asym and r[ix["label_seq_id"]].isdigit()]
    other = [r for r in rows if base(r) != asym and r[ix["label_comp_id"]] not in WATER]
    if not mine:
        raise ValueError(f"chain {asym} not in the answer")
    kind = np.array([1 if r[ix["label_comp_id"]] in NUC else 2 if r[ix["group_PDB"]] == "ATOM" else 3 for r in other], int)
    seq = np.array([int(r[ix["label_seq_id"]]) for r in mine])
    res = np.unique(seq)
    contact = np.zeros((len(res), 3), bool)                 # nucleic acid, protein, ligand
    if len(other):
        from scipy.spatial import cKDTree
        P = xyz(mine)
        for k in (1, 2, 3):
            O = xyz([o for o, kk in zip(other, kind) if kk == k])
            if len(O):
                near = np.unique(seq[cKDTree(O).query(P)[0] <= 4.5])
                contact[np.searchsorted(res, near), k - 1] = True
    return dict(xyz=xyz(mine).astype(np.float32), seq=seq, heavy=np.array([r[ix["type_symbol"]] != "H" for r in mine]),
                main=np.array([r[ix["label_alt_id"]] in (".", "?", "A") for r in mine]),
                atom=np.array([r[ix["group_PDB"]] == "ATOM" for r in mine]), res=res, contact=contact,
                auth=np.array([int(mine[i][ix["auth_seq_id"]]) for i in np.unique(seq, return_index=True)[1]]))


def cmd_structures(a):
    import common as K
    sel = list(csv.DictReader(open(Path(a.out) / "selection.csv")))
    d = Path(a.out) / "structures"
    d.mkdir(exist_ok=True)
    todo = [s for s in sel if not (d / f"{s['split']}_{s['id']}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"structures: {len(sel)} selected, {len(todo)} to fetch", flush=True)

    def one(s):
        p, _, asym, _, model = K.parse_name(s["name"])
        try:
            arr = parse_cif(get(MODEL.format(pdb=p, asym=asym, model=model)).decode(), asym)
            tmp = d / f".{s['split']}_{s['id']}.npz"
            np.savez_compressed(tmp, **arr)
            tmp.rename(d / f"{s['split']}_{s['id']}.npz")
            return None
        except Exception as e:  # noqa: BLE001
            return f"{s['name']}: {type(e).__name__} {str(e)[:80]}"
    bad, t0 = [], time.time()
    with ThreadPoolExecutor(4) as ex:
        for i, f in enumerate(as_completed([ex.submit(one, s) for s in todo]), 1):
            if f.result():
                bad.append(f.result())
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}  failed {len(bad)}  {(time.time() - t0) / 60:.0f} min", flush=True)
    (Path(a.out) / "structures_failed.txt").write_text("\n".join(bad))
    have = len(list(d.glob("[!.]*.npz")))
    print(f"structures: {have} available, {len(bad)} failed this time (see structures_failed.txt)")
    if have < 0.8 * len(sel) and not a.limit:
        sys.exit("!! fewer than 80 % of the selected structures: resubmit to retry the failed ones")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="+", choices=["names", "entities", "select", "structures"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=str(REPO / "data_labels" / "shrec25_final"))
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--n-test", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    for w in a.what:
        {"names": cmd_names, "entities": cmd_entities, "select": cmd_select, "structures": cmd_structures}[w](a)
