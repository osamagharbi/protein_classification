# Interpretability of HiPatch (SHREC2025, FINAL release)

Which patches drive a prediction, what do the proteins of a class share, and does it mean something biologically?
Model: `r25_inv_bidir` (exactly rotation invariant, k = 64), seeds 1-3. Nothing is retrained.

## The core work is not affected

- Separate clone and branch (`interpretability`); everything new is in `interpret/`. Core files are imported, never edited.
- Outputs go to `$SCRATCH/hipatch_interpret` and `runs/interpret/` of this clone, never to the core checkout.
- `guard.py` (start and end of the jobs): sha256 of every core file of this clone against the frozen commit, and of
  the checkpoints before / after. `step1.py verify` stops everything unless each checkpoint reproduces its recorded test metrics.

## Steps

| Step | What | Gate |
|---|---|---|
| 1 `step1.py` | Occlusion: cut a patch (and its neighbours, and k = 16 / 256 regions) out of the graph, measure the drop of log p. Deletion / insertion curves, seed agreement, untrained-network control, feature groups | G1-G4 in the file header, fixed in advance |
| 2 `step2.py` | Dictionary of local patch types, class signatures (learned on train, tested on test, causal deletion check); patch matching between proteins and consensus maps | runs only if G1, G2, G4 pass |
| 3 `step3.py` | Surfaces placed on their PDB atoms; importance vs DNA / protein / ligand contacts, conservation, residues that differ between sibling classes; correctness of the patch matching | registration fit; spin-test null |

`fetch_pdb.py` downloads the public PDB data (prepost node). Tests: `tests/` (occlusion = core model on physically cut
graphs; matching; alignment and spin-test calibration).

## Facts about the data that limit the claims (RCSB, November 2026)

250 distinct proteins (UniProt) in 98 classes; 52 classes contain one protein. 2,297 of the 2,305 test surfaces are of a
protein that also occurs in training in the same class (by design of the challenge). So every statistic is averaged per
protein first, CIs resample proteins, and "common to a class" often means common to the structures of one protein.

## Jean-Zay

    ./interpret/jz/submit.sh smoke      # dev QoS check + PDB download
    ./interpret/jz/submit.sh step1
    ./interpret/jz/submit.sh step23
