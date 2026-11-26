"""
81_phone_level_diagnosis.py — Phone-level diagnosis scoring (rebuttal, 2026-11-25).

Reviewers asked whether the word-level GA hides wrong phonetic diagnoses. This script
re-scores the EXISTING ladder responses (no new API calls) at the phone level.

On gold-positive phoneme utterances that the model rated "yes":
  word_hit      cited item names a mispronounced word (same rule as GA)
  pair_ok       ... AND its (canonical_phone, produced_phone) equals a gold error in that word
                (phone_position is NOT required: models index positions inconsistently)
  type_ok       ... AND its error_type equals that gold error's type
  full_ok       pair_ok and type_ok
Per-utterance F1 is computed with one-to-one matching at three levels:
  GA_word (paper's GA+), GA_pair (word + phone pair), GA_full (word + pair + type).
Deletion: produced phone empty; addition: canonical phone empty (null/""/"-"/"none" -> "").

Output: outputs/20261125_rebuttal/phone_level_diagnosis.{csv,md}
"""
from __future__ import annotations
import argparse, collections, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import grounded_metrics as GM
import importlib.util

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gs", HERE / "25_grounded_scorer.py")
GS = importlib.util.module_from_spec(spec); spec.loader.exec_module(GS)

EMPTY = {"", "-", "NONE", "NULL", "Ø", "∅", "SIL", "<EPS>", "EPS"}
COND_MAP = {"C1": "C1", "C2": "C2", "C3": "C3", "C4": "C4", "C5": "C5"}


def ph(p):
    s = GM.norm_phone(p) if p is not None else ""
    return "" if s.upper() in EMPTY else s


def match(item, gt):
    w = GM._word_matches(item, gt)
    if not w:
        return 0, 0, 0
    pair = ph(item.get("canonical_phone")) == ph(gt.get("canonical_phone")) and \
           ph(item.get("produced_phone")) == ph(gt.get("produced_phone"))
    typ = str(item.get("error_type", "")).strip().lower() == str(gt.get("error_type", "")).strip().lower()
    return 1, int(pair), int(pair and typ)


def f1(m, c, g):
    if m == 0 or c == 0 or g == 0:
        return 0.0
    p, r = m / c, m / g
    return 2 * p * r / (p + r)


def best(matrix):
    if matrix.size == 0:
        return 0
    r, c = linear_sum_assignment(-matrix)
    return int(matrix[r, c].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", default="outputs/20261005_balanced609_visible")
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--out", default="outputs/20261125_rebuttal")
    ap.add_argument("--tag", default="ladder")
    a = ap.parse_args()
    B = Path(a.benchmark_dir)
    J = Path(a.jsonl) if a.jsonl else B / "responses_ladder_revised_c1c5_v2f_20261010.jsonl"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    gold = json.loads((B / "grounded_gold.json").read_text())
    GS.add_gold_word_occurrences(gold, B / "gold_benchmark_union.csv")
    lab = pd.read_csv(B / "gold_phoneme_subset.csv")
    labels = {(r.speaker, r.file_id): int(r.phoneme_label) for r in lab.itertuples()}
    recs, _ = GS.load_responses(J)

    rows, neg = [], []
    for o in recs.values():
        if o.get("validation") != "ok":
            continue
        key = (o["speaker"], o["file_id"])
        blk = (o.get("parsed") or {}).get("phoneme_error") or {}
        if labels.get(key) == 0:
            neg.append(dict(spk=key[0], fid=key[1], model=o["model_key"], cond=o["condition"],
                            said_no=int(str(blk.get("rating", "")).lower() == "no")))
            continue
        if labels.get(key) != 1:
            continue
        if str(blk.get("rating", "")).lower() != "yes":
            rows.append(dict(spk=key[0], fid=key[1], model=o["model_key"], cond=o["condition"], rated_yes=0))
            continue
        items = [x for x in (blk.get("evidence") or []) if isinstance(x, dict)]
        gts = gold[f"{key[0]}/{key[1]}"]["phoneme_errors"]
        n_c, n_g = len(items), len(gts)
        M = np.zeros((3, n_c, n_g), dtype=int)
        for i, it in enumerate(items):
            for j, gt in enumerate(gts):
                M[:, i, j] = match(it, gt)
        # claim-level: does each cited item hit ANY gold error at each level
        hit = M.max(axis=2) if n_g else np.zeros((3, n_c), dtype=int)
        rows.append(dict(spk=key[0], fid=key[1], model=o["model_key"], cond=o["condition"], rated_yes=1,
                         n_cited=n_c, n_gold=n_g,
                         c_word=int(hit[0].sum()) if n_c else 0,
                         c_pair=int(hit[1].sum()) if n_c else 0,
                         c_full=int(hit[2].sum()) if n_c else 0,
                         ga_word=f1(best(M[0]), n_c, n_g),
                         ga_pair=f1(best(M[1]), n_c, n_g),
                         ga_full=f1(best(M[2]), n_c, n_g)))
    d = pd.DataFrame(rows)
    d.to_csv(out / f"phone_level_rows_{a.tag}.csv", index=False)
    pd.DataFrame(neg).to_csv(out / f"phone_level_neg_rows_{a.tag}.csv", index=False)
    # GA+ in the paper = mean over ALL gold-positive answered utts (rating-gated: "no" -> 0)
    for c in ["ga_word", "ga_pair", "ga_full"]:
        d[c] = d[c].fillna(0.0)
    g = d.groupby(["model", "cond"])
    s = pd.DataFrame({
        "n_pos": g.size(),
        "RA+": g["rated_yes"].mean(),
        "GA+_word": g["ga_word"].mean(),
        "GA+_pair": g["ga_pair"].mean(),
        "GA+_full": g["ga_full"].mean(),
        "cited": g["n_cited"].sum(),
        "word_hit/cited": g["c_word"].sum() / g["n_cited"].sum(),
        "pair_ok/word_hit": g["c_pair"].sum() / g["c_word"].sum(),
        "full_ok/word_hit": g["c_full"].sum() / g["c_word"].sum(),
        "exact_word(GA=1)": g["ga_word"].apply(lambda x: (x >= 0.999).mean()),
        "exact_full(GA=1)": g["ga_full"].apply(lambda x: (x >= 0.999).mean()),
    }).round(3)
    ng = pd.DataFrame(neg).groupby(["model", "cond"])
    s.insert(1, "RA-", ng["said_no"].mean().round(3))
    s.insert(0, "n_neg", ng.size())
    s = s.reset_index()
    s.to_csv(out / f"phone_level_diagnosis_{a.tag}.csv", index=False)
    (out / f"phone_level_diagnosis_{a.tag}.md").write_text(s.to_markdown(index=False))
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
