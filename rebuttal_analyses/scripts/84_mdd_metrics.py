"""
84_mdd_metrics.py — Standard MDD metrics for the LLM phoneme claims (rebuttal 2026-11-25).

Follows the usual MDD hierarchy (true/false rejection, correct diagnosis / diagnosis error):
  a claimed error DETECTS a gold error if it names the same word (same occurrence rule as GA)
  and the same canonical phone (substitution/deletion) or is an addition in that word;
  matching is one-to-one (Hungarian) within each utterance.
  TR  = gold errors detected            FR = claims matching no gold error (false rejections)
  FA  = gold errors not detected        CD = TR whose produced phone (incl. deletion = empty) is also right
  Precision = TR/(TR+FR)   Recall = TR/(TR+FA)   F1   Diagnosis accuracy = CD/TR
  Detection+diagnosis F1 uses CD in place of TR.
All answered utterances of the 260-utterance phoneme subset count (error-free utterances add FR only).
A "no" rating contributes no claims. Phone position is not used.

Usage: python 84_mdd_metrics.py [--jsonl FILE] [--tag NAME]
Output: outputs/20261125_rebuttal/mdd_metrics_<tag>.{csv,md} and per-utterance counts.
"""
from __future__ import annotations
import argparse, json, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import grounded_metrics as GM

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gs", HERE / "25_grounded_scorer.py")
GS = importlib.util.module_from_spec(spec); spec.loader.exec_module(GS)
spec = importlib.util.spec_from_file_location("pl", HERE / "81_phone_level_diagnosis.py")
PL = importlib.util.module_from_spec(spec); spec.loader.exec_module(PL)
ph = PL.ph


def etype(x):
    return str(x.get("error_type", "")).strip().lower()


def detects(item, gt):
    if not GM._word_matches(item, gt):
        return False
    if gt["error_type"] == "addition":
        return etype(item) == "addition" or (ph(item.get("canonical_phone")) == "" and ph(item.get("produced_phone")) != "")
    return ph(item.get("canonical_phone")) == ph(gt.get("canonical_phone")) and etype(item) != "addition"


def diagnoses(item, gt):
    return ph(item.get("produced_phone")) == ph(gt.get("produced_phone"))


def score_utt(items, gts):
    nc, ng = len(items), len(gts)
    if nc == 0 or ng == 0:
        return dict(TR=0, CD=0, FR=nc, FA=ng)
    M = np.array([[2 * detects(i, g) + (detects(i, g) and diagnoses(i, g)) for g in gts] for i in items])
    r, c = linear_sum_assignment(-M)
    tr = int((M[r, c] >= 2).sum()); cd = int((M[r, c] == 3).sum())
    return dict(TR=tr, CD=cd, FR=nc - tr, FA=ng - tr)


def summarize(d):
    TR, CD, FR, FA = (d[k].sum() for k in ["TR", "CD", "FR", "FA"])
    P = TR / (TR + FR) if TR + FR else np.nan
    R = TR / (TR + FA)
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    Pd = CD / (CD + FR + (TR - CD)) if (TR + FR) else np.nan   # claims fully right / all claims
    Rd = CD / (TR + FA)
    F1d = 2 * Pd * Rd / (Pd + Rd) if Pd + Rd else 0.0
    return pd.Series(dict(claims=int(TR + FR), gold=int(TR + FA), precision=P, recall=R, F1=F1,
                          diag_acc=CD / TR if TR else np.nan, P_diag=Pd, R_diag=Rd, F1_diag=F1d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", default="outputs/20261005_balanced609_visible")
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--tag", default="ladder")
    ap.add_argument("--out", default="outputs/20261125_rebuttal")
    a = ap.parse_args()
    B = Path(a.benchmark_dir)
    J = Path(a.jsonl) if a.jsonl else B / "responses_ladder_revised_c1c5_v2f_20261010.jsonl"
    gold = json.loads((B / "grounded_gold.json").read_text())
    GS.add_gold_word_occurrences(gold, B / "gold_benchmark_union.csv")
    lab = pd.read_csv(B / "gold_phoneme_subset.csv", dtype={"file_id": str})
    labels = {(r.speaker, r.file_id): int(r.phoneme_label) for r in lab.itertuples()}
    recs, _ = GS.load_responses(J)
    rows = []
    for o in recs.values():
        key = (o["speaker"], o["file_id"])
        if o.get("validation") != "ok" or key not in labels:
            continue
        blk = (o.get("parsed") or {}).get("phoneme_error") or {}
        yes = str(blk.get("rating", "")).lower() == "yes"
        items = [x for x in (blk.get("evidence") or []) if isinstance(x, dict)] if yes else []
        gts = gold[f"{key[0]}/{key[1]}"]["phoneme_errors"] if labels[key] == 1 else []
        rows.append(dict(spk=key[0], fid=key[1], model=o["model_key"], cond=o["condition"],
                         label=labels[key], **score_utt(items, gts)))
    d = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / f"mdd_rows_{a.tag}.csv", index=False)
    s = d.groupby(["model", "cond"]).apply(summarize, include_groups=False).round(3).reset_index()
    s.to_csv(out / f"mdd_metrics_{a.tag}.csv", index=False)
    (out / f"mdd_metrics_{a.tag}.md").write_text(s.to_markdown(index=False))
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
