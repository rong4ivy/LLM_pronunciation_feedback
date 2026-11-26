"""Item-level agreement between C4 with audio and C4 without audio (same model, same utterance)."""
import json, re, importlib.util, pandas as pd
B = "outputs/20261005_balanced609_visible/"
spec = importlib.util.spec_from_file_location("gs", "25_grounded_scorer.py")
GS = importlib.util.module_from_spec(spec); spec.loader.exec_module(GS)
lab = pd.read_csv(B + "gold_phoneme_subset.csv", dtype={"file_id": str})
keys = {(r.speaker, r.file_id): r.phoneme_label for r in lab.itertuples()}

def load(path, cond):
    recs, _ = GS.load_responses(path); out = {}
    for o in recs.values():
        k = (o["speaker"], o["file_id"])
        if o["condition"] != cond or o.get("validation") != "ok" or k not in keys: continue
        b = o["parsed"]["phoneme_error"]
        words = frozenset(re.sub(r"[^a-z]", "", str(e.get("word", "")).lower())
                          for e in (b.get("evidence") or []) if isinstance(e, dict)) if b["rating"] == "yes" else frozenset()
        pairs = frozenset((re.sub(r"[^a-z]", "", str(e.get("word", "")).lower()), str(e.get("canonical_phone")).upper(), str(e.get("produced_phone")).upper())
                          for e in (b.get("evidence") or []) if isinstance(e, dict)) if b["rating"] == "yes" else frozenset()
        out[(o["model_key"], k)] = (b["rating"], words, pairs)
    return out

A = load(B + "responses_ladder_revised_c1c5_v2f_20261010.jsonl", "C4")
N = load("outputs/20261125_rebuttal/responses_c4na_merged.jsonl", "C4NA")
for m in ["gemini", "qwen"]:
    ks = [k for (mm, k) in N if mm == m and (m, k) in A]
    same_r = sum(A[(m, k)][0] == N[(m, k)][0] for k in ks)
    same_w = sum(A[(m, k)][0] == N[(m, k)][0] and A[(m, k)][1] == N[(m, k)][1] for k in ks)
    same_p = sum(A[(m, k)][0] == N[(m, k)][0] and A[(m, k)][2] == N[(m, k)][2] for k in ks)
    pos = [k for k in ks if keys[k] == 1]
    same_w_pos = sum(A[(m, k)][0] == N[(m, k)][0] and A[(m, k)][1] == N[(m, k)][1] for k in pos)
    print(f"{m}: n={len(ks)}  same rating {same_r/len(ks):.3f}  same rating+same word set {same_w/len(ks):.3f}"
          f"  (error utts only {same_w_pos/len(pos):.3f})  same rating+identical claims (word,phones) {same_p/len(ks):.3f}")
