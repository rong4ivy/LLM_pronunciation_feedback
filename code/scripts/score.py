"""Score ladder responses: RA, GA, exact-word rate, and ungrounded feedback rate.

Usage:
  python score.py --responses results/responses_ladder.jsonl
Writes results/utterance_scores.csv and results/summary.csv, and prints the
rating table (RA with RA+/RA-) and the localization table (GA+ and exact-word rate).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import config
import metrics

SUBSETS = {"phoneme_error": config.PHONEME_SUBSET,
           "lexical_stress_error": config.STRESS_SUBSET,
           "temporal_disfluency": config.FLUENCY_SUBSET}
GOLD_KEY = {"phoneme_error": "phoneme_errors", "lexical_stress_error": "stress_errors"}
MODEL_NAMES = {"gemini": "Gemini", "gpt_audio": "GPT-Audio", "qwen": "Qwen"}


def load_responses(path: Path) -> list[dict]:
    """Last record per call_id."""
    latest = {}
    for line in Path(path).open():
        if line.strip():
            rec = json.loads(line)
            latest[rec["call_id"]] = rec
    return list(latest.values())


def load_gold(data_dir: Path = config.DATA_DIR):
    utt = pd.read_csv(data_dir / config.UTTERANCES, dtype={"file_id": str})
    sentences = {f"{r.speaker}/{r.file_id}": r.sentence for r in utt.itertuples()}
    l1 = dict(zip(utt.speaker, utt.l1))
    gold = json.loads((data_dir / config.GOLD_ERRORS).read_text())
    metrics.add_word_positions(gold, sentences)
    labels = {}
    for dim, name in SUBSETS.items():
        sub = pd.read_csv(data_dir / name, dtype={"file_id": str}).dropna(subset=["label"])
        labels[dim] = {(r.speaker, r.file_id): int(r.label) for r in sub.itertuples()}
    return labels, gold, l1


def category(status: str, rating, gold_label: int, n_cited: int, matches: int):
    """What the response tells the learner (phoneme and stress only)."""
    if status != "ok":
        return None
    if rating == 0:
        return "missed" if gold_label == 1 else "correct_no"
    if n_cited == 0:
        return "unlocated"
    return "grounded" if matches > 0 else "confabulated"


def utterance_table(responses: list[dict], data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    labels, gold, l1 = load_gold(data_dir)
    by_key = {(r["model_key"], r["condition"], r["speaker"], str(r["file_id"])): r for r in responses}
    models = sorted({k[0] for k in by_key})
    conds = sorted({k[1] for k in by_key})
    rows = []
    for dim, lab in labels.items():
        for (spk, fid), g in lab.items():
            gold_items = gold.get(f"{spk}/{fid}", {}).get(GOLD_KEY.get(dim, ""), [])
            for model in models:
                for cond in conds:
                    rec = by_key.get((model, cond, spk, fid))
                    row = dict(dim=dim, model=model, cond=cond, speaker=spk, file_id=fid,
                               l1=l1[spk], gold=g, status="missing")
                    if rec is not None:
                        row["status"] = "ok" if rec.get("validation") == "ok" else "invalid"
                    if row["status"] == "ok":
                        block = rec["parsed"][dim]
                        rating = int(block["rating"] == "yes")
                        items = block.get("evidence") or []
                        s = metrics.utterance_score(rating, g, items, gold_items)
                        row.update(rating=rating, correct=int(s["correct"]), ga=s["ga"],
                                   matches=s["matches"], n_cited=s["n_cited"],
                                   confidence=block.get("confidence"))
                        if dim in GOLD_KEY:
                            row["category"] = category("ok", rating, g, s["n_cited"], s["matches"])
                    rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (dim, model, cond), d in df.groupby(["dim", "model", "cond"]):
        ok = d[d.status == "ok"]
        pos, neg = ok[ok.gold == 1], ok[ok.gold == 0]
        claims = ok[(ok.rating == 1) & (ok.n_cited > 0)]
        ra_pos, ra_neg = pos.rating.mean(), 1 - neg.rating.mean()
        row = dict(dim=dim, model=model, cond=cond, n=len(d), valid=len(ok),
                   coverage=len(ok) / len(d), ra_pos=ra_pos, ra_neg=ra_neg,
                   ra=(ra_pos + ra_neg) / 2)
        if dim in GOLD_KEY:
            row.update(ga_pos=pos.ga.mean(), ga=(pos.ga.mean() + neg.ga.mean()) / 2,
                       exact=(pos.ga == 1).mean(),
                       ufr=(claims.matches == 0).mean() if len(claims) else float("nan"),
                       n_claims=len(claims))
        out.append(row)
    return pd.DataFrame(out)


def print_tables(s: pd.DataFrame) -> None:
    s = s.assign(model=s.model.map(MODEL_NAMES).fillna(s.model))
    print("Rating accuracy: RA (RA+/RA-)")
    for dim in SUBSETS:
        d = s[s.dim == dim]
        cell = d.apply(lambda r: f"{r.ra:.2f} ({r.ra_pos:.2f}/{r.ra_neg:.2f})", axis=1)
        print(f"\n{dim}\n" + d.assign(cell=cell).pivot(index="model", columns="cond", values="cell").to_string())
    print("\nLocalization on utterances with an error: GA+ | exact-word rate")
    for dim in GOLD_KEY:
        d = s[s.dim == dim]
        print(f"\n{dim} GA+\n" + d.pivot(index="model", columns="cond", values="ga_pos").round(2).to_string())
        if dim == "phoneme_error":
            print(f"\n{dim} exact words\n" + d.pivot(index="model", columns="cond", values="exact").round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", default=str(config.RESULTS_DIR))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df = utterance_table(load_responses(Path(args.responses)))
    df.to_csv(out / "utterance_scores.csv", index=False)
    s = summarize(df)
    s.to_csv(out / "summary.csv", index=False)
    print_tables(s)


if __name__ == "__main__":
    main()
