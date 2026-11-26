"""
grounded_gold.py — Structured per-utterance GOLD evidence for grounding.

For each union utterance, from the human L2-Arctic alignment
(l2_phoneme_labels.csv), build the actual error TOKENS the model's cited
evidence is scored against:

  phoneme_errors : [{word, word_index, phone_position, canonical_phone,
                     produced_phone, error_type, start_s, end_s}]
                   (error_type in substitution/deletion/addition; unknown_* excluded)
  stress_errors  : [{word, word_index, canonical_stress_pattern,
                     produced_stress_pattern, polysyllabic}]
                   (one object per word whose canonical and produced stress
                    patterns differ; patterns follow canonical-vowel order)
  fluency_events : [{event_type, start_s, end_s, duration_s, word_before, word_after}]
                   (inter-phone gaps >= GAP_MIN_S; word_internal_pause vs long_pause)

word_index is 0-based over contiguous word runs; phone_position is 1-based within
the word. Cached to outputs/grounded_gold.json (keyed "speaker/file_id").
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
PHONE_CSV = ROOT / "aligned_data" / "l2_phoneme_labels.csv"

VOWELS = {"AA","AE","AH","AO","AW","AY","EH","ER","EY","IH","IY","OW","OY","UH","UW"}
REAL_ERR = {"substitution", "deletion", "addition"}
GAP_MIN_S = 0.25       # gold pause event threshold (countable pause)
SEVERE_S = 1.00


def _norm_phone(p):
    if pd.isna(p):
        return None
    import re
    return re.sub(r"\d+$", "", str(p).upper().strip())


def build_one(g: pd.DataFrame) -> dict:
    g = g.sort_values("phone_idx").copy()
    words = g["word"].astype(str)
    g["_run"] = (words != words.shift()).cumsum()
    # word_index (0-based) per run
    run_to_idx = {run: i for i, run in enumerate(g["_run"].unique())}
    g["_widx"] = g["_run"].map(run_to_idx)

    phoneme_errors, stress_errors = [], []
    for run, wg in g.groupby("_run", sort=True):
        wg = wg.sort_values("phone_idx")
        for _, r in wg.iterrows():
            et = str(r["error_type"])
            word = str(r["word"]); widx = int(r["_widx"])
            if et in REAL_ERR:
                canonical_phone = _norm_phone(r["canonical"])
                produced_phone = _norm_phone(r["produced"])
                # Starred same-phone deviations are human distortion labels,
                # not representable substitution/deletion/addition evidence in
                # the frozen response schema. Keep them out of this gold key.
                if (et == "substitution" and canonical_phone is not None
                        and produced_phone is not None
                        and canonical_phone == produced_phone):
                    continue
                phoneme_errors.append(dict(
                    word=word, word_index=widx,
                    phone_position=int(r["phone_pos_in_word"]) if pd.notna(r["phone_pos_in_word"]) else None,
                    canonical_phone=canonical_phone,
                    produced_phone=produced_phone,
                    error_type=et,
                    start_s=round(float(r["start"]), 3) if pd.notna(r["start"]) else None,
                    end_s=round(float(r["end"]), 3) if pd.notna(r["end"]) else None))

        stress_rows = wg[
            wg["canonical"].astype(str).str.upper().isin(VOWELS)
            & wg["canonical_stress"].notna()
            & wg["produced_stress"].notna()
        ]
        canonical_pattern = [int(float(x)) for x in stress_rows["canonical_stress"]]
        produced_pattern = [int(float(x)) for x in stress_rows["produced_stress"]]
        # Preserve both monosyllabic stress-level mismatches and polysyllabic
        # relocations/level changes, but represent each erroneous word once.
        if canonical_pattern and canonical_pattern != produced_pattern:
            first = stress_rows.iloc[0]
            stress_errors.append(dict(
                word=str(first["word"]), word_index=int(first["_widx"]),
                canonical_stress_pattern=canonical_pattern,
                produced_stress_pattern=produced_pattern,
                polysyllabic=bool(len(canonical_pattern) >= 2)))

    # fluency gold events from inter-phone gaps (produced phones only)
    fluency_events = []
    gp = g[g["produced"].notna() & (g["produced"].astype(str).str.strip() != "")]
    gp = gp.sort_values("start")
    prev = None
    for _, r in gp.iterrows():
        st, en = float(r["start"]), float(r["end"])
        if prev is not None:
            gap = st - prev["end"]
            if gap >= GAP_MIN_S:
                same_word = (prev["run"] == r["_run"])
                fluency_events.append(dict(
                    event_type="word_internal_pause" if same_word else "long_pause",
                    start_s=round(prev["end"], 3), end_s=round(st, 3),
                    duration_s=round(gap, 3),
                    word_before=str(prev["word"]), word_after=str(r["word"]),
                    severe=bool(gap >= SEVERE_S)))
        prev = {"end": en, "run": r["_run"], "word": r["word"]}

    return dict(phoneme_errors=phoneme_errors, stress_errors=stress_errors,
                fluency_events=fluency_events)


def build_all(union_csv: Path) -> dict:
    ph = pd.read_csv(PHONE_CSV)
    ph["file_id"] = ph["file_id"].astype(str).str.replace(r"^arctic_", "", regex=True)
    union = pd.read_csv(union_csv)
    gold = {}
    for _, u in union.iterrows():
        spk, fid = u["speaker"], u["file_id"]
        g = ph[(ph["speaker"] == spk) & (ph["file_id"] == fid)]
        gold[f"{spk}/{fid}"] = build_one(g)
    return gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", default=None)
    args = parser.parse_args()
    benchmark_dir = Path(args.benchmark_dir).resolve() if args.benchmark_dir else OUT
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    union_csv = benchmark_dir / "gold_benchmark_union.csv"
    gold_json = benchmark_dir / "grounded_gold.json"
    gold = build_all(union_csv)
    gold_json.write_text(json.dumps(gold, ensure_ascii=False))
    npe = sum(len(v["phoneme_errors"]) for v in gold.values())
    nse = sum(len(v["stress_errors"]) for v in gold.values())
    nfe = sum(len(v["fluency_events"]) for v in gold.values())
    print(f"gold utts: {len(gold)}  phoneme_errs={npe}  stress_errs={nse}  fluency_events={nfe}")
    print("wrote", gold_json)


if __name__ == "__main__":
    main()
