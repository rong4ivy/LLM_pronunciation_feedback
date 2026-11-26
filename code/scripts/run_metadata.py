"""Speaker-label ablation and output-protocol comparison (phoneme task).

Each utterance in DATA_DIR/metadata_sample.csv (speaker, file_id, l1, gender) is run
at C1, C2, and C5 with no speaker label, the true L1 and gender, or a different L1
with the true gender, under the located protocol (as in the main experiment) and the
phones-only protocol. The different L1 is the next L1 in alphabetical order.

Usage:
  python run_metadata.py --out results/responses_metadata.jsonl
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

import config
import prompts
from llm_client import call_llm, model_id
from run_ladder import done_ids, load_inputs

CONDS = ["C1", "C2", "C5"]
LABELS = ["none", "true_l1", "wrong_l1"]
PROTOCOLS = {"located": "localized", "phones_only": "list"}


def speaker_label(row: dict, label: str, next_l1: dict):
    if label == "none":
        return None
    return (row["l1"] if label == "true_l1" else next_l1[row["l1"]], row["gender"])


def run_one(row, inp, cond, label, protocol, model, next_l1) -> dict:
    lab = speaker_label(row, label, next_l1)
    rec = dict(call_id=f"{row['speaker']}_{row['file_id']}__{cond}__{model}__{label}__{protocol}",
               speaker=row["speaker"], file_id=str(row["file_id"]), condition=cond,
               label=label, protocol=protocol, true_l1=row["l1"], true_gender=row["gender"],
               displayed_l1=lab[0] if lab else None, model_key=model, model_id=model_id(model),
               ts=int(time.time()))
    fmt = PROTOCOLS[protocol]
    messages = prompts.build_phoneme_only_messages(fmt, cond, inp["materials"], lab)
    try:
        raw = call_llm(model, messages, audio_path=config.AUDIO_ROOT / inp["audio_path"])
    except Exception as err:  # noqa: BLE001
        return {**rec, "raw": "", "parsed": None, "validation": f"api_error:{err}"}
    parsed = prompts.normalize_types(prompts.extract_json(raw))
    ok, reason = prompts.validate_phoneme_only(parsed, fmt)
    return {**rec, "raw": raw, "parsed": parsed if ok else None,
            "validation": "ok" if ok else reason}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(config.MODELS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    sample = pd.read_csv(config.DATA_DIR / config.METADATA_SAMPLE, dtype={"file_id": str})
    l1s = sorted(sample.l1.unique())
    next_l1 = {l1: l1s[(i + 1) % len(l1s)] for i, l1 in enumerate(l1s)}
    inputs = {(r["speaker"], str(r["file_id"])): r for r in load_inputs()}
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(out)
    tasks = [(row, inputs[(row["speaker"], row["file_id"])], c, lab, p, m)
             for row in sample.to_dict("records") for c in CONDS for lab in LABELS
             for p in PROTOCOLS for m in args.models
             if f"{row['speaker']}_{row['file_id']}__{c}__{m}__{lab}__{p}" not in done]
    print(f"{len(tasks)} calls ({len(done)} already done)")
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(run_one, *t, next_l1) for t in tasks]), 1):
            rec = fut.result()
            with lock, out.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(tasks)}")


if __name__ == "__main__":
    main()
