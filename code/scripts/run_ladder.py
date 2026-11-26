"""Query the models on the evidence ladder (C1-C5).

Each input record (one line of DATA_DIR/ladder_inputs.jsonl) holds speaker, file_id,
audio_path (relative to AUDIO_ROOT), and the evidence strings produced by
prompts.build_input_materials plus the target sentence. One call per utterance,
model, and condition; finished calls are skipped, so an interrupted run can be resumed.

Usage:
  python run_ladder.py --out results/responses_ladder.jsonl [--models gemini qwen] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config
import prompts
from llm_client import call_llm, model_id


def load_inputs() -> list[dict]:
    path = config.DATA_DIR / config.LADDER_INPUTS
    return [json.loads(line) for line in path.open() if line.strip()]


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {r["call_id"] for r in map(json.loads, path.open()) if r.get("validation") == "ok"}


def run_one(inp: dict, cond: str, model: str) -> dict:
    rec = dict(call_id=f"{inp['speaker']}_{inp['file_id']}__{cond}__{model}",
               speaker=inp["speaker"], file_id=str(inp["file_id"]), condition=cond,
               model_key=model, model_id=model_id(model), ts=int(time.time()))
    messages = prompts.build_messages(cond, **inp["materials"])
    try:
        raw = call_llm(model, messages, audio_path=config.AUDIO_ROOT / inp["audio_path"])
    except Exception as err:  # noqa: BLE001
        return {**rec, "raw": "", "parsed": None, "validation": f"api_error:{err}"}
    parsed = prompts.normalize_types(prompts.extract_json(raw))
    ok, reason = prompts.validate(parsed)
    return {**rec, "raw": raw, "parsed": parsed if ok else None,
            "validation": "ok" if ok else reason}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(config.MODELS))
    ap.add_argument("--conditions", nargs="+", default=prompts.CONDITIONS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="print one prompt per condition")
    args = ap.parse_args()
    inputs = load_inputs()
    if args.dry_run:
        for cond in args.conditions:
            for m in prompts.build_messages(cond, **inputs[0]["materials"]):
                print(f"--- {cond} {m['role']} ---\n{m['content']}\n")
        return
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(out)
    tasks = [(inp, c, m) for inp in inputs for m in args.models for c in args.conditions
             if f"{inp['speaker']}_{inp['file_id']}__{c}__{m}" not in done]
    print(f"{len(tasks)} calls ({len(done)} already done)")
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(run_one, *t) for t in tasks]), 1):
            rec = fut.result()
            with lock, out.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(tasks)}")


if __name__ == "__main__":
    main()
