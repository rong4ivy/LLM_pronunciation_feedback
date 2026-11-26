"""
22_run_ladder.py — Run the audited C1-C5 evidence ladder on L2-Arctic.

For each utterance in the balanced union x model x condition, one joint call
returns the three binary dimensions (phoneme / lexical-stress / temporal
disfluency). NO L1/gender metadata (main experiment).

  python 22_run_ladder.py --smoke                         # 3 positive probes x models x C1-C5
  python 22_run_ladder.py --run-id formal_clean_v2_20260801
  python 22_run_ladder.py --dry-run --limit 4             # print prompts only

Output -> outputs/responses_ladder_<RUN_ID>.jsonl  (append-only, idempotent)
"""
from __future__ import annotations
import argparse, hashlib, json, re, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

from llm_client import call_llm, resolved_model
import ladder_prompts as LP

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT  = HERE / "outputs"
DATE = time.strftime("%Y%m%d")

DEFAULT_MODELS = ["gemini", "gpt4o", "qwen"]


def make_call_id(spk, fid, cond, model):
    return f"{spk}_{fid}__{cond}__{model}"


def existing_completed_ids(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for line in open(path):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if o.get("validation") in {"ok", "abstention"} and "call_id" in o:
                done.add(o["call_id"])
    return done


def append_jsonl(path: Path, rec: dict, lock: threading.Lock):
    with lock:
        with open(path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def repair_omitted_negative_feedback(parsed, dims=None):
    """Repair one harmless serialization omission without changing diagnosis.

    Some providers omit learner_feedback only when rating=no and evidence is
    empty. Fill that absent string field; never alter ratings or evidence and
    never repair positive or otherwise malformed blocks.
    """
    repaired = False
    if not isinstance(parsed, dict):
        return parsed, repaired
    for dim in (dims or LP.DIMS):
        block = parsed.get(dim)
        if (isinstance(block, dict)
                and set(block) == {"rating", "confidence", "evidence"}
                and block.get("rating") == "no"
                and block.get("evidence") == []):
            block["learner_feedback"] = ""
            repaired = True
    return parsed, repaired


def load_prepared_inputs(union_csv: Path, input_jsonl: Path) -> list[dict]:
    """Load the frozen, separately audited label-free input artifact."""
    records = [json.loads(line) for line in input_jsonl.open() if line.strip()]
    union = pd.read_csv(union_csv, usecols=["speaker", "file_id"])
    expected_ids = set(union["speaker"].astype(str) + "/" + union["file_id"].astype(str))
    record_ids = {record["input_id"] for record in records}
    if len(records) != len(union):
        raise RuntimeError(
            f"expected {len(union)} prepared inputs, found {len(records)}")
    if len({record["input_id"] for record in records}) != len(records):
        raise RuntimeError("duplicate input_id in prepared inputs")
    if record_ids != expected_ids:
        raise RuntimeError("prepared input keys do not match current union")
    for record in records:
        if record.get("schema_version") != LP.PROMPT_SCHEMA_VERSION:
            raise RuntimeError(f"schema mismatch in {record.get('input_id')}")
    return records


def run_one(u: dict, cond: str, model: str, dry: bool,
            run_meta: dict, stress_only: bool = False) -> dict:
    spk, fid = u["speaker"], u["file_id"]
    messages = (LP.build_stress_only_messages(cond, **u["materials"])
                if stress_only else LP.build_messages(cond, **u["materials"]))
    audio = str(ROOT / u["audio_path"]) if LP.USES_AUDIO[cond] else None
    provider, model_id = resolved_model(model, audio is not None)
    base = dict(call_id=make_call_id(spk, fid, cond, model), speaker=spk, file_id=fid,
                condition=cond, model_key=model, provider=provider, model_id=model_id,
                audio_path=audio, ts=int(time.time()), **run_meta)
    if dry:
        return {**base, "messages": messages, "validation": "dry_run"}
    try:
        raw = call_llm(model, messages, audio_path=Path(audio) if audio else None)
    except Exception as ex:                                   # noqa: BLE001
        return {**base, "raw": "", "parsed": None, "validation": f"api_error:{type(ex).__name__}:{ex}"}
    extracted = LP.extract_json(raw)
    parsed = LP.normalize_types(extracted)
    dims = ["lexical_stress_error"] if stress_only else LP.DIMS
    parsed, serialization_repaired = repair_omitted_negative_feedback(parsed, dims)
    ok, reason = (LP.validate_stress_only(parsed) if stress_only else LP.validate(parsed))
    structured_abstention = (isinstance(parsed, dict)
                             and all(str(parsed.get(d, {}).get("rating", "")).strip().lower()
                                     == "insufficient_information" for d in dims)
                             and all(parsed.get(d, {}).get("evidence") == [] for d in dims))
    if not ok and (LP.is_refusal(raw) or structured_abstention):
        return {
            **base,
            "raw": raw,
            "parsed": None,
            "abstention_parsed": parsed,
            "binary": None,
            "validation": "abstention",
            "response_status": "refusal",
            "normalized_abstention": {
                d: {
                    "rating": None,
                    "confidence": None,
                    "evidence": [],
                    "learner_feedback": "",
                }
                for d in dims
            },
        }
    rec = {**base, "raw": raw, "validation": "ok" if ok else reason,
           "response_status": "answered" if ok else "invalid",
           "type_normalized": parsed != extracted,
           "serialization_repaired": serialization_repaired,
           "parsed": parsed if ok else None}
    if ok:
        rec["binary"] = (LP.binarize_stress_only(parsed)
                         if stress_only else LP.binarize(parsed))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--conditions", nargs="+", default=LP.CONDITIONS)
    ap.add_argument("--smoke", action="store_true",
                    help="phoneme/stress/fluency positive probes x models x conditions")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample-csv", default=None,
                    help="Optional CSV containing the speaker/file_id keys to run")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--run-id", default=None,
                    help="Required for a formal run; creates an isolated output namespace")
    ap.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stress-only", action="store_true",
                    help="Return lexical_stress_error only; C1-C5 inputs are unchanged")
    ap.add_argument("--benchmark-dir", default=None,
                    help="Isolated benchmark/results directory; defaults to outputs/")
    args = ap.parse_args()

    benchmark_dir = Path(args.benchmark_dir).resolve() if args.benchmark_dir else OUT
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    union_csv = benchmark_dir / "gold_benchmark_union.csv"
    input_jsonl = benchmark_dir / f"ladder_inputs_{LP.PROMPT_SCHEMA_VERSION}.jsonl"

    if args.run_id is None:
        if args.smoke:
            args.run_id = f"smoke_{LP.PROMPT_SCHEMA_VERSION}_{DATE}"
        elif args.dry_run:
            args.run_id = f"dry_{LP.PROMPT_SCHEMA_VERSION}_{DATE}"
        else:
            ap.error("--run-id is required for a formal run")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id):
        ap.error("--run-id may contain only letters, digits, dot, underscore, and hyphen")
    ladder_jsonl = benchmark_dir / f"responses_ladder_{args.run_id}.jsonl"
    manifest_path = benchmark_dir / f"responses_ladder_{args.run_id}.manifest.json"

    prepared = load_prepared_inputs(union_csv, input_jsonl)
    sample_sha256 = None
    sample_name = None
    if args.sample_csv:
        if args.smoke:
            ap.error("--sample-csv and --smoke cannot be combined")
        sample_path = Path(args.sample_csv)
        sample = pd.read_csv(sample_path, dtype={"file_id": str})
        if not {"speaker", "file_id"} <= set(sample.columns):
            raise ValueError("sample CSV must contain speaker and file_id")
        sample_keys = list(zip(sample["speaker"].astype(str), sample["file_id"].astype(str)))
        if len(sample_keys) != len(set(sample_keys)):
            raise ValueError("duplicate keys in sample CSV")
        indexed = {(record["speaker"], record["file_id"]): record for record in prepared}
        missing = [key for key in sample_keys if key not in indexed]
        if missing:
            raise ValueError(f"sample keys absent from prepared inputs: {missing[:5]}")
        prepared = [indexed[key] for key in sample_keys]
        sample_sha256 = hashlib.sha256(sample_path.read_bytes()).hexdigest()
        sample_name = sample_path.name
    if args.smoke:
        probes = [
            ("gold_phoneme_subset.csv", "phoneme_label"),
            ("gold_stress_subset.csv", "stress_label"),
            ("gold_fluency_subset.csv", "disfluency_candidate"),
        ]
        selected = []
        seen = set()
        indexed = {(record["speaker"], record["file_id"]): record for record in prepared}
        for filename, label in probes:
            candidates = pd.read_csv(benchmark_dir / filename, dtype={"file_id": str})
            for _, row in candidates[candidates[label] == 1].iterrows():
                key = (row["speaker"], row["file_id"])
                if key not in seen and key in indexed:
                    selected.append(indexed[key])
                    seen.add(key)
                    break
        prepared = selected
    print(f"utts={len(prepared)}  models={args.models}  conditions={args.conditions}")

    response_schema = (LP.STRESS_ONLY_SCHEMA_VERSION
                       if args.stress_only else LP.PROMPT_SCHEMA_VERSION)
    run_meta = {
        "run_id": args.run_id,
        "schema_version": response_schema,
        "dimensions": ["lexical_stress_error"] if args.stress_only else LP.DIMS,
        "prompt_source_sha256": hashlib.sha256(
            Path(LP.__file__).read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(union_csv.read_bytes()).hexdigest(),
        "prepared_inputs_sha256": hashlib.sha256(input_jsonl.read_bytes()).hexdigest(),
        "sample_sha256": sample_sha256,
    }
    manifest = {
        **run_meta,
        "created_at": int(time.time()),
        "models": args.models,
        "conditions": args.conditions,
        "n_utterances": len(prepared),
        "sample_csv": sample_name,
        "planned_cells": len(prepared) * len(args.models) * len(args.conditions),
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        immutable = ("schema_version", "prompt_source_sha256", "benchmark_sha256",
                     "prepared_inputs_sha256",
                     "sample_sha256", "dimensions",
                     "conditions", "n_utterances")
        changed = [k for k in immutable if previous.get(k) != manifest.get(k)]
        previous_models = set(previous.get("models", []))
        requested_models = set(args.models)
        if not requested_models or not requested_models <= previous_models:
            changed.append("models")
        if changed:
            raise RuntimeError(
                f"run-id {args.run_id!r} already has an incompatible manifest: {changed}")
        if requested_models != previous_models:
            print(f"subset resume: requested models={args.models}; "
                  f"frozen manifest models={previous.get('models')}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # ALWAYS idempotent: skip cells already ok in the target jsonl, so an
    # accidental re-launch (with or without --resume) never duplicates work.
    done = existing_completed_ids(ladder_jsonl)
    if done:
        print(f"idempotent skip: {len(done)} completed cells in {ladder_jsonl.name}")

    tasks = []
    for ud in prepared:
        for model in args.models:
            for cond in args.conditions:
                cid = make_call_id(ud["speaker"], ud["file_id"], cond, model)
                if cid in done:
                    continue
                tasks.append((ud, cond, model))
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"planned calls: {len(tasks)} (workers={args.workers}) -> {ladder_jsonl.name}")

    if args.dry_run:
        for ud, cond, model in tasks:
            rec = run_one(ud, cond, model, dry=True, run_meta=run_meta,
                          stress_only=args.stress_only)
            print("\n" + "=" * 78 + f"\nCALL {rec['call_id']}  audio={rec['audio_path'] is not None}")
            for m in rec["messages"]:
                print(f"\n--- {m['role'].upper()} ---\n{m['content']}")
        print("\n(dry-run: no API calls)")
        return
    if not tasks:
        print("nothing to do."); return

    lock = threading.Lock()
    t0 = time.time(); n_ok = n_err = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as exd:
        futs = {exd.submit(run_one, ud, cond, model, False, run_meta,
                          args.stress_only): (ud, cond, model)
                for (ud, cond, model) in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            append_jsonl(ladder_jsonl, rec, lock)
            if rec["validation"] == "ok":
                n_ok += 1
            else:
                n_err += 1
                if n_err <= 12:
                    print(f"  ! {rec['call_id']}: {rec['validation'][:80]}")
            if i % 50 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"  {i}/{len(tasks)}  ok={n_ok} err={n_err}  {el:.0f}s  ({i/el:.1f}/s)")
    print(f"done. ok={n_ok} err={n_err}  -> {ladder_jsonl}")


if __name__ == "__main__":
    main()
