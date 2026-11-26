"""
25_grounded_scorer.py — Clean deterministic scoring of a C1-C5 ladder run.

Locks thresholds, matching rules, and gold hashes in
outputs/scorer_manifest_<run>.json. EAC is intentionally excluded because
audio-derived evidence is implicit and not field-comparable across conditions.

Reports, per model x condition x dimension:
  RA           : macro-F1, balanced-acc, MCC, sensitivity, specificity — in two
                 variants (answered-only, abstention-as-error). Abstention is
                 never turned into "no"; coverage reported separately.
  GA           : rating-gated three-level {0, 0.5, 1} score with one-to-one
                 exhaustive localization. Missing/extra evidence prevents 1.
  Diagnostics  : word/fine localization precision and recall; phone/stress
                 pair and error type are separate and do not enter GA.
  Negatives    : grounded-negative rate + false-localization rate on gold negatives.

Usage: python 25_grounded_scorer.py --jsonl outputs/responses_ladder_<run>.jsonl
"""
from __future__ import annotations
import argparse, collections, glob, hashlib, json, re, time
from pathlib import Path
import pandas as pd

import grounded_metrics as GM

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
ROOT = HERE.parent
PHONE_CSV = ROOT / "aligned_data" / "l2_phoneme_labels.csv"
CONDS = list(GM.OBTAINABLE)
DIM_SUBSET = {
    "phoneme_error":        ("gold_phoneme_subset.csv", "phoneme_label", "phoneme_errors"),
    "lexical_stress_error": ("gold_stress_subset.csv",  "stress_label",  "stress_errors"),
    "temporal_disfluency":  ("gold_fluency_subset.csv",  "disfluency_candidate", "fluency_events"),
}
# --fluency-gold: provisional pause-based candidates (default) or human consensus
# from 42_build_human_fluency_gold.py (A/B disagreements are empty -> excluded).
# Fluency localization gold (fluency_events) stays the pause-alignment events.
FLUENCY_GOLD = {
    "candidate": ("gold_fluency_subset.csv",       "disfluency_candidate"),
    "human_p1":  ("gold_fluency_subset_human.csv", "disfluency_human_p1"),
    "human_p2":  ("gold_fluency_subset_human.csv", "disfluency_human_p2"),
    # 45_finalize_fluency_gold.py: A/B consensus + blind annotator C on disagreements;
    # *_ga drops final-positive items without C-marked pause events (for fluency GA).
    "human_final":    ("gold_fluency_subset_human.csv", "disfluency_human_final"),
    "human_final_ga": ("gold_fluency_subset_human.csv", "disfluency_human_final_ga"),
    # 69_build_ladder_v2_final.py (2026-10-10): final fluency gold, rounds 1/3/4 + strict rule
    "final_main":  ("gold_fluency_final.csv", "disfluency_final_main"),
    "final_full":  ("gold_fluency_final.csv", "disfluency_final_full"),
    "final_human": ("gold_fluency_final.csv", "disfluency_final_human"),
}
FLUENCY_CAP8 = False   # --fluency-cap8: predefined <=8 pairs/speaker view (cap8_keep=1)


def read_subset(benchmark_dir: Path, dim: str, csv: str) -> pd.DataFrame:
    d = pd.read_csv(benchmark_dir / csv)
    if dim == "temporal_disfluency" and FLUENCY_CAP8:
        d = d[d["cap8_keep"] == 1]
    return d
_PROSE_ABSTENTION_RE = re.compile(
    r"(?:can(?:not|'t)|unable to)\s+(?:determine|assess|judge|evaluate).*"
    r"(?:without (?:hearing|listening to)|cannot hear|can't hear)", re.I | re.S)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def load_responses(jsonl: Path):
    """dedup by call_id (last wins). Returns dict call_id -> record, plus coverage."""
    recs, cov = {}, []
    for line in open(jsonl):
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        cid = o.get("call_id")
        if not cid:
            continue
        recs[cid] = o
    for o in recs.values():
        if (o.get("validation") not in {"ok", "abstention"}
                and _PROSE_ABSTENTION_RE.search(str(o.get("raw", "")))):
            # Preserve the raw response, but classify an explicit inability as
            # abstention rather than silently excluding it as malformed JSON.
            o["validation"] = "abstention"
            o["response_status"] = "refusal"
        cov.append((o.get("model_key"), o.get("condition"), o.get("validation")))
    cov = pd.DataFrame(cov, columns=["model", "condition", "validation"])
    cov = (cov.assign(ok=lambda d: d["validation"].eq("ok"),
                      abst=lambda d: d["validation"].eq("abstention"))
              .groupby(["model", "condition"])
              .agg(attempted=("ok", "size"), ok=("ok", "sum"), abstention=("abst", "sum")).reset_index())
    cov["invalid"] = cov["attempted"] - cov["ok"] - cov["abstention"]
    return recs, cov


def gold_labels(benchmark_dir: Path):
    lab = {}
    for dim, (csv, col, _) in DIM_SUBSET.items():
        d = read_subset(benchmark_dir, dim, csv).dropna(subset=[col])
        lab[dim] = {(r["speaker"], r["file_id"]): int(r[col]) for _, r in d.iterrows()}
    return lab


def items_of(block, dim):
    return block.get(GM.ARRAY_KEY[dim], []) or []


def add_gold_word_occurrences(gold_struct: dict, union_csv: Path) -> None:
    """Add the schema's repeated-word occurrence index to phoneme/stress gold.

    The cached gold predates ``word_occurrence``.  Derive it from the target
    sentence and the gold 0-based word_index without modifying the cache.
    """
    union = pd.read_csv(union_csv)
    sentences = {(r.speaker, r.file_id): str(r.sentence) for r in union.itertuples()}
    for key, block in gold_struct.items():
        speaker, file_id = key.split("/", 1)
        words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", sentences.get((speaker, file_id), ""))
        normed = [GM.norm_word(w) for w in words]
        for gold_key in ("phoneme_errors", "stress_errors"):
            for item in block.get(gold_key, []):
                try:
                    idx = int(item.get("word_index"))
                except (TypeError, ValueError):
                    continue
                word = GM.norm_word(item.get("word"))
                if 0 <= idx < len(normed) and normed[idx] == word:
                    item["word_occurrence"] = sum(x == word for x in normed[:idx + 1])
                    item["word_count"] = sum(x == word for x in normed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--dimension", choices=list(DIM_SUBSET), default=None,
                    help="Score only one response dimension")
    ap.add_argument("--output", default="grounded_results.md",
                    help="Output Markdown filename under outputs/")
    ap.add_argument("--benchmark-dir", default=None,
                    help="Isolated benchmark/results directory; defaults to outputs/")
    ap.add_argument("--fluency-gold", choices=list(FLUENCY_GOLD), default="candidate")
    ap.add_argument("--fluency-cap8", action="store_true",
                    help="Fluency: keep only the predefined <=8 pairs/speaker view (cap8_keep=1)")
    ap.add_argument("--occurrence-rule", choices=["relaxed", "strict"], default="relaxed",
                    help="How cited word_occurrence is matched (see grounded_metrics.OCCURRENCE_RULE)")
    args = ap.parse_args()
    GM.OCCURRENCE_RULE = args.occurrence_rule
    global FLUENCY_CAP8
    FLUENCY_CAP8 = args.fluency_cap8
    csv, col = FLUENCY_GOLD[args.fluency_gold]
    DIM_SUBSET["temporal_disfluency"] = (csv, col, "fluency_events")
    benchmark_dir = Path(args.benchmark_dir).resolve() if args.benchmark_dir else OUT
    gold_json = benchmark_dir / "grounded_gold.json"
    union_csv = benchmark_dir / "gold_benchmark_union.csv"
    cands = sorted(glob.glob(str(benchmark_dir / "responses_ladder_*.jsonl")))
    jsonl = Path(args.jsonl) if args.jsonl else Path(cands[-1])

    recs, cov = load_responses(jsonl)
    schema_versions = {o.get("schema_version") for o in recs.values() if o.get("schema_version")}
    allowed_schemas = {GM.SCHEMA_VERSION}
    if args.dimension == "lexical_stress_error":
        allowed_schemas.add(GM.STRESS_ONLY_SCHEMA_VERSION)
    if len(schema_versions) != 1 or not schema_versions <= allowed_schemas:
        raise ValueError(
            f"response_schema_mismatch:expected_one_of={sorted(allowed_schemas)},"
            f"found={sorted(schema_versions)}"
        )
    response_schema = next(iter(schema_versions))
    gold_struct = json.loads(gold_json.read_text())
    add_gold_word_occurrences(gold_struct, union_csv)
    labels = gold_labels(benchmark_dir)
    models = sorted({o.get("model_key") for o in recs.values() if o.get("model_key")})

    # index responses by (model, cond, spk, fid)
    by = {}
    for o in recs.values():
        by[(o.get("model_key"), o.get("condition"), o.get("speaker"), o.get("file_id"))] = o

    md = [f"# Grounded results — {jsonl.name}",
          f"scorer={GM.SCORER_VERSION} occurrence_rule={GM.OCCURRENCE_RULE} schema={response_schema}  "
          f"onset_tol={GM.FLUENCY_ONSET_TOL_S}s  phone_pos={GM.PHONE_POS_INDEXING}\n",
          "## Coverage (attempted / ok / abstention / invalid)\n",
          cov.to_markdown(index=False), ""]

    print("COVERAGE:\n", cov.to_string(index=False), "\n")

    dimensions = ({args.dimension: DIM_SUBSET[args.dimension]}
                  if args.dimension else DIM_SUBSET)
    for dim, (csv, lab_col, gold_key) in dimensions.items():
        subset = read_subset(benchmark_dir, dim, csv).dropna(subset=[lab_col])[["speaker", "file_id"]]
        subkeys = [(r.speaker, r.file_id) for r in subset.itertuples()]
        md.append(f"\n## {dim}  (subset n={len(subkeys)})\n")
        print(f"=== {dim} ===")
        # RA table
        md.append("### RA (answered-only | abstention-as-error)\n")
        md.append("| model | cond | n_ans | accuracy | macroF1 | balAcc | MCC | sens | spec | n_ae | balAcc_ae | MCC_ae |")
        md.append("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        for model in models:
            for cond in CONDS:
                pred_ans, gold_ans, pred_ae, gold_ae = [], [], [], []
                for k in subkeys:
                    o = by.get((model, cond, k[0], k[1]))
                    if o is None:
                        continue
                    g = labels[dim][k]
                    v = o.get("validation")
                    if v == "ok" and o.get("binary"):
                        p = int(o["binary"][dim])
                        pred_ans.append(p); gold_ans.append(g)
                        pred_ae.append(p); gold_ae.append(g)
                    elif v == "abstention":
                        pred_ae.append(1 - g); gold_ae.append(g)   # abstention counts as error
                if not gold_ans and not gold_ae:
                    continue
                ra = GM.ra_metrics(pred_ans, gold_ans)
                rae = GM.ra_metrics(pred_ae, gold_ae)
                md.append(f"| {model} | {cond} | {ra.get('n',0)} | {ra.get('accuracy')} | {ra.get('macro_f1')} | "
                          f"{ra.get('balanced_acc')} | {ra.get('mcc')} | {ra.get('sensitivity')} | "
                          f"{ra.get('specificity')} | {rae.get('n',0)} | {rae.get('balanced_acc')} | {rae.get('mcc')} |")
                print(f"  RA {model:7} {cond} n={ra.get('n',0):3} macroF1={ra.get('macro_f1')} "
                      f"balAcc={ra.get('balanced_acc')} MCC={ra.get('mcc')} sens={ra.get('sensitivity')} spec={ra.get('specificity')}")

        # Rating-gated GA + decomposed localization diagnostics
        md.append("\n### Rating-gated Grounding Accuracy (GA)\n")
        md.append("Per utterance: 0=no valid grounding, 0.5=partially/coarsely grounded, "
                  "1=exhaustive exact match (or a correct negative). Pair/type do not enter GA.\n")
        md.append("| model | cond | posN | negN | balRA | balGA | RA-GA | GA_pos | GA_neg | GA levels 0/.5/1 | balGA_ae | cited/gold | coarse P/R | fine P/R/F1 | pair|fine | type|fine | false_loc |")
        md.append("|---|---|--:|--:|--:|--:|--:|--:|--:|---:|--:|---:|---:|---:|--:|--:|--:|")
        for model in models:
            for cond in CONDS:
                agg = ground_cell(dim, model, cond, subkeys, labels[dim], gold_struct, gold_key, by)
                if agg is None:
                    continue
                md.append("| {model} | {cond} | {posN} | {negN} | {balRA} | {balGA} | {gap} | "
                          "{ga_pos} | {ga_neg} | {ga_levels} | {balGA_ae} | {cited_n}/{gold_n} | "
                          "{coarse_pr} | {fine_prf} | {pair} | {type} | {floc} |".format(
                              model=model, cond=cond, **agg))
                print(f"  GA  {model:7} {cond} balRA={agg['balRA']} balGA={agg['balGA']} "
                      f"gap={agg['gap']} GApos={agg['ga_pos']} GAneg={agg['ga_neg']} "
                      f"fine={agg['fine_prf']} false_loc={agg['floc']}")
        print()

    output_path = benchmark_dir / args.output
    output_path.write_text("\n".join(md))

    manifest = dict(
        scorer_version=GM.SCORER_VERSION, schema_version=response_schema,
        frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        thresholds=dict(fluency_onset_tol_s=GM.FLUENCY_ONSET_TOL_S,
                        phone_pos_indexing=GM.PHONE_POS_INDEXING,
                        gap_min_s_gold=0.25, stress_digits_stripped=GM.STRESS_DIGITS_STRIPPED),
        metric_denominators=GM.METRIC_DENOMINATORS,
        matching_rules=["word string plus occurrence when derivable (word_index fallback only)",
                        "phone_position strictly 1-based; stress localization is the erroneous word",
                        "stress canonical/produced patterns are compared as ordered 0/1/2 arrays",
                        "phones compared without stress digits",
                        "fluency fine: onset tolerance, overlap, or exact two-sided boundary",
                        "one-to-one assignment; exhaustive exact set match required for GA=1",
                        "GA per utterance is exactly 0, 0.5, or 1; rating wrong => 0",
                        "pair/type excluded from GA",
                        "EAC not reported: audio can support implicit perception, so field obtainability is not comparable across conditions"],
        gold_sources={"l2_phoneme_labels.csv": _sha(PHONE_CSV),
                      "gold_benchmark_union.csv": _sha(union_csv),
                      "grounded_gold.json": _sha(gold_json)},
        responses_file=jsonl.name,
        fluency_gold=dict(zip(("file", "column"), FLUENCY_GOLD[args.fluency_gold]),
                          cap8=args.fluency_cap8),
        occurrence_rule=GM.OCCURRENCE_RULE,
    )
    suffix = "" if args.fluency_gold == "candidate" else f"_fluency_{args.fluency_gold}"
    suffix += "_cap8" if args.fluency_cap8 else ""
    suffix += "_occstrict" if GM.OCCURRENCE_RULE == "strict" else ""
    man_path = benchmark_dir / f"scorer_manifest_{jsonl.stem}{suffix}.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("wrote", output_path, "and", man_path.name)


def ground_cell(dim, model, cond, subkeys, lab, gold_struct, gold_key, by):
    """Aggregate rating-gated GA and one-to-one localization diagnostics."""
    pos_ga, neg_ga, pos_ra, neg_ra = [], [], [], []
    pos_ga_ae, neg_ga_ae = [], []
    cited_n = gold_n = coarse = fine = pair = typ = 0
    assigned_fine = false_loc = 0
    any_ = False
    for k in subkeys:
        o = by.get((model, cond, k[0], k[1]))
        if o is None:
            continue
        g = int(lab[k])
        if o.get("validation") == "abstention":
            (pos_ga_ae if g else neg_ga_ae).append(0.0)
            continue
        if o.get("validation") != "ok" or not o.get("parsed") or not o.get("binary"):
            continue
        any_ = True
        block = o["parsed"][dim]
        rating = int(o["binary"][dim])
        gerr = gold_struct.get(f"{k[0]}/{k[1]}", {}).get(gold_key, [])
        items = items_of(block, dim)
        scored = GM.grounded_utterance_score(dim, rating, g, items, gerr)
        a = scored["assignment"]
        if g:
            pos_ga.append(scored["ga"]); pos_ga_ae.append(scored["ga"])
            pos_ra.append(float(scored["rating_correct"]))
            cited_n += a["cited_n"]; gold_n += a["gold_n"]
            coarse += a["coarse_matches"]; fine += a["fine_matches"]
            pair += a["pair_correct"]; typ += a["type_correct"]
            assigned_fine += a["assigned_fine"]
        else:
            neg_ga.append(scored["ga"]); neg_ga_ae.append(scored["ga"])
            neg_ra.append(float(scored["rating_correct"]))
            false_loc += int(rating == 1 and bool(items))
    if not any_:
        return None
    def mean(xs): return sum(xs) / len(xs) if xs else None
    def avg2(a, b): return (a + b) / 2 if a is not None and b is not None else None
    def r(x): return round(x, 3) if x is not None else None
    def ratio(x, d): return x / d if d else None
    ga_pos, ga_neg = mean(pos_ga), mean(neg_ga)
    bal_ga = avg2(ga_pos, ga_neg)
    bal_ra = avg2(mean(pos_ra), mean(neg_ra))
    ga_pos_ae, ga_neg_ae = mean(pos_ga_ae), mean(neg_ga_ae)
    bal_ga_ae = avg2(ga_pos_ae, ga_neg_ae)
    levels = collections.Counter(pos_ga + neg_ga)
    cp, cr = ratio(coarse, cited_n), ratio(coarse, gold_n)
    fp, fr = ratio(fine, cited_n), ratio(fine, gold_n)
    ff1 = (2 * fp * fr / (fp + fr)) if fp is not None and fr is not None and (fp + fr) else None
    return dict(
        posN=len(pos_ga), negN=len(neg_ga), balRA=r(bal_ra), balGA=r(bal_ga),
        gap=r(bal_ra - bal_ga) if bal_ra is not None and bal_ga is not None else None,
        ga_pos=r(ga_pos), ga_neg=r(ga_neg),
        ga_levels=f"{levels[0.0]}/{levels[0.5]}/{levels[1.0]}", balGA_ae=r(bal_ga_ae),
        cited_n=cited_n, gold_n=gold_n,
        coarse_pr=f"{r(cp)}/{r(cr)}", fine_prf=f"{r(fp)}/{r(fr)}/{r(ff1)}",
        pair=r(ratio(pair, assigned_fine)) if dim != "temporal_disfluency" else "-",
        type=r(ratio(typ, assigned_fine)) if dim == "phoneme_error" else "-",
        floc=r(ratio(false_loc, len(neg_ga))),
    )


if __name__ == "__main__":
    main()
