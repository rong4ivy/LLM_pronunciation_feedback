"""
grounded_metrics.py — Pure, frozen scoring functions for the C1-C5 ladder.

Everything here is deterministic and gold-source-free at import time. Scoring
thresholds and matching rules are module constants and are recorded in the
scorer manifest. GA combines the binary decision with localization only; phone
pair and error type remain separate diagnostics with explicit denominators.

Design commitments (from the spec):
  * RA reported independently: macro-F1, balanced accuracy, MCC, sensitivity,
    specificity — in TWO variants: answered-only and abstention-as-error.
  * Abstention is never silently turned into "no".
  * Legacy EAC helpers remain for backward compatibility but EAC is not emitted
    by the v3 scorer: audio makes field obtainability non-comparable across the
    evidence conditions.
  * Grounding (needs gold) reports localization, pair correctness, and error-type
    correctness SEPARATELY; type/pair accuracy are conditional on matched
    localization (explicit denominator).
  * Negative cases handled separately: a grounded negative = rating "no" +
    empty evidence + no fabricated localization.
Speaker-cluster bootstrap / leave-one-speaker-out live in a later inference
layer, NOT here.
"""
from __future__ import annotations
import math
import re

SCORER_VERSION = "grounded_v6_f1_word"
SCHEMA_VERSION = "clean_exhaustive_v5_stress_pattern"  # must match ladder_prompts.PROMPT_SCHEMA_VERSION
STRESS_ONLY_SCHEMA_VERSION = "clean_exhaustive_v5b_stress_pattern_only"

# ── frozen thresholds / matching rules ───────────────────────────────────────
FLUENCY_ONSET_TOL_S = 0.30      # a cited event localizes a gold event if their
                                # onsets are within this, OR the intervals overlap
PHONE_POS_INDEXING = "one_based" # prompt and gold both define 1-based positions
# How a cited word is tied to a gold word token (decided 2026-10-08 after models
# were found to fill word_occurrence with the word's sentence position):
#   "relaxed" - a word that occurs once in the target sentence matches on the word
#               string alone; a repeated word matches if the cited value equals
#               either the gold occurrence count or the gold 1-based word position.
#   "strict"  - cited word_occurrence must equal the gold occurrence count
#               (grounded_v4 behaviour; kept as a sensitivity analysis).
# Relaxed matching needs gold `word_count` / `word_index` (added by the scorer);
# without them it falls back to the strict comparison.
OCCURRENCE_RULE = "relaxed"
# Grounding Accuracy per utterance (decided 2026-10-08):
#   "f1_word"     F1 between listed items and gold errors, an item counting as a match
#                 when it names the erroneous word (phone position ignored). Default.
#   "f1_exact"    same F1, but a phoneme item must also give the gold phone position.
#   "three_level" the earlier 0 / 0.5 / 1 rule (grounded_v5), kept for reproducibility.
# All modes are rating-gated: a wrong rating scores 0; a correct "no" scores 1 only
# when no error is listed.
GA_MODE = "f1_word"
STRESS_DIGITS_STRIPPED = True   # canonical_phone/produced_phone compared without stress digits

# Condition-obtainability: which evidence FIELD NAMES a model could legitimately
# fill from the evidence actually supplied in each condition. A non-null cited
# field NOT in this set is unsupported specificity (EAC-incoherent). Frozen.
_C2 = {"word", "word_occurrence", "phone_position", "canonical_phone",
       "canonical_stress_pattern"}
_C3 = _C2 | {"produced_phone", "produced_stress_pattern", "error_type"}
_C4 = _C3 | {"start_s", "end_s", "cue"}
_C5 = _C4 | {"word_before", "word_after"}
OBTAINABLE = {"C1": set(), "C2": _C2, "C3": _C3, "C4": _C4, "C5": _C5}

DIMS = ["phoneme_error", "lexical_stress_error", "temporal_disfluency"]
ARRAY_KEY = {"phoneme_error": "evidence", "lexical_stress_error": "evidence",
             "temporal_disfluency": "evidence"}

METRIC_DENOMINATORS = {
    "ra": "balanced subset rows with a usable rating (variant-dependent)",
    "localization_precision": "cited evidence items (rating=yes, non-empty)",
    "localization_recall": "gold error tokens in the utterance",
    "pair_correct_given_localized": "cited items whose location matched a gold token",
    "type_correct_given_localized": "cited items whose location matched a gold token",
    "ga": ("answered utterances scored only in {0, 0.5, 1}; rating error -> 0; "
           "correct negative -> 1; correct positive uses one-to-one exhaustive localization"),
    "grounded_negative": "gold-negative utterances (answered)",
}


# ── normalisation helpers ────────────────────────────────────────────────────

def norm_word(w) -> str:
    return re.sub(r"[^a-z]", "", str(w).lower()) if w is not None else ""


def norm_phone(p) -> str:
    if p is None:
        return ""
    s = str(p).upper().strip()
    return re.sub(r"\d+$", "", s) if STRESS_DIGITS_STRIPPED else s


def _nn(v) -> bool:
    """non-null / present."""
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and v != ""


# ── RA metrics ───────────────────────────────────────────────────────────────

def confusion(pred, gold):
    tp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 1)
    tn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 0)
    fp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 1)
    return tp, tn, fp, fn


def ra_metrics(pred, gold) -> dict:
    """macro-F1, balanced accuracy, MCC, sensitivity, specificity. pred/gold are
    0/1 lists of equal length."""
    n = len(gold)
    if n == 0:
        return {"n": 0}
    tp, tn, fp, fn = confusion(pred, gold)
    sens = tp / (tp + fn) if (tp + fn) else float("nan")     # recall on gold=1
    spec = tn / (tn + fp) if (tn + fp) else float("nan")     # recall on gold=0
    # F1 per class (class1 = error, class0 = clean)
    prec1 = tp / (tp + fp) if (tp + fp) else 0.0
    rec1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * prec1 * rec1 / (prec1 + rec1) if (prec1 + rec1) else 0.0
    prec0 = tn / (tn + fn) if (tn + fn) else 0.0
    rec0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0) if (prec0 + rec0) else 0.0
    macro_f1 = (f1_0 + f1_1) / 2
    bal_acc = (( sens if sens == sens else 0) + (spec if spec == spec else 0)) / 2
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": round((tp + tn) / n, 4),
            "macro_f1": round(macro_f1, 4), "balanced_acc": round(bal_acc, 4),
            "mcc": round(mcc, 4),
            "sensitivity": round(sens, 4) if sens == sens else None,
            "specificity": round(spec, 4) if spec == spec else None}


# ── EAC: gold-free, condition-aware coherence ────────────────────────────────

def consistency_ok(rating: str, n_items: int) -> bool:
    """Rating/evidence consistency under the clean schema (no gold)."""
    r = str(rating).strip().lower()
    if r == "yes":
        return n_items >= 0  # localized and unlocalized positives are both valid
    if r == "no":
        return n_items == 0
    return False


def obtainability_violations(items: list, measurements: dict, cond: str) -> list:
    """Return the list of (field) citations not obtainable in this condition.
    A non-null field cited but absent from OBTAINABLE[cond] is unsupported
    specificity."""
    allowed = OBTAINABLE.get(cond, set())
    viol = []
    for it in (items or []):
        if not isinstance(it, dict):
            viol.append("_nonobject_item")
            continue
        for k, v in it.items():
            if _nn(v) and k not in allowed and k not in ("error_type_isnull",):
                viol.append(k)
    for k, v in (measurements or {}).items():
        if _nn(v) and k not in allowed:
            viol.append(k)
    return viol


def eac_dimension(dim_block: dict, dim: str, cond: str) -> dict:
    """Gold-free coherence for one dimension block. Returns fields:
    consistency (bool), obtainable (bool), coherent (bool), violations (list)."""
    rating = dim_block.get("rating", "")
    items = dim_block.get(ARRAY_KEY[dim], []) or []
    cons = consistency_ok(rating, len(items))
    viol = obtainability_violations(items, {}, cond)
    obtain = len(viol) == 0
    return {"consistency": cons, "obtainable": obtain,
            "coherent": bool(cons and obtain), "violations": viol}


# ── grounding matchers (need gold) ───────────────────────────────────────────

def _word_matches(cited, gold_tok) -> bool:
    # Word string is primary. Repeated-word occurrence must agree when it can be
    # derived on both sides; an index is only a fallback for a missing string.
    cw = norm_word(cited.get("word"))
    if cw:
        if cw != norm_word(gold_tok.get("word")):
            return False
        # When occurrence information exists on both sides, repeated target
        # words must match the same occurrence.  Otherwise retain the word-
        # string match and expose this limitation in the scorer manifest.
        co = cited.get("word_occurrence")
        go = gold_tok.get("word_occurrence")
        if OCCURRENCE_RULE == "relaxed" and _nn(gold_tok.get("word_count")):
            if int(gold_tok["word_count"]) <= 1:
                return True                     # unambiguous: the word occurs once
            if not _nn(co):
                return True
            try:
                c = int(co)
            except (TypeError, ValueError):
                return False
            position = (int(gold_tok["word_index"]) + 1
                        if _nn(gold_tok.get("word_index")) else None)
            return (_nn(go) and c == int(go)) or (position is not None and c == position)
        if _nn(co) and _nn(go):
            try:
                return int(co) == int(go)
            except (TypeError, ValueError):
                return False
        return True
    cited_index = cited.get("word_occurrence", cited.get("word_index"))
    gold_index = gold_tok.get("word_occurrence", gold_tok.get("word_index"))
    if _nn(cited_index) and _nn(gold_index):
        try:
            return int(cited_index) == int(gold_index)
        except (TypeError, ValueError):
            return False
    return False


def _pos_matches(cited_pos, gold_pos) -> bool:
    if not _nn(cited_pos) or not _nn(gold_pos):
        return False
    try:
        c, g = int(cited_pos), int(gold_pos)
    except (TypeError, ValueError):
        return False
    return c == g


def match_phoneme_item(item: dict, gold_errors: list) -> dict:
    """Best match of one cited phoneme item to the gold phoneme-error tokens.
    Returns flags word_match / pos_match / pair_correct / type_correct."""
    best = {"word_match": False, "pos_match": False,
            "pair_correct": False, "type_correct": False}
    for gt in gold_errors:
        if not _word_matches(item, gt):
            continue
        best["word_match"] = True
        pos = _pos_matches(item.get("phone_position"), gt.get("phone_position"))
        if pos:
            best["pos_match"] = True
            can_ok = norm_phone(item.get("canonical_phone")) == norm_phone(gt.get("canonical_phone"))
            prod_ok = norm_phone(item.get("produced_phone")) == norm_phone(gt.get("produced_phone"))
            if can_ok and prod_ok:
                best["pair_correct"] = True
            if str(item.get("error_type", "")).strip().lower() == str(gt.get("error_type", "")).strip().lower():
                best["type_correct"] = True
            return best   # a position-level match is the strongest; stop
    return best


def match_stress_item(item: dict, gold_errors: list) -> dict:
    best = {"word_match": False, "loc_match": False, "stress_pair_correct": False}
    for gt in gold_errors:
        if not _word_matches(item, gt):
            continue
        best["word_match"] = True
        # Lexical stress is localized at the erroneous word.  The complete
        # within-word canonical/produced patterns remain a separate diagnostic
        # and do not affect rating-gated GA.
        best["loc_match"] = True
        canonical = _stress_pattern(item.get("canonical_stress_pattern"))
        produced = _stress_pattern(item.get("produced_stress_pattern"))
        gold_canonical = _stress_pattern(gt.get("canonical_stress_pattern"))
        gold_produced = _stress_pattern(gt.get("produced_stress_pattern"))
        if (canonical is not None and produced is not None
                and canonical == gold_canonical and produced == gold_produced):
            best["stress_pair_correct"] = True
        return best
    return best


def _stress_pattern(value):
    if not isinstance(value, (list, tuple)) or not value:
        return None
    try:
        pattern = tuple(int(x) for x in value)
    except (TypeError, ValueError):
        return None
    return pattern if all(x in {0, 1, 2} for x in pattern) else None


def match_fluency_event(ev: dict, gold_events: list, tol: float = FLUENCY_ONSET_TOL_S) -> dict:
    """Localize a cited pause by time or its adjacent word boundary.

    A fine match is a timestamp match or an exact two-sided word boundary.
    A one-sided boundary match is retained as coarse (0.5) localization.
    """
    best = {"word_match": False, "loc_match": False}
    cs, ce = ev.get("start_s"), ev.get("end_s")
    for gt in gold_events:
        gs, ge = gt.get("start_s"), gt.get("end_s")
        onset_ok = _nn(cs) and _nn(gs) and abs(float(cs) - float(gs)) <= tol
        overlap = (_nn(cs) and _nn(ce) and _nn(gs) and _nn(ge)
                   and min(float(ce), float(ge)) - max(float(cs), float(gs)) > 0)
        before_c = norm_word(ev.get("word_before"))
        after_c = norm_word(ev.get("word_after"))
        before_g = norm_word(gt.get("word_before"))
        after_g = norm_word(gt.get("word_after"))
        before_ok = bool(before_c and before_c == before_g)
        after_ok = bool(after_c and after_c == after_g)
        boundary_ok = before_ok and after_ok
        if before_ok or after_ok:
            best["word_match"] = True
        if onset_ok or overlap or boundary_ok:
            best["loc_match"] = True
            return best
    return best


def _match_one(dim: str, item: dict, gold_item: dict) -> dict:
    """Match one citation against exactly one gold item."""
    if dim == "phoneme_error":
        return match_phoneme_item(item, [gold_item])
    if dim == "lexical_stress_error":
        return match_stress_item(item, [gold_item])
    if dim == "temporal_disfluency":
        return match_fluency_event(item, [gold_item])
    raise ValueError(f"unknown_dimension:{dim}")


def optimal_localization_assignment(dim: str, items: list, gold_items: list) -> dict:
    """One-to-one citation/gold matching, maximizing fine then coarse location.

    Fine localization is phone position, stress-error word, or pause time/exact
    boundary.  Coarse localization is the correct word (phoneme/stress) or one
    correct adjacent word (fluency).  Pair and error-type fields are diagnostics
    only and never affect the assignment or GA.
    """
    cited = [x for x in (items or []) if isinstance(x, dict)]
    gold = [x for x in (gold_items or []) if isinstance(x, dict)]
    out = dict(cited_n=len(cited), gold_n=len(gold), coarse_matches=0,
               fine_matches=0, pair_correct=0, type_correct=0,
               assigned_fine=0, assignment=[])
    if not cited or not gold:
        return out

    # scipy is already a project dependency (also used by benchmark sampling).
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    matrix = np.zeros((len(cited), len(gold)), dtype=int)
    flags = {}
    for i, item in enumerate(cited):
        for j, gt in enumerate(gold):
            m = _match_one(dim, item, gt)
            coarse = bool(m.get("word_match", False))
            fine_key = {"phoneme_error": "pos_match",
                        "lexical_stress_error": "loc_match",
                        "temporal_disfluency": "loc_match"}[dim]
            fine = bool(m.get(fine_key, False))
            # A fine match is worth more than any coarse-only match.
            matrix[i, j] = 2 if fine else (1 if coarse else 0)
            flags[(i, j)] = (m, coarse, fine)

    rows, cols = linear_sum_assignment(-matrix)
    for i, j in zip(rows.tolist(), cols.tolist()):
        m, coarse, fine = flags[(i, j)]
        if not coarse and not fine:
            continue
        out["coarse_matches"] += int(coarse or fine)
        out["fine_matches"] += int(fine)
        out["assigned_fine"] += int(fine)
        if fine and dim == "phoneme_error":
            out["pair_correct"] += int(m.get("pair_correct", False))
            out["type_correct"] += int(m.get("type_correct", False))
        elif fine and dim == "lexical_stress_error":
            out["pair_correct"] += int(m.get("stress_pair_correct", False))
        out["assignment"].append({"cited_index": i, "gold_index": j,
                                  "coarse": bool(coarse or fine),
                                  "fine": fine})
    return out


def max_matches(dim: str, items: list, gold_items: list, level: str) -> int:
    """Largest one-to-one matching between listed items and gold errors.

    level="word": an item matches a gold error when it names the same word token.
    level="exact": for phonemes it must also give the gold phone position; for
    stress the erroneous word is the unit, so exact equals word.
    """
    cited = [x for x in (items or []) if isinstance(x, dict)]
    gold = [x for x in (gold_items or []) if isinstance(x, dict)]
    if not cited or not gold:
        return 0
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    key = "word_match" if level == "word" else {"phoneme_error": "pos_match",
                                                 "lexical_stress_error": "loc_match",
                                                 "temporal_disfluency": "loc_match"}[dim]
    m = np.array([[int(bool(_match_one(dim, c, g).get(key, False))) for g in gold] for c in cited])
    rows, cols = linear_sum_assignment(-m)
    return int(m[rows, cols].sum())


def f1_score(n_match: int, n_cited: int, n_gold: int) -> float:
    if n_match == 0 or n_cited == 0 or n_gold == 0:
        return 0.0
    p, r = n_match / n_cited, n_match / n_gold
    return 2 * p * r / (p + r)


def grounded_utterance_score(dim: str, rating: int, gold_label: int,
                             items: list, gold_items: list) -> dict:
    """Rating-gated Grounding Accuracy for one utterance.

    * wrong rating -> GA 0;
    * correct gold-negative with empty evidence -> GA 1;
    * correct gold-positive -> 0 if no citation reaches the correct word/region;
      0.5 if at least one citation is grounded but localization is coarse,
      incomplete, or contains extras; 1 only for an exhaustive one-to-one exact
      match. Thus every utterance receives exactly one of {0, 0.5, 1}.
    """
    rating = int(rating)
    gold_label = int(gold_label)
    valid_items = [x for x in (items or []) if isinstance(x, dict)]
    rating_correct = rating == gold_label
    base = {"rating_correct": rating_correct, "ga": 0.0,
            "assignment": optimal_localization_assignment(dim, valid_items, gold_items)}
    if not rating_correct:
        return _finish(base, dim, rating_correct, gold_label, valid_items, gold_items)
    if gold_label == 0:
        base["ga"] = 1.0 if not valid_items else 0.0
        return _finish(base, dim, rating_correct, gold_label, valid_items, gold_items)
    a = base["assignment"]
    if a["coarse_matches"] == 0:
        return _finish(base, dim, rating_correct, gold_label, valid_items, gold_items)
    exhaustive_exact = (a["fine_matches"] == a["gold_n"] == a["cited_n"]
                        and a["gold_n"] > 0)
    base["ga"] = 1.0 if exhaustive_exact else 0.5
    return _finish(base, dim, rating_correct, gold_label, valid_items, gold_items)


def _finish(base, dim, rating_correct, gold_label, items, gold_items):
    """Attach all GA variants and set `ga` according to GA_MODE."""
    three = base["ga"]
    if not rating_correct:
        word = exact = 0.0
        mw = me = 0
    elif gold_label == 0:
        word = exact = 1.0 if not items else 0.0
        mw = me = 0
    else:
        mw = max_matches(dim, items, gold_items, "word")
        me = max_matches(dim, items, gold_items, "exact")
        word = f1_score(mw, len(items), len(gold_items))
        exact = f1_score(me, len(items), len(gold_items))
    base.update(ga_three_level=three, ga_f1_word=word, ga_f1_exact=exact,
                word_matches=mw, exact_matches=me, n_cited=len(items), n_gold=len(gold_items or []))
    base["ga"] = {"f1_word": word, "f1_exact": exact, "three_level": three}[GA_MODE]
    return base
