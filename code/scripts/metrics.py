"""Word-level matching between cited and annotated errors, and the per-utterance scores.

A cited item matches an annotated error when it names the same word. For a word
that occurs more than once in the sentence, the cited word_occurrence must equal
either the annotated occurrence or the word's 1-based position in the sentence.
Each cited item can match at most one annotated error (optimal one-to-one
assignment). The phone position given by the model is not used.
"""
from __future__ import annotations

import math
import re

import numpy as np
from scipy.optimize import linear_sum_assignment


def norm_word(w) -> str:
    return re.sub(r"[^a-z]", "", str(w).lower()) if w is not None else ""


def norm_phone(p) -> str:
    return "" if p is None else re.sub(r"\d+$", "", str(p).upper().strip())


def _present(v) -> bool:
    return v is not None and v != "" and not (isinstance(v, float) and math.isnan(v))


def word_matches(cited: dict, gold: dict) -> bool:
    word = norm_word(cited.get("word"))
    if not word:  # no word string: fall back to the occurrence index
        c, g = cited.get("word_occurrence"), gold.get("word_occurrence", gold.get("word_index"))
        try:
            return _present(c) and _present(g) and int(c) == int(g)
        except (TypeError, ValueError):
            return False
    if word != norm_word(gold.get("word")):
        return False
    occ, gold_occ = cited.get("word_occurrence"), gold.get("word_occurrence")
    if _present(gold.get("word_count")):
        if int(gold["word_count"]) <= 1 or not _present(occ):
            return True
        try:
            occ = int(occ)
        except (TypeError, ValueError):
            return False
        position = int(gold["word_index"]) + 1 if _present(gold.get("word_index")) else None
        return (_present(gold_occ) and occ == int(gold_occ)) or occ == position
    if _present(occ) and _present(gold_occ):
        try:
            return int(occ) == int(gold_occ)
        except (TypeError, ValueError):
            return False
    return True


def n_matches(items: list, gold_items: list) -> int:
    """Size of the largest one-to-one matching between cited and annotated words."""
    cited = [x for x in (items or []) if isinstance(x, dict)]
    gold = [x for x in (gold_items or []) if isinstance(x, dict)]
    if not cited or not gold:
        return 0
    m = np.array([[int(word_matches(c, g)) for g in gold] for c in cited])
    rows, cols = linear_sum_assignment(-m)
    return int(m[rows, cols].sum())


def f1(n_match: int, n_cited: int, n_gold: int) -> float:
    if n_match == 0 or n_cited == 0 or n_gold == 0:
        return 0.0
    p, r = n_match / n_cited, n_match / n_gold
    return 2 * p * r / (p + r)


def utterance_score(rating: int, gold_label: int, items: list, gold_items: list) -> dict:
    """Rating correctness and Grounding Accuracy (GA) for one response and dimension.

    GA is 0 for a wrong rating; 1 for a correct "no" with no cited errors (else 0);
    and, for a correct "yes", the F1 between cited and annotated error words.
    """
    items = [x for x in (items or []) if isinstance(x, dict)]
    correct = int(rating) == int(gold_label)
    matches = n_matches(items, gold_items) if int(rating) == 1 else 0
    if not correct:
        ga = 0.0
    elif int(gold_label) == 0:
        ga = 1.0 if not items else 0.0
    else:
        ga = f1(matches, len(items), len(gold_items or []))
    return {"correct": correct, "ga": ga, "matches": matches,
            "n_cited": len(items), "n_gold": len(gold_items or [])}


def add_word_positions(gold: dict, sentences: dict) -> None:
    """Add word_occurrence and word_count to annotated errors (in place).

    gold: "SPK/file_id" -> {"phoneme_errors": [...], "stress_errors": [...]}, each error
    with "word" and its 0-based "word_index" in the sentence.
    """
    for key, block in gold.items():
        words = [norm_word(w) for w in
                 re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", sentences.get(key, ""))]
        for err in block.get("phoneme_errors", []) + block.get("stress_errors", []):
            try:
                idx = int(err.get("word_index"))
            except (TypeError, ValueError):
                continue
            w = norm_word(err.get("word"))
            if 0 <= idx < len(words) and words[idx] == w:
                err["word_occurrence"] = words[:idx + 1].count(w)
                err["word_count"] = words.count(w)
