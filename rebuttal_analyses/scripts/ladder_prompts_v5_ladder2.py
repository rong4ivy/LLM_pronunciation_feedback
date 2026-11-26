"""[Ladder v2, 2026-10-10: ladder_prompts_v5_c4t.py + conditions C3P and C4P.
  Paper ladder: C1, C2 (reused), C3 = code C3P (produced phones only, no duration),
  C4 = code C4P (C3P + canonical sequence; no duration, no timestamps),
  C5 = code C4 (canonical + timestamped produced phones + duration + temporal hint; reused).
  System message identical to the main run.]
Prompt schema and input formatting for the C1-C5 evidence ladder.

All conditions include audio.  The ladder changes only the diagnostic cues
available to the model:

  C1  audio only
  C2  + target sentence
  C3  + flat produced-phone sequence + utterance speech span
  C4  + flat canonical sequence + timestamped flat produced sequence + speech span
  C5  + word-boundary grouping + explicit internal SIL intervals + speech span
  C4T C3 + timestamps on the produced phones (no canonical sequence, no SIL labels).
      Added 2026-10-08 for the revised ladder C1, C2, C3, C4T, C4(old, now "C5").

The model returns three independent binary judgments in one call.  Gold labels,
L1, and gender are never included in these messages.
"""
from __future__ import annotations

import copy
import json
import re

import pandas as pd


CONDITIONS = ["C1", "C2", "C3", "C4", "C5", "C4T", "C3P", "C4P"]
USES_AUDIO = {condition: True for condition in CONDITIONS}
SIL_MIN_S = 0.15
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
          "IH", "IY", "OW", "OY", "UH", "UW"}
PROMPT_SCHEMA_VERSION = "clean_exhaustive_v5_stress_pattern"
STRESS_ONLY_SCHEMA_VERSION = "clean_exhaustive_v5b_stress_pattern_only"


SYSTEM_PROMPT = """You are assessing three independent dimensions of an L2
English utterance:

1. PHONEME ERROR: whether at least one segmental phone is substituted, deleted,
   or added.
2. LEXICAL-STRESS ERROR: whether at least one word has an incorrect lexical-
   stress pattern, including primary-stress relocation or a within-word stress-
   level mismatch. This includes one-element patterns in monosyllabic words.
   Do not use intonation or speaking rate as lexical stress.
3. TEMPORAL DISFLUENCY: whether silent pauses materially break the continuity
   of the speech stream. Slow but continuous speech is fluent for this task;
   speaking speed alone does not make an utterance disfluent.

Judge the three dimensions independently. For every dimension, return a binary
rating, "yes" or "no", and an integer confidence from 0 to 100.

EVIDENCE ARRAYS:
- List every distinct error or temporal event that you judge to be present, not
  only the strongest one. Use one object per error/event.
- If the rating is "no", return an empty evidence array.
- If you judge "yes" but cannot localize the problem, an empty evidence array is
  allowed. The binary rating is still required.
- Use null only when a requested field cannot be determined from the available
  input.
- word_occurrence is the 1-based occurrence of that word in the target sentence.
- phone_position is 1-based within the word.
- Use ARPAbet without stress digits in canonical_phone and produced_phone.
  Stress-pattern arrays follow vowel order within the word and use 0 for
  unstressed, 1 for primary stress, and 2 for secondary stress. Return one
  stress evidence object per erroneous word. The canonical and produced arrays
  must have equal length; use null when a pattern cannot be determined.
- Times are seconds from the start of the audio.

LEARNER FEEDBACK:
Give brief, understandable, and actionable pronunciation feedback. It may
include a practical production tip. Do not put machine-readable evidence only
in the feedback string; put localizable evidence in the evidence array.

Return JSON only, with exactly this shape. The values below define types and
allowed categories; they are not a worked example:
{
  "phoneme_error": {
    "rating": "yes|no",
    "confidence": 0,
    "evidence": [
      {
        "word": null,
        "word_occurrence": null,
        "phone_position": null,
        "canonical_phone": null,
        "produced_phone": null,
        "error_type": "substitution|deletion|addition"
      }
    ],
    "learner_feedback": ""
  },
  "lexical_stress_error": {
    "rating": "yes|no",
    "confidence": 0,
    "evidence": [
      {
        "word": null,
        "word_occurrence": null,
        "canonical_stress_pattern": null,
        "produced_stress_pattern": null
      }
    ],
    "learner_feedback": ""
  },
  "temporal_disfluency": {
    "rating": "yes|no",
    "confidence": 0,
    "evidence": [
      {
        "cue": "pause",
        "start_s": null,
        "end_s": null,
        "word_before": null,
        "word_after": null
      }
    ],
    "learner_feedback": ""
  }
}"""


STRESS_ONLY_SYSTEM_PROMPT = """You are assessing one dimension of an L2 English
utterance:

LEXICAL-STRESS ERROR: whether at least one word has an incorrect lexical-stress
pattern, including primary-stress relocation or a within-word stress-level
mismatch. This includes one-element patterns in monosyllabic words. Do not use
intonation or speaking rate as lexical stress.

Return a binary rating, "yes" or "no", and an integer confidence from 0 to 100.

EVIDENCE ARRAY:
- List every distinct erroneous word that you judge to be present, not only the
  strongest one. Use one object per erroneous word.
- If the rating is "no", return an empty evidence array.
- If you judge "yes" but cannot localize the problem, an empty evidence array is
  allowed. The binary rating is still required.
- Use null only when a requested field cannot be determined from the available
  input.
- word_occurrence is the 1-based occurrence of that word in the target sentence.
- Stress-pattern arrays follow vowel order within the word and use 0 for
  unstressed, 1 for primary stress, and 2 for secondary stress. The canonical
  and produced arrays must have equal length; use null when a pattern cannot be
  determined.

LEARNER FEEDBACK:
Give brief, understandable, and actionable feedback about lexical stress. It
may include a practical production tip. Do not put machine-readable evidence
only in the feedback string; put localizable evidence in the evidence array.

Return JSON only, with exactly this shape. The values below define types; they
are not a worked example:
{
  "lexical_stress_error": {
    "rating": "yes|no",
    "confidence": 0,
    "evidence": [
      {
        "word": null,
        "word_occurrence": null,
        "canonical_stress_pattern": null,
        "produced_stress_pattern": null
      }
    ],
    "learner_feedback": ""
  }
}"""


# ---------------------------------------------------------------------------
# Evidence reconstruction from the per-utterance phone table

def _missing(value) -> bool:
    return pd.isna(value) or str(value).strip().lower() in {"", "nan", "none"}


def _phone_token(phone, stress) -> str | None:
    if _missing(phone):
        return None
    token = re.sub(r"\d+$", "", str(phone).strip().upper())
    token = re.sub(r"[^A-Z]", "", token)
    if not token:
        return "UNK"
    if token in {"SIL", "SP"}:
        return None
    if token in {"ERR", "ERROR"}:
        return "UNK"
    if token in VOWELS and not _missing(stress):
        token += str(int(float(stress)))
    return token


def _ordered(g: pd.DataFrame) -> pd.DataFrame:
    if g.empty:
        raise ValueError("empty_phone_table")
    required = {"phone_idx", "canonical", "produced", "canonical_stress",
                "produced_stress", "word", "start", "end"}
    missing = required - set(g.columns)
    if missing:
        raise ValueError(f"missing_phone_columns:{','.join(sorted(missing))}")
    return g.sort_values("phone_idx", kind="stable").copy()


def build_produced_sequence(g: pd.DataFrame) -> str:
    """C3: flat produced phones with available stress digits, no timestamps."""
    tokens = []
    for row in _ordered(g).itertuples():
        token = _phone_token(row.produced, row.produced_stress)
        if token is not None:
            tokens.append(token)
    if not tokens:
        raise ValueError("empty_produced_sequence")
    return " ".join(tokens)


def build_canonical_sequence(g: pd.DataFrame) -> str:
    """C4: flat canonical phones with available stress digits."""
    tokens = []
    for row in _ordered(g).itertuples():
        token = _phone_token(row.canonical, row.canonical_stress)
        if token is not None:
            tokens.append(token)
    if not tokens:
        raise ValueError("empty_canonical_sequence")
    return " ".join(tokens)


def build_timed_produced_sequence(g: pd.DataFrame) -> str:
    """C4: flat produced phones with times; gaps remain implicit."""
    tokens = []
    for row in _ordered(g).itertuples():
        token = _phone_token(row.produced, row.produced_stress)
        if token is None:
            continue
        if _missing(row.start) or _missing(row.end):
            raise ValueError("missing_produced_phone_time")
        start, end = float(row.start), float(row.end)
        if end < start:
            raise ValueError("negative_phone_duration")
        tokens.append(f"{token}@{start:.2f}-{end:.2f}")
    if not tokens:
        raise ValueError("empty_timed_produced_sequence")
    return " ".join(tokens)


def _word_runs(g: pd.DataFrame, target_word_count: int | None) -> list[pd.DataFrame]:
    """Return contiguous annotated word runs, rejecting ambiguous boundaries.

    Unassigned addition rows and whole-word omissions cannot be repaired from
    the phone table alone.  They are rejected rather than silently rendered as
    a fake word named ``nan``.  A later input-preparation layer may resolve them
    from a verified target-word alignment.
    """
    ordered = _ordered(g)
    if ordered["word"].map(_missing).any():
        raise ValueError("unassigned_word_boundary")
    words = ordered["word"].astype(str)
    new_run = words != words.shift()
    # Consecutive repetitions such as "you you" have the same word string.
    # L2-Arctic distinguishes them by word_start and by a reset of
    # phone_pos_in_word; use those cues instead of merging the repetitions.
    if "word_start" in ordered:
        new_run |= ordered["word_start"].ne(ordered["word_start"].shift())
    if "phone_pos_in_word" in ordered:
        pos = pd.to_numeric(ordered["phone_pos_in_word"], errors="coerce")
        new_run |= pos.eq(1) & pos.shift().notna()
    ordered["_word_run"] = new_run.cumsum()
    runs = [run.copy() for _, run in ordered.groupby("_word_run", sort=True)]
    if target_word_count is not None and len(runs) != int(target_word_count):
        raise ValueError(
            f"target_word_count_mismatch:annotated={len(runs)},target={int(target_word_count)}"
        )
    return runs


def build_grouped_sequences(
    g: pd.DataFrame,
    *,
    target_word_count: int | None = None,
) -> tuple[str, str, float]:
    """C5: bracketed word groups, explicit internal SIL, and speech span.

    The canonical and produced rows are grouped by word, but phones are not
    slot-aligned.  SIL is a neutral interval extracted only from gaps between
    consecutive produced phones; leading and trailing silence are excluded.
    """
    runs = _word_runs(g, target_word_count)
    canonical_groups = []
    produced_parts = []
    previous_end = None
    first_start = None
    last_end = None

    for run in runs:
        canonical = []
        produced = []
        silence_before_group = None
        first_produced_in_group = True
        for row in run.itertuples():
            can = _phone_token(row.canonical, row.canonical_stress)
            if can is not None:
                canonical.append(can)

            prod = _phone_token(row.produced, row.produced_stress)
            if prod is None:
                continue
            if _missing(row.start) or _missing(row.end):
                raise ValueError("missing_produced_phone_time")
            start, end = float(row.start), float(row.end)
            if end < start:
                raise ValueError("negative_phone_duration")
            if first_start is None:
                first_start = start
            if previous_end is not None and start - previous_end >= SIL_MIN_S:
                silence = f"<SIL@{previous_end:.2f}-{start:.2f}/{start-previous_end:.2f}s>"
                if first_produced_in_group:
                    silence_before_group = silence
                else:
                    produced.append(silence)
            produced.append(f"{prod}@{start:.2f}-{end:.2f}")
            previous_end = end
            last_end = end
            first_produced_in_group = False

        canonical_groups.append(f"[{' '.join(canonical)}]")
        if silence_before_group is not None:
            produced_parts.append(silence_before_group)
        produced_parts.append(f"[{' '.join(produced)}]")

    if first_start is None or last_end is None:
        raise ValueError("empty_timed_produced_sequence")
    speech_span_s = round(last_end - first_start, 2)
    return " | ".join(canonical_groups), " | ".join(produced_parts), speech_span_s


def build_input_materials(g: pd.DataFrame, *, target_word_count: int | None = None) -> dict:
    """Build all condition-specific evidence strings for one utterance."""
    canonical_grouped, produced_grouped_timed, speech_span_s = build_grouped_sequences(
        g, target_word_count=target_word_count
    )
    return {
        "produced_flat": build_produced_sequence(g),
        "canonical_flat": build_canonical_sequence(g),
        "produced_timed": build_timed_produced_sequence(g),
        "canonical_grouped": canonical_grouped,
        "produced_grouped_timed": produced_grouped_timed,
        "speech_span_s": speech_span_s,
    }


# ---------------------------------------------------------------------------
# User-message assembly

def _require(cond: str, name: str, value):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{cond}_missing_{name}")


def _require_positive_span(cond: str, value) -> float:
    if not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{cond}_missing_speech_span_s")
    return float(value)


def build_user_message(
    cond: str,
    *,
    sentence: str | None = None,
    produced_flat: str | None = None,
    canonical_flat: str | None = None,
    produced_timed: str | None = None,
    canonical_grouped: str | None = None,
    produced_grouped_timed: str | None = None,
    speech_span_s: float | None = None,
) -> str:
    if cond not in CONDITIONS:
        raise ValueError(f"unknown_condition:{cond}")

    lines = ["INPUT:", "- Learner audio is attached."]
    if cond == "C1":
        lines.append("- No target sentence or auxiliary transcription is provided.")
    else:
        _require(cond, "sentence", sentence)
        lines.append(f'- Target sentence: "{sentence}"')

    if cond == "C3":
        _require(cond, "produced_flat", produced_flat)
        span = _require_positive_span(cond, speech_span_s)
        lines.extend([
            "- Produced phone sequence (flat ARPAbet; stress digits may occur on vowels; "
            "a vowel without a digit has no supplied stress annotation, not stress 0; "
            "UNK is an unresolved produced segment, not an error label):",
            f"  {produced_flat}",
            f"- Temporal primitive: speech_span_s: {span:.2f}",
        ])
    elif cond == "C4":
        _require(cond, "canonical_flat", canonical_flat)
        _require(cond, "produced_timed", produced_timed)
        span = _require_positive_span(cond, speech_span_s)
        lines.extend([
            "- Canonical phone sequence (flat ARPAbet; stress digits may occur on vowels; "
            "a vowel without a digit has no supplied stress annotation, not stress 0):",
            f"  {canonical_flat}",
            "- Produced phone sequence (flat ARPAbet; PHONE@start-end in seconds; "
            "UNK is an unresolved produced segment, not an error label):",
            f"  {produced_timed}",
            f"- Temporal primitive: speech_span_s: {span:.2f}",
            "- The two phone sequences are not explicitly aligned. For temporal "
            "continuity, you may consider articulation rate and silent gaps in the "
            "phone intervals. No derived rate, pause summary, or diagnosis is supplied.",
        ])
    elif cond == "C3P":
        # Paper C3: produced phones only (code C3 without the speech_span_s line).
        _require(cond, "produced_flat", produced_flat)
        lines.extend([
            "- Produced phone sequence (flat ARPAbet; stress digits may occur on vowels; "
            "a vowel without a digit has no supplied stress annotation, not stress 0; "
            "UNK is an unresolved produced segment, not an error label):",
            f"  {produced_flat}",
        ])
    elif cond == "C4P":
        # Paper C4: C3P plus the canonical sequence; no duration, no timestamps.
        # Canonical first, as in code C4 (paper C5).
        _require(cond, "canonical_flat", canonical_flat)
        _require(cond, "produced_flat", produced_flat)
        lines.extend([
            "- Canonical phone sequence (flat ARPAbet; stress digits may occur on vowels; "
            "a vowel without a digit has no supplied stress annotation, not stress 0):",
            f"  {canonical_flat}",
            "- Produced phone sequence (flat ARPAbet; stress digits may occur on vowels; "
            "a vowel without a digit has no supplied stress annotation, not stress 0; "
            "UNK is an unresolved produced segment, not an error label):",
            f"  {produced_flat}",
        ])
    elif cond == "C4T":
        # C3 plus produced-phone timestamps; identical to C4 minus the canonical sequence.
        _require(cond, "produced_timed", produced_timed)
        span = _require_positive_span(cond, speech_span_s)
        lines.extend([
            "- Produced phone sequence (flat ARPAbet; PHONE@start-end in seconds; "
            "stress digits may occur on vowels; a vowel without a digit has no supplied "
            "stress annotation, not stress 0; UNK is an unresolved produced segment, "
            "not an error label):",
            f"  {produced_timed}",
            f"- Temporal primitive: speech_span_s: {span:.2f}",
            "- For temporal continuity, you may consider articulation rate and silent "
            "gaps in the phone intervals. No derived rate, pause summary, or diagnosis "
            "is supplied.",
        ])
    elif cond == "C5":
        _require(cond, "canonical_grouped", canonical_grouped)
        _require(cond, "produced_grouped_timed", produced_grouped_timed)
        span = _require_positive_span(cond, speech_span_s)
        lines.extend([
            "- Brackets mark word boundaries separately in each sequence. Canonical "
            "groups follow the target sentence; produced groups follow the annotated "
            "produced word units. Group counts need not be equal. Braces, if present, "
            "contain produced phones with no assigned word boundary. No phones are "
            "slot-aligned and no error labels are supplied.",
            "- Canonical phones by target word:",
            f"  {canonical_grouped}",
            "- Produced phones with annotated word boundaries (PHONE@start-end; UNK is "
            "an unresolved produced segment, not an error label; neutral inter-phone "
            "gaps >=0.15 s are <SIL@start-end/duration>):",
            f"  {produced_grouped_timed}",
            f"- Temporal primitive: speech_span_s: {span:.2f}",
            "- For temporal continuity, you may consider articulation rate and the "
            "frequency, duration, and location of the listed SIL intervals. No derived "
            "rate, pause summary, or diagnosis is supplied.",
        ])

    lines.extend(["", "Return only the JSON specified in the system message."])
    return "\n".join(lines)


def build_messages(cond: str, **materials):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(cond, **materials)},
    ]


def build_stress_only_messages(cond: str, **materials):
    """Use the unchanged condition input with the stress-only response task."""
    return [
        {"role": "system", "content": STRESS_ONLY_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(cond, **materials)},
    ]


# ---------------------------------------------------------------------------
# JSON extraction, normalization, and strict validation

DIMS = ["phoneme_error", "lexical_stress_error", "temporal_disfluency"]
_PHONE_TYPES = {"substitution", "deletion", "addition"}
_FLUENCY_CUES = {"pause"}
_PHONE_KEYS = {"word", "word_occurrence", "phone_position", "canonical_phone",
               "produced_phone", "error_type"}
_STRESS_KEYS = {"word", "word_occurrence", "canonical_stress_pattern",
                "produced_stress_pattern"}
_FLUENCY_KEYS = {"cue", "start_s", "end_s", "word_before", "word_after"}
_REFUSAL_RE = re.compile(
    r"cannot (?:access|hear|listen)|unable to (?:access|hear|listen)|"
    r"cannot identify (?:the )?speakers?|"
    r"do not have (?:access|the (?:capability|ability))|"
    r"don'?t have (?:access|the (?:capability|ability))|please provide (?:the )?audio",
    re.IGNORECASE,
)


def extract_json(raw: str):
    if not raw:
        return None
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text,
                  flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    depth, start = 0, None
    for index, char in enumerate(text):
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(text[start:index + 1])
                except json.JSONDecodeError:
                    start = None
    return None


def normalize_types(parsed):
    """Normalize harmless JSON serialization variants before validation."""
    if not isinstance(parsed, dict):
        return parsed
    out = copy.deepcopy(parsed)

    def nullish(value):
        return None if isinstance(value, str) and value.strip().lower() == "null" else value

    def integer(value):
        value = nullish(value)
        if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    def number(value):
        value = nullish(value)
        if isinstance(value, str) and re.fullmatch(
                r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", value.strip()):
            return float(value)
        return value

    def stress_pattern(value):
        value = nullish(value)
        if not isinstance(value, list):
            return value
        return [integer(x) for x in value]

    int_fields = {"word_occurrence", "phone_position"}
    number_fields = {"start_s", "end_s"}
    nullable_strings = {"word", "canonical_phone", "produced_phone",
                        "word_before", "word_after"}
    for dim in DIMS:
        block = out.get(dim)
        if not isinstance(block, dict):
            continue
        if isinstance(block.get("rating"), str):
            block["rating"] = block["rating"].strip().lower()
        block["confidence"] = integer(block.get("confidence"))
        items = block.get("evidence")
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in int_fields & set(item):
                item[key] = integer(item[key])
            for key in number_fields & set(item):
                item[key] = number(item[key])
            for key in {"canonical_stress_pattern", "produced_stress_pattern"} & set(item):
                item[key] = stress_pattern(item[key])
            for key in nullable_strings & set(item):
                item[key] = nullish(item[key])
            for key in ("error_type", "cue"):
                if key in item and isinstance(item[key], str):
                    item[key] = item[key].strip().lower()
    return out


def _nullable_string(value) -> bool:
    return value is None or isinstance(value, str)


def _nullable_integer(value) -> bool:
    return value is None or (isinstance(value, int) and not isinstance(value, bool))


def _nullable_number(value) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))


def _validate_evidence(item, keys, dim, index) -> tuple[bool, str]:
    if not isinstance(item, dict):
        return False, f"{dim}_item_{index}_not_object"
    if set(item) != keys:
        return False, f"{dim}_item_{index}_bad_keys"

    for key in {"word", "canonical_phone", "produced_phone", "word_before", "word_after"} & keys:
        if not _nullable_string(item[key]):
            return False, f"{dim}_item_{index}_bad_{key}"
    for key in {"word_occurrence", "phone_position"} & keys:
        if not _nullable_integer(item[key]):
            return False, f"{dim}_item_{index}_bad_{key}"
    for key in {"start_s", "end_s"} & keys:
        if not _nullable_number(item[key]):
            return False, f"{dim}_item_{index}_bad_{key}"

    if "error_type" in keys and item["error_type"] not in _PHONE_TYPES:
        return False, f"{dim}_item_{index}_bad_error_type"
    if "cue" in keys and item["cue"] not in _FLUENCY_CUES:
        return False, f"{dim}_item_{index}_bad_cue"
    for key in ("canonical_stress_pattern", "produced_stress_pattern"):
        if key not in keys or item[key] is None:
            continue
        pattern = item[key]
        if (not isinstance(pattern, list) or not pattern
                or any(not isinstance(x, int) or isinstance(x, bool) or x not in {0, 1, 2}
                       for x in pattern)):
            return False, f"{dim}_item_{index}_bad_{key}"
    # Pattern equality or unequal lengths are semantic evidence failures, not
    # malformed JSON. Preserve them so deterministic grounding can score the
    # response instead of silently dropping a model error from the denominator.
    for key in ("word_occurrence", "phone_position"):
        if key in keys and item[key] is not None and item[key] < 1:
            return False, f"{dim}_item_{index}_bad_{key}"
    if {"start_s", "end_s"} <= keys:
        start, end = item["start_s"], item["end_s"]
        if start is not None and start < 0:
            return False, f"{dim}_item_{index}_negative_start_s"
        if end is not None and end < 0:
            return False, f"{dim}_item_{index}_negative_end_s"
        if start is not None and end is not None and end < start:
            return False, f"{dim}_item_{index}_reversed_interval"
    return True, "ok"


def validate(parsed) -> tuple[bool, str]:
    if not isinstance(parsed, dict):
        return False, "not_dict"
    if set(parsed) != set(DIMS):
        return False, "bad_top_level_keys"

    for dim in DIMS:
        block = parsed.get(dim)
        if not isinstance(block, dict):
            return False, f"missing_{dim}"
        if set(block) != {"rating", "confidence", "evidence", "learner_feedback"}:
            return False, f"bad_keys_{dim}"
        if block["rating"] not in {"yes", "no"}:
            return False, f"bad_rating_{dim}"
        confidence = block["confidence"]
        if (not isinstance(confidence, int) or isinstance(confidence, bool)
                or not 0 <= confidence <= 100):
            return False, f"bad_confidence_{dim}"
        if not isinstance(block["evidence"], list):
            return False, f"bad_evidence_{dim}"
        if block["rating"] == "no" and block["evidence"]:
            return False, f"negative_with_evidence_{dim}"
        if not isinstance(block["learner_feedback"], str):
            return False, f"bad_learner_feedback_{dim}"

        keys = (_PHONE_KEYS if dim == "phoneme_error"
                else _STRESS_KEYS if dim == "lexical_stress_error"
                else _FLUENCY_KEYS)
        for index, item in enumerate(block["evidence"]):
            ok, reason = _validate_evidence(item, keys, dim, index)
            if not ok:
                return ok, reason
    return True, "ok"


def validate_stress_only(parsed) -> tuple[bool, str]:
    """Strict validation for the one-dimension pilot response."""
    dim = "lexical_stress_error"
    if not isinstance(parsed, dict):
        return False, "not_dict"
    if set(parsed) != {dim}:
        return False, "bad_top_level_keys"
    block = parsed[dim]
    if not isinstance(block, dict):
        return False, f"missing_{dim}"
    if set(block) != {"rating", "confidence", "evidence", "learner_feedback"}:
        return False, f"bad_keys_{dim}"
    if block["rating"] not in {"yes", "no"}:
        return False, f"bad_rating_{dim}"
    confidence = block["confidence"]
    if (not isinstance(confidence, int) or isinstance(confidence, bool)
            or not 0 <= confidence <= 100):
        return False, f"bad_confidence_{dim}"
    if not isinstance(block["evidence"], list):
        return False, f"bad_evidence_{dim}"
    if block["rating"] == "no" and block["evidence"]:
        return False, f"negative_with_evidence_{dim}"
    if not isinstance(block["learner_feedback"], str):
        return False, f"bad_learner_feedback_{dim}"
    for index, item in enumerate(block["evidence"]):
        ok, reason = _validate_evidence(item, _STRESS_KEYS, dim, index)
        if not ok:
            return ok, reason
    return True, "ok"


def is_refusal(raw: str) -> bool:
    return bool(raw and _REFUSAL_RE.search(raw))


def is_structured_abstention(parsed) -> bool:
    """Recognize a provider response that refuses the required binary ratings."""
    if not isinstance(parsed, dict) or not all(dim in parsed for dim in DIMS):
        return False
    for dim in DIMS:
        block = parsed.get(dim)
        if not isinstance(block, dict):
            return False
        if str(block.get("rating", "")).strip().lower() != "insufficient_information":
            return False
        if block.get("evidence") != []:
            return False
    return True


def binarize(parsed) -> dict:
    """Convert three valid ratings to 0/1 and retain 0-100 confidence."""
    out = {}
    for dim in DIMS:
        block = parsed.get(dim, {}) if isinstance(parsed, dict) else {}
        out[dim] = 1 if block.get("rating") == "yes" else 0
        out[f"{dim}_conf"] = block.get("confidence")
    return out


def binarize_stress_only(parsed) -> dict:
    block = parsed.get("lexical_stress_error", {}) if isinstance(parsed, dict) else {}
    return {
        "lexical_stress_error": 1 if block.get("rating") == "yes" else 0,
        "lexical_stress_error_conf": block.get("confidence"),
    }
