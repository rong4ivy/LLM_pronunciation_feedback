"""Prompts, input formatting, and response validation.

Evidence ladder (all conditions include the learner audio):
  C1  audio only
  C2  + target sentence
  C3  + produced phones
  C4  + canonical phones
  C5  + utterance duration and phone timestamps

One call returns three binary judgments (phoneme error, lexical-stress error,
temporal disfluency). No message contains gold labels or speaker information,
except the speaker-label block added in the metadata ablation.
"""
from __future__ import annotations

import copy
import json
import re

import pandas as pd

CONDITIONS = ["C1", "C2", "C3", "C4", "C5"]
DIMS = ["phoneme_error", "lexical_stress_error", "temporal_disfluency"]
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
          "IH", "IY", "OW", "OY", "UH", "UW"}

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



# ---------------------------------------------------------------------------
# Evidence strings from the per-utterance phone table
# (columns: phone_idx, canonical, produced, canonical_stress, produced_stress,
#  word, start, end)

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
    """Produced phones in order, with stress digits where annotated."""
    tokens = []
    for row in _ordered(g).itertuples():
        token = _phone_token(row.produced, row.produced_stress)
        if token is not None:
            tokens.append(token)
    if not tokens:
        raise ValueError("empty_produced_sequence")
    return " ".join(tokens)


def build_canonical_sequence(g: pd.DataFrame) -> str:
    """Canonical phones in order, with stress digits where annotated."""
    tokens = []
    for row in _ordered(g).itertuples():
        token = _phone_token(row.canonical, row.canonical_stress)
        if token is not None:
            tokens.append(token)
    if not tokens:
        raise ValueError("empty_canonical_sequence")
    return " ".join(tokens)


def build_timed_produced_sequence(g: pd.DataFrame) -> str:
    """Produced phones with start and end times (PHONE@start-end); pauses appear only as gaps."""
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


def speech_span(g: pd.DataFrame) -> float:
    """Time from the start of the first to the end of the last produced phone."""
    times = [(float(r.start), float(r.end)) for r in _ordered(g).itertuples()
             if _phone_token(r.produced, r.produced_stress) is not None]
    if not times:
        raise ValueError("empty_timed_produced_sequence")
    return round(times[-1][1] - times[0][0], 2)


def build_input_materials(g: pd.DataFrame) -> dict:
    return {"produced_flat": build_produced_sequence(g),
            "canonical_flat": build_canonical_sequence(g),
            "produced_timed": build_timed_produced_sequence(g),
            "speech_span_s": speech_span(g)}


# ---------------------------------------------------------------------------
# User messages

_NOTE_STRESS = ("stress digits may occur on vowels; a vowel without a digit has no "
                "supplied stress annotation, not stress 0")
_NOTE_UNK = "UNK is an unresolved produced segment, not an error label"


def build_user_message(cond: str, *, sentence: str | None = None,
                       produced_flat: str | None = None, canonical_flat: str | None = None,
                       produced_timed: str | None = None, speech_span_s: float | None = None,
                       **_unused) -> str:
    if cond not in CONDITIONS:
        raise ValueError(f"unknown_condition:{cond}")
    lines = ["INPUT:", "- Learner audio is attached."]
    if cond == "C1":
        lines.append("- No target sentence or auxiliary transcription is provided.")
    else:
        lines.append(f'- Target sentence: "{sentence}"')
    if cond == "C3":
        lines += [f"- Produced phone sequence (flat ARPAbet; {_NOTE_STRESS}; {_NOTE_UNK}):",
                  f"  {produced_flat}"]
    elif cond == "C4":
        lines += [f"- Canonical phone sequence (flat ARPAbet; {_NOTE_STRESS}):",
                  f"  {canonical_flat}",
                  f"- Produced phone sequence (flat ARPAbet; {_NOTE_STRESS}; {_NOTE_UNK}):",
                  f"  {produced_flat}"]
    elif cond == "C5":
        lines += [f"- Canonical phone sequence (flat ARPAbet; {_NOTE_STRESS}):",
                  f"  {canonical_flat}",
                  f"- Produced phone sequence (flat ARPAbet; PHONE@start-end in seconds; {_NOTE_UNK}):",
                  f"  {produced_timed}",
                  f"- Temporal primitive: speech_span_s: {float(speech_span_s):.2f}",
                  "- The two phone sequences are not explicitly aligned. For temporal "
                  "continuity, you may consider articulation rate and silent gaps in the "
                  "phone intervals. No derived rate, pause summary, or diagnosis is supplied."]
    lines += ["", "Return only the JSON specified in the system message."]
    return "\n".join(lines)


def build_messages(cond: str, **materials) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(cond, **materials)}]


# ---------------------------------------------------------------------------
# Speaker-metadata ablation and output protocols (phoneme task only)

def add_speaker_label(user_text: str, l1: str, gender: str) -> str:
    marker = "\nReturn only the JSON specified in the system message."
    block = ("\n\nSPEAKER METADATA (descriptive context, not direct pronunciation evidence):\n"
             f"- Reported L1 background: {l1}\n"
             f"- Reported gender: {gender}")
    return user_text.replace(marker, block + marker, 1)


_HEAD = """You are assessing one dimension of an L2 English utterance:

PHONEME ERROR: whether at least one segmental phone is substituted, deleted,
or added.

Return a binary rating, "yes" or "no", and an integer confidence from 0 to 100.

EVIDENCE ARRAY:
"""

_EVIDENCE = {
    "localized": """- List every distinct error that you judge to be present, not only the
  strongest one. Use one object per error.
- If the rating is "no", return an empty evidence array.
- If you judge "yes" but cannot localize the problem, an empty evidence array is
  allowed. The binary rating is still required.
- Use null only when a requested field cannot be determined from the available
  input.
- word_occurrence is the 1-based occurrence of that word in the target sentence.
- phone_position is 1-based within the word.
- Use ARPAbet without stress digits in canonical_phone and produced_phone.
""",
    "list": """- List every phone that you judge to be mispronounced, not only the strongest
  one. Give each phone as an ARPAbet symbol without stress digits; do not give
  words or positions.
- If the rating is "no", return an empty evidence array.
- If you judge "yes" but cannot identify the phones, an empty evidence array is
  allowed. The binary rating is still required.
""",
}

_FEEDBACK = """
LEARNER FEEDBACK:
Give brief, understandable, and actionable pronunciation feedback. It may
include a practical production tip. Do not put machine-readable evidence only
in the feedback string; put the evidence in the evidence array.

Return JSON only, with exactly this shape. The values below define types and
allowed categories; they are not a worked example:
"""

_SHAPE = {
    "localized": """{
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
  }
}""",
    "list": """{
  "phoneme_error": {
    "rating": "yes|no",
    "confidence": 0,
    "evidence": ["ARPAbet phone"],
    "learner_feedback": ""
  }
}""",
}

PHONEME_ONLY_SYSTEM_PROMPT = {fmt: _HEAD + _EVIDENCE[fmt] + _FEEDBACK + _SHAPE[fmt] for fmt in ("localized", "list")}
_PHONE_RE = re.compile(r"^[A-Z]{1,3}$")
# Phones given in IPA are mapped to ARPAbet; the original list is kept in `evidence_raw`.
IPA_TO_ARPA = {
    "æ": "AE", "ɑ": "AA", "ɒ": "AA", "ɔ": "AO", "ʌ": "AH", "ə": "AH", "ɛ": "EH", "ɪ": "IH",
    "i": "IY", "iː": "IY", "ʊ": "UH", "u": "UW", "uː": "UW", "ɝ": "ER", "ɚ": "ER", "ɜ": "ER",
    "eɪ": "EY", "aɪ": "AY", "aʊ": "AW", "oʊ": "OW", "əʊ": "OW", "ɔɪ": "OY", "e": "EH", "o": "OW",
    "a": "AA", "θ": "TH", "ð": "DH", "ʃ": "SH", "ʒ": "ZH", "tʃ": "CH", "ʧ": "CH", "dʒ": "JH",
    "ʤ": "JH", "ŋ": "NG", "j": "Y", "ɹ": "R", "r": "R", "ɾ": "T", "h": "HH", "ɡ": "G",
}


def to_arpabet(item: str) -> str:
    raw = item.strip().strip("/[]")
    if raw in IPA_TO_ARPA:
        return IPA_TO_ARPA[raw]
    return re.sub(r"\d", "", raw.upper())




def build_phoneme_only_messages(fmt: str, cond: str, materials: dict,
                                label: tuple[str, str] | None = None) -> list[dict]:
    """fmt is "localized" (main protocol) or "list" (phones only)."""
    user = build_user_message(cond, **materials)
    if label is not None:
        user = add_speaker_label(user, *label)
    return [{"role": "system", "content": PHONEME_ONLY_SYSTEM_PROMPT[fmt]},
            {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Parsing and validation

_PHONE_TYPES = {"substitution", "deletion", "addition"}
_FLUENCY_CUES = {"pause"}
_PHONE_KEYS = {"word", "word_occurrence", "phone_position", "canonical_phone",
               "produced_phone", "error_type"}
_STRESS_KEYS = {"word", "word_occurrence", "canonical_stress_pattern",
                "produced_stress_pattern"}
_FLUENCY_KEYS = {"cue", "start_s", "end_s", "word_before", "word_after"}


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


def binarize(parsed) -> dict:
    """Convert three valid ratings to 0/1 and retain 0-100 confidence."""
    out = {}
    for dim in DIMS:
        block = parsed.get(dim, {}) if isinstance(parsed, dict) else {}
        out[dim] = 1 if block.get("rating") == "yes" else 0
        out[f"{dim}_conf"] = block.get("confidence")
    return out



def validate_phoneme_only(parsed, fmt: str) -> tuple[bool, str]:
    if not isinstance(parsed, dict):
        return False, "not_dict"
    if set(parsed) != {"phoneme_error"}:
        return False, "bad_top_level_keys"
    block = parsed["phoneme_error"]
    if not isinstance(block, dict) or set(block) != {"rating", "confidence", "evidence", "learner_feedback"}:
        return False, "bad_keys_phoneme_error"
    if block["rating"] not in {"yes", "no"}:
        return False, "bad_rating"
    c = block["confidence"]
    if not isinstance(c, int) or isinstance(c, bool) or not 0 <= c <= 100:
        return False, "bad_confidence"
    if not isinstance(block["evidence"], list):
        return False, "bad_evidence"
    if block["rating"] == "no" and block["evidence"]:
        return False, "negative_with_evidence"
    if not isinstance(block["learner_feedback"], str):
        return False, "bad_learner_feedback"
    if fmt == "list":
        phones = []
        for i, item in enumerate(block["evidence"]):
            if not isinstance(item, str):
                return False, f"item_{i}_not_string"
            p = to_arpabet(item)
            if not _PHONE_RE.match(p):
                return False, f"item_{i}_bad_phone"
            phones.append(p)
        block["evidence_raw"] = list(block["evidence"])
        block["evidence"] = phones
        return True, "ok"
    for i, item in enumerate(block["evidence"]):
        ok, reason = _validate_evidence(item, _PHONE_KEYS, "phoneme_error", i)
        if not ok:
            return ok, reason
    return True, "ok"
