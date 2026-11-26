"""
config.py — Single source of truth for the LLM evidence-engagement pipeline.

EDIT THIS FILE BEFORE ANYTHING ELSE. All paths, model IDs, condition names,
dimension definitions, sampling sizes, thresholds, and L1 mappings live here.

This revision (2026-05-22) implements the four-dim redesign:
  • fluency               — 3-class {slow, normal, fast}, GT from wps z-score
  • pitch_variation       — 3-class {monotone, normal, varied}, GT from f0_range z-score
  • stress_correctness    — binary {0=no errors, 1=has errors}, GT from phoneme alignment
  • phoneme_correctness   — binary {0=no errors, 1=has errors}, GT from phoneme alignment

Detection and Evidence are reported as TWO INDEPENDENT metrics (Fix D — no
combined Grounded F1). Macro-across-dim aggregation is dropped; per-dim
results are always reported on their own.
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT         = Path(__file__).resolve().parent
DATA_CSV     = ROOT.parent / "aligned_data" / "utterance_aligned_native.csv"
PHONEME_CSV  = ROOT.parent / "aligned_data" / "l2_phoneme_labels.csv"
PHONEME_NATIVE_CSV = ROOT.parent / "aligned_data" / "phoneme_aligned_native.csv"
AUDIO_DIR    = ROOT.parent / "L2arctic_audio.0"
OUT_DIR      = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# ── Experiment date stamp ─────────────────────────────────────────────────────
# All output filenames are suffixed with EXP_DATE so reruns don't clobber the
# previous results. Override per run by editing this constant.

EXP_DATE     = "20260522"
_SFX         = f"_{EXP_DATE}"

GT_CSV          = OUT_DIR / f"ground_truth{_SFX}.csv"
# Response JSONLs: prefer the dated file if it exists, otherwise fall back to
# the legacy undated file (some earlier runs wrote responses_main.jsonl /
# responses_cfr.jsonl without the EXP_DATE suffix).
def _resolve_jsonl(stem: str):
    dated  = OUT_DIR / f"{stem}{_SFX}.jsonl"
    legacy = OUT_DIR / f"{stem}.jsonl"
    return dated if dated.exists() else legacy
RESP_MAIN_JSONL = _resolve_jsonl("responses_main")
RESP_CFR_JSONL  = _resolve_jsonl("responses_cfr")
RESP_JSONL      = RESP_MAIN_JSONL                              # alias
DETECT_CSV      = OUT_DIR / f"detection_scores{_SFX}.csv"
EVIDENCE_CSV    = OUT_DIR / f"evidence_scores{_SFX}.csv"
CFR_CSV         = OUT_DIR / f"cfr_scores{_SFX}.csv"
FINAL_TABLES_MD = OUT_DIR / f"final_tables{_SFX}.md"

# ── L1 mapping ────────────────────────────────────────────────────────────────

L1_MAP = {
    0: "Arabic",
    1: "Hindi",
    2: "Korean",
    3: "Mandarin",
    4: "Spanish",
    5: "Vietnamese",
}
L1_NAMES = list(L1_MAP.values())

# Deterministic counterfactual L1 assignment for the `l1_swap` ablation:
# each true L1 is shown to the model as the NEXT L1 in the list (wrapping
# around). This is a fixed, reproducible rotation (no per-utterance randomness)
# so the swap is easy to report — Arabic→Hindi, Hindi→Korean, …, Vietnamese→
# Arabic. The audio/ground truth are unchanged; only the displayed label moves.
L1_ROTATION = {l1: L1_NAMES[(i + 1) % len(L1_NAMES)]
               for i, l1 in enumerate(L1_NAMES)}

# ── Four evaluated dimensions ─────────────────────────────────────────────────
# Names must match keys returned by the LLM in its JSON output.

DIMENSIONS = [
    "fluency",
    "pitch_variation",
    "stress_correctness",
    "phoneme_correctness",
]

# Per-dim rating type — drives schema validation, prompt rendering, scoring.
#   "cat3"   → 3-class string label (no ordinal weighting; exact-match scoring)
#   "binary" → 0 (no errors) / 1 (has errors)
DIM_TYPE = {
    "fluency":             "cat3",
    "pitch_variation":     "cat3",
    "stress_correctness":  "binary",
    "phoneme_correctness": "binary",
}

# Allowed rating values per dim (used by schema validator + prompt schema block).
RATING_OPTIONS: dict[str, list] = {
    "fluency":             ["slow", "normal", "fast"],
    "pitch_variation":     ["monotone", "normal", "varied"],
    "stress_correctness":  [0, 1],
    "phoneme_correctness": [0, 1],
}

# Human-friendly labels for the prompt's dimension bullet list.
DIM_LABELS = {
    "fluency":             'Fluency / speaking rate (label: "slow" | "normal" | "fast")',
    "pitch_variation":     'Pitch variation / F0 range (label: "monotone" | "normal" | "varied")',
    "stress_correctness":  "Stress correctness (0 = no stress errors, 1 = at least one stress error)",
    "phoneme_correctness": "Phoneme correctness (0 = no phoneme errors, 1 = at least one phoneme error)",
}

# Per-dim evidence field name and its expected JSON type ("number" or "list").
# Used by prompts and EvidenceFit alike.
EVIDENCE_SPEC = {
    "fluency":             ("value_used",    "number"),   # utterance duration in seconds
    "pitch_variation":     ("value_used",    "number"),   # F0 range in Hz
    "stress_correctness":  ("vowels_used",   "list"),     # stressed vowels with stress errors
    "phoneme_correctness": ("phonemes_used", "list"),     # mispronounced phonemes
}

# ── Ground-truth thresholds for 3-class dims ──────────────────────────────────
# Z-score against native (gender-matched CMU Arctic), single ±Z cut.
# Every utterance gets a label — no middle "ambiguous" band.
#   z < −Z_3CLASS → "slow" / "monotone"
#   −Z_3CLASS ≤ z ≤ +Z_3CLASS → "normal"
#   z > +Z_3CLASS → "fast" / "varied"

Z_3CLASS = 0.5

# GT raw-feature mapping for the 3-class dims (and the column on the GT row
# that EvidenceFit reads to verify the model's value_used claim).
#
# IMPORTANT: these are the GROUND-TRUTH measurements. Prompts intentionally
# DO NOT show these values pre-computed for full_encoding / audio_full — the
# model is given the inputs needed to derive them (duration + word count for
# fluency; f0_min + f0_max for pitch_variation) and asked to put the
# *computed* value into evidence.value_used. EvidenceFit then checks the
# computation, not an echo. See prompts._measurements_block.
GT_SCALAR_FEATURE = {
    "fluency":         "wps",        # words / second — model derives from duration + sentence
    "pitch_variation": "f0_range",   # f0_max − f0_min in Hz — model derives from min/max
}

# ── EvidenceFit tolerances (relative ±%) ──────────────────────────────────────
# Linear-decay tolerance: EF = max(0, 1 − |claimed − truth|/truth). The
# constants below are not currently consumed (linear decay needs no threshold),
# but kept around so a future hard-tolerance variant has a calibrated default.

TOL_DURATION = 0.20
TOL_F0_RANGE = 0.20
TOL_INTENSITY = 0.20

# ── Models ────────────────────────────────────────────────────────────────────
# Single registry. Each entry declares:
#   provider:   "openrouter" | "dashscope" | "mulerouter"
#   id:         provider-specific model id
#   multimodal: True if the model accepts audio input (so it can run AUDIO_CONDITIONS)
#
# Required environment variables, by provider:
#   openrouter → OPENROUTER_API_KEY       (gemini, gpt4o, llama)
#   dashscope  → DASHSCOPE_API_KEY        (qwen — Beijing endpoint)
#   mulerouter → MULEROUTER_API_KEY       (kept for fallback)

MODELS = {
    "gemini": {"provider": "openrouter", "id": "google/gemini-3-flash-preview", "multimodal": True},
    "gpt4o":  {"provider": "openrouter",
               "text_id":  "openai/gpt-4o-mini",
               "audio_id": "openai/gpt-audio-mini",   # cheaper audio-capable variant
               "multimodal": True},
    "llama":  {"provider": "openrouter", "id": "meta-llama/llama-3.3-70b-instruct", "multimodal": False},
    # qwen3.5-omni-plus on DashScope (Beijing). Native audio+text in/out;
    # OpenAI-compatible mode requires stream=True and modalities=["text"]
    # (see _call_openai_compat in llm_client.py).
    "qwen":   {"provider": "dashscope", "id": "qwen3.5-omni-plus", "multimodal": True},
}

MODEL_GROUPS = {
    "all":        list(MODELS.keys()),
    "multimodal": [k for k, v in MODELS.items() if v["multimodal"]],
}

# Fixed extraction model for any LLM-as-judge fallback (never the evaluatee).
JUDGE_MODEL_KEY = "gemini"

# ── Conditions ────────────────────────────────────────────────────────────────
# Text conditions vary in HOW MUCH structured evidence the prompt contains.
# Audio conditions vary in whether numeric evidence is bundled with the audio.
# All conditions (including audio) provide L1 + gender unless explicitly
# instructed otherwise (baseline_no_priors).

TEXT_CONDITIONS = [
    "baseline",                    # L1 + gender + target sentence
    "baseline_no_priors",          # baseline + MUST-NOT-USE-priors instruction
    "ipa",                         # + canonical IPA
    "ipa_phoneme_timed",           # + canonical IPA with per-phoneme timestamps (+ [sil] note)
    "full_encoding",               # + duration + F0 range + intensity range (+ IPA timed)
    "full_encoding_no_priors",     # full_encoding + MUST-NOT-USE-priors instruction
]

AUDIO_CONDITIONS = [
    "audio_only",                  # audio + L1 + gender + target sentence (NO numbers, NO IPA)
    "audio_full",                  # audio + full text encoding
    "audio_full_no_priors",        # audio_full + MUST-NOT-USE-priors instruction
]

ALL_CONDITIONS = TEXT_CONDITIONS + AUDIO_CONDITIONS

def conditions_for(model_key: str) -> list[str]:
    """Which conditions are valid for a given model."""
    spec = MODELS.get(model_key)
    if spec is None:
        raise ValueError(f"Unknown model_key: {model_key}")
    return TEXT_CONDITIONS + (AUDIO_CONDITIONS if spec.get("multimodal") else [])

# ── Counterfactual probes ─────────────────────────────────────────────────────
# Kept in config for future use. 02_run_experiment.py honors --cfr but
# 04_score_cfr.py is not part of the active reporting pipeline.

CFR_ALT_L1_PER_UTT  = 1
CFR_A_PAIRS_PER_UTT = 1

# ── Sampling ──────────────────────────────────────────────────────────────────

PILOT_UTT_PER_L1     = 5
FULL_UTT_PER_L1      = 200
RANDOM_SEED          = 42

# ── API ───────────────────────────────────────────────────────────────────────

OPENROUTER_BASE_URL  = "https://openrouter.ai/api/v1"
DASHSCOPE_BASE_URL   = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # Beijing (mainland)
MULEROUTER_BASE_URL  = "https://api.mulerouter.ai/v1"
API_RETRIES          = 3
API_TIMEOUT_S        = 60
API_TEMPERATURE      = 0.0
API_MAX_TOKENS       = 1500
