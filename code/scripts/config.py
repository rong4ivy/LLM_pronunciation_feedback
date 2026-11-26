"""Paths, models, and API settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
AUDIO_ROOT = Path(os.environ.get("AUDIO_ROOT", DATA_DIR))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))

# Input files in DATA_DIR.
UTTERANCES = "utterances.csv"        # speaker, file_id, l1, sentence, audio_path
PHONEME_SUBSET = "phoneme_subset.csv"  # speaker, file_id, label
STRESS_SUBSET = "stress_subset.csv"
FLUENCY_SUBSET = "fluency_subset.csv"
GOLD_ERRORS = "gold_errors.json"     # "SPK/file_id" -> {"phoneme_errors": [...], "stress_errors": [...]}
LADDER_INPUTS = "ladder_inputs.jsonl"  # prepared evidence strings per utterance
METADATA_SAMPLE = "metadata_sample.csv"  # speaker, file_id, l1, gender (180 utterances)

# Models. Keys are short names used in file names and records.
MODELS = {
    "gemini": {"provider": "openrouter", "id": "google/gemini-3-flash-preview"},
    "gpt_audio": {"provider": "openrouter", "id": "openai/gpt-audio-mini"},
    "qwen": {"provider": "dashscope", "id": "qwen3.5-omni-plus"},
}

# API keys are read from the environment: OPENROUTER_API_KEY, DASHSCOPE_API_KEY.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
API_RETRIES = 3
API_TIMEOUT_S = 60
API_TEMPERATURE = 0.0
API_MAX_TOKENS = 1500
