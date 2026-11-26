"""
82_run_c4_noaudio.py — Audio-free C4 control (rebuttal, Reviewer GkrA, 2026-11-25).

Condition C4NA = paper C4 (code C4P: target sentence + produced phones + canonical
phones) with NO audio. The user message is byte-identical to C4P except the audio
line, which becomes "No learner audio is provided; use the text input only."
System prompt, schema, and models are unchanged; GPT keeps the SAME model
(openai/gpt-audio-mini) instead of falling back to its text_id (gpt-4o-mini).

  python 82_run_c4_noaudio.py --benchmark-dir outputs/20261005_balanced609_visible \
      --sample-csv outputs/20261125_rebuttal/c4na_sample.csv \
      --run-id c4_noaudio_20261125 [--dry-run --limit 2]
"""
import importlib.util, sys
from pathlib import Path
import ladder_prompts_v5_ladder2 as LP2
import config

AUDIO_LINE = "- Learner audio is attached."
NOAUDIO_LINE = "- No learner audio is provided; use the text input only."

LP2.CONDITIONS.append("C4NA")
LP2.USES_AUDIO["C4NA"] = False
_orig = LP2.build_user_message


def build_user_message(cond, **m):
    if cond == "C4NA":
        msg = _orig("C4P", **m)
        assert msg.count(AUDIO_LINE) == 1
        return msg.replace(AUDIO_LINE, NOAUDIO_LINE)
    return _orig(cond, **m)


LP2.build_user_message = build_user_message
# same model with and without audio
config.MODELS["gpt4o"]["text_id"] = config.MODELS["gpt4o"]["audio_id"]
import llm_client
assert llm_client.MODELS["gpt4o"]["text_id"] == "openai/gpt-audio-mini"

sys.modules["ladder_prompts"] = LP2
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("run_ladder", HERE / "22_run_ladder.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
sys.argv = [sys.argv[0], "--conditions", "C4NA", "--models", "gemini", "gpt4o", "qwen"] + sys.argv[1:]
R.main()
