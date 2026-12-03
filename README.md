# Prior over Evidence: Stereotype-Driven Diagnosis in LLM-Based L2 Pronunciation Feedback

Rong Wang and Kun Sun · [arXiv:2606.15325](https://arxiv.org/abs/2606.15325)

Code for the extended version of arXiv:2606.15325 (current title: *Prior over Evidence:
Grounding Bottlenecks in LLM-Based Pronunciation Feedback*, under review).

This repository contains the code, data labels and model responses for the paper. Audio and
the original corpus annotations are not redistributed; L2-Arctic and SpeechOcean762 are
available from their distributors.

## Contents

| Folder | Content |
|---|---|
| `code/` | Scripts for the evidence ladder (C1-C5), the speaker-label and output-format experiment, scoring (RA, GA, UFR) and bootstrap intervals. See `code/README.md`. |
| `results/` | Utterance lists and labels for every subset, and the summary results behind the tables and figures. |
| `model_responses/` | Every model response used in the paper and the author response, one JSON object per line (gzip). |
| `rebuttal_analyses/` | Scripts and results for the analyses added during the author response. |

## Model responses

| File | Content |
|---|---|
| `l2arctic_ladder_C1-C5.jsonl.gz` | Main experiment on L2-Arctic: 3 models x 5 conditions, all three dimensions |
| `so762_phoneme_ladder.jsonl.gz` | SpeechOcean762 phoneme ladder (C1-C5) |
| `so762_stress_fluency_C1-C2.jsonl.gz` | SpeechOcean762 stress and fluency (C1, C2) |
| `speaker_label_x_output_format.jsonl.gz` | Speaker-label ablation (none, true L1, wrong L1) crossed with the two output formats (C1, C2, C5) |
| `audio_free_C4.jsonl.gz` | Audio-free version of C4 (Gemini, Qwen); GPT-Audio Mini accepts only requests that contain audio |
| `phone_recognizer_wav2vec2.jsonl.gz` | Off-the-shelf phone recognizer (wav2vec 2.0 trained on Common Voice), aligned to the canonical phones, in the same format as the LLM responses |
| `phone_recognizer_wav2vec2_phones.jsonl` | The recognized phone sequences (ARPAbet and the original IPA tokens) |

Each record gives the speaker, utterance id, condition, model, validation status, the
parsed response (rating, confidence, cited evidence, learner feedback) and the binary
ratings. Local file paths, timestamps and API error payloads were removed.

## Analyses added during the author response

Scripts are in `rebuttal_analyses/scripts/` and results in `rebuttal_analyses/results/`.
Result files ending in `_ladder` refer to the main experiment, `_c4na` to the audio-free
C4, and `_w2v` to the phone recognizer. The scripts use the scoring and prompting modules
of the main pipeline.

### Audio-free C4

The C4 prompt with only the audio line replaced, run with the same models and settings.

- Script: `run_c4_noaudio.py`
- Responses: `model_responses/audio_free_C4.jsonl.gz`
- Results: `noaudio_bootstrap.csv` (paired bootstrap, without minus with audio) and `c4_item_agreement.txt` (agreement between the two runs)

### Listening check at C1

Share of the words cited at C1, where the prompt contains no text, that occur in the spoken sentence.

- Result: `c1_listening_check.txt`

### Phone-level GA

A reported error counts as correct only if its word, canonical phone and produced phone all match the annotation.

- Script: `phone_level_diagnosis.py`
- Results: `phone_level_diagnosis_*.csv`

### Comparison with MDD

Standard phone-level MDD metrics (precision, recall, F1, diagnosis accuracy) for the LLMs and for an off-the-shelf phone recognizer aligned to the canonical phones.

- Scripts: `mdd_metrics.py`, `phone_recognizer_mdd.py`
- Responses: `model_responses/phone_recognizer_wav2vec2.jsonl.gz`, `model_responses/phone_recognizer_wav2vec2_phones.jsonl`
- Results: `mdd_metrics_*.csv`


