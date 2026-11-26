# Prior over Evidence: Grounding Bottlenecks in LLM-Based Pronunciation Feedback

Anonymous code, data labels and model responses for the submission. Audio and the
original corpus annotations are not redistributed; L2-Arctic and SpeechOcean762 are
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

| Script | Result file | Content |
|---|---|---|
| `81_phone_level_diagnosis.py` | `phone_level_diagnosis_*.csv` | Phone-level GA: a reported error counts only if its word, canonical phone and produced phone match the annotation |
| `82_run_c4_noaudio.py` | (responses above) | Audio-free C4: the C4 prompt with the audio line replaced, same models and settings |
| `83_phone_recognizer_mdd.py` | (responses above) | Off-the-shelf phone recognizer, IPA to ARPAbet mapping, alignment to the canonical phones |
| `84_mdd_metrics.py` | `mdd_metrics_*.csv` | Standard phone-level MDD metrics (precision, recall, F1, diagnosis accuracy) |
| `85_noaudio_bootstrap.py` | `noaudio_bootstrap.csv` | Paired speaker-cluster bootstrap, C4 without audio minus C4 with audio |
| `c4_item_agreement.py` | `c4_item_agreement.txt` | Utterance-level agreement between C4 with and without audio |
| `c1_listening_check.py` | `c1_listening_check.txt` | Share of words cited at C1 (no text in the prompt) that occur in the spoken sentence |

Result files with suffix `_ladder` refer to the main experiment, `_c4na` to the
audio-free C4, and `_w2v` to the phone recognizer. The remaining files in
`rebuttal_analyses/scripts/` are the pipeline modules these scripts import. Gold error
tokens are rebuilt from the L2-Arctic annotation with `grounded_gold.py`. Model calls
read API keys from environment variables only.
