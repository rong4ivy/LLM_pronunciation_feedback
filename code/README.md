# Prior over Evidence: Grounding Bottlenecks in LLM-Based Pronunciation Feedback
# experiment code and results

This folder documents how the experiments were run and scored. It contains the
core scripts, the label files we created, and summary results. Audio and the
L2-Arctic annotation are not included; they are available from the corpus
distributors.

## Code

| File | Purpose |
|---|---|
| `prompts.py` | System and user messages for the evidence ladder (C1–C5), the speaker-label block, the two output protocols, and response validation |
| `llm_client.py`, `config.py` | Model calls with the learner audio attached (Gemini 3 Flash, GPT-Audio Mini, Qwen3.5-Omni-Plus; temperature 0) |
| `run_ladder.py` | Main experiment: every utterance × model × condition |
| `run_metadata.py` | Speaker-label ablation and output-protocol comparison (phoneme task, C1/C2/C5) |
| `metrics.py` | Word-level matching of cited and annotated errors; per-response RA and GA |
| `score.py` | RA (RA+/RA−), GA+, exact-word rate, ungrounded feedback rate |
| `bootstrap.py` | Speaker-resampling intervals and paired contrasts |
| `confabulation.py` | Response categories (Figure 2) and confidence by category |
| `metadata_analysis.py` | Speaker-label effects and textbook-phone share by protocol (Figure 3, Appendix F) |

## Data

| File | Content |
|---|---|
| `phoneme_subset.csv`, `stress_subset.csv` | L2-Arctic utterances in the balanced phoneme (260) and stress (270) subsets, with labels |
| `fluency_labels_all.csv` | All 305 labelled clips, label source (listeners or strict pause rule), and membership in the main fluency set of 221 clips (`in_main_set`, 1 = disfluent in `label`) |
| `metadata_sample.csv` | The 180 utterances of the speaker-label ablation |

## Results

| File | Content |
|---|---|
| `summary.csv` | RA, RA+, RA−, GA+, GA, exact-word rate, and UFR per dimension, model, and condition (Tables 2–3) |
| `bootstrap_ci.csv`, `bootstrap_contrasts.csv` | 95% intervals and paired contrasts (Appendix B) |
| `response_categories.csv`, `confidence_by_category.csv` | Figure 2 and the confidence comparison (§4.3) |
| `metadata_label_effects.csv` | Speaker-label effects with intervals (§5, Appendix F) |
