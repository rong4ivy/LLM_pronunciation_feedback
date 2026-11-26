"""C1 listening check: at C1 the prompt has NO target sentence. If a model names words
that occur in the utterance's own sentence (vs. a random other sentence from the same
speaker set), it must have taken them from the audio."""
import json, re, numpy as np, pandas as pd, collections
B = "outputs/20261005_balanced609_visible/"
u = pd.read_csv("../aligned_data/l2_phoneme_labels.csv", usecols=["speaker", "file_id", "sentence"]).drop_duplicates(["speaker", "file_id"])
u["file_id"] = u["file_id"].str.replace("arctic_", "", regex=False)
sent = {(r.speaker, r.file_id): set(w.lower() for w in re.findall(r"[A-Za-z']+", r.sentence)) for r in u.itertuples()}
keys = list(sent); rng = np.random.default_rng(0)
stats = collections.defaultdict(lambda: [0, 0, 0, 0])  # cited, in_own, in_other, responses_with_words
for l in open(B + "responses_ladder_revised_c1c5_v2f_20261010.jsonl"):
    o = json.loads(l)
    if o["condition"] != "C1" or o.get("validation") != "ok": continue
    k = (o["speaker"], o["file_id"])
    words = []
    for dim in ("phoneme_error", "lexical_stress_error"):
        for it in (o["parsed"].get(dim) or {}).get("evidence") or []:
            w = it.get("word") if isinstance(it, dict) else None
            if w: words.append(re.sub(r"[^a-z']", "", str(w).lower()))
    words = [w for w in words if w]
    if not words: continue
    other = keys[rng.integers(len(keys))]
    while other == k: other = keys[rng.integers(len(keys))]
    s = stats[o["model_key"]]
    s[0] += len(words); s[1] += sum(w in sent[k] for w in words); s[2] += sum(w in sent[other] for w in words); s[3] += 1
for m, (c, own, oth, n) in stats.items():
    print(f"{m}: responses naming words={n}, cited words={c}, in OWN sentence={own/c:.2f}, in random OTHER sentence={oth/c:.2f}")
