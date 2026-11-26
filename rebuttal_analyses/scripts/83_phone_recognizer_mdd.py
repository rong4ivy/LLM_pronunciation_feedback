"""
83_phone_recognizer_mdd.py — Off-the-shelf phone-recognizer MDD reference (rebuttal 2026-11-25).

Recognizer: facebook/wav2vec2-lv-60-espeak-cv-ft (Common Voice, espeak IPA; NOT trained
on L2-Arctic). Greedy CTC decoding from vocab.json (no phonemizer needed). IPA -> ARPAbet,
then Levenshtein alignment to the canonical phones of the target sentence. Every
substitution / deletion / insertion becomes an evidence item on its word (insertions go
to the preceding word). No threshold or tuning on our data.

Writes, for the phoneme subset (or --sample-csv):
  outputs/20261125_rebuttal/recognized_phones.jsonl   (speaker, file_id, recognized_flat)
  outputs/20261125_rebuttal/responses_mdd_w2v.jsonl  (pseudo-responses in ladder format,
      model_key=w2v_mdd, condition=MDD) -> scored by 81_phone_level_diagnosis.py
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCTC, Wav2Vec2FeatureExtractor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
LOCAL = HERE / "outputs/20261125_rebuttal/w2v"   # config/vocab/weights downloaded here

IPA2ARPA = {
    "i": "IY", "iː": "IY", "ɪ": "IH", "ᵻ": "IH", "ɨ": "IH", "e": "EY", "eɪ": "EY", "ɛ": "EH",
    "æ": "AE", "a": "AE", "ɑ": "AA", "ɑː": "AA", "ɒ": "AA", "ɔ": "AO", "ɔː": "AO",
    "o": "OW", "oʊ": "OW", "əʊ": "OW", "oː": "OW", "ʊ": "UH", "u": "UW", "uː": "UW",
    "ʌ": "AH", "ə": "AH", "ɐ": "AH", "ɚ": "ER", "ɝ": "ER", "ɜ": "ER", "ɜː": "ER",
    "aɪ": "AY", "aʊ": "AW", "ɔɪ": "OY",
    "p": "P", "b": "B", "t": "T", "d": "D", "k": "K", "g": "G", "ɡ": "G",
    "f": "F", "v": "V", "θ": "TH", "ð": "DH", "s": "S", "z": "Z", "ʃ": "SH", "ʒ": "ZH",
    "h": "HH", "tʃ": "CH", "dʒ": "JH", "m": "M", "n": "N", "ŋ": "NG", "l": "L", "ɫ": "L",
    "ɹ": "R", "r": "R", "ɾ": "DX", "j": "Y", "w": "W", "n̩": "N", "l̩": "L", "m̩": "M",
    # multi-phone espeak tokens (CMU-dictionary spelling)
    "ɑːɹ": "AA R", "ɔːɹ": "AO R", "oːɹ": "AO R", "ɛɹ": "EH R", "ɪɹ": "IH R", "ʊɹ": "UH R",
    "əl": "AH L", "oɪ": "OY", "ç": "HH", "aɪɚ": "AY ER", "aɪə": "AY AH", "iə": "IY AH", "ju": "Y UW", "ɑ̃": "AA",
}
DROP = {"ʔ", "<pad>", "<s>", "</s>", "<unk>", "|", ""}
# recognizer token equivalences accepted as a match
EQUIV = {("DX", "T"), ("DX", "D")}


def to_arpa(tok: str) -> str | None:
    if tok in DROP:
        return None
    t = tok.replace("ː", "ː")
    if t in IPA2ARPA:
        return IPA2ARPA[t]
    t2 = t.replace("ː", "")
    return IPA2ARPA.get(t2, "?" + tok)


def same(c, r):
    return c == r or (r, c) in EQUIV


def align(can, rec):
    n, m = len(can), len(rec)
    D = np.zeros((n + 1, m + 1)); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1,
                          D[i - 1, j - 1] + (0 if same(can[i - 1], rec[j - 1]) else 1))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (0 if same(can[i - 1], rec[j - 1]) else 1):
            ops.append(("M" if same(can[i - 1], rec[j - 1]) else "S", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("D", i - 1, None)); i -= 1
        else:
            ops.append(("I", i - 1 if i > 0 else 0, j - 1)); j -= 1
    return ops[::-1]


def load_wav(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if np.abs(x).max() > 1.5:
        x = x / 32768.0
    if sr != 16000:
        g = gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g)
    return x.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", default="outputs/20261005_balanced609_visible")
    ap.add_argument("--sample-csv", default=None)
    ap.add_argument("--out", default="outputs/20261125_rebuttal")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    B = HERE / a.benchmark_dir; out = HERE / a.out; out.mkdir(parents=True, exist_ok=True)
    keys = pd.read_csv(a.sample_csv or (B / "gold_phoneme_subset.csv"), dtype={"file_id": str})
    keys = list(zip(keys.speaker, keys.file_id))[: a.limit]
    inputs = {(r["speaker"], r["file_id"]): r for r in
              (json.loads(l) for l in open(B / "ladder_inputs_clean_exhaustive_v5_stress_pattern.jsonl"))}

    vocab = json.load(open(LOCAL / "vocab.json"))
    inv = {v: k for k, v in vocab.items()}
    fe = Wav2Vec2FeatureExtractor.from_pretrained(LOCAL)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCTC.from_pretrained(LOCAL).to(dev).eval()
    pad = vocab.get("<pad>", 0)

    f_rec = open(out / "recognized_phones.jsonl", "w")
    f_res = open(out / "responses_mdd_w2v.jsonl", "w")
    unmapped = {}
    for k in keys:
        u = inputs[k]; m = u["materials"]
        x = load_wav(ROOT / u["audio_path"])
        with torch.no_grad():
            iv = fe(x, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
            ids = model(iv).logits.argmax(-1)[0].cpu().tolist()
        toks, prev = [], None
        for t in ids:
            if t != prev and t != pad:
                toks.append(inv[t])
            prev = t
        rec = [q for p in (to_arpa(t) for t in toks) if p for q in p.split()]
        for p in rec:
            if p.startswith("?"):
                unmapped[p] = unmapped.get(p, 0) + 1
        # canonical phones with word index
        groups = [g.strip().strip("[]").split() for g in m["canonical_grouped"].split("|")]
        words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", m["sentence"])
        can, widx = [], []
        for wi, g in enumerate(groups):
            for p in g:
                can.append(re.sub(r"\d", "", p)); widx.append(wi)
        assert len(groups) == len(words), (k, len(groups), len(words))
        ev = []
        occ = lambda wi: sum(w.lower() == words[wi].lower() for w in words[: wi + 1])
        for op, i, j in align(can, rec):
            if op == "M":
                continue
            wi = widx[min(i, len(can) - 1)]
            item = dict(word=words[wi], word_occurrence=occ(wi), phone_position=None,
                        canonical_phone=can[i] if op in "SD" else None,
                        produced_phone=rec[j] if op in "SI" else None,
                        error_type={"S": "substitution", "D": "deletion", "I": "addition"}[op])
            ev.append(item)
        rec_str = " ".join("SPN" if p.startswith("?") else ("T" if p == "DX" else p) for p in rec)
        f_rec.write(json.dumps(dict(speaker=k[0], file_id=k[1], recognized_flat=rec_str,
                                    raw_ipa=" ".join(toks))) + "\n")
        f_res.write(json.dumps(dict(
            call_id=f"{k[0]}_{k[1]}__MDD__w2v_mdd", speaker=k[0], file_id=k[1],
            condition="MDD", model_key="w2v_mdd", model_id=MODEL, validation="ok",
            parsed={"phoneme_error": {"rating": "yes" if ev else "no", "evidence": ev}})) + "\n")
    print("done", len(keys), "unmapped:", sorted(unmapped.items(), key=lambda x: -x[1])[:20])


if __name__ == "__main__":
    main()
