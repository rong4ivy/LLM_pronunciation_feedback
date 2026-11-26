"""Speaker-label ablation and output-protocol comparison (Section 5, Figure 3, Appendix F).

For each response (phoneme task, valid responses) we record whether it claims an
error, whether a cited word matches an annotated error (main protocol only), and
whether the named phones include /TH/, /DH/, /R/, or /V/.

Usage:
  python metadata_analysis.py --responses results/responses_metadata.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import metrics
from prompts import to_arpabet
from score import load_responses

TEXTBOOK = {"TH", "DH", "R", "V"}
CONDS = ["C1", "C2", "C5"]


def named_phones(block: dict, protocol: str) -> list[str]:
    """Phones claimed as mispronounced; located items whose canonical and produced
    phones are identical are not error claims."""
    phones = []
    for item in block.get("evidence") or []:
        if protocol == "phones_only":
            phones.append(to_arpabet(str(item)))
        elif isinstance(item, dict):
            can = metrics.norm_phone(item.get("canonical_phone"))
            if can and can != metrics.norm_phone(item.get("produced_phone")):
                phones.append(to_arpabet(str(item.get("canonical_phone"))))
    return phones


def response_table(path: Path) -> pd.DataFrame:
    utt = pd.read_csv(config.DATA_DIR / config.UTTERANCES, dtype={"file_id": str})
    gold = json.loads((config.DATA_DIR / config.GOLD_ERRORS).read_text())
    metrics.add_word_positions(gold, {f"{r.speaker}/{r.file_id}": r.sentence for r in utt.itertuples()})
    rows = []
    for r in load_responses(path):
        if r.get("validation") != "ok":
            continue
        protocol = r["protocol"]
        errors = gold.get(f"{r['speaker']}/{r['file_id']}", {}).get("phoneme_errors", [])
        block = r["parsed"]["phoneme_error"]
        claim = int(block["rating"] == "yes")
        phones = named_phones(block, protocol)
        matched = (claim and protocol == "located"
                   and metrics.n_matches(block.get("evidence"), errors) > 0)
        rows.append(dict(speaker=r["speaker"], l1=r["true_l1"], cond=r["condition"],
                         protocol=protocol, label=r["label"],
                         model=r["model_key"], gold=int(bool(errors)), claim=claim,
                         matched=int(bool(matched)), n_phones=len(phones),
                         textbook=int(bool(TEXTBOOK & set(phones))) if phones else np.nan))
    return pd.DataFrame(rows)


def speaker_draws(d: pd.DataFrame, B: int, seed: int) -> list[collections.Counter]:
    rng = np.random.default_rng(seed)
    groups = d.drop_duplicates("speaker").groupby("l1").speaker.apply(list)
    draws = []
    for _ in range(B):
        w = collections.Counter()
        for spks in groups:
            for s in rng.choice(spks, size=len(spks), replace=True):
                w[s] += 1
        draws.append(w)
    return draws


def share(cell: pd.DataFrame, col: str, w) -> float:
    c = cell.dropna(subset=[col])
    wt = c.speaker.map(w).fillna(0).to_numpy() if w is not None else np.ones(len(c))
    return 100 * (wt * c[col].to_numpy()).sum() / wt.sum() if wt.sum() else np.nan


def label_effects(d: pd.DataFrame, draws) -> pd.DataFrame:
    """Change vs. no label (percentage points) with 95% intervals, pooled over models."""
    measures = [("false_claims", "located", 0, "claim"), ("matched", "located", 1, "matched"),
                ("textbook_located", "located", None, "textbook"),
                ("textbook_phones_only", "phones_only", None, "textbook")]
    rows = []
    for name, protocol, gold, col in measures:
        for cond in CONDS:
            sel = d[(d.protocol == protocol) & (d.cond == cond)]
            if gold is not None:
                sel = sel[sel.gold == gold]
            base = sel[sel.label == "none"]
            for label in ("true_l1", "wrong_l1"):
                cell = sel[sel.label == label]
                diffs = [share(cell, col, w) - share(base, col, w) for w in draws]
                lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
                rows.append(dict(measure=name, cond=cond, label=label,
                                 no_label=share(base, col, None), with_label=share(cell, col, None),
                                 diff=share(cell, col, None) - share(base, col, None), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def plot_label_effects(d: pd.DataFrame, out: Path) -> None:
    """Figure 3: false claims and matched claims under the main protocol, by speaker label."""
    loc = d[d.protocol == "located"]
    series = [(0, "claim", "False error claim (error-free utterances)", "#D55E00", "-", "o"),
              (1, "matched", "≥1 gold error word matched (error utterances)", "#009E73", "-", "s")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(3.35, 2.0), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.17, top=0.72, wspace=0.12)
    for ax, cond in zip(axes, CONDS):
        for gold, col, name, colour, ls, mk in series:
            ys = [share(loc[(loc.cond == cond) & (loc.gold == gold) & (loc.label == lab)], col, None)
                  for lab in ("none", "true_l1", "wrong_l1")]
            ax.plot(range(3), ys, color=colour, ls=ls, marker=mk, ms=3.2, lw=1.1, label=name)
            for x, y in zip(range(3), ys):
                ax.text(x, y + 3.5, f"{y:.0f}", ha="center", va="bottom", fontsize=5.4, color=colour)
        ax.set_xticks(range(3)); ax.set_xticklabels(["no\nlabel", "true\nL1", "wrong\nL1"], fontsize=6)
        ax.set_xlim(-0.35, 2.35); ax.set_ylim(0, 100); ax.set_title(cond, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Responses (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.55, 1.0), frameon=False, fontsize=5.8)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = config.RESULTS_DIR; out.mkdir(parents=True, exist_ok=True)
    d = response_table(Path(args.responses))
    d.to_csv(out / "metadata_responses.csv", index=False)
    effects = label_effects(d, speaker_draws(d, args.B, args.seed))
    effects.to_csv(out / "metadata_label_effects.csv", index=False)
    plot_label_effects(d, out / "figure3_speaker_label.pdf")
    print(effects.round(1).to_string(index=False))
    print("\nPhones named per response:",
          d[d.n_phones > 0].groupby("protocol").n_phones.mean().round(1).to_dict())


if __name__ == "__main__":
    main()
