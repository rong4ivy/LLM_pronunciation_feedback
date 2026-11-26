"""What each response tells the learner (Figure 2) and self-reported confidence by category.

Categories (phoneme and stress, valid responses, three models pooled):
  grounded      "yes" and at least one cited word matches an annotated error
  confabulated  "yes" and no cited word matches an annotated error
  missed        "no" on an utterance with an annotated error
  correct_no    "no" on an utterance without one

Usage:
  python confabulation.py --scores results/utterance_scores.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GREEN, ORANGE, GREY = "#009E73", "#D55E00", "#E2E4E8"
DIMS = [("phoneme_error", "Phoneme"), ("lexical_stress_error", "Stress")]
CONDS = ["C1", "C2", "C3", "C4", "C5"]
PANELS = [(1, "With annotated error", [("grounded", "≥1 gold error word matched", GREEN),
                                       ("confabulated", "No gold error word matched", ORANGE),
                                       ("missed", "No error reported (miss)", GREY)]),
          (0, "Without annotated error", [("confabulated", "False error claim", ORANGE),
                                          ("correct_no", "Correct no-error response", GREY)])]


def shares(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.status == "ok") & df.dim.isin([k for k, _ in DIMS])]
    t = (d.groupby(["dim", "gold", "cond"]).category.value_counts(normalize=True)
         .unstack(fill_value=0) * 100)
    return t.reset_index()


def plot(t: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(3.35, 2.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.14, top=0.74, hspace=0.23, wspace=0.2)
    for r, (dim, label) in enumerate(DIMS):
        for c, (gold, title, cats) in enumerate(PANELS):
            ax = axes[r, c]
            s = t[(t.dim == dim) & (t.gold == gold)].set_index("cond").reindex(CONDS)
            left = pd.Series(0.0, index=CONDS)
            for cat, name, col in cats:
                vals = s[cat] if cat in s else pd.Series(0.0, index=CONDS)
                ax.barh(CONDS, vals, left=left, color=col, height=0.7, edgecolor="white",
                        linewidth=0.3, label=name)
                for i, cond in enumerate(CONDS):
                    if vals[cond] >= 5:
                        ax.text(left[cond] + vals[cond] / 2, i, f"{vals[cond]:.0f}",
                                ha="center", va="center", fontsize=6.5)
                left += vals
            ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                x0 = ax.get_position().x0
                fig.text(x0, 0.97, title, fontsize=7.3, fontweight="bold", va="top")
                h, l = ax.get_legend_handles_labels()
                fig.legend(h, l, loc="upper left", bbox_to_anchor=(x0, 0.925), frameon=False,
                           fontsize=5.8, handlelength=1.1, labelspacing=0.35)
            if c == 0:
                ax.set_ylabel(label)
            if r == 1:
                ax.set_xlabel("Responses (%)")
    axes[0, 0].invert_yaxis()
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.scores, dtype={"file_id": str})
    out = Path(args.scores).parent
    t = shares(df)
    t.to_csv(out / "response_categories.csv", index=False)
    plot(t, out / "figure2_confabulation.pdf")
    print(t.round(1).to_string(index=False))
    d = df[df.category.isin(["grounded", "confabulated"])]
    conf = d.groupby(["dim", "model", "category"]).confidence.mean().unstack().round(1)
    conf.to_csv(out / "confidence_by_category.csv")
    print("\nMean confidence by category\n" + conf.to_string())


if __name__ == "__main__":
    main()
