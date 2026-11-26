"""Speaker-resampling confidence intervals and paired contrasts between conditions.

Speakers are resampled with replacement within each L1 (B draws); every utterance
enters with the multiplicity of its speaker. The same draws are used for all models
and conditions, so differences between conditions are paired.

Usage:
  python bootstrap.py --scores results/utterance_scores.csv [--B 2000]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONTRASTS = [("C2", "C1"), ("C3", "C2"), ("C4", "C3"), ("C5", "C4")]


def speaker_weights(keys: pd.DataFrame, B: int, rng) -> np.ndarray:
    """(B, n) multiplicity of each utterance under L1-stratified speaker resampling."""
    speakers = list(keys.speaker.unique())
    index = {s: i for i, s in enumerate(speakers)}
    counts = np.zeros((B, len(speakers)))
    for spks in keys.drop_duplicates("speaker").groupby("l1").speaker.apply(list):
        draws = rng.integers(0, len(spks), size=(B, len(spks)))
        for j, s in enumerate(spks):
            counts[:, index[s]] += (draws == j).sum(axis=1)
    return counts[:, keys.speaker.map(index).to_numpy()]


def balanced(values, use, gold, W):
    """Mean of the two per-class means, for each row of W."""
    parts = []
    for cls in (1, 0):
        m = (gold == cls) & use
        num = W[:, m] @ values[m]
        den = W[:, m].sum(axis=1)
        parts.append(np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0))
    return (parts[0] + parts[1]) / 2


def cell(d: pd.DataFrame, W: np.ndarray) -> dict:
    gold = d.gold.to_numpy()
    ok = (d.status == "ok").to_numpy()
    everyone = np.ones(len(d), dtype=bool)
    ra = d.correct.fillna(0).to_numpy(float)   # invalid responses count as wrong when attempted
    ga = d.ga.fillna(0).to_numpy(float)
    return {"RA": balanced(ra, ok, gold, W), "GA": balanced(ga, ok, gold, W),
            "RA_attempted": balanced(ra, everyone, gold, W)}


def interval(x):
    x = x[~np.isnan(x)]
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    df = pd.read_csv(args.scores, dtype={"file_id": str})
    rng = np.random.default_rng(args.seed)
    rows, contrasts = [], []
    for dim, dd in df.groupby("dim"):
        keys = dd[["speaker", "file_id", "l1"]].drop_duplicates(["speaker", "file_id"]).reset_index(drop=True)
        pos = {k: i for i, k in enumerate(zip(keys.speaker, keys.file_id))}
        W = speaker_weights(keys, args.B, rng)
        W0 = np.ones((1, len(keys)))
        boot = {}
        for (model, cond), d in dd.groupby(["model", "cond"]):
            d = d.assign(_i=[pos[k] for k in zip(d.speaker, d.file_id)]).sort_values("_i")
            point, bs = cell(d, W0), cell(d, W)
            boot[(model, cond)] = bs
            row = dict(dim=dim, model=model, cond=cond, valid=int((d.status == "ok").sum()), n=len(d))
            for m in bs:
                if m == "GA" and dim == "temporal_disfluency":
                    continue
                lo, hi = interval(bs[m])
                row.update({m: point[m][0], f"{m}_lo": lo, f"{m}_hi": hi})
            rows.append(row)
        for model in dd.model.unique():
            for a, b in CONTRASTS:
                if (model, a) not in boot or (model, b) not in boot:
                    continue
                for m in ("RA", "GA") if dim != "temporal_disfluency" else ("RA",):
                    diff = boot[(model, a)][m] - boot[(model, b)][m]
                    pa = next(r[m] for r in rows if (r["dim"], r["model"], r["cond"]) == (dim, model, a))
                    pb = next(r[m] for r in rows if (r["dim"], r["model"], r["cond"]) == (dim, model, b))
                    lo, hi = interval(diff)
                    contrasts.append(dict(dim=dim, model=model, metric=m, contrast=f"{a}-{b}",
                                          diff=pa - pb, lo=lo, hi=hi, excludes_0=bool(lo > 0 or hi < 0)))
    out = Path(args.scores).parent
    pd.DataFrame(rows).to_csv(out / "bootstrap_ci.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "bootstrap_contrasts.csv", index=False)
    print(pd.DataFrame(contrasts).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
