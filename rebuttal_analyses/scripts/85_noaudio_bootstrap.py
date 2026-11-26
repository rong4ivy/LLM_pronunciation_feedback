"""
85_noaudio_bootstrap.py — Paired speaker-cluster bootstrap, C4 without audio minus C4 with audio
(rebuttal 2026-11-25). Utterances valid in BOTH conditions only. Resamples speakers within L1
(as in the paper's App. B), 5,000 draws, seed 0.

Metrics: RA+, RA-, GA+ (word), GA+ (word + phone pair), exact-word rate, MDD detection F1,
MDD detection+diagnosis F1 (pooled counts within each draw).
"""
import numpy as np, pandas as pd
D = "outputs/20261125_rebuttal/"
L1 = pd.read_csv("outputs/20261005_balanced609_visible/gold_phoneme_subset.csv", dtype={"file_id": str})
l1 = dict(zip(L1.speaker, L1.l1))


def load(tag, cond):
    pos = pd.read_csv(D + f"phone_level_rows_{tag}.csv", dtype={"fid": str}); pos = pos[pos.cond == cond]
    neg = pd.read_csv(D + f"phone_level_neg_rows_{tag}.csv", dtype={"fid": str}); neg = neg[neg.cond == cond]
    mdd = pd.read_csv(D + f"mdd_rows_{tag}.csv", dtype={"fid": str}); mdd = mdd[mdd.cond == cond]
    for c in ["ga_word", "ga_pair"]:
        pos[c] = pos[c].fillna(0.0)
    pos["exact"] = (pos.ga_word >= 0.999).astype(float)
    return pos, neg, mdd


def f1(tr, fr, fa):
    p = tr / (tr + fr) if tr + fr else 0; r = tr / (tr + fa) if tr + fa else 0
    return 2 * p * r / (p + r) if p + r else 0


def stats(pos, neg, mdd):
    return dict(**{"RA+": pos.rated_yes.mean(), "RA-": neg.said_no.mean(), "GA+word": pos.ga_word.mean(),
                   "GA+pair": pos.ga_pair.mean(), "exact": pos.exact.mean(),
                   "F1det": f1(mdd.TR.sum(), mdd.FR.sum(), mdd.FA.sum()),
                   "F1diag": f1d(mdd.CD.sum(), mdd.TR.sum(), mdd.FR.sum(), mdd.FA.sum())})


def f1d(cd, tr, fr, fa):
    # same definition as 84_mdd_metrics.py: P = CD/(TR+FR), R = CD/(TR+FA)
    p = cd / (tr + fr) if tr + fr else 0; r = cd / (tr + fa) if tr + fa else 0
    return 2 * p * r / (p + r) if p + r else 0


rng = np.random.default_rng(0)
out = []
for m in ["gemini", "qwen"]:
    A = [x[x.model == m] for x in load("ladder", "C4")]
    N = [x[x.model == m] for x in load("c4na", "C4NA")]
    keys = lambda x: set(zip(x.spk, x.fid))
    both = [keys(a) & keys(n) for a, n in zip(A, N)]
    A = [a[[k in b for k in zip(a.spk, a.fid)]] for a, b in zip(A, both)]
    N = [n[[k in b for k in zip(n.spk, n.fid)]] for n, b in zip(N, both)]
    point = {k: stats(*N)[k] - stats(*A)[k] for k in stats(*A)}
    spk = sorted(set(A[0].spk) | set(A[1].spk)); by_l1 = {}
    for s in spk: by_l1.setdefault(l1[s], []).append(s)
    draws = []
    for _ in range(5000):
        samp = [s for g in by_l1.values() for s in rng.choice(g, len(g))]
        cnt = pd.Series(samp).value_counts()
        pick = lambda x: x.loc[x.spk.repeat(1).index.repeat(x.spk.map(cnt).fillna(0).astype(int))]
        a = [pick(x) for x in A]; n = [pick(x) for x in N]
        sa, sn = stats(*a), stats(*n)
        draws.append({k: sn[k] - sa[k] for k in sa})
    dr = pd.DataFrame(draws)
    for k in point:
        lo, hi = np.percentile(dr[k], [2.5, 97.5])
        out.append(dict(model=m, metric=k, audio=round(stats(*A)[k], 3), no_audio=round(stats(*N)[k], 3),
                        diff=round(point[k], 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                        n_pos=len(A[0]), n_neg=len(A[1])))
o = pd.DataFrame(out)
o.to_csv(D + "noaudio_bootstrap.csv", index=False)
print(o.to_string(index=False))
