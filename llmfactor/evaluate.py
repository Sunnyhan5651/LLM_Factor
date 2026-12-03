import numpy as np
import pandas as pd


def weekly_ic(pred, fwd):
    z = pd.concat({"p": pred, "f": fwd}, axis=1).dropna()
    r = z.groupby(level="date").rank()
    g = r.groupby(level="date")
    c = r - g.transform("mean")
    num = (c["p"] * c["f"]).groupby(level="date").sum()
    den = np.sqrt((c["p"] ** 2).groupby(level="date").sum() * (c["f"] ** 2).groupby(level="date").sum())
    return (num / den).where(g.size() >= 20).dropna()


def nw_t(x, lags):
    """평균의 Newey–West t값."""
    x = np.asarray(x, float)
    e, n = x - x.mean(), len(x)
    v = e @ e / n
    for l in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


def block_ci(x, n, block, seed):
    """순환 블록 부트스트랩 95% 구간."""
    x, rng = np.asarray(x, float), np.random.default_rng(seed)
    T, b = len(x), min(block, len(x))
    st = rng.integers(0, T, size=(n, -(-T // b)))
    idx = ((st[:, :, None] + np.arange(b)) % T).reshape(n, -1)[:, :T]
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


def summary(x, prm):
    lo, hi = block_ci(x, prm.boot_n, prm.boot_block, prm.seed)
    return {"mean": float(np.mean(x)), "t_NW": float(nw_t(x, prm.nw_lags)), "ci_low": float(lo),
            "ci_high": float(hi), "weeks": int(len(x))}


def perf(r, periods=52):
    r = pd.Series(r).dropna()
    eq = (1 + r).cumprod()
    vol = r.std() * np.sqrt(periods)
    return {"ann_ret": eq.iloc[-1] ** (periods / len(r)) - 1, "ann_vol": vol,
            "sharpe": r.mean() * periods / vol if vol > 0 else np.nan,
            "mdd": (eq / np.maximum(eq.cummax(), 1.0) - 1).min()}


def quadratic_kappa(a, b, labels=(-2, -1, 0, 1, 2)):
    k = len(labels)
    m = {l: i for i, l in enumerate(labels)}
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[m[x], m[y]] += 1
    W = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in np.unique(np.r_[a, b]))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan
