"""라벨 → 주간 의견 변수."""
import numpy as np
import pandas as pd

OPINION_FEATURES = ["S", "D", "A", "fundamental", "dS", "dD"]
CUTOFF = pd.Timedelta(hours=15)


def session_of(created, index):
    """15:00까지의 글은 당일, 이후·휴일 글은 다음 거래일. 범위 밖은 NaT."""
    cut = (index + CUTOFF).values.astype("datetime64[ns]")
    pos = np.searchsorted(cut, created.values.astype("datetime64[ns]"), side="left")
    ok = (pos < len(index)) & (created >= index[0]).values
    out = np.full(len(created), np.datetime64("NaT"), dtype="datetime64[ns]")
    out[ok] = index.values[pos[ok]].astype("datetime64[ns]")
    return pd.Series(out, index=created.index)


def opinion_features(posts, index, signals, prm, counts=None):
    """posts: code, created_at, spam, relevant, stance, topic. 반환 index=(date, code).

    counts: code, end, n (시간별 전체 글 수). 글을 일부만 뽑았을 때 관심도 A는 이것으로 계산한다."""
    x = posts[~posts["spam"].astype(bool) & posts["relevant"].astype(bool)].copy()
    x["day"] = session_of(x["created_at"], index)
    x = x.dropna(subset=["day"])
    x["s2"] = x["stance"] ** 2
    x["fu"] = x["topic"].eq("fundamental")
    g = x.groupby(["day", "code"]).agg(n=("stance", "size"), s=("stance", "sum"), s2=("s2", "sum"), fu=("fu", "sum"))
    first = x["day"].min()
    days = index[(index >= first) & (index <= x["day"].max())]
    w = {c: g[c].unstack("code").reindex(days).fillna(0.0) for c in g}
    roll = {c: w[c].rolling(prm.window).sum() for c in w}
    n, k = roll["n"], prm.shrink_k
    var = (roll["s2"] / n - (roll["s"] / n) ** 2).clip(lower=0)
    mvar = var.where(n >= prm.min_posts).mean(axis=1)      # 그 시점까지의 글로만 계산
    vol = w["n"]
    if counts is not None:
        c = counts.assign(day=session_of(counts["end"], index)).dropna(subset=["day"])
        vol = c.groupby(["day", "code"])["n"].sum().unstack("code").reindex(index=days, columns=w["n"].columns)
    base = np.log1p(vol).rolling(prm.attn_base).mean().shift(prm.window)
    f = {"n": n, "S": roll["s"] / (n + k),
         "D": (var * n).div(n + k).fillna(0).add((k / (n + k)).mul(mvar, axis=0)),
         "A": np.log1p(vol.rolling(prm.window).mean()) - base,
         "fundamental": roll["fu"] / (n + k)}
    sig = pd.DatetimeIndex(signals).intersection(days)
    f["dS"], f["dD"] = f["S"] - f["S"].shift(prm.window), f["D"] - f["D"].shift(prm.window)
    out = pd.concat({c: d.loc[sig].stack() for c, d in f.items()}, axis=1)
    out.index.names = ["date", "code"]
    return out[out["n"] > 0]
