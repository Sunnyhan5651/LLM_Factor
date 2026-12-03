"""공매도 제약 × 불일치 검정. 식별에는 2021-05-03과 2023-11-06 전환만 쓴다."""
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

from .config import SHORT_REGIMES

EVENTS = {"resume_2021": ("2021-05-03", 0), "ban_2023": ("2023-11-06", 2)}   # (전환일, 직후 제외 주)


def load_members(path):
    """열: code, start, end(비면 현재까지). KOSPI200 편입 이력."""
    m = pd.read_csv(path, dtype={"code": str}, parse_dates=["start", "end"])
    m["code"] = m["code"].str.zfill(6)
    m["end"] = m["end"].fillna(pd.Timestamp("2100-01-01"))
    return m


def members_on(m, date):
    d = pd.Timestamp(date)
    return set(m.loc[(m["start"] <= d) & (m["end"] >= d), "code"])


def shortable(date, is_member):
    d = pd.Timestamp(date)
    for a, b, mem, non in SHORT_REGIMES:
        if pd.Timestamp(a) <= d <= pd.Timestamp(b):
            return mem if is_member else non
    raise ValueError(date)


def _z(s):
    g = s.groupby(level="date")
    return ((s - g.transform("mean")) / g.transform("std")).fillna(0.0)


def prepare(df, members, event, controls, months=12, drop_weeks=0, window=None):
    """구성종목 여부는 전환 전날 기준으로 고정한다(전환 뒤 편출입의 영향을 막기 위해)."""
    ev = pd.Timestamp(event)
    a, b = window or (ev - pd.DateOffset(months=months), ev + pd.DateOffset(months=months))
    d = df.index.get_level_values("date")
    x = df[(d >= a) & (d < b) & ~((d >= ev) & (d < ev + pd.Timedelta(weeks=drop_weeks)))]
    mem = members_on(members, ev - pd.Timedelta(days=1))
    o = pd.DataFrame(index=x.index)
    o["y"] = x["fwd"].clip(*x["fwd"].quantile([.005, .995]))
    o["D"] = _z(x["D"])
    for c in controls:
        o[c] = _z(x[c])
    o["M"] = x.index.get_level_values("code").isin(mem).astype(float)
    o["post"] = (x.index.get_level_values("date") >= ev).astype(float)
    return o


def _ols(o, cols):
    z = o.copy()
    z.index = z.index.set_names(["date", "code"])
    z = z.swaplevel().sort_index()
    return PanelOLS(z["y"], z[cols], entity_effects=True, time_effects=True, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True)


def triple_diff(df, members, event, controls, sign, **kw):
    """gamma: 제약이 생길 때 구성종목의 D 기울기 변화. sign=+1(전환 후 제약) / -1(전환 후 해제)."""
    o = prepare(df, members, event, controls, **kw)
    if o["post"].nunique() < 2 or o["M"].nunique() < 2:
        return None
    o["C"] = o["M"] * o["post"] if sign > 0 else 1 - o["M"] * o["post"]
    o["MP"] = o["M"] * o["post"] * sign       # C와 상수만 다르므로 시점·종목 효과 안에서 같은 변수
    o["DC"], o["DM"], o["DP"] = o["D"] * o["MP"], o["D"] * o["M"], o["D"] * o["post"]
    r = _ols(o, ["DC", "D", "DM", "DP", "MP"] + controls)
    return {"gamma": r.params["DC"], "t": r.tstats["DC"], "p": r.pvalues["DC"], "nobs": int(r.nobs),
            "members": int(o.loc[o["M"] > 0].index.get_level_values("code").nunique()),
            "weeks": int(o.index.get_level_values("date").nunique())}


def placebo(df, members, event, controls, sign, shift_months=6, months=12):
    """실제 전환 전 자료만으로 가짜 전환일을 검정한다."""
    ev = pd.Timestamp(event)
    fake = ev - pd.DateOffset(months=shift_months)
    return triple_diff(df, members, fake, controls, sign, window=(ev - pd.DateOffset(months=months), ev))


def pretrend(df, members, event, controls, months=12, drop_weeks=0):
    """분기별 D×구성종목 기울기. 전환 직전 분기(-1)가 기준."""
    o = prepare(df, members, event, controls, months=months, drop_weeks=drop_weeks)
    d = o.index.get_level_values("date")
    q = np.floor((d - pd.Timestamp(event)).days / 91.3125).astype(int)
    o["DM"] = o["D"] * o["M"]
    cols = []
    for k in sorted(set(q) - {-1}):
        f = (q == k).astype(float)
        for nm, v in [("DM", o["DM"]), ("D", o["D"]), ("M", o["M"])]:
            o[f"{nm}_q{k}"] = v * f
            cols.append(f"{nm}_q{k}")
    r = _ols(o, ["D", "DM"] + cols + controls)
    keep = [c for c in r.params.index if c.startswith("DM_q")]
    return pd.DataFrame({"coef": r.params[keep], "t": r.tstats[keep]})
