"""코드 점검용 가상 자료. 여기서 나온 성과는 전략의 근거가 아니다."""
import numpy as np
import pandas as pd

from .prices import weekly_calendar


def make(n_codes=150, start="2018-01-01", end="2026-11-27", effect=0.0, seed=0, posts_per_day=8):
    """effect: 불일치가 한 표준편차 클 때 다음 보유기간 일수익률 변화."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    codes = [f"{i:05d}0" for i in range(1, n_codes + 1)]
    T, N = len(idx), n_codes
    weeks = weekly_calendar(idx)
    wk = np.searchsorted(weeks.index.values, idx.values)          # 날짜 → 그 주의 신호 번호
    nw = wk.max() + 1
    lat = np.zeros((nw, N))
    for k in range(1, nw):
        lat[k] = 0.7 * lat[k - 1] + np.sqrt(1 - 0.49) * rng.standard_normal(N)
    r = 0.02 * rng.standard_normal((T, N)) + 0.008 * rng.standard_normal((T, 1))
    for k, (sig, row) in enumerate(weeks.iterrows()):
        d = (idx > row["entry"]) & (idx <= row["exit"])
        r[d] += lat[k] * effect
    close = pd.DataFrame(10000 * np.exp(np.cumsum(np.log1p(np.clip(r, -.29, .29)), 0)), idx, codes).clip(lower=1500)
    cap = close * rng.lognormal(16, 1, N)
    val = pd.DataFrame(rng.lognormal(20, 1, (T, N)), idx, codes)
    ret = close.pct_change(fill_method=None)
    p = {"close": close, "mktcap": cap, "trdval": val, "ret": ret,
         "names": pd.Series([f"가상{i}" for i in range(N)], codes),
         "sector": pd.Series([f"S{i % 8}" for i in range(N)], codes)}
    n = rng.poisson(posts_per_day, (T, N))
    ti, ci = np.repeat(np.arange(T), n.sum(1)), np.repeat(np.tile(np.arange(N), T), n.ravel())
    spread = 1 / (1 + np.exp(-lat[wk[ti], ci]))                  # 불일치가 크면 ±2가 많아진다
    s = np.where(rng.random(len(ti)) < spread, rng.choice([-2, 2], len(ti)), rng.choice([-1, 0, 1], len(ti)))
    posts = pd.DataFrame({"code": np.array(codes)[ci],
                          "created_at": idx[ti] + pd.to_timedelta(rng.integers(0, 15 * 3600, len(ti)), unit="s"),
                          "spam": False, "relevant": True, "stance": s,
                          "topic": rng.choice(["fundamental", "flow", "chat"], len(ti))})
    return p, posts
