"""주간 Long-only 백테스트. 진입일에 거래가 없는 종목은 사고팔 수 없다."""
import numpy as np
import pandas as pd


def _fill(total, names, room):
    """room(종목별 한도) 안에서 total을 고르게 나눈다."""
    w = pd.Series(0.0, index=names)
    left, act = total, list(names)
    while left > 1e-12 and act:
        add = min(left / len(act), min(room[a] - w[a] for a in act))
        w[act] += add
        left -= add * len(act)
        act = [a for a in act if room[a] - w[a] > 1e-12]
    return w


def target_weights(names, sector, bench_sec, prm):
    """동일가중 + 섹터 편차 ±band + 종목 상한. 못 채운 부분은 현금으로 둔다."""
    names = list(names)
    if not names:
        return pd.Series(dtype=float)
    sec = sector.reindex(names).fillna("NA")
    cnt = sec.value_counts()
    b = bench_sec.reindex(cnt.index).fillna(0.0)
    cap = pd.concat([b + prm.sector_band, cnt * prm.max_weight], axis=1).min(axis=1)
    lo = pd.concat([(b - prm.sector_band).clip(lower=0), cap], axis=1).min(axis=1)
    raw = cnt / cnt.sum()
    # 총합이 1(또는 가능한 최대)이 되는 배수를 이분법으로 찾는다
    f = lambda m: np.minimum(np.maximum(raw * m, lo), cap)
    tgt = min(1.0, cap.sum())
    a, z = 0.0, 1e4
    for _ in range(80):
        mid = (a + z) / 2
        a, z = (mid, z) if f(mid).sum() < tgt else (a, mid)
    sw = f(z)
    if sw.sum() > 1:
        sw = sw / sw.sum()
    parts = [_fill(sw[s], list(sec.index[sec == s]), dict.fromkeys(sec.index[sec == s], prm.max_weight)) for s in cnt.index]
    return pd.concat(parts)


def long_only(pred, p, cal, uni, prm):
    trd, last = p["trdval"], p["close"].apply(lambda s: s.last_valid_index())
    cum = (1 + p["ret"].fillna(0)).cumprod()
    w, held, rows = pd.Series(dtype=float), set(), []
    for t in pred.index.get_level_values("date").unique():
        en, ex = cal.loc[t, "entry"], cal.loc[t, "exit"]
        pr = pred.loc[t]
        pct = pr.rank(pct=True, method="first")
        pick = (set(pct.index[pct > prm.buy_pct]) | {c for c in held if pct.get(c, 0) > prm.keep_pct})
        tradable = trd.loc[en].fillna(0) > 0
        gone = {c for c in w.index if last[c] < en}             # 상폐: 마지막 가격으로 현금화
        frozen = w[[c for c in w.index if not tradable[c] and c not in gone]]
        buyable = sorted(c for c in pick if tradable[c] and c not in frozen.index)
        u = uni.loc[t]
        members = u.index[u]
        bench_sec = p["sector"].reindex(members).fillna("NA").value_counts(normalize=True)
        tw = target_weights(buyable, p["sector"], bench_sec, prm)
        room = 1 - frozen.sum()
        if tw.sum() > room:
            tw = tw * max(room, 0) / tw.sum()
        new = pd.concat([frozen, tw])
        new = new[new > 0]
        traded = new.sub(w, fill_value=0.0).drop(labels=list(gone), errors="ignore").abs().sum()
        r = cum.loc[ex] / cum.loc[en] - 1
        gross = float((new * r.reindex(new.index)).sum())
        bench_ew = float(r.reindex(members).mean())
        mc = p["mktcap"].loc[t, members]
        bench_vw = float((r.reindex(members) * mc).sum() / mc.sum())
        rows.append({"date": t, "entry": en, "gross": gross, "turnover": traded, "bench_ew": bench_ew, "bench_vw": bench_vw,
                     "n": len(new), "cash": 1 - new.sum(), "max_w": new.max() if len(new) else 0})
        w = new * (1 + r.reindex(new.index)) / (1 + gross)
        held = set(new.index)
    return pd.DataFrame(rows).set_index("date")


def net(bt, bps):
    """진입 시 비용을 먼저 떼고 남은 돈이 굴러간다."""
    return (1 - bt["turnover"] * bps / 1e4) * (1 + bt["gross"]) - 1


def quantile_ls(pred, fwd, q=5):
    """연구용 5분위 롱숏(비용 전). 공매도 금지 기간에는 실행할 수 없다."""
    z = pd.concat({"p": pred, "f": fwd}, axis=1).dropna()
    pct = z.groupby(level="date")["p"].rank(pct=True, method="first")
    top = z["f"][pct > 1 - 1 / q].groupby(level="date").mean()
    bot = z["f"][pct <= 1 / q].groupby(level="date").mean()
    return (top - bot).rename("ls")
