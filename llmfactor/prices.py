"""가격 패널, 주간 달력, 유니버스, 가격 변수, 타깃.

시점: 주 마지막 거래일 15:30 신호 → 다음 거래일 종가 진입 → 그다음 주 진입일 종가 청산.
"""
import numpy as np
import pandas as pd

from .config import PANEL_DIR, SECTOR_FILE

PRICE_FEATURES = ["ret_1", "ret_5", "ret_20", "log_val", "vol_20", "log_cap", "max_20"]


def load_panels():
    out = {k: pd.read_parquet(PANEL_DIR / f"{k}.parquet") for k in ["close", "mktcap", "trdval"]}
    out["names"] = pd.read_parquet(PANEL_DIR / "names.parquet")["name"]
    out["sector"] = pd.read_parquet(SECTOR_FILE)["sector"]
    out["ret"] = daily_returns(pd.read_parquet(PANEL_DIR / "fluc.parquet"))
    out["adj"] = (1 + out["ret"].fillna(0)).cumprod().where(out["close"].ffill().notna())
    return out


def daily_returns(fluc):
    """KRX 등락률. 액면분할 등으로 바뀐 기준가가 반영되어 있다(배당은 미포함).

    급락은 그대로 두고, 가격제한을 넘는 급등(상장 첫날 등)만 0으로 둔다. 보수적인 선택이다.
    """
    return fluc.mask(fluc > 0.301, 0.0)


def weekly_calendar(index):
    """signal / entry / exit 날짜표. 진입일은 다음 주의 첫 거래일이다."""
    s = pd.Series(index, index=index)
    week = index.to_period("W-SUN")
    last = pd.DatetimeIndex(s.groupby(week).last().values)
    pos = index.get_indexer(last)
    cal = pd.DataFrame({"signal": last, "pos": pos})
    cal = cal[cal["pos"] + 1 < len(index)].copy()
    cal["entry"] = index[cal["pos"] + 1]
    cal["exit"] = cal["entry"].shift(-1)
    return cal.dropna().drop(columns="pos").set_index("signal")


def universe(p, dates, prm):
    nobs = p["close"].pct_change(fill_method=None).notna().rolling(252, min_periods=1).sum()
    ok = (p["close"] >= prm.min_price) & (p["trdval"] > 0) & (nobs >= prm.min_history) & p["mktcap"].notna()
    cap = p["mktcap"].where(ok).loc[dates]
    return cap.rank(axis=1, ascending=False, method="first") <= prm.universe_size


def price_features(p, dates):
    r, cl = p["ret"], p["adj"]
    f = {"ret_1": r, "ret_5": cl.pct_change(5, fill_method=None), "ret_20": cl.pct_change(20, fill_method=None),
         "log_val": np.log1p(p["trdval"].rolling(20, min_periods=10).mean()),
         "vol_20": r.rolling(20, min_periods=10).std(), "log_cap": np.log(p["mktcap"]),
         "max_20": r.rolling(20, min_periods=10).max()}
    return {k: v.loc[dates] for k, v in f.items()}


def holding_returns(ret, cal):
    """진입일 종가 → 청산일 종가 수익률. index=signal."""
    cum = (1 + ret.fillna(0.0)).cumprod()
    out = cum.loc[cal["exit"]].values / cum.loc[cal["entry"]].values - 1
    return pd.DataFrame(out, index=cal.index, columns=ret.columns)


def build_dataset(p, prm, opinion=None):
    """(signal, code) 긴 표. opinion이 있으면 글 수 기준을 넘는 종목만 남긴다."""
    cal = weekly_calendar(p["close"].index)
    cal = cal[(cal.index >= prm.train_start) & (cal.index <= prm.oos_end)]
    uni = universe(p, cal.index, prm)
    frames = {k: v.where(uni) for k, v in price_features(p, cal.index).items()}
    # 진입일에 거래가 없으면 살 수 없다 → 학습·IC 표본에서는 유지하고 백테스트에서 막는다 (미래 정보로 거르지 않음)
    frames["fwd"] = holding_returns(p["ret"], cal).where(uni)
    df = pd.concat({k: v.stack() for k, v in frames.items()}, axis=1)
    df.index.names = ["date", "code"]
    df = df.dropna(subset=["fwd", "log_cap"])
    if opinion is not None:
        df = df.join(opinion, how="inner")
        df = df[df["n"] >= prm.min_posts]
    return df.sort_index(), cal


def xs_rank(s):
    """날짜별 순위를 [-0.5, 0.5]로. 결측은 0(중립)."""
    g = s.groupby(level="date")
    n = g.transform("count")
    return ((g.rank() - 0.5) / n - 0.5).fillna(0.0)
