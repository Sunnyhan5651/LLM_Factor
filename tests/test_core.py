import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, pytest
from llmfactor import backtest, evaluate, events, prices
from llmfactor.config import Params

PRM = Params()


def test_calendar():
    idx = pd.bdate_range("2024-01-01", "2024-02-29").drop(pd.Timestamp("2024-01-15"))
    cal = prices.weekly_calendar(idx)
    assert (cal.index < cal["entry"]).all() and cal.loc["2024-01-12", "entry"] == pd.Timestamp("2024-01-16")
    h = prices.holding_returns(pd.DataFrame(0.01, idx, ["a"]), cal).loc["2024-01-19", "a"]
    assert h == pytest.approx(1.01 ** 5 - 1)


def test_disclosure_is_known_before_buying():
    cal = prices.weekly_calendar(pd.bdate_range("2024-01-01", "2024-02-29"))
    d = pd.Series(pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-08"]))
    w = events.week_of(d, cal)
    assert list(w) == list(pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-12"]))
    assert (d < cal.loc[w, "entry"].values).all()


def test_types_and_counts():
    t = pd.Series(["[기재정정]단일판매ㆍ공급계약체결", "주요사항보고서(유상증자결정)", "주요사항보고서(자기주식처분결정)",
                   "연결재무제표기준영업(잠정)실적(공정공시)", "분기보고서 (2024.03)"])
    assert list(events.classify(t)) == ["contract", "capital_raise", "treasury_sale", "earnings", "other"]
    cal = prices.weekly_calendar(pd.bdate_range("2024-01-01", "2024-02-29"))
    d = pd.DataFrame({"date": pd.Timestamp("2024-01-03"), "stock_code": "a", "type": events.classify(t)})
    r = events.weekly(d, cal).loc[(pd.Timestamp("2024-01-05"), "a")]
    assert r["n_all"] == 5 and r["n_contract"] == 1 and "other" not in r


def test_weights():
    n = [str(i) for i in range(100)]
    s = pd.Series(["A"] * 70 + ["B"] * 30, n)
    w = backtest.target_weights(n, s, pd.Series({"A": .5, "B": .5}), PRM)
    assert w.sum() == pytest.approx(1) and w.max() <= .02 + 1e-9 and abs(w[s == "A"].sum() - .5) <= .05 + 1e-6


def test_kappa():
    from sklearn.metrics import cohen_kappa_score as ck
    a, b = [1, 0, -1, 1, 0, 1], [1, 0, 0, 1, -1, 1]
    assert evaluate.kappa(a, b) == pytest.approx(ck(a, b))
