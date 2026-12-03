import json, sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pytest
from llmfactor import backtest, evaluate, features, labeler as L, models, posts as P, prices, synthetic
from llmfactor.config import Params

PRM = Params()


def test_calendar_and_holding():
    idx = pd.bdate_range("2024-01-01", "2024-02-29").drop(pd.Timestamp("2024-01-15"))   # 월요일 휴장
    cal = prices.weekly_calendar(idx)
    assert (cal.index < cal["entry"]).all() and (cal["entry"] < cal["exit"]).all()
    assert cal.loc["2024-01-12", "entry"] == pd.Timestamp("2024-01-16")
    r = pd.DataFrame(0.01, idx, ["a"])
    h = prices.holding_returns(r, cal).loc["2024-01-19", "a"]
    assert h == pytest.approx(1.01 ** 5 - 1)


def test_crash_kept_spike_dropped_halt():
    c = pd.DataFrame({"a": [100, 50, np.nan, 40, 80]}, pd.bdate_range("2024-01-01", periods=5))
    r = prices.daily_returns(c)["a"]
    assert r.iloc[1] == -0.5 and r.iloc[2] == 0 and r.iloc[3] == pytest.approx(-0.2) and r.iloc[4] == 0


def test_price_features_ignore_future():
    p, _ = synthetic.make(n_codes=20, start="2021-01-01", end="2022-12-31")
    t = prices.weekly_calendar(p["close"].index).index[60]
    q = {k: v.copy() for k, v in p.items()}
    for k in ["close", "mktcap", "trdval"]:
        q[k].loc[q[k].index > t] *= 1.2
    q["ret"] = prices.daily_returns(q["close"])
    p["ret"] = prices.daily_returns(p["close"])
    a, b = (prices.price_features(x, [t]) for x in (p, q))
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_session_cutoff():
    idx = pd.bdate_range("2024-01-01", "2024-01-31")
    s = pd.Series(pd.to_datetime(["2024-01-05 15:00:00", "2024-01-05 15:00:01", "2024-01-06 10:00", "2025-01-01"], format="mixed"))
    r = features.session_of(s, idx)
    assert list(r[:3]) == list(pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-08"])) and pd.isna(r[3])


def test_opinion_by_hand_and_no_future():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    sig = prices.weekly_calendar(idx).index
    d = pd.Timestamp("2024-02-09")
    base = pd.DataFrame([{"code": "000010", "created_at": x + pd.Timedelta(hours=10), "spam": False, "relevant": True, "stance": s,
                          "topic": "chat"} for x in idx for s in (2, 2, -2, -2)])
    f = features.opinion_features(base, idx, sig, PRM).loc[(d, "000010")]
    assert f["n"] == 20 and f["S"] == 0 and f["D"] == pytest.approx(4.0) and f["A"] == pytest.approx(0)
    late = base.copy()
    late.loc[late["created_at"] > d + pd.Timedelta(hours=16), "stance"] = 2
    g = features.opinion_features(late, idx, sig, PRM).loc[(d, "000010")]
    pd.testing.assert_series_equal(f, g)


def test_training_only_uses_closed_weeks(monkeypatch):
    p, _ = synthetic.make(n_codes=40, start="2018-01-01", end="2023-03-31")
    prm = replace(PRM, oos_end="2023-03-31")
    df, cal = prices.build_dataset(p, prm)
    X, y = models.design(df, prices.PRICE_FEATURES)
    cut = pd.Timestamp("2023-01-31")
    a, _ = models.walk_forward(X, y, cal, "2023-01-01", cut, "ridge", {"alpha": 1.0}, 0)
    late = cal.index[cal["exit"] >= a.index.get_level_values("date").min()]
    y2 = y.copy()
    y2[y2.index.get_level_values("date").isin(late)] = 9.0
    b, _ = models.walk_forward(X, y2, cal, "2023-01-01", cut, "ridge", {"alpha": 1.0}, 0)
    pd.testing.assert_series_equal(a, b)


def test_posts_clean_and_mask():
    df = pd.DataFrame({"post_id": list("1234"), "code": ["005930"] * 4, "text": ["가즈아!!", "가즈 아!!", "카톡방 무료 체험", "탈출"],
                       "created_at": pd.to_datetime(["2024-01-02 10:00", "2024-01-02 09:00", "2024-01-02", "2024-01-03"], format="mixed")})
    assert list(P.clean(df)["post_id"]) == ["2", "4"]
    m = P.Masker(pd.Series({"005930": "삼성전자", "000660": "SK하이닉스", "001680": "대상"}), {"005930": ["삼전"]})
    t = m("삼전 sk하이닉스 2024.3.5 80,000원 010-1234-5678 005930 관심 대상", "005930")
    assert t == "[종목] [타종목] [날짜] [가격] [연락처] [코드] 관심 대상"


def test_label_parse_and_params():
    ch = [("p1", ""), ("p2", ""), ("p3", "")]
    x = {"spam": False, "stance": 1, "relevant": True, "topic": "chat", "sarcasm": False}
    got = L.parse_labels(json.dumps({"labels": [{"id": 0, **x}, {"id": 1, **x}, {"id": 1, **x}, {"id": 9, **x}]}), ch)
    assert [g["post_id"] for g in got] == ["p1"]
    import inspect
    from anthropic import Anthropic
    sig = inspect.signature(Anthropic(api_key="x").messages.create).parameters
    assert set(L.request_params(ch)) <= set(sig)


def test_fake_batch_roundtrip(tmp_path, monkeypatch):
    """가짜 API로 제출→수집→재제출. 실패한 글만 다시 보내야 한다."""
    import anthropic
    from types import SimpleNamespace as N
    monkeypatch.setattr(L, "LABEL_DIR", tmp_path)
    sent = []

    class B:
        def create(self, requests):
            sent.append(requests); return N(id=f"b{len(sent)}")
        def retrieve(self, i): return N(processing_status="ended")
        def results(self, i):
            for r in sent[int(i[1:]) - 1]:
                k = len(json.loads(r["params"]["messages"][0]["content"])["posts"])
                if len(sent) == 1 and r["custom_id"] == "c1":
                    yield N(custom_id="c1", result=N(type="errored")); continue
                t = json.dumps({"labels": [{"id": j, "spam": False, "stance": 0, "relevant": True, "topic": "chat",
                                            "sarcasm": False} for j in range(k)]})
                msg = N(content=[N(type="thinking"), N(type="text", text=t)], stop_reason="end_turn", to_dict=lambda: {})
                yield N(custom_id=r["custom_id"], result=N(type="succeeded", message=msg))
    monkeypatch.setattr(anthropic, "Anthropic", lambda: N(messages=N(batches=B())))
    ids = [f"p{i}" for i in range(40)]
    L.submit(ids, ["x"] * 40, L.DEFAULT_MODEL); L.submit(ids, ["x"] * 40, L.DEFAULT_MODEL)
    assert len(sent) == 1
    L.collect(L.DEFAULT_MODEL); L.submit(ids, ["x"] * 40, L.DEFAULT_MODEL); L.collect(L.DEFAULT_MODEL)
    assert len(sent) == 2 and L.done_ids(L.run_dir(L.DEFAULT_MODEL)) == set(ids)
    assert len(L._jsonl(L.run_dir(L.DEFAULT_MODEL) / "labels.jsonl")) == 40


def test_weights():
    names = [f"{i}" for i in range(100)]
    sec = pd.Series(["A"] * 70 + ["B"] * 30, names)
    w = backtest.target_weights(names, sec, pd.Series({"A": .5, "B": .5}), PRM)
    assert w.sum() == pytest.approx(1) and w.max() <= .02 + 1e-9
    assert abs(w[sec == "A"].sum() - .5) <= .05 + 1e-6
    assert backtest.target_weights(names[:10], sec, pd.Series({"A": 1.}), PRM).sum() == pytest.approx(.2)


def test_stats():
    import statsmodels.api as sm
    x = np.random.default_rng(0).standard_normal(200) + .1
    t = sm.OLS(x, np.ones(200)).fit(cov_type="HAC", cov_kwds={"maxlags": 4}).tvalues[0]
    assert evaluate.nw_t(x, 4) == pytest.approx(t)
    from sklearn.metrics import cohen_kappa_score as ck
    a, b = np.random.default_rng(1).integers(-2, 3, (2, 300))
    assert evaluate.kappa(a, b) == pytest.approx(ck(a, b))
    assert evaluate.quadratic_kappa(a, b) == pytest.approx(ck(a, b, weights="quadratic"))


def test_load_posts_mixed_dates(tmp_path):
    f = tmp_path / "posts.csv"
    f.write_text("post_id,code,created_at,text\n1,5930,2024-01-02,a\n2,005930,2024-01-02 10:00:05,b\n")
    d = P.load_posts(f)
    assert list(d["code"]) == ["005930"] * 2 and d["created_at"].iloc[1].second == 5
