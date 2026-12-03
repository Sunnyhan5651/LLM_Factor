import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, pytest
from llmfactor import features, prices, xapi as X
from llmfactor.config import Params


class R:
    def __init__(s, code, js): s.status_code, s.js, s.text = code, js, str(js)
    def json(s): return s.js


class S:
    def __init__(s, seq): s.seq, s.calls = list(seq), []
    def get(s, url, **k): s.calls.append((url, k["params"])); return s.seq.pop(0)


def client(tmp_path, seq, limit=10):
    b = X.Budget(tmp_path / "l.jsonl", limit)
    return X.Client("t", b, S(seq), pause=0), b


def test_budget_blocks_before_request(tmp_path):
    c, b = client(tmp_path, [], limit=0.04)
    with pytest.raises(X.BudgetError):
        c.search("q", "2024-07-01", "2024-07-02", 10)
    assert c.s.calls == [] and b.spent() == 0


def test_search_bills_actual_and_drops_author(tmp_path):
    d = {"data": [{"id": "1", "created_at": "2024-07-01T06:00:00Z", "text": "a", "author_id": "9"}]}
    c, b = client(tmp_path, [R(429, {}), R(200, d)])
    out = c.search("q", "2024-07-01 14:00", "2024-07-01 15:00", 3)
    assert out == [{"tweet_id": "1", "created_at": "2024-07-01 15:00:00", "text": "a"}]
    assert b.spent() == pytest.approx(0.005)
    assert c.s.calls[0][1]["start_time"] == "2024-07-01T05:00:00Z" and c.s.calls[0][1]["max_results"] == 10


def test_counts_pages_and_error(tmp_path):
    pg = lambda h, m: R(200, {"data": [{"end": f"2024-07-01T0{h}:00:00Z", "tweet_count": h}], "meta": m})
    c, b = client(tmp_path, [pg(5, {"next_token": "z"}), pg(6, {})])
    d = c.counts("q", "2024-07-01", "2024-07-02")
    assert list(d["n"]) == [5, 6] and d["end"].iloc[1] == pd.Timestamp("2024-07-01 15:00") and b.spent() == pytest.approx(.02)
    c, b = client(tmp_path / "e", [R(403, {"x": 1})])
    with pytest.raises(RuntimeError, match="403"):
        c.counts("q", "2024-07-01", "2024-07-02")
    assert b.spent() == 0


def test_network_failure_keeps_reservation(tmp_path):
    class Bad:
        def get(s, *a, **k): raise OSError()
    b = X.Budget(tmp_path / "l", 1)
    with pytest.raises(OSError):
        X.Client("t", b, Bad(), pause=0).search("q", "2024-07-01", "2024-07-02", 10)
    assert b.spent() == pytest.approx(.05)


def test_plan_weeks_and_cap():
    sig = pd.to_datetime(["2024-07-05", "2024-07-12", "2024-07-19"])
    wk = X.weeks(sig, "2024-07-08", "2024-07-31")
    assert len(wk) == 2 and wk[0] == (pd.Timestamp("2024-07-05 15:00"), pd.Timestamp("2024-07-12 15:00"))
    c = pd.DataFrame({"code": "a", "end": pd.date_range("2024-07-05 16:00", "2024-07-19 15:00", freq="h"), "n": 50})
    p = X.sample_plan(c, wk)
    assert p["expect"].sum() == 80 and not p.duplicated().any()
    assert X.sample_plan(c.assign(n=0), wk).empty
    low = X.sample_plan(c.assign(n=(c.index % 24 == 0).astype(int)), wk)
    assert len(low) == 2 and (low["start"] == [w[0] for w in wk]).all()      # 글이 적으면 한 주에 요청 한 번
    mid = X.sample_plan(c.assign(n=1), wk)                                   # 주 168건
    assert (mid["end"] - mid["start"] == pd.Timedelta(hours=6)).all() and len(mid) <= 16
    for s, e in zip(mid["start"], mid["end"]):
        assert any(a <= s and e <= b for a, b in wk)


def test_queries_fit():
    u = json.loads((Path(__file__).parents[1] / "x_universe.json").read_text(encoding="utf-8"))
    assert len(u) == 30
    for n in u.values():
        assert "-is:retweet" in X.build_query(n)


def test_attention_uses_full_counts():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    d = pd.Timestamp("2024-02-09")
    po = pd.DataFrame([{"code": "a", "created_at": x + pd.Timedelta(hours=10), "spam": False, "relevant": True, "stance": 1,
                        "topic": "chat"} for x in idx for _ in range(4)])
    ct = pd.DataFrame({"code": "a", "end": idx + pd.Timedelta(hours=10), "n": 100})
    ct.loc[ct["end"] > d - pd.Timedelta(days=5), "n"] = 1000
    sig = prices.weekly_calendar(idx).index
    a = features.opinion_features(po, idx, sig, Params(), ct).loc[(d, "a"), "A"]
    b = features.opinion_features(po, idx, sig, Params()).loc[(d, "a"), "A"]
    assert a > 2 and b == pytest.approx(0)


def test_irrelevant_dropped():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    po = pd.DataFrame([{"code": "a", "created_at": x + pd.Timedelta(hours=10), "spam": False, "relevant": k < 4, "stance": 1 if k < 4 else -2,
                        "topic": "chat"} for x in idx for k in range(8)])
    f = features.opinion_features(po, idx, prices.weekly_calendar(idx).index, Params()).loc[(pd.Timestamp("2024-02-09"), "a")]
    assert f["n"] == 20 and f["S"] == pytest.approx(20 / 30)
