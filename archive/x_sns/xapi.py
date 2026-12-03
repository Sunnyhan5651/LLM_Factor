"""X 공식 API 수집. 돈이 나가는 요청은 모두 Budget을 먼저 통과한다.

저장하는 것: 글 번호, 시각, 글, 종목코드. 작성자 정보는 요청하지도 저장하지도 않는다.
"""
import json
import time

import numpy as np
import pandas as pd

BASE = "https://api.x.com/2/tweets"
PRICE_POST, PRICE_COUNT = 0.005, 0.010     # 2026-12 공식 문서. 쓰기 전 개발자 콘솔에서 다시 확인
KST = "Asia/Seoul"
WORDS = ["주가", "주식", "매수", "매도", "실적", "목표가", "주주", "상승", "하락", "급등", "급락"]


class BudgetError(RuntimeError):
    pass


class Budget:
    """요청 전에 최대 비용을 장부에 적고, 응답을 받으면 실제 비용으로 고친다."""

    def __init__(self, path, limit):
        self.path, self.limit = path, limit
        self.total = sum(json.loads(l)["usd"] for l in path.read_text().splitlines()) if path.exists() else 0.0

    def spent(self):
        return self.total

    def _add(self, usd, why):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"usd": usd, "why": why, "at": time.strftime("%F %T")}) + "\n")
        self.total += usd

    def reserve(self, usd, why):
        if self.spent() + usd > self.limit + 1e-9:
            raise BudgetError(f"한도 ${self.limit}에 도달했습니다(사용 ${self.spent():.2f}).")
        self._add(usd, why)

    def settle(self, reserved, actual, why):
        if abs(actual - reserved) > 1e-12:
            self._add(actual - reserved, "정산 " + why)


class Client:
    def __init__(self, token, budget, session=None, pause=3.1):
        if session is None:
            import requests
            session = requests.Session()
        self.s, self.h, self.b, self.pause = session, {"Authorization": f"Bearer {token}"}, budget, pause

    def _get(self, path, params, reserve, cost, why):
        for k in range(4):
            self.b.reserve(reserve, why)
            time.sleep(self.pause)
            # 연결이 끊기면 청구 여부를 모르므로 예약액을 돌려놓지 않는다
            r = self.s.get(BASE + path, params=params, headers=self.h, timeout=30)
            if r.status_code == 200:
                js = r.json()
                self.b.settle(reserve, cost(js), why)
                return js
            if r.status_code == 429 or r.status_code >= 500:
                if r.status_code == 429:
                    self.b.settle(reserve, 0.0, why)
                time.sleep(self.pause * 2 ** k * 20)
                continue
            self.b.settle(reserve, 0.0, why)
            raise RuntimeError(f"X API {r.status_code}: {r.text[:300]}")
        raise RuntimeError("X API가 계속 응답하지 않습니다.")

    def counts(self, query, start, end):
        rows, tok = [], None
        while True:
            q = {"query": query, "start_time": _utc(start), "end_time": _utc(end), "granularity": "hour"}
            if tok:
                q["next_token"] = tok
            js = self._get("/counts/all", q, PRICE_COUNT, lambda j: PRICE_COUNT, "counts")
            for d in js.get("data", []):
                n = d["tweet_count"] if "tweet_count" in d else d["post_count"]
                rows.append({"end": _kst(d["end"]), "n": int(n)})
            tok = js.get("meta", {}).get("next_token")
            if not tok:
                return pd.DataFrame(rows, columns=["end", "n"])

    def search(self, query, start, end, n):
        n = int(min(500, max(10, n)))
        js = self._get("/search/all", {"query": query, "start_time": _utc(start), "end_time": _utc(end),
                                       "max_results": n, "post.fields": "created_at"},
                       n * PRICE_POST, lambda j: len(j.get("data", [])) * PRICE_POST, "posts")
        data = js.get("data", [])
        if data and "created_at" not in data[0]:
            raise RuntimeError("응답에 created_at이 없습니다. X API 문서의 필드 이름을 확인하세요.")
        return [{"tweet_id": str(d["id"]), "created_at": str(_kst(d["created_at"])), "text": d["text"]} for d in data]


def _utc(t):
    return pd.Timestamp(t).tz_localize(KST).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _kst(t):
    return pd.Timestamp(t).tz_convert(KST).tz_localize(None)


def build_query(names):
    q = "(" + " OR ".join(f'"{n}"' for n in names) + ") (" + " OR ".join(WORDS) + ") lang:ko -is:retweet -is:nullcast"
    if len(q) > 1024:
        raise ValueError("검색식이 너무 깁니다.")
    return q


def weeks(signals, start, end):
    """(직전 신호일 15시, 이번 신호일 15시] 구간들."""
    s = pd.DatetimeIndex(signals) + pd.Timedelta(hours=15)
    return [(a, b) for a, b in zip(s[:-1], s[1:]) if b >= pd.Timestamp(start) and b <= pd.Timestamp(end) + pd.Timedelta(days=1)]


def sample_plan(counts, wk, target=40, per_req=10, seed=42):
    """종목·주마다 읽을 구간을 정한다. 글이 적으면 한 주를 통째로, 많으면 짧은 구간을 글 수에 비례해 뽑는다.

    구간 길이는 한 구간에 글이 per_req건쯤 들도록 고른다(요청 수를 줄이기 위해).
    글이 많은 구간에서는 그 구간의 최신 글부터 읽히므로 완전한 무작위는 아니다.
    """
    rng, out = np.random.default_rng(seed), []
    cols = ["code", "start", "end", "expect"]
    for code, c in counts.groupby("code"):
        c = c.sort_values("end")
        for a, b in wk:
            x = c[(c["end"] > a) & (c["end"] <= b)]
            total = int(x["n"].sum())
            if total == 0:
                continue
            if total <= target:
                out.append((code, a, b, total))
                continue
            hours = (b - a) / pd.Timedelta(hours=1)
            h = next((k for k in (24, 12, 6, 3) if total * k / hours <= per_req), 1)
            k = ((b - x["end"]) / pd.Timedelta(hours=h)).astype(int)
            g = x.groupby(k)["n"].sum()
            g = g[g > 0]
            got = 0
            for i in rng.choice(g.index.values, len(g), replace=False, p=(g / g.sum()).values):
                if got >= target:
                    break
                e = b - pd.Timedelta(hours=h * int(i))
                m = int(min(g[i], per_req))
                out.append((code, max(a, e - pd.Timedelta(hours=h)), e, m))
                got += m
    return pd.DataFrame(out, columns=cols)
