"""공시 제목 → 종류 → 주간 개수."""
import pandas as pd

# 위에서부터 먼저 맞는 종류로 분류한다
TYPES = {
    "earnings": r"영업\(잠정\)실적|매출액또는손익구조|실적등에대한전망",
    "contract": r"단일판매ㆍ공급계약",
    "capital_raise": r"유상증자결정|전환사채권발행결정|신주인수권부사채권발행결정|교환사채권발행결정",
    "buyback": r"자기주식취득|주식소각결정",
    "treasury_sale": r"자기주식처분결정",
    "dividend": r"배당결정|무상증자결정",
    "lawsuit": r"소송등|횡령|배임|벌금",
    "invest_mna": r"신규시설투자|타법인주식|회사합병|회사분할|유형자산",
    "ownership": r"최대주주변경|대량보유|소유상황보고|소유주식변동",
}
# LLM이 본문을 읽을 종류
LLM_TYPES = ["earnings", "contract", "capital_raise", "buyback", "treasury_sale", "lawsuit", "invest_mna"]
COUNT_FEATURES = [f"n_{t}" for t in TYPES] + ["n_all"]


def classify(titles):
    t = titles.str.replace(r"\s+", "", regex=True)
    out = pd.Series("other", index=titles.index)
    for k, rx in reversed(list(TYPES.items())):
        out[t.str.contains(rx)] = k
    return out


def week_of(dates, cal):
    """접수일 → 그 공시를 쓸 수 있는 첫 신호. 금요일 공시까지 쓰고 다음 거래일 종가에 산다.
    주말·공휴일에 접수된 공시는 다음 주로 넘긴다."""
    i = cal.index.searchsorted(dates, side="left")
    ok = i < len(cal)
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    out[ok] = cal.index[i[ok]].values
    return out


def weekly(d, cal, col=None):
    """col이 없으면 종류별 개수, 있으면 그 점수의 주간 평균."""
    d = d.assign(week=week_of(d["date"], cal)).dropna(subset=["week"])
    idx = ["week", "stock_code"]
    if col:
        out = d.groupby(idx)[[col]].mean()
    else:
        out = pd.crosstab([d["week"], d["stock_code"]], d["type"]).reindex(columns=[*TYPES, "other"], fill_value=0)
        out["n_all"] = out.sum(axis=1)
        out = out.drop(columns="other").rename(columns={t: f"n_{t}" for t in TYPES})
    out.index.names = ["date", "code"]
    return out
