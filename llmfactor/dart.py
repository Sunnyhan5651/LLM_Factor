"""DART 공시 목록 수집(무료 공식 API). 받은 달은 저장해 두고 다시 받지 않는다."""
import io
import json
import time
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import requests

from .config import ROOT

DIR = ROOT / "data" / "dart"
KEEP = ["corp_code", "corp_name", "stock_code", "report_nm", "rcept_no", "rcept_dt"]
API = "https://opendart.fss.or.kr/api/"


def key():
    f = ROOT.parent / "Multi_Factor" / "config.json"
    return json.loads(f.read_text(encoding="utf-8"))["DART_API_KEY"]


def _get(path, **q):
    for k in range(5):
        try:
            r = requests.get(API + path, params={"crtfc_key": key(), **q}, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            err = type(e).__name__          # 주소에 키가 들어 있으므로 오류 원문은 출력하지 않는다
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"DART 응답 없음: {err}")


def _list(**q):
    rows, page = [], 1
    while True:
        j = _get("list.json", page_no=page, page_count=100, **q).json()
        if j["status"] == "013":
            return rows
        if j["status"] != "000":
            raise RuntimeError(f"DART {j['status']}: {j['message']}")
        rows += [{k: x.get(k, "") for k in KEEP} for x in j["list"]]
        if page >= int(j["total_page"]):
            return rows
        page += 1
        time.sleep(0.1)


def fetch_months(start, end):
    DIR.mkdir(parents=True, exist_ok=True)
    for m in pd.period_range(start, end, freq="M"):
        f = DIR / f"list_{m}.parquet"
        if f.exists():
            continue
        d = pd.DataFrame(_list(bgn_de=m.start_time.strftime("%Y%m%d"), end_de=m.end_time.strftime("%Y%m%d"), corp_cls="Y"), columns=KEEP)
        d.to_parquet(f)
        print(m, len(d), flush=True)


def fetch_missing(codes, start, end):
    """지금 KOSPI로 분류되지 않는 종목(상장폐지 등)은 회사별로 따로 받는다.
    빼면 '공시가 없는 회사 = 나중에 상폐'라는 미래 정보가 섞인다."""
    f = DIR / "missing.parquet"
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=KEEP)
    done = DIR / "missing_done.json"           # 이미 확인한 종목은 다시 받지 않는다
    seen = set(json.loads(done.read_text())) if done.exists() else set(old["stock_code"])
    z = zipfile.ZipFile(io.BytesIO(_get("corpCode.xml").content))
    root = ET.fromstring(z.read(z.namelist()[0]))
    m = {x.findtext("stock_code").strip(): x.findtext("corp_code") for x in root.iter("list") if (x.findtext("stock_code") or "").strip()}
    have = set(pd.concat([pd.read_parquet(p, columns=["stock_code"]) for p in DIR.glob("list_*.parquet")])["stock_code"])
    out, unknown = [], []
    for c in sorted(set(codes) - have - seen):
        if c not in m:
            unknown.append(c)
            continue
        out += [{**r, "stock_code": c} for r in _list(corp_code=m[c], bgn_de=start, end_de=end)]
    pd.concat([old, pd.DataFrame(out, columns=KEEP)], ignore_index=True).to_parquet(f)
    done.write_text(json.dumps(sorted(seen | set(codes))))
    (DIR / "unknown.json").write_text(json.dumps(unknown))
    print("따로 받은 공시", len(out), "| DART에 없는 종목", len(unknown))


def load():
    d = pd.concat([pd.read_parquet(p) for p in [*DIR.glob("list_*.parquet"), *DIR.glob("missing.parquet")]])
    d = d.drop_duplicates("rcept_no")
    d = d[d["stock_code"].str.len() == 6]
    d["date"] = pd.to_datetime(d["rcept_dt"])
    return d.reset_index(drop=True)
