"""KRX Open API 일별 시세(KOSPI). 하루씩 저장하고, 중단되면 이어받는다."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .config import ROOT

RAW, PANEL = ROOT / "data" / "krx" / "raw", ROOT / "data" / "krx" / "panel"
URL = "https://data-dbg.krx.co.kr/svc/apis/sto/stk_bydd_trd"
NUM = ["TDD_CLSPRC", "FLUC_RT", "ACC_TRDVAL", "MKTCAP"]


def key():
    f = ROOT.parent / "Multi_Factor" / "config.json"
    return json.loads(f.read_text(encoding="utf-8"))["KRX_API_KEY"].strip()


def _day(d, k):
    for i in range(5):
        try:
            r = requests.get(URL, headers={"AUTH_KEY": k}, params={"basDd": d}, timeout=30)
            if r.status_code == 401:
                raise PermissionError("KRX 키가 거절됐습니다.")
            if r.status_code == 200 and "OutBlock_1" in r.json():
                return r.json()["OutBlock_1"]
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"KRX 응답 없음: {d}")


def fetch(start, end, workers=3):
    """휴장일은 빈 파일로 남겨 다시 요청하지 않는다."""
    RAW.mkdir(parents=True, exist_ok=True)
    k = key()
    todo = [d for d in pd.bdate_range(start, end).strftime("%Y%m%d") if not (RAW / f"{d}.parquet").exists()]

    def one(d):
        pd.DataFrame(_day(d, k), columns=["BAS_DD", "ISU_CD", "ISU_NM", *NUM]).to_parquet(RAW / f"{d}.parquet")
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 100 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}", flush=True)


def build():
    x = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("*.parquet"))], ignore_index=True)
    for c in NUM:
        x[c] = pd.to_numeric(x[c].astype(str).str.replace(",", ""), errors="coerce")
    x["date"] = pd.to_datetime(x["BAS_DD"])
    x = x[x["ISU_CD"].str.endswith("0") & ~x["ISU_NM"].str.contains("스팩")]      # 보통주, 스팩 제외
    if x.duplicated(["date", "ISU_CD"]).any():
        raise ValueError("같은 날 같은 종목이 두 번 있습니다.")
    PANEL.mkdir(parents=True, exist_ok=True)
    pv = lambda c: x.pivot(index="date", columns="ISU_CD", values=c).sort_index()
    out = {"close": pv("TDD_CLSPRC"), "fluc": pv("FLUC_RT") / 100, "mktcap": pv("MKTCAP"), "trdval": pv("ACC_TRDVAL")}
    out["close"] = out["close"].where(out["close"] > 0)
    for n, d in out.items():
        d.to_parquet(PANEL / f"{n}.parquet")
    x.drop_duplicates("ISU_CD", keep="last").set_index("ISU_CD")[["ISU_NM"]].rename(columns={"ISU_NM": "name"}).to_parquet(PANEL / "names.parquet")
