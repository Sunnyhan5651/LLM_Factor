"""M0(가격) vs M1(가격+공시 종류). 본문 점수가 있으면 M2도 함께 비교한다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from llmfactor import dart, events, prices, report
from llmfactor.config import RESULTS, ROOT, Params
from llmfactor.models import fit_predict

prm, p = Params(), prices.load_panels()
df, cal = prices.build_dataset(p, prm)
uni = prices.universe(p, cal.index, prm)
full_cal = prices.weekly_calendar(p["close"].index)
d = dart.load()
d["type"] = events.classify(d["report_nm"])
df = df.join(events.weekly(d, full_cal))
df[events.COUNT_FEATURES] = df[events.COUNT_FEATURES].fillna(0)      # 공시 없음 = 0건
print("분류된 공시:\n", d["type"].value_counts().to_string())
P, C = prices.PRICE_FEATURES, events.COUNT_FEATURES
sets, base = {"M0": P, "M1": P + C}, {"M1": "M0"}
f = ROOT / "data" / "llm_scores.parquet"
if f.exists():
    s = d.merge(pd.read_parquet(f), on="rcept_no")
    df = df.join(events.weekly(s, full_cal, "score"))
    df["score"] = df["score"].fillna(0)
    sets["M2"], base["M2"] = P + C + ["score"], "M1"
res = {k: fit_predict(df, cal, v, "ridge", prm) for k, v in sets.items()}
report.write(RESULTS / "dart", res, df, p, cal, uni, prm, "DART 공시 비교", base=("M0", base))
