"""X 수집.  plan(무료) → count --confirm(약 $4) → plan → fetch --confirm → build → check → (끝나면) purge"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import os
import pandas as pd
from llmfactor import labeler as L, prices, xapi as X
from llmfactor.config import INPUT, ROOT, Params

DIR = ROOT / "data" / "x"
COUNTS, RAW, DONE, LEDGER = DIR / "counts.parquet", DIR / "posts.jsonl", DIR / "done.jsonl", DIR / "ledger.jsonl"
WINDOWS = [("2024-07-01", "2024-12-31"), ("2025-05-01", "2025-10-31")]
UNIVERSE = ROOT / "x_universe.json"


def lines(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def append(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def make_plan(cal):
    wk = [w for a, b in WINDOWS for w in X.weeks(cal.index, a, b)]
    return X.sample_plan(pd.read_parquet(COUNTS), wk)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["plan", "count", "fetch", "build", "check", "purge"])
    a.add_argument("--max-usd", type=float, default=10.0, help="지금까지 쓴 돈을 포함한 총 한도")
    a.add_argument("--confirm", action="store_true")
    o = a.parse_args()
    uni = json.loads(UNIVERSE.read_text(encoding="utf-8"))
    cal = prices.weekly_calendar(pd.read_parquet(prices.PANEL_DIR / "close.parquet").index)
    budget = X.Budget(LEDGER, o.max_usd)

    if o.cmd == "plan":
        pages = sum(-(-((pd.Timestamp(e) - pd.Timestamp(s)).days + 40) // 31) for s, e in WINDOWS)
        print(f"종목 {len(uni)}개, 기간 {WINDOWS}")
        print(f"글 수 세기: 요청 최대 {len(uni) * pages}번, 최대 약 ${len(uni) * pages * X.PRICE_COUNT:.2f}")
        if COUNTS.exists():
            p = make_plan(cal)
            print(f"글 읽기: {len(p)}번 요청, 예상 {p['expect'].sum():,}건, 약 ${p['expect'].sum() * X.PRICE_POST:.2f}, 최소 {len(p) * 3.1 / 3600:.1f}시간")
        else:
            print("글 읽기 비용은 글 수를 센 뒤에 나옵니다. 상한은 약 $400입니다.")
        return print(f"지금까지 장부상 사용: ${budget.spent():.2f}")
    if o.cmd == "purge":
        if not o.confirm:
            sys.exit("원문 파일을 지웁니다. 되돌릴 수 없으니 --confirm을 붙이세요.")
        for f in [RAW, INPUT / "posts.parquet", INPUT / "gold.csv"]:
            f.unlink(missing_ok=True)
        return print("원문을 지웠습니다. 글 번호별 라벨은 data/labels에 남습니다. raw_*.jsonl도 확인하세요.")
    if o.cmd in ("count", "fetch"):
        if not o.confirm:
            sys.exit("유료 요청입니다. plan으로 비용을 본 뒤 --confirm을 붙이세요.")
        tok = os.environ.get("X_BEARER_TOKEN")
        if not tok:
            sys.exit("환경변수 X_BEARER_TOKEN이 없습니다.")
        cl = X.Client(tok, budget)
        try:
            if o.cmd == "count":
                DIR.mkdir(parents=True, exist_ok=True)
                old = pd.read_parquet(COUNTS) if COUNTS.exists() else pd.DataFrame(columns=["code", "end", "n", "win"])
                for code, names in uni.items():
                    for s, e in WINDOWS:
                        if ((old["code"] == code) & (old["win"] == s)).any():
                            continue
                        # 관심도 기준선(직전 20거래일)을 위해 앞쪽을 40일 더 센다
                        d = cl.counts(X.build_query(names), pd.Timestamp(s) - pd.Timedelta(days=40), pd.Timestamp(e) + pd.Timedelta(hours=15))
                        old = pd.concat([old, d.assign(code=code, win=s)], ignore_index=True) if len(old) else d.assign(code=code, win=s)
                        old.to_parquet(COUNTS)
            else:
                done = {(r["code"], r["start"], r["end"]) for r in lines(DONE)}
                for r in make_plan(cal).itertuples():
                    key = (r.code, str(r.start), str(r.end))
                    if key in done:
                        continue
                    got = cl.search(X.build_query(uni[r.code]), r.start, r.end, r.expect)
                    append(RAW, [{**g, "code": r.code} for g in got])
                    append(DONE, [{"code": r.code, "start": str(r.start), "end": str(r.end)}])
        except X.BudgetError as e:
            print(e)
        return print(f"장부상 사용: ${budget.spent():.2f}")
    if o.cmd == "build":
        d = pd.DataFrame(lines(RAW))
        if d.empty:
            sys.exit("수집한 글이 없습니다.")
        d["post_id"] = d["tweet_id"] + "_" + d["code"]
        d = d.drop_duplicates("post_id")
        INPUT.mkdir(parents=True, exist_ok=True)
        d[["post_id", "code", "created_at", "text"]].to_parquet(INPUT / "posts.parquet")
        pd.read_parquet(COUNTS)[["code", "end", "n"]].drop_duplicates(["code", "end"]).to_parquet(INPUT / "counts.parquet")
        (INPUT / "aliases.json").write_text(json.dumps(uni, ensure_ascii=False), encoding="utf-8")
        return print(f"{len(d):,}건 저장")
    # check: 라벨까지 끝난 뒤 쓸 만한 글이 충분한지
    lab = pd.DataFrame(L._jsonl(L.run_dir(L.DEFAULT_MODEL) / "labels.jsonl"))
    if lab.empty:
        sys.exit("라벨이 없습니다.")
    x = pd.read_parquet(INPUT / "posts.parquet").merge(lab, on="post_id")
    x["created_at"] = pd.to_datetime(x["created_at"])
    ok = x[~x["spam"].astype(bool) & x["relevant"].astype(bool)]
    wk = [w for s, e in WINDOWS for w in X.weeks(cal.index, s, e)]
    n = pd.DataFrame({b: ok[(ok["created_at"] > a) & (ok["created_at"] <= b)].groupby("code").size() for a, b in wk}).reindex(list(uni)).fillna(0)
    share = (n >= Params().min_posts).mean(axis=1)
    print(f"쓸 만한 글 비율 {len(ok) / len(x):.1%}, 주간 글 수 중앙값 {n.stack().median():.0f}")
    print(f"주의 80% 이상에서 20건을 넘긴 종목: {(share >= .8).sum()}/{len(uni)}")
    print("통과" if (share >= .8).sum() >= 20 else "미달: 20종목 이상이어야 주간 순위 상관을 잴 수 있음")


if __name__ == "__main__":
    main()
