"""M0 vs M1/M2 비교.  --synthetic: 가상 자료로 코드만 점검"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import pandas as pd
from llmfactor import features, labeler as L, posts as P, prices, report, synthetic
from llmfactor.config import INPUT, RESULTS, Params
from llmfactor.models import fit_predict


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--synthetic", action="store_true")
    a.add_argument("--effect", type=float, default=-0.001, help="가상 자료에 심을 효과(0이면 효과 없음)")
    a.add_argument("--model", default=L.DEFAULT_MODEL)
    o = a.parse_args()
    prm = Params()
    if o.synthetic:
        p, posts = synthetic.make(effect=o.effect)
        counts = None
        out, note = RESULTS / "synthetic", "가상 자료: 코드 점검용이며 성과 근거가 아님"
    else:
        p = prices.load_panels()
        f = next((INPUT / n for n in ["posts.parquet", "posts.csv"] if (INPUT / n).exists()), None)
        lab = pd.DataFrame(L._jsonl(L.run_dir(o.model) / "labels.jsonl"))
        if f is None or lab.empty:
            sys.exit("게시글 또는 라벨이 없습니다. README의 순서를 따르거나 --synthetic으로 점검하세요.")
        posts = P.clean(P.load_posts(f))
        n0 = len(posts)
        posts = posts.merge(lab, on="post_id")
        print(f"라벨 확보율 {len(posts) / n0:.1%}")
        cf = INPUT / "counts.parquet"
        counts = pd.read_parquet(cf) if cf.exists() else None
        out, note = RESULTS / "full_model", "M0와 M1·M2를 같은 종목·같은 주에서 비교"
    cal = prices.weekly_calendar(p["close"].index)
    op = features.opinion_features(posts, p["close"].index, cal.index, prm, counts)
    df, cal = prices.build_dataset(p, prm, op)
    uni = pd.Series(True, df.index).unstack(fill_value=False).reindex(columns=p["close"].columns, fill_value=False)
    pf, of = prices.PRICE_FEATURES, features.OPINION_FEATURES
    res = {"M0_ridge": fit_predict(df, cal, pf, "ridge", prm), "M0_tree": fit_predict(df, cal, pf, "tree", prm),
           "M1_ridge": fit_predict(df, cal, pf + of, "ridge", prm), "M2_tree": fit_predict(df, cal, pf + of, "tree", prm)}
    report.write(out, res, df, p, cal, uni, prm, note, base=("M0_ridge", {"M1_ridge": "M0_ridge", "M2_tree": "M0_tree"}))


if __name__ == "__main__":
    main()
