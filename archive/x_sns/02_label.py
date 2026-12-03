"""게시글 라벨링.  sample → (사람이 라벨) → estimate → submit --confirm → collect → validate"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import pandas as pd
from llmfactor import labeler as L
from llmfactor import evaluate, posts as P
from llmfactor.config import INPUT, PANEL_DIR, Params

GOLD = INPUT / "gold.csv"


def load():
    f = next((INPUT / n for n in ["posts.parquet", "posts.csv"] if (INPUT / n).exists()), None)
    if f is None:
        sys.exit(f"{INPUT}에 posts.parquet 또는 posts.csv가 없습니다.")
    df = P.clean(P.load_posts(f))
    al = INPUT / "aliases.json"
    mask = P.Masker(pd.read_parquet(PANEL_DIR / "names.parquet")["name"],
                    json.loads(al.read_text(encoding="utf-8")) if al.exists() else None)
    df["masked"] = [mask(t, c) for t, c in zip(df["text"], df["code"])]
    return df


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["sample", "estimate", "submit", "collect", "validate"])
    a.add_argument("--model", default=L.DEFAULT_MODEL, choices=list(L.BATCH_PRICE))
    a.add_argument("--pilot", action="store_true", help="gold.csv의 글만")
    a.add_argument("--confirm", action="store_true", help="실제로 제출(유료, 마스킹한 글이 Anthropic으로 전송됨)")
    a.add_argument("--n", type=int, default=1500)
    o = a.parse_args()
    if o.cmd == "collect":
        return L.collect(o.model)
    if o.cmd == "validate":
        g = pd.read_csv(GOLD, dtype={"post_id": str}).dropna(subset=["stance"])
        y = pd.DataFrame(L._jsonl(L.run_dir(o.model) / "labels.jsonl"))
        if y.empty:
            sys.exit("수집된 라벨이 없습니다.")
        m = g.merge(y, on="post_id", suffixes=("_h", "_m"))
        h, s = m["stance_h"].astype(int), m["stance_m"].astype(int)
        sg = lambda x: (x > 0).astype(int) - (x < 0).astype(int)
        print({"n": len(m), "사람라벨중 누락": len(g) - len(m), "kappa_3분류": round(evaluate.kappa(sg(h), sg(s)), 3),
               "kappa_5단계(가중)": round(evaluate.quadratic_kappa(h, s), 3)})
        return
    df = load()
    if o.cmd == "sample":
        if GOLD.exists():
            sys.exit(f"{GOLD}가 이미 있어 덮어쓰지 않습니다.")
        x = df.sample(min(o.n, len(df)), random_state=Params().seed)
        x[["post_id", "masked"]].assign(stance="").to_csv(GOLD, index=False, encoding="utf-8-sig")
        return print("저장:", GOLD, "— stance 열에 -2~2를 적으세요.")
    if o.pilot:
        df = df[df["post_id"].isin(pd.read_csv(GOLD, dtype={"post_id": str})["post_id"])]
    print(L.estimate(df["masked"].tolist(), o.model))
    if o.cmd == "submit":
        if not o.confirm:
            sys.exit("비용을 확인한 뒤 --confirm을 붙이면 제출합니다.")
        L.submit(df["post_id"].tolist(), df["masked"].tolist(), o.model)


if __name__ == "__main__":
    main()
