import json

import pandas as pd

from . import backtest, evaluate


def write(out, res, df, p, cal, uni, prm, note, base=None):
    out.mkdir(parents=True, exist_ok=True)
    ics = {k: evaluate.weekly_ic(v["pred"], df["fwd"]) for k, v in res.items()}
    ic = pd.DataFrame({k: evaluate.summary(v, prm) for k, v in ics.items()}).T
    if base:
        for k in res:
            if k != base[0] and k in base[1]:
                d = (ics[k] - ics[base[1][k]]).dropna()
                ic.loc[f"delta {k} - {base[1][k]}"] = evaluate.summary(d, prm)
    rows = {}
    for k, v in res.items():
        bt = backtest.long_only(v["pred"], p, cal, uni, prm)
        bt.to_csv(out / f"weekly_{k}.csv")
        for bps in (0, 15, 30, 50):
            r = backtest.net(bt, bps)
            x = r - bt["bench_ew"]
            rows[f"{k} {bps}bp"] = {**evaluate.perf(r), "excess_ew_ann": x.mean() * 52,
                                    "excess_ew_t": evaluate.nw_t(x, prm.nw_lags),
                                    "excess_vw_ann": (r - bt["bench_vw"]).mean() * 52,
                                    "turnover_wk": bt["turnover"].mean(), "cash": bt["cash"].mean(), "n": bt["n"].mean()}
        ls = backtest.quantile_ls(v["pred"], df["fwd"])
        rows[f"{k} 롱숏(연구용, 비용전)"] = evaluate.perf(ls)
        if len(v["coefs"]):
            v["coefs"].to_csv(out / f"coefs_{k}.csv")
    rows["벤치 동일가중"], rows["벤치 시총가중"] = evaluate.perf(bt["bench_ew"]), evaluate.perf(bt["bench_vw"])
    pf = pd.DataFrame(rows).T
    ic.to_csv(out / "ic.csv")
    pf.to_csv(out / "performance.csv")
    hp = {k: {"hp": v["hp"], "val_ic": float(v["val_ic"])} for k, v in res.items()}
    (out / "run.json").write_text(json.dumps({"params": prm.__dict__, "models": hp, "note": note}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{note}]\n\nRank IC (OOS)\n{ic.round(4)}\n\n성과 (OOS, 연율)\n{pf.round(3).to_string()}\n\n{hp}\n저장: {out}")
    return ic, pf
