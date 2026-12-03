"""Walk-forward 예측. 학습에는 예측 시점 이전에 청산이 끝난 주만 쓴다."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .evaluate import weekly_ic
from .prices import xs_rank

RIDGE_GRID = [{"alpha": a} for a in (1.0, 100.0, 1e4, 1e5)]
TREE_GRID = [{"max_leaf_nodes": l, "max_iter": i} for l in (4, 8) for i in (50, 150)]


def make(kind, hp, seed):
    if kind == "ridge":
        return Ridge(**hp)
    return HistGradientBoostingRegressor(learning_rate=0.05, min_samples_leaf=500, l2_regularization=10.0,
                                         early_stopping=False, random_state=seed, **hp)


def design(df, feats):
    X = pd.concat({f: xs_rank(df[f]) for f in feats}, axis=1)
    return X, xs_rank(df["fwd"])


def walk_forward(X, y, cal, start, end, kind, hp, seed):
    """매월 첫 신호일에 확장 윈도로 재학습."""
    d = X.index.get_level_values("date")
    exits = pd.DatetimeIndex(cal["exit"].reindex(d).values)
    dates = d.unique()[(d.unique() >= start) & (d.unique() <= end)]
    preds, coefs = [], {}
    for _, ds in pd.Series(dates, index=dates).groupby(dates.to_period("M")):
        t0 = ds.iloc[0]
        tr = np.asarray(exits < t0)
        if d[tr].nunique() < 26:
            continue
        m = make(kind, hp, seed).fit(X.values[tr], y.values[tr])
        te = np.asarray(d.isin(ds.values))
        preds.append(pd.Series(m.predict(X.values[te]), index=X.index[te]))
        if kind == "ridge":
            coefs[t0] = pd.Series(m.coef_, index=X.columns)
    if not preds:
        raise ValueError("학습 가능한 기간이 부족합니다.")
    return pd.concat(preds), pd.DataFrame(coefs).T


def fit_predict(df, cal, feats, kind, prm):
    """검증 구간에서 하이퍼파라미터를 고른 뒤 고정하고 OOS를 예측한다."""
    X, y = design(df, feats)
    grid = RIDGE_GRID if kind == "ridge" else TREE_GRID
    val_start = pd.Timestamp(prm.train_end) + pd.Timedelta(days=1)
    scores = []
    for hp in grid:
        pv, _ = walk_forward(X, y, cal, val_start, prm.val_end, kind, hp, prm.seed)
        scores.append(weekly_ic(pv, df["fwd"]).mean())
    best = grid[int(np.argmax(scores))]
    pred, coefs = walk_forward(X, y, cal, prm.oos_start, prm.oos_end, kind, best, prm.seed)
    return {"pred": pred, "hp": best, "val_ic": max(scores), "coefs": coefs}
