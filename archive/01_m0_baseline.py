"""M0(가격 변수만): 가진 실제 자료로 바로 돌아간다."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llmfactor import prices, report
from llmfactor.config import RESULTS, Params
from llmfactor.models import fit_predict


def main():
    prm, p = Params(), prices.load_panels()
    df, cal = prices.build_dataset(p, prm)
    uni = prices.universe(p, cal.index, prm)
    out = RESULTS / "m0_baseline"
    res = {f"M0_{k}": fit_predict(df, cal, prices.PRICE_FEATURES, k, prm) for k in ["ridge", "tree"]}
    report.write(out, res, df, p, cal, uni, prm, note="가격 변수만 쓴 기준선. 종토방·LLM 정보 없음.")


if __name__ == "__main__":
    main()
