"""모든 설정값. OOS 결과를 보기 전에 고정하고, 본 뒤에는 바꾸지 않는다."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL_DIR = ROOT / "data" / "krx" / "panel"      # KRX Open API
SECTOR_FILE = ROOT.parent / "Multi_Factor" / "data" / "sectors.parquet"
INPUT = ROOT / "data" / "input"
LABEL_DIR = ROOT / "data" / "labels"
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class Params:
    # 기간 (신호일 기준)
    train_start: str = "2019-01-01"
    train_end: str = "2021-04-30"     # 최초 학습
    val_end: str = "2022-12-31"       # 하이퍼파라미터 선택
    oos_start: str = "2023-01-01"
    oos_end: str = "2026-10-31"
    # 유니버스
    universe_size: int = 500
    min_price: float = 1000.0
    min_history: int = 200
    # 의견 변수
    window: int = 5                   # 집계 거래일
    min_posts: int = 20
    shrink_k: float = 10.0
    attn_base: int = 20
    # 포트폴리오
    buy_pct: float = 0.80             # 상위 20%면 매수
    keep_pct: float = 0.65            # 상위 35% 밖이면 매도
    max_weight: float = 0.02
    sector_band: float = 0.05
    cost_bps: float = 30.0            # 거래금액(Σ|Δw|) 1단위당
    # 검정
    nw_lags: int = 4
    boot_n: int = 2000
    boot_block: int = 8
    seed: int = 42

