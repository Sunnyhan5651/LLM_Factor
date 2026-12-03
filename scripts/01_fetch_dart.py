import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmfactor import dart, prices

dart.fetch_months("2018-11", "2026-11")
dart.fetch_missing(prices.load_panels()["close"].columns, "20181101", "20261130")
print(len(dart.load()))
