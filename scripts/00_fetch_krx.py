import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmfactor import krx

krx.fetch("2017-12-01", "2026-11-30")
krx.build()
print("완료")
