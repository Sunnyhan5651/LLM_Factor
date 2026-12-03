# LLM × DART 공시 팩터

**질문:** 공시를 읽으면 가격만 볼 때보다 다음 주 주가 순위를 더 잘 맞힐 수 있을까?

| 모형 | 쓰는 정보 | 상태 |
|---|---|---|
| M0 | 가격 | 완료 |
| M1 | 가격 + 공시 종류별 개수 | 완료 |
| M2 | M1 + LLM이 읽은 공시 점수 | 아직 안 함 (203건 시험만 완료) |

## 지금까지의 결과 (2023-01 ~ 2026-10, 200주)
| | Rank IC | 연 수익률 (비용 전) | 연 수익률 (비용 0.3% 차감) |
|---|---:|---:|---:|
| M0 | 0.0743 | 7.9% | -0.2% |
| M1 | 0.0745 | 8.2% | -0.6% |

- 공시 종류와 개수를 더해서 좋아졌다는 증거는 없었다 (차이 t = 0.2).
- LLM(Qwen3-4B)이 수익에 도움이 되는지는 아직 모른다.
- **이 숫자와 `results/`는 네이버 주가로 계산한 것이다.** 코드는 KRX 자료를 쓰도록 바꿨고, 다시 계산하면 숫자가 달라질 수 있다.

## 실행
KRX와 DART 키를 `../Multi_Factor/config.json`에 넣는다 (`KRX_API_KEY`, `DART_API_KEY`). 키는 이 저장소에 올리지 않는다.
업종 파일은 `../Multi_Factor/data/sectors.parquet`를 쓴다.
```bash
uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt
PY=.venv/bin/python
$PY scripts/00_fetch_krx.py     # KRX 주가
$PY scripts/01_fetch_dart.py    # DART 공시 목록
$PY scripts/02_compare.py       # M0와 M1 비교
$PY scripts/03_llm.py pilot     # 무료 LLM 시험 (Apple Silicon 맥)
$PY -m pytest -q tests
```
`04_make_ppt.py`, `05_make_script.py`는 실행하면 **발표자료와 대본을 덮어쓴다.**

## 한계
- 네이버 결과는 과거 시가총액을 현재 주식 수로 어림해 미래 정보가 일부 섞여 있다.
- 2022년 이후 성적은 이전 과제에서 이미 봤다. 배당은 포함하지 않았다.
- LLM 점수를 사람 채점과 아직 비교하지 않았다.

`archive/x_sns`는 쓰지 않는 예전 코드이며, 그 안의 `results_synthetic`은 **가짜 자료로 코드를 점검한 결과**다.
