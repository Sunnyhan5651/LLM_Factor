# LLM_Factor: SNS(X) 글로 다음 주 주가 예측하기

질문: **SNS 의견을 더하면 가격 정보만 볼 때보다 다음 주 수익률 순위를 더 잘 맞히는가?** (M1 − M0)

## 현재 상태
- 실제 자료로 돌린 것: **M0(가격 변수만)**
- X 글은 아직 없다. API 키와 결제가 필요하다.
- `results/synthetic`은 **가짜 자료로 코드를 점검한 것**이라 성과로 인용하면 안 된다.
- 공매도 검정은 뺐다(`archive/did.py`에 보관, 지금은 쓰지 않음).

## 실행
```bash
cd LLM_Factor
uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt   # 처음 한 번
.venv/bin/python -m pytest -q tests                    # 테스트
.venv/bin/python scripts/01_m0_baseline.py             # 실제 가격 자료
.venv/bin/python scripts/03_full_model.py --synthetic  # 코드 점검 (--effect=0 이면 효과 없는 자료)
```
가격은 `../Multi_Factor/data`를 읽기만 한다.

## X 글 모으기 (30종목, 6개월씩 두 구간)
먼저 X 개발자 콘솔에서 **지출 한도**를 걸고 자동 충전을 끈다. 키는 파일에 적지 않는다.
```bash
PY=.venv/bin/python
read -s X_BEARER_TOKEN && export X_BEARER_TOKEN     # 키 입력
$PY scripts/00_x_collect.py plan                            # 무료: 비용 보기
$PY scripts/00_x_collect.py count --confirm --max-usd 5     # 글 수만 세기
$PY scripts/00_x_collect.py plan                            # 글 읽기 예상 비용
$PY scripts/00_x_collect.py fetch --confirm --max-usd 10    # 먼저 조금만. 나중에 한도를 올리면 이어받음
$PY scripts/00_x_collect.py build
$PY scripts/02_label.py sample --n 500                      # gold.csv에 사람이 stance(-2~2) 기입
$PY scripts/02_label.py estimate --pilot
$PY scripts/02_label.py submit --pilot --confirm            # 유료, 글이 Anthropic으로 전송됨
$PY scripts/02_label.py collect && $PY scripts/02_label.py validate   # κ ≥ 0.6이면 진행
$PY scripts/02_label.py submit --confirm                    # 전체. 끝나면 collect
$PY scripts/00_x_collect.py check                           # 글이 충분한지 판정
```
`--max-usd`는 장부(`data/x/ledger.jsonl`)에 적힌 누적 사용액까지 합친 한도다. 실제 청구액은 콘솔에서 확인한다.

`03_full_model.py`는 2019년부터의 글이 있어야 학습할 수 있다. 위 파일럿만으로는 수익 예측을 평가하지 않는다.

## X 규칙 (2026-12 공식 문서 확인)
- 개인정보를 저장하지 않는 집계 분석은 허용. 작성자 정보는 받지 않는다.
- 개인의 나쁜 재정 상태 등 민감한 특성 추정 금지 → 손실·보유 여부 분류를 뺐다.
- X 글로 기반(foundation) 모델을 학습시키는 것 금지 → 이미 있는 LLM으로 분류만 한다.
- 삭제된 글은 보관본에서도 지워야 한다. 공개 저장소에 원문을 올리지 않는다. 분석이 끝나면 `purge --confirm`.
- **미확인:** 글을 Anthropic에 보내 분류하는 것이 제3자 제공에 해당하는지. X에 문의한 뒤 진행한다.

## 시점
금요일 15:00까지의 글 → 다음 거래일(보통 월요일) 종가에 매수 → 그다음 주 첫 거래일 종가에 매도.
학습에는 예측 시점 전에 매도까지 끝난 주만 쓴다. 테스트가 이를 확인한다.

## 알려진 한계
- 시총 = 수정종가 × **현재** 상장주식수. 과거 유니버스와 시총 변수에 미래 정보가 섞인다. KRX 자료로 교체가 필요하다.
- 2022년 이후 성과는 이전 프로젝트에서 이미 봤고 M0의 OOS도 이제 봤다. 설정을 여기에 맞춰 바꾸면 안 된다.
- 배당 미포함. 거래가 멈춘 종목은 평가액을 유지하고, 상폐 종목은 마지막 가격에 현금화했다고 본다.
- 하루 +30.1%를 넘는 수익률은 오류로 보고 0으로 둔다(급락은 그대로 반영).
- M2는 LightGBM과 같은 방식인 scikit-learn의 HistGradientBoosting을 쓴다(macOS 추가 설치 불필요).
- 마스킹해도 글 내용으로 종목이 드러날 수 있다. 마스킹 전후 비교는 아직 구현하지 않았다.
- 여섯 주제 중 펀더멘털 비중만 변수로 쓴다. 주제별 D와 DART 공시 연결은 아직 없다.
- 30종목은 2022년 말 시총 근사치 순서에서 이름이 모호한 종목(SK, LG, KT, NAVER, 카카오 등)을 뺀 것이다.
- 검색은 종목명과 투자 단어(주가, 매수 등)가 함께 있는 글만 잡는다. 한국어 조사("삼성전자가")를 얼마나 놓치는지는 실제로 확인해야 한다.
- 글을 시간대별로 일부만 뽑으므로 글이 폭주한 시간은 덜 반영된다. 관심도는 전체 글 수로 계산한다.
- X에서 이미 지워진 글은 볼 수 없다.
