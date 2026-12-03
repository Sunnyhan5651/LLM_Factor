"""발표자료. 양식은 Multi_Factor/발표자료.pptx를 그대로 쓰고, 숫자는 results에서 읽는다."""
import copy, sys
from pathlib import Path
import numpy as np, pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt
R = Path(__file__).resolve().parents[1]
NAVY, BLUE, GRAY, RED, LG = [RGBColor.from_string(x) for x in ("004C86", "4F81BD", "595959", "C00000", "A6A6A6")]
src = R.parent / "Multi_Factor" / "발표자료.pptx"
p = Presentation(src)
title_xml = copy.deepcopy(p.slides[2].shapes[0]._element)
bg_xml = copy.deepcopy(p.slides[2]._element.cSld.find("{*}bg"))
bg_part = p.slides[2].part.related_part("rId2")
IMG = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
EMB = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
ids = p.slides._sldIdLst
for s in list(ids)[1:]:
    p.part.drop_rel(s.rId); ids.remove(s)
def settext(shape, t):
    ps = shape.text_frame.paragraphs
    for q in ps[1:]: q._p.getparent().remove(q._p)
    ps[0].runs[0].text = t
    for r in ps[0].runs[1:]: r._r.getparent().remove(r._r)
def new(title, note):
    s = p.slides.add_slide(p.slide_layouts[1])
    for h in list(s.placeholders): h._element.getparent().remove(h._element)
    b = copy.deepcopy(bg_xml); b.find(".//{*}blip").set(EMB, s.part.relate_to(bg_part, IMG)); s._element.cSld.insert(0, b)
    s.shapes._spTree.append(copy.deepcopy(title_xml)); t = s.shapes[-1]; t.width = Pt(656); settext(t, title)
    s.notes_slide.notes_text_frame.text = note
    return s
def text(s, y, h, rows, size=15):
    b = s.shapes.add_textbox(Pt(32), Pt(y), Pt(656), Pt(h)).text_frame; b.word_wrap = True
    for i, r in enumerate(rows):
        q = b.paragraphs[0] if i == 0 else b.add_paragraph()
        bold, color, sz, t = (False, GRAY, size, r)
        if r.startswith("# "): bold, color, t = True, NAVY, r[2:]
        elif r.startswith("> "): bold, color, t = True, NAVY, "➔ " + r[2:]
        elif r.startswith("- "): t = r
        elif r.startswith("~ "): sz, t = 12, r[2:]
        u = q.add_run(); u.text = t; u.font.size = Pt(sz); u.font.bold = bold; u.font.color.rgb = color; q.space_after = Pt(4)
def table(s, y, rows, widths, rh=28, size=13, red=()):
    t = s.shapes.add_table(len(rows), len(rows[0]), Pt(32), Pt(y), Pt(656), Pt(rh * len(rows))).table
    for j, w in enumerate(widths): t.columns[j].width = Pt(656 * w / sum(widths))
    for i, r in enumerate(rows):
        t.rows[i].height = Pt(rh)
        for j, v in enumerate(r):
            c = t.cell(i, j); c.vertical_anchor = MSO_ANCHOR.MIDDLE; c.margin_top = c.margin_bottom = Pt(2)
            q = c.text_frame.paragraphs[0]; q.alignment = PP_ALIGN.CENTER; u = q.add_run(); u.text = str(v)
            u.font.size = Pt(size); u.font.bold = i == 0 or j == 0 or (i, j) in red
            if (i, j) in red: u.font.color.rgb = RED
def chart_fmt(c, colors):
    c.has_legend = True; c.legend.position = XL_LEGEND_POSITION.BOTTOM; c.legend.include_in_layout = False; c.legend.font.size = Pt(12)
    for a in (c.category_axis, c.value_axis): a.tick_labels.font.size = Pt(11)
    c.value_axis.major_gridlines.format.line.color.rgb = RGBColor(217, 217, 217)
    return c
def line(s, y, h, df, colors):
    d = CategoryChartData(); d.categories = [x.strftime("%Y-%m") for x in df.index]
    for k in df: d.add_series(k, df[k].round(4).tolist())
    c = chart_fmt(s.shapes.add_chart(XL_CHART_TYPE.LINE, Pt(32), Pt(y), Pt(656), Pt(h), d).chart, colors)
    c.value_axis.minimum_scale = float(np.floor(df.min().min() * 5) / 5); c.value_axis.tick_labels.number_format = "0.0"; c.value_axis.tick_labels.number_format_is_linked = False
    from lxml import etree
    ax = c.category_axis._element
    for tag in ("tickLblSkip", "tickMarkSkip"):
        e = etree.SubElement(ax, "{http://schemas.openxmlformats.org/drawingml/2006/chart}" + tag); e.set("val", "26")
        nm = ax.find("{*}noMultiLvlLbl")
        if nm is not None: nm.addprevious(e)
    for x, col in zip(c.plots[0].series, colors): x.smooth = False; x.format.line.width = Pt(2.25); x.format.line.color.rgb = col
pc = lambda x: f"{x * 100:.1f}%"

s = p.slides[0]; settext(s.shapes[0], "LLM × DART 공시 팩터"); settext(s.shapes[1], "공시를 읽으면 다음 주 주가 순위를 더 잘 맞힐 수 있을까?")
s.notes_slide.notes_text_frame.text = "안녕하세요. 공시를 LLM으로 읽어 다음 주 주가를 예측할 수 있는지 시험한 결과를 발표하겠습니다. 아직 끝나지 않은 연구라서, 확인한 것과 못 한 것을 나눠 말씀드리겠습니다."

s = new("연구 질문", "주가 예측에는 보통 과거 가격을 씁니다. 저희는 회사가 직접 올리는 공시에 추가 정보가 있는지 물었습니다. 공시 종류만 세는 것과 내용을 읽는 것을 나눈 이유는, 세기만 해도 된다면 LLM이 필요 없기 때문입니다.")
table(s, 125, [["질문", "확인 방법"], ["Q1. 가격만으로 얼마나 맞힐까?", "M0: 가격 변수 7개"], ["Q2. 공시 종류가 도움이 될까?", "M1: M0 + 공시 종류별 개수"], ["Q3. LLM이 읽으면 더 나을까?", "M2: M1 + LLM 점수 (향후 과제)"]], [1, 1], 40, 15)
text(s, 310, 150, ["# 왜 세 단계로 나누나?", "- 앞 단계보다 좋아져야 새 정보가 도움이 된 것", "- M2가 M1보다 나아야 LLM을 쓸 이유가 있음", "> 오늘은 M0·M1의 결과와 LLM 시험 결과를 발표"])

s = new("왜 DART 공시인가", "처음에는 종목토론방 글을 쓰려 했습니다. 하지만 네이버는 자동 수집을 금지하고 있고, X는 유료입니다. DART는 공식 API로 무료이고, 종목코드와 날짜가 있어 선택했습니다. 대신 투자자 감정은 볼 수 없습니다.")
table(s, 125, [["자료", "장점", "문제", "선택"], ["네이버 종토방", "개인 의견이 많음", "자동 수집 금지", "✕"], ["X(트위터)", "과거 글 검색 가능", "유료, 큰 종목에 치우침", "✕"], ["DART 공시", "무료 공식 API, 종목코드 있음", "투자자 감정은 알 수 없음", "○"]], [1.2, 2, 2, .6], 40, 14)
text(s, 310, 150, ["# 사용한 자료", "- 공시 목록: 2018-11 ~ 2026-11, KOSPI (상장폐지 종목은 따로 수집)", "- 주가: KOSPI 시가총액 상위 500종목", "> 주제는 ‘투자자 감성’이 아니라 ‘공시의 좋고 나쁨’"])

s = new("모형과 검증 방법", "미래 정보를 쓰지 않는 것이 가장 중요합니다. 금요일까지 나온 공시로 점수를 만들고, 다음 거래일 종가에 산다고 계산했습니다. 2022년까지 자료로 설정을 고르고, 2023년부터 평가했습니다. 평가 중에는 매달 과거 자료만으로 다시 학습합니다.")
table(s, 120, [["구간", "기간", "용도"], ["학습", "2019-01 ~ 2021-04", "처음 학습"], ["검증", "2021-05 ~ 2022-12", "설정 고르기"], ["평가", "2023-01 ~ 2026-10", "성적 확인 (200주)"]], [1, 2, 2], 30, 14)
text(s, 252, 230, ["# 매주 하는 일", "- 금요일까지의 가격·공시로 다음 주 수익률 순위를 예측 (Ridge 회귀)", "- 다음 거래일(보통 월요일) 종가에 예측 상위 20% 매수, 1주 보유", "- 35% 밖으로 밀려나면 매도 (성과는 거래비용 차감 전)", "# 공시 종류 9개", "- 실적, 공급계약, 증자·사채, 자사주 매입, 자사주 처분, 배당, 소송, 투자·M&A, 지분", "~ 종목당 최대 2%, 업종 비중은 시장과 ±5%p 이내"], 14)

dart = R / "results" / "dart"; has = (dart / "ic.csv").exists()
d0 = dart if has else R / "results" / "m0_baseline"; k0 = "M0" if has else "M0_ridge"
ic = pd.read_csv(d0 / "ic.csv", index_col=0); pf = pd.read_csv(d0 / "performance.csv", index_col=0)
bt = pd.read_csv(d0 / f"weekly_{k0}.csv", index_col=0, parse_dates=True)
def curve(b, bps): return ((1 - b["turnover"] * bps / 1e4) * (1 + b["gross"])).cumprod()
s = new("결과 1: 가격만 쓴 모형 (M0)", f"Rank IC는 예측 순위와 실제 순위가 얼마나 비슷한지 나타냅니다. 평균 {ic.loc[k0,'mean']:.3f}이고 t값이 {ic.loc[k0,'t_NW']:.1f}로 우연이라고 보기 어렵습니다. 거래비용을 빼기 전 수익률은 연 {pc(pf.loc[k0+' 0bp','ann_ret'])}로, 500종목 동일가중 {pc(pf.loc['벤치 동일가중','ann_ret'])}와 비슷합니다. 이 숫자는 거래비용을 빼기 전이라는 점을 말씀드립니다.")
line(s, 108, 225, pd.DataFrame({"M0": curve(bt, 0), "500종목 동일가중": (1 + bt["bench_ew"]).cumprod()}), [NAVY, LG])
B = lambda k: [pc(pf.loc[k, "ann_ret"]), f"{pf.loc[k, 'sharpe']:.2f}", pc(pf.loc[k, "mdd"])]
table(s, 340, [["연 환산, 2023~2026", "수익률", "Sharpe", "MDD"], ["M0 (거래비용 차감 전)"] + B(k0 + " 0bp"), ["500종목 동일가중"] + B("벤치 동일가중"), ["500종목 시총가중"] + B("벤치 시총가중")], [2, 1, 1, 1], 25, 13)
text(s, 454, 32, [f"> Rank IC {ic.loc[k0,'mean']:.3f} (t = {ic.loc[k0,'t_NW']:.1f}): 순위는 맞히지만 수익률은 동일가중과 비슷"], 13)

if has:
    dl = ic.loc["delta M1 - M0"]; up = dl["ci_low"] > 0; dn = dl["ci_high"] < 0
    msg = "공시 종류를 더하면 예측력이 좋아짐" if up else "공시 종류를 더하니 예측력이 나빠짐" if dn else "공시 종류만으로 좋아졌다는 증거 없음"
    s = new("결과 2: 공시 종류를 더하면 (M1)", f"M1은 M0에 공시 종류별 개수를 더한 모형입니다. Rank IC 차이는 {dl['mean']:+.4f}, t값은 {dl['t_NW']:.1f}입니다. 95% 구간은 {dl['ci_low']:+.4f}부터 {dl['ci_high']:+.4f}입니다. 결론은 '{msg}'입니다. 수익률은 거래비용을 빼기 전 숫자입니다.")
    b1 = pd.read_csv(dart / "weekly_M1.csv", index_col=0, parse_dates=True)
    line(s, 108, 205, pd.DataFrame({"M0": curve(bt, 0), "M1": curve(b1, 0), "500종목 동일가중": (1 + bt["bench_ew"]).cumprod()}), [BLUE, NAVY, LG])
    row = lambda k: [f"{ic.loc[k,'mean']:.4f}"] + B(k + " 0bp") + [f"{pf.loc[k + ' 0bp','turnover_wk']:.2f}"]
    table(s, 320, [["거래비용 차감 전", "Rank IC", "수익률", "Sharpe", "MDD", "주간 거래량"], ["M0 가격"] + row("M0"), ["M1 + 공시 종류"] + row("M1")], [1.6, 1, 1, 1, 1, 1], 27, 12)
    text(s, 412, 70, [f"Rank IC 차이 {dl['mean']:+.4f}  (t = {dl['t_NW']:.1f}, 95% 구간 {dl['ci_low']:+.4f} ~ {dl['ci_high']:+.4f})", "> " + msg, "~ 주간 거래량: 매주 사고판 금액 ÷ 전체 투자금"], 14)

sc = pd.read_parquet(R / "data" / "llm_pilot.parquet")
K = {"earnings": "실적", "contract": "공급계약", "lawsuit": "소송·횡령", "buyback": "자사주 매입", "capital_raise": "증자·사채", "treasury_sale": "자사주 처분", "invest_mna": "투자·M&A"}
g = pd.DataFrame({"나쁨 (-2, -1)": sc.score < 0, "모름 (0)": sc.score == 0, "좋음 (1, 2)": sc.score > 0}).groupby(sc.type).sum().loc[list(K)]
z = int((sc.score == 0).sum())
s = new("LLM 시험: 203건 채점", f"컴퓨터에서 무료로 돌린 작은 모델 Qwen3 4B에게 2019년부터 2021년 공시 {len(sc)}건을 채점하게 했습니다. 회사 이름과 날짜는 가렸습니다. 실적과 계약은 좋고 나쁨을 나누려 했지만, {z}건, 약 {z/len(sc):.0%}가 0점이었고 증자는 전부 0점이었습니다. 정답률은 아직 모릅니다. 사람이 채점한 자료가 없기 때문입니다.")
d = CategoryChartData(); d.categories = list(K.values())
for c in g: d.add_series(c, g[c].astype(int).tolist())
c = chart_fmt(s.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, Pt(32), Pt(108), Pt(656), Pt(245), d).chart, None); c.plots[0].gap_width = 60; c.plots[0].overlap = 100
for x, col in zip(c.plots[0].series, [RED, RGBColor(191, 191, 191), NAVY]):
    x.format.fill.solid(); x.format.fill.fore_color.rgb = col
    x.data_labels.show_value = True; x.data_labels.number_format = "[>1]0;;"; x.data_labels.number_format_is_linked = False; x.data_labels.font.size = Pt(11)
    x.data_labels.font.color.rgb = RGBColor(0, 0, 0) if col == RGBColor(191, 191, 191) else RGBColor(255, 255, 255)
text(s, 360, 125, ["모델: Qwen3-4B (무료, 내 컴퓨터) · 종류별 29건 · 2019~2021년 공시", f"- 0점이 {z}건 ({z/len(sc):.0%}), 증자·사채는 29건 모두 0점", "- 실적·공급계약·소송은 방향을 나누려는 모습", "> 사람 채점과 비교하기 전이라 정답률은 아직 모름"], 14)

s = new("LLM이 틀린 예", "두 사례는 직접 읽어 본 오답입니다. 첫째, 2심 무죄 판결인데 제목에 횡령, 배임이 있어 최하점을 줬습니다. 둘째, 매출의 20%를 넘어야 2점인데 1.8% 계약에 2점을 줬습니다. 왜 틀렸는지는 추정입니다.")
table(s, 125, [["공시", "실제 내용", "LLM 점수", "문제"], ["횡령·배임사실확인", "2심에서 무죄 판결", "-2", "제목에 끌린 것으로 보임"], ["공급계약 체결", "매출의 1.8%인 계약", "+2", "기준은 매출의 20% 초과"]], [1.5, 1.6, .8, 1.8], 46, 14, {(1, 2), (2, 2)})
text(s, 285, 190, ["# 배운 점", "- 작은 무료 LLM은 제목과 숫자 기준을 잘못 다룰 수 있음", "- 그래서 점수를 바로 투자에 쓰지 않고, 사람 채점과 먼저 비교", "- 일치도(κ)가 0.6 이상일 때만 전체 공시로 확대", "> 검증 없이 LLM 점수를 팩터로 쓰면 위험"])

s = new("Conclusion", "정리하겠습니다. 예측을 맞히는 것과 돈을 버는 것은 다르다는 것을 확인했습니다. LLM이 수익을 높인다는 것은 아직 확인하지 못했습니다. 성과는 거래비용을 빼기 전이고, 비용을 반영하면 수익이 거의 남지 않는다는 한계가 있습니다. 다음에는 사람 채점, 전체 공시 채점, 그리고 거래를 줄이는 방법을 시험하겠습니다. 감사합니다.")
q2 = f"- M1 − M0 Rank IC {dl['mean']:+.4f} (t = {dl['t_NW']:.1f}): {msg}" if has else "- M1은 계산 중"
text(s, 112, 375, ["# 1. 예측을 맞히는 것과 돈을 버는 것은 다름", f"- M0 Rank IC {ic.loc[k0,'mean']:.3f}, 수익률 {pc(pf.loc[k0+' 0bp','ann_ret'])} (동일가중 {pc(pf.loc['벤치 동일가중','ann_ret'])}, 거래비용 차감 전)", "# 2. 공시 종류의 효과", q2, "# 3. LLM은 아직 시험 단계", f"- {len(sc)}건 중 {z}건이 0점, 오답 확인 → 수익 효과는 아직 모름", "# 한계", "- 성과는 거래비용 차감 전이며, 비용을 반영하면 수익이 거의 남지 않음", "- 과거 시가총액을 현재 주식 수로 계산 → 미래 정보가 일부 섞임", "- 2022년 이후 성적은 이전 과제에서 이미 봄", "# 다음 단계", "- 사람 채점과 비교 → 통과하면 전체 공시 채점(M2) → 거래 줄이기", "> LLM은 단계별로 검증한 뒤에 써야 한다"], 14)
out = R / "LLM_Factor_발표자료.pptx"; p.save(out)
md = "".join(f"## {i}. {x.shapes[0].text_frame.text}\n{x.notes_slide.notes_text_frame.text}\n\n" for i, x in enumerate(p.slides, 1))
(R / "발표대본.md").write_text(md, encoding="utf-8"); print(out, len(p.slides), "M1 포함" if has else "M1 없음")
