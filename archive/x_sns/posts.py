"""게시글 입력 검사, 스팸·중복 제거, 마스킹.

이 프로젝트에는 크롤러가 없다(네이버 robots.txt가 자동 수집을 금지). 사용 허가를 받은 자료를
data/input/posts.parquet 또는 posts.csv 로 넣는다.
필수 열: post_id, code(6자리), created_at(한국시간), text   /  닉네임은 넣지 않는다.
"""
import re

import pandas as pd

REQUIRED = ["post_id", "code", "created_at", "text"]
SPAM = re.compile(r"(오픈\s*채팅|카톡\s*(방|문의|추가)|텔레그램|리딩방|무료\s*체험|t\.me/|open\.kakao|수익\s*인증.{0,10}(문의|입장))", re.I)
URL = re.compile(r"(https?://|www\.)\S+", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}")
DATE = re.compile(r"(?:20)?\d{2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{1,2}|20\d{2}\s*년|\d{1,2}\s*월\s*\d{1,2}\s*일|\d{1,2}\s*월(?!세)")
CODE = re.compile(r"(?<!\d)\d{6}(?!\d)")
PRICE = re.compile(r"\d[\d,]*\.?\d*\s*(?:만\s*원|만원|만|원|층)|(?<!\d)\d{1,3}(?:,\d{3})+|(?<!\d)\d{4,}(?!\d)")


def load_posts(path):
    path = str(path)
    if path.endswith(".csv"):
        df = pd.read_csv(path, dtype={"post_id": str, "code": str})
    else:
        df = pd.read_parquet(path)
    miss = set(REQUIRED) - set(df.columns)
    if miss:
        raise ValueError(f"필수 열이 없습니다: {sorted(miss)}")
    df = df[REQUIRED].copy()
    df["post_id"] = df["post_id"].astype(str)
    df["code"] = df["code"].astype(str).str.zfill(6)
    t = pd.to_datetime(df["created_at"], format="mixed")
    df["created_at"] = t.dt.tz_convert("Asia/Seoul").dt.tz_localize(None) if t.dt.tz is not None else t
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    if df["post_id"].duplicated().any():
        raise ValueError("post_id가 중복됩니다.")
    return df


def clean(df):
    """규칙 스팸과 도배 제거. 같은 종목·같은 날 같은 글은 처음 것만 남긴다."""
    out = df[df["text"].str.len() >= 2]
    out = out[~out["text"].str.contains(SPAM)]
    out = out.sort_values("created_at")
    key = pd.DataFrame({"c": out["code"], "d": out["created_at"].dt.date,
                        "t": out["text"].str.replace(r"\s+", "", regex=True)})
    return out[~key.duplicated()]



class Masker:
    """종목명·코드·날짜·가격·연락처를 가린다. 그래도 사업 내용 등으로 종목이 드러날 수 있다."""

    def __init__(self, names, aliases=None):
        self.names = names.to_dict()
        self.aliases = aliases or {}          # {code: [별명, ...]}
        # 다른 종목은 3글자 이상만 (두 글자 이름은 일상어와 겹침)
        other = {n for n in self.names.values() if len(n) >= 3}
        other |= {a for v in self.aliases.values() for a in v if len(a) >= 2}
        self.other = re.compile("|".join(map(re.escape, sorted(other, key=len, reverse=True))), re.I) if other else None

    def __call__(self, text, code):
        own = [self.names.get(code, "")] + self.aliases.get(code, [])
        for n in sorted(filter(None, own), key=len, reverse=True):
            text = re.sub(re.escape(n), "[종목]", text, flags=re.I)
        if self.other:
            text = self.other.sub("[타종목]", text)
        for rx, tag in [(URL, "[링크]"), (EMAIL, "[연락처]"), (PHONE, "[연락처]"), (DATE, "[날짜]"),
                        (CODE, "[코드]"), (PRICE, "[가격]")]:
            text = rx.sub(tag, text)
        return text
