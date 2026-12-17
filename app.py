import os

# Orange가 내부적으로 Qt(화면 라이브러리)를 import 하므로, 화면 없는 서버에서도 동작하게 설정
# (반드시 Orange import 보다 먼저 와야 합니다)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import hashlib
import io
import pickle
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# ------------------------------------------------------------------
# 설정
# ------------------------------------------------------------------
# Orange의 [Image Embedding] 위젯에서 선택했던 임베더와 반드시 같아야 합니다.
# (이 모델은 특성이 2048개 → inception-v3 또는 painters)
EMBEDDER_NAME = "inception-v3"

KST = timezone(timedelta(hours=9))

st.set_page_config(page_title="멍멍 품종 탐정", page_icon="🐶", layout="centered")


def find_model_path() -> str:
    """app.py 위치 기준으로 dog.pkcls를 찾고, 없으면 저장소 전체에서 *.pkcls를 검색."""
    base = Path(__file__).resolve().parent
    direct = base / "dog.pkcls"
    if direct.exists():
        return str(direct)
    found = sorted(base.rglob("*.pkcls"))
    return str(found[0]) if found else str(direct)


MODEL_PATH = find_model_path()

# ------------------------------------------------------------------
# 품종 정보 (도감)
# ------------------------------------------------------------------
BREEDS = {
    "Beagle": dict(
        ko="비글", emoji="🐕", size="중형", color="#FFB28A",
        trait="호기심 대장 · 코가 최고",
        desc="축 처진 귀와 반짝이는 눈이 매력! 냄새를 따라 탐험하는 걸 좋아하는 활발한 사냥견 출신이에요.",
    ),
    "Boxer": dict(
        ko="복서", emoji="🐕", size="대형", color="#FF8FA3",
        trait="에너지 폭발 · 장난꾸러기",
        desc="네모난 얼굴과 탄탄한 몸을 가졌어요. 어른이 되어도 강아지처럼 뛰어노는 걸 좋아하는 가족 바보예요.",
    ),
    "Bulldog": dict(
        ko="불독", emoji="🐶", size="중형", color="#B5A6FF",
        trait="느긋함 · 순둥이",
        desc="주름진 얼굴과 듬직한 체형이 귀여워요. 느긋하고 온순하지만 더위에는 약해서 시원하게 지내야 해요.",
    ),
    "Dachshund": dict(
        ko="닥스훈트", emoji="🐕", size="소형", color="#FFD36E",
        trait="소시지 몸매 · 용감함",
        desc="긴 몸통과 짧은 다리가 트레이드마크! 몸집은 작아도 용감하고 고집이 있어요. 허리 건강에 신경 써 주세요.",
    ),
    "German Shepherd": dict(
        ko="저먼 셰퍼드", emoji="🐕‍🦺", size="대형", color="#8FD3B6",
        trait="똑똑함 · 든든한 충성심",
        desc="영리하고 훈련을 잘 받아서 경찰견과 군견으로 유명해요. 보호자에게 깊은 충성심을 보여요.",
    ),
    "Golden Retriever": dict(
        ko="골든 리트리버", emoji="🦮", size="대형", color="#FFC94D",
        trait="온순함 · 사람 좋아",
        desc="황금빛 털과 환한 미소의 대표 순둥이! 사람을 좋아해서 안내견, 치료견으로도 활약해요.",
    ),
    "Labrador Retriever": dict(
        ko="래브라도 리트리버", emoji="🦮", size="대형", color="#A8D8F0",
        trait="활발함 · 친화력 만점",
        desc="물놀이와 공놀이를 사랑하는 에너자이저예요. 성격이 밝고 친근해서 안내견으로 많이 활동해요.",
    ),
    "Poodle": dict(
        ko="푸들", emoji="🐩", size="소형", color="#F7A8E0",
        trait="똑똑함 · 곱슬곱슬 털",
        desc="곱슬곱슬한 털과 높은 지능이 매력이에요. 털 빠짐이 적은 편이지만 미용은 꾸준히 해줘야 해요. (스탠다드 푸들은 대형!)",
    ),
    "Rottweiler": dict(
        ko="로트와일러", emoji="🐕", size="대형", color="#9AA5F5",
        trait="듬직함 · 의리파",
        desc="근육질의 믿음직한 체격을 가졌어요. 가족에게는 다정하지만 어릴 때부터 사회화 훈련이 중요해요.",
    ),
    "Yorkshire Terrier": dict(
        ko="요크셔 테리어", emoji="🐶", size="소형", color="#C5E384",
        trait="작지만 당찬 · 비단결 털",
        desc="손바닥만 한 몸집에 찰랑이는 긴 털! 작지만 자신감 넘치고 씩씩한 성격이에요.",
    ),
}
FALLBACK = dict(ko="", emoji="🐶", size="-", color="#D9CFC4", trait="", desc="")


def clean_label(name: str) -> str:
    """'dataset\\Golden_Retriever' -> 'Golden Retriever'"""
    name = name.replace("\\", "/").split("/")[-1]
    return name.replace("_", " ")


def info(label: str) -> dict:
    d = dict(FALLBACK)
    d["ko"] = label
    d.update(BREEDS.get(label, {}))
    return d


# ------------------------------------------------------------------
# 스타일
# ------------------------------------------------------------------
def H(s: str) -> str:
    """들여쓰기 때문에 마크다운이 코드블록으로 오해하지 않도록 한 줄로 합친다."""
    return "".join(line.strip() for line in s.strip().splitlines())


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Jua&display=swap');
.stApp{background:linear-gradient(180deg,#FFF7EC 0%,#FFEDF3 55%,#EEF6FF 100%);}
.stApp,.stApp p,.stApp h1,.stApp h2,.stApp h3,.stApp label,.stApp button,.stApp li,.dg,.dg *{font-family:'Jua','Apple SD Gothic Neo','Malgun Gothic',sans-serif;}
.stApp p,.stApp label,.stApp li{color:#5B4636;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{max-width:860px;padding-top:2rem;padding-bottom:4rem;}

.hero{background:linear-gradient(135deg,#FFD9B8 0%,#FFC4D6 100%);border-radius:36px;padding:2.2rem 1.2rem 2rem;text-align:center;box-shadow:0 10px 30px rgba(255,140,120,.25);position:relative;overflow:hidden;}
.hero:before{content:"🐾";position:absolute;left:5%;top:12%;font-size:2rem;opacity:.35;transform:rotate(-20deg);}
.hero:after{content:"🐾";position:absolute;right:6%;bottom:10%;font-size:2.4rem;opacity:.35;transform:rotate(20deg);}
.hero .big{font-size:4.4rem;display:inline-block;animation:bounce 2s ease-in-out infinite;}
@keyframes bounce{0%,100%{transform:translateY(0)}50%{transform:translateY(-10px)}}
.hero .t1{font-size:2.3rem;color:#5B4636;margin:.2rem 0 .3rem;}
.hero .t2{font-size:1.1rem;color:#7A5A48;}

.card{background:#fff;border-radius:26px;padding:1.1rem 1.3rem;box-shadow:0 6px 20px rgba(120,80,60,.10);margin:.6rem 0;color:#5B4636;}
.card .ct{font-size:1.2rem;margin-bottom:.3rem;}
.card .cd{font-size:.98rem;line-height:1.6;color:#7A5A48;}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.9rem;margin:.9rem 0;}
.grid3 .card{margin:0;text-align:center;}
.emo{font-size:2.4rem;}
.sec{font-size:1.5rem;color:#5B4636;margin:1.4rem 0 .4rem;}
.sub{font-size:.95rem;color:#9A7B66;margin-bottom:.6rem;}

.result{border-radius:34px;padding:1.6rem 1rem 1.4rem;text-align:center;box-shadow:0 10px 28px rgba(120,80,60,.18);margin:1rem 0;color:#5B4636;}
.result .emo{font-size:4rem;display:inline-block;animation:bounce 2s ease-in-out infinite;}
.result .nm{font-size:2rem;margin-top:.2rem;}
.result .en{font-size:.95rem;color:#8a6c58;}
.result .pct{font-size:3.4rem;color:#FF6F91;line-height:1.1;margin:.3rem 0;}
.badge{display:inline-block;padding:.3rem 1rem;border-radius:999px;background:rgba(255,255,255,.8);font-size:1rem;color:#5B4636;}

.podium{display:flex;align-items:flex-end;justify-content:center;gap:.7rem;margin:1rem 0 .4rem;}
.pod{flex:1;max-width:220px;border-radius:26px 26px 14px 14px;text-align:center;padding:.9rem .4rem;color:#5B4636;box-shadow:0 6px 16px rgba(120,80,60,.12);}
.pod .medal{font-size:2rem;}
.pod .pn{font-size:1.05rem;}
.pod .pp{font-size:1.5rem;color:#5B4636;}

.donutwrap{display:flex;flex-wrap:wrap;gap:1.4rem;align-items:center;justify-content:center;}
.donut{width:190px;height:190px;border-radius:50%;position:relative;flex:none;}
.donut:after{content:"";position:absolute;inset:28px;background:#fff;border-radius:50%;}
.donut .ctr{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;z-index:2;color:#5B4636;}
.donut .ctr .a{font-size:1.9rem;color:#FF6F91;}
.donut .ctr .b{font-size:.9rem;}
.lg{display:flex;align-items:center;gap:.5rem;margin:.25rem 0;color:#5B4636;font-size:.98rem;}
.dot{width:13px;height:13px;border-radius:50%;flex:none;}
.lg .v{margin-left:auto;padding-left:1rem;color:#9A7B66;}

.bar{display:flex;align-items:center;gap:.6rem;margin:.5rem 0;color:#5B4636;}
.bar .nm{width:10.5rem;font-size:.98rem;flex:none;}
@media (max-width:600px){.bar .nm{width:7.4rem;font-size:.82rem;}.bar .pc{width:3.4rem;font-size:.85rem;}.pod .pn{font-size:.85rem;}}
.bar .tr{flex:1;height:20px;background:#F6EDE4;border-radius:999px;overflow:hidden;}
.bar .fl{height:100%;border-radius:999px;animation:grow .9s ease-out;}
@keyframes grow{from{width:0}}
.bar .pc{width:4.2rem;text-align:right;font-size:.98rem;flex:none;}

.bc{background:#fff;border-radius:26px;padding:1rem 1.1rem 1.1rem;box-shadow:0 6px 18px rgba(120,80,60,.10);margin-bottom:.9rem;color:#5B4636;border-top:9px solid #FFB28A;}
.bc .top{display:flex;align-items:center;gap:.7rem;}
.bc .emo{font-size:2.3rem;}
.bc .nm{font-size:1.3rem;}
.bc .en{font-size:.85rem;color:#9A7B66;}
.bc .ds{font-size:.95rem;line-height:1.6;color:#7A5A48;margin-top:.5rem;}
.tag{display:inline-block;background:#FFF1E4;border-radius:999px;padding:.1rem .7rem;margin:.4rem .25rem 0 0;font-size:.85rem;color:#8a6c58;}

.empty{text-align:center;padding:2rem 1rem;color:#9A7B66;}
.empty .emo{font-size:3.4rem;}
.hist{display:flex;align-items:center;gap:.8rem;}
.hist .nm{font-size:1.15rem;}
.hist .sm{font-size:.88rem;color:#9A7B66;}
.step{display:flex;gap:.8rem;align-items:flex-start;margin:.6rem 0;color:#5B4636;}
.step .n{background:linear-gradient(135deg,#FF9F68,#FF7EA8);color:#fff;border-radius:50%;width:2rem;height:2rem;display:flex;align-items:center;justify-content:center;flex:none;}
.foot{text-align:center;color:#B39A88;font-size:.85rem;margin-top:2.2rem;}

/* 메뉴(라디오) 알약 모양 */
div[data-testid="stRadio"] div[role="radiogroup"]{gap:.45rem;flex-wrap:wrap;justify-content:center;}
div[data-testid="stRadio"] label{background:#fff;border-radius:999px;padding:.35rem 1rem;box-shadow:0 3px 10px rgba(120,80,60,.10);cursor:pointer;margin:0;}
div[data-testid="stRadio"] label div:not(:has([data-testid="stMarkdownContainer"])):not([data-testid="stMarkdownContainer"]):not([data-testid="stMarkdownContainer"] *){display:none !important;}
div[data-testid="stRadio"] label span:not([data-testid="stMarkdownContainer"] *):not(:has([data-testid="stMarkdownContainer"])){display:none !important;}
div[data-testid="stRadio"] label [data-testid="stMarkdownContainer"]{display:block !important;}
div[data-testid="stRadio"] label p{color:#5B4636;margin:0;font-size:1rem;}
div[data-testid="stButton"]{display:flex;justify-content:center;}
div[data-testid="stRadio"] label:has(input:checked){background:linear-gradient(90deg,#FF9F68,#FF7EA8);}
div[data-testid="stRadio"] label:has(input:checked) p{color:#fff;}

/* 버튼 */
.stButton > button,div[data-testid="stButton"] button{border-radius:999px;border:none;background:linear-gradient(90deg,#FF9F68,#FF7EA8);color:#fff;padding:.65rem 1.6rem;font-size:1.1rem;box-shadow:0 6px 16px rgba(255,126,168,.35);transition:transform .15s;}
.stButton > button:hover,div[data-testid="stButton"] button:hover{transform:translateY(-2px) scale(1.02);color:#fff;border:none;}
.stButton > button p,div[data-testid="stButton"] button p{color:#fff;}

[data-testid="stFileUploaderDropzone"]{border-radius:26px;border:2px dashed #FFB28A;background:#FFFAF3;}
[data-testid="stImage"] img{border-radius:24px;box-shadow:0 8px 22px rgba(120,80,60,.18);}
button[data-baseweb="tab"] p{font-size:1.05rem;}
</style>
"""

st.markdown(H(CSS), unsafe_allow_html=True)


# ------------------------------------------------------------------
# 모델 / 예측
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="🐾 똑똑한 AI를 깨우는 중...")
def load_model(path: str):
    import Orange  # noqa: F401  (pkcls 불러오기 전에 import 필요)

    with open(path, "rb") as f:
        return pickle.load(f)


def prepare_image(raw: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)  # 폰으로 찍은 사진 회전 보정
    return img.convert("RGB")


def embed_image(image: Image.Image) -> np.ndarray:
    """Orange 이미지 임베더로 (1, 2048) 특성 벡터를 만든다."""
    from orangecontrib.imageanalytics.image_embedder import ImageEmbedder

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "input.jpg")
        image.save(path, format="JPEG")
        with ImageEmbedder(model=EMBEDDER_NAME) as embedder:
            result = embedder([path])
    if not result or result[0] is None:
        raise RuntimeError("이미지 임베딩에 실패했습니다. 인터넷 연결을 확인해 주세요.")
    return np.asarray(result[0], dtype=float).reshape(1, -1)


def predict(model, features: np.ndarray):
    """[(품종, 확률), ...] 를 확률 높은 순으로 돌려준다."""
    from Orange.classification import Model
    from Orange.data import Domain, Table

    # 새 사진에는 정답(품종)이 없으므로, 정답 열을 뺀 도메인으로 입력 데이터를 만든다.
    # 모델이 학습할 때 쓴 원래 입력 변수(original_domain)를 우선 사용한다.
    src = getattr(model, "original_domain", None) or model.domain
    if len(src.attributes) != features.shape[1]:
        src = model.domain
    table = Table.from_numpy(Domain(src.attributes), features)
    probs = np.asarray(model(table, Model.Probs)[0], dtype=float)
    probs = probs / probs.sum()
    labels = [clean_label(v) for v in model.domain.class_var.values]
    order = np.argsort(-probs)
    return [(labels[i], float(probs[i])) for i in order]


# ------------------------------------------------------------------
# 화면 조각(HTML)
# ------------------------------------------------------------------
def pct(p: float) -> str:
    return f"{p * 100:.1f}%"


def verdict(p: float, ko: str) -> str:
    if p >= 0.8:
        return f"딱 봐도 {ko}! 🎯"
    if p >= 0.5:
        return f"{ko}일 가능성이 높아요 ✨"
    if p >= 0.3:
        return f"{ko} 느낌이 나지만 조금 헷갈려요 🤔"
    return "누굴 닮았는지 많이 헷갈려요 🥲"


def result_card(label: str, p: float) -> str:
    b = info(label)
    return H(f"""
    <div class="result dg" style="background:linear-gradient(135deg,{b['color']}88,#ffffff);">
      <div class="emo">{b['emoji']}</div>
      <div class="nm">{b['ko']}</div>
      <div class="en">{label}</div>
      <div class="pct">{pct(p)}</div>
      <div class="badge">{verdict(p, b['ko'])}</div>
    </div>""")


def podium_html(ranking) -> str:
    medals = ["🥇", "🥈", "🥉"]
    heights = [190, 160, 140]
    order = [1, 0, 2]  # 2등 - 1등 - 3등 순서로 배치
    items = []
    for i in order:
        label, p = ranking[i]
        b = info(label)
        items.append(f"""
        <div class="pod" style="background:{b['color']};min-height:{heights[i]}px;">
          <div class="medal">{medals[i]}</div>
          <div class="emo" style="font-size:2rem">{b['emoji']}</div>
          <div class="pn">{b['ko']}</div>
          <div class="pp">{pct(p)}</div>
        </div>""")
    return H(f'<div class="podium dg">{"".join(items)}</div>')


def donut_html(ranking) -> str:
    parts = [(info(l)["ko"], p, info(l)["color"]) for l, p in ranking[:5]]
    rest = sum(p for _, p in ranking[5:])
    if rest > 0.0005:
        parts.append(("기타", rest, "#E8E1DA"))
    stops, acc = [], 0.0
    for i, (_, p, c) in enumerate(parts):
        start = acc * 100
        acc += p
        end = 100.0 if i == len(parts) - 1 else acc * 100
        stops.append(f"{c} {start:.2f}% {end:.2f}%")
    legend = "".join(
        f'<div class="lg"><span class="dot" style="background:{c}"></span>{n}<span class="v">{pct(p)}</span></div>'
        for n, p, c in parts
    )
    top_label, top_p = ranking[0]
    return H(f"""
    <div class="card dg"><div class="donutwrap">
      <div class="donut" style="background:conic-gradient({",".join(stops)});">
        <div class="ctr"><div class="a">{pct(top_p)}</div><div class="b">{info(top_label)['ko']}</div></div>
      </div>
      <div style="min-width:200px;flex:1;max-width:320px;">{legend}</div>
    </div></div>""")


def bars_html(ranking) -> str:
    rows = []
    for label, p in ranking:
        b = info(label)
        w = max(p * 100, 0.6)
        rows.append(
            f'<div class="bar"><div class="nm">{b["emoji"]} {b["ko"]}</div>'
            f'<div class="tr"><div class="fl" style="width:{w:.2f}%;background:{b["color"]}"></div></div>'
            f'<div class="pc">{pct(p)}</div></div>'
        )
    return H(f'<div class="card dg">{"".join(rows)}</div>')


def breed_card(label: str) -> str:
    b = info(label)
    return H(f"""
    <div class="bc dg" style="border-top-color:{b['color']};">
      <div class="top"><div class="emo">{b['emoji']}</div>
        <div><div class="nm">{b['ko']}</div><div class="en">{label}</div></div></div>
      <span class="tag">📏 {b['size']}견</span><span class="tag">💛 {b['trait']}</span>
      <div class="ds">{b['desc']}</div>
    </div>""")


def empty_state(emoji: str, title: str, text: str) -> str:
    return H(f"""
    <div class="card empty dg"><div class="emo">{emoji}</div>
      <div class="ct">{title}</div><div class="cd">{text}</div></div>""")


# ------------------------------------------------------------------
# 상태
# ------------------------------------------------------------------
PAGES = ["🏠 홈", "📸 품종 맞히기", "📖 강아지 도감", "🗂️ 내 기록", "💡 알아보기"]

st.session_state.setdefault("page", PAGES[0])
st.session_state.setdefault("history", [])  # 이번 접속에서 분석한 기록
st.session_state.setdefault("results", {})  # 사진 해시 -> 분석 결과


def go(page: str):
    st.session_state.page = page


def stretch() -> dict:
    """버튼을 컬럼 너비에 꽉 채우는 옵션 (Streamlit 버전에 따라 이름이 달라서 자동 선택)."""
    import inspect

    params = inspect.signature(st.button).parameters
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


def make_thumb(img: Image.Image) -> bytes:
    t = img.copy()
    t.thumbnail((200, 200))
    buf = io.BytesIO()
    t.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


# ------------------------------------------------------------------
# 페이지
# ------------------------------------------------------------------
def page_home():
    st.markdown(
        H("""
        <div class="hero dg">
          <div class="big">🐶</div>
          <div class="t1">멍멍 품종 탐정</div>
          <div class="t2">사진 한 장이면 우리 강아지가 어떤 품종을 닮았는지 알려줄게요!</div>
        </div>"""),
        unsafe_allow_html=True,
    )
    st.markdown(
        H("""
        <div class="grid3 dg">
          <div class="card"><div class="emo">📸</div><div class="ct">사진 올리기</div>
            <div class="cd">앨범 사진을 올리거나 바로 카메라로 찍어 보세요.</div></div>
          <div class="card"><div class="emo">🔍</div><div class="ct">AI가 분석해요</div>
            <div class="cd">Orange3로 만든 AI가 10가지 품종과 얼마나 닮았는지 계산해요.</div></div>
          <div class="card"><div class="emo">📊</div><div class="ct">닮은 비율 보기</div>
            <div class="cd">1등뿐 아니라 어떤 품종과 몇 % 닮았는지 그래프로 확인해요.</div></div>
        </div>"""),
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.button("🐾 지금 시작하기", on_click=go, args=(PAGES[1],), key="start", **stretch())

    seen = len(st.session_state.history)
    if seen:
        st.markdown(
            H(f'<div class="card dg" style="text-align:center">오늘 벌써 <b>{seen}마리</b>를 분석했어요! 🎉</div>'),
            unsafe_allow_html=True,
        )


def page_predict():
    st.markdown('<div class="sec dg">📸 누굴 닮았을까요?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub dg">강아지가 잘 보이는 사진일수록 정확해요. 얼굴이 크게 나온 사진을 추천해요!</div>',
        unsafe_allow_html=True,
    )

    try:
        model = load_model(MODEL_PATH)
    except FileNotFoundError:
        base = Path(__file__).resolve().parent
        st.error("`dog.pkcls` 파일을 찾을 수 없습니다. GitHub 저장소에 모델 파일이 올라갔는지 확인해 주세요.")
        st.write("현재 앱 폴더에 있는 파일:", sorted(p.name for p in base.iterdir()))
        return
    except Exception as e:
        st.error(f"모델을 불러오지 못했습니다: {e}")
        return

    tab_up, tab_cam = st.tabs(["📁 사진 올리기", "📷 바로 찍기"])
    with tab_up:
        uploaded = st.file_uploader(
            "강아지 사진을 올려주세요", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed"
        )
    with tab_cam:
        captured = st.camera_input("강아지를 촬영해 보세요", label_visibility="collapsed")

    source = uploaded or captured
    if source is None:
        st.markdown(
            empty_state(
                "🦴", "사진을 기다리고 있어요",
                "사진을 올리거나 촬영하면 분석 버튼이 나타나요.<br>강아지 사진이 아니어도 괜찮아요. 가장 닮은 품종을 찾아드려요!",
            ),
            unsafe_allow_html=True,
        )
        return

    raw = source.getvalue()
    key = hashlib.md5(raw).hexdigest()
    try:
        img = prepare_image(raw)
    except Exception:
        st.error("이미지를 열 수 없어요. 다른 사진으로 다시 시도해 주세요.")
        return

    left, mid, right = st.columns([1, 3, 1])
    with mid:
        st.image(img, width=380)

    c1, c2, c3 = st.columns([1, 3, 1])
    with c2:
        clicked = st.button("🔍 누굴 닮았는지 볼까요?", key="analyze", **stretch())

    if clicked and key not in st.session_state.results:
        try:
            with st.spinner("🐾 킁킁… 냄새 맡는 중이에요…"):
                ranking = predict(model, embed_image(img))
        except Exception as e:
            st.error(f"분석 중 오류가 발생했어요: {e}")
            return
        st.session_state.results[key] = ranking
        (l1, p1), (l2, p2) = ranking[0], ranking[1]
        st.session_state.history.append(
            dict(
                time=datetime.now(KST).strftime("%m/%d %H:%M"),
                label=l1, p=p1, label2=l2, p2=p2, thumb=make_thumb(img),
            )
        )

    ranking = st.session_state.results.get(key)
    if not ranking:
        return

    label, p = ranking[0]
    b = info(label)
    st.markdown(result_card(label, p), unsafe_allow_html=True)

    # 닮은꼴 안내 (정답이 아닐 때를 위해 2~3위도 설명)
    (l2, p2), (l3, p3) = ranking[1], ranking[2]
    b2, b3 = info(l2), info(l3)
    if p2 >= 0.15:
        mix = f"{b['ko']} <b>{pct(p)}</b> + {b2['ko']} <b>{pct(p2)}</b> — 두 품종의 매력이 섞여 보여요! 💕"
    else:
        mix = f"{b['ko']}의 특징이 가장 뚜렷해요. 그다음으로는 {b2['ko']}({pct(p2)})를 닮았어요."
    st.markdown(
        H(f"""
        <div class="card dg"><div class="ct">🔎 혹시 아니었나요? 이런 친구들도 닮았어요</div>
          <div class="cd">{mix}<br>
          2등 {b2['emoji']} <b>{b2['ko']}</b> ({pct(p2)}) · 3등 {b3['emoji']} <b>{b3['ko']}</b> ({pct(p3)})</div></div>"""),
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec dg">🏆 닮은 품종 TOP 3</div>', unsafe_allow_html=True)
    st.markdown(podium_html(ranking), unsafe_allow_html=True)

    st.markdown('<div class="sec dg">🍩 닮은 비율</div>', unsafe_allow_html=True)
    st.markdown(donut_html(ranking), unsafe_allow_html=True)

    st.markdown('<div class="sec dg">📊 모든 품종과 닮은 정도</div>', unsafe_allow_html=True)
    st.markdown(bars_html(ranking), unsafe_allow_html=True)

    st.markdown('<div class="sec dg">📖 이 품종은 어떤 아이일까요?</div>', unsafe_allow_html=True)
    st.markdown(breed_card(label), unsafe_allow_html=True)

    st.markdown(
        '<div class="sub dg">※ 이 AI는 10가지 품종만 배웠어요. 다른 품종이나 믹스견은 가장 비슷한 품종으로 보여드려요. '
        '퍼센트는 AI의 추정값이니 재미로 봐주세요!</div>',
        unsafe_allow_html=True,
    )


def page_encyclopedia():
    st.markdown('<div class="sec dg">📖 강아지 도감</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub dg">이 AI가 알고 있는 10가지 품종이에요.</div>', unsafe_allow_html=True)
    size = st.radio(
        "크기", ["전체", "소형", "중형", "대형"], horizontal=True, key="size_filter", label_visibility="collapsed"
    )
    labels = [k for k, v in BREEDS.items() if size == "전체" or v["size"] == size]
    cols = st.columns(2)
    for i, lab in enumerate(labels):
        with cols[i % 2]:
            st.markdown(breed_card(lab), unsafe_allow_html=True)


def page_history():
    st.markdown('<div class="sec dg">🗂️ 내 기록</div>', unsafe_allow_html=True)
    hist = st.session_state.history
    if not hist:
        st.markdown(
            empty_state("📭", "아직 기록이 없어요", "‘품종 맞히기’에서 사진을 분석하면 여기에 차곡차곡 쌓여요."),
            unsafe_allow_html=True,
        )
        st.button("📸 사진 분석하러 가기", on_click=go, args=(PAGES[1],), key="to_predict")
        return

    st.markdown(
        '<div class="sub dg">이번 접속에서 분석한 기록이에요. 페이지를 새로고침하면 사라져요.</div>',
        unsafe_allow_html=True,
    )
    counts = Counter(h["label"] for h in hist)
    top_label, top_n = counts.most_common(1)[0]
    tb = info(top_label)
    st.markdown(
        H(f"""
        <div class="card dg" style="text-align:center">
          총 <b>{len(hist)}번</b> 분석했고, 가장 많이 나온 품종은
          <b>{tb['emoji']} {tb['ko']}</b> ({top_n}번)이에요!</div>"""),
        unsafe_allow_html=True,
    )

    # 품종별 횟수 그래프
    total = len(hist)
    rows = []
    for lab, n in counts.most_common():
        bi = info(lab)
        w = n / total * 100
        rows.append(
            f'<div class="bar"><div class="nm">{bi["emoji"]} {bi["ko"]}</div>'
            f'<div class="tr"><div class="fl" style="width:{w:.1f}%;background:{bi["color"]}"></div></div>'
            f'<div class="pc">{n}번</div></div>'
        )
    st.markdown(H(f'<div class="card dg">{"".join(rows)}</div>'), unsafe_allow_html=True)

    st.markdown('<div class="sec dg">🕒 최근 분석</div>', unsafe_allow_html=True)
    for h in reversed(hist):
        b1, b2 = info(h["label"]), info(h["label2"])
        c_img, c_txt = st.columns([1, 3])
        with c_img:
            st.image(h["thumb"], width=110)
        with c_txt:
            st.markdown(
                H(f"""
                <div class="card hist dg"><div>
                  <div class="nm">{b1['emoji']} {b1['ko']} <b>{pct(h['p'])}</b></div>
                  <div class="sm">2등: {b2['ko']} {pct(h['p2'])} · {h['time']}</div>
                </div></div>"""),
                unsafe_allow_html=True,
            )

    if st.button("🧹 기록 지우기", key="clear"):
        st.session_state.history = []
        st.session_state.results = {}
        st.rerun()


def page_about():
    st.markdown('<div class="sec dg">💡 알아보기</div>', unsafe_allow_html=True)
    st.markdown(
        H("""
        <div class="card dg"><div class="ct">🧠 어떻게 알아맞힐까요?</div>
          <div class="step"><div class="n">1</div><div>사진을 AI가 이해할 수 있는 숫자 2048개(특성)로 바꿔요.</div></div>
          <div class="step"><div class="n">2</div><div>Orange3에서 학습한 로지스틱 회귀 모델이 10가지 품종과 비교해요.</div></div>
          <div class="step"><div class="n">3</div><div>품종마다 얼마나 닮았는지 확률(%)로 계산해서 보여줘요.</div></div>
        </div>
        <div class="card dg"><div class="ct">📷 잘 나오는 사진 팁</div>
          <div class="cd">• 얼굴이 크고 선명하게 나온 사진<br>• 강아지가 한 마리만 나온 사진<br>
          • 옷이나 장난감이 얼굴을 가리지 않은 사진<br>• 너무 어둡거나 흔들리지 않은 사진</div></div>
        <div class="card dg"><div class="ct">⚠️ 알아두세요</div>
          <div class="cd">이 AI는 비글, 복서, 불독, 닥스훈트, 저먼 셰퍼드, 골든 리트리버, 래브라도 리트리버, 푸들,
          로트와일러, 요크셔 테리어 <b>10품종</b>만 배웠어요. 믹스견이나 다른 품종, 강아지가 아닌 사진도
          가장 비슷한 품종으로 보여드려요. 결과는 재미로만 봐주세요 😊</div></div>"""),
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# 실행
# ------------------------------------------------------------------
page = st.radio("메뉴", PAGES, horizontal=True, key="page", label_visibility="collapsed")

if page == PAGES[0]:
    page_home()
elif page == PAGES[1]:
    page_predict()
elif page == PAGES[2]:
    page_encyclopedia()
elif page == PAGES[3]:
    page_history()
else:
    page_about()

st.markdown('<div class="foot dg">Made with 🐾 Orange3 &amp; Streamlit</div>', unsafe_allow_html=True)
