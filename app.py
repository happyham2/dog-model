import os

# Orange가 내부적으로 Qt(화면 라이브러리)를 import 하므로, 화면 없는 서버에서도 동작하게 설정
# (반드시 Orange import 보다 먼저 와야 합니다)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pickle
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import Orange  # noqa: F401  (pkcls 불러오기 전에 반드시 import 필요)
from Orange.data import Table
from Orange.classification import Model
from orangecontrib.imageanalytics.image_embedder import ImageEmbedder

# ------------------------------------------------------------------
# 설정
# ------------------------------------------------------------------
MODEL_PATH = "dog.pkcls"

# Orange의 [Image Embedding] 위젯에서 선택했던 임베더와 반드시 같아야 합니다.
# (inception-v3, painters, squeezenet, vgg16, vgg19, openface, deeplog 등)
# 이 모델은 특성이 2048개 → inception-v3 또는 painters 입니다.
EMBEDDER_NAME = "inception-v3"

st.set_page_config(page_title="강아지 품종 분류기", page_icon="🐶", layout="centered")


# ------------------------------------------------------------------
# 모델 로딩 (한 번만)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="모델을 불러오는 중...")
def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def clean_label(name: str) -> str:
    """'dataset\\Golden_Retriever' -> 'Golden Retriever'"""
    name = name.replace("\\", "/").split("/")[-1]
    return name.replace("_", " ")


def embed_image(image: Image.Image) -> np.ndarray:
    """Orange 이미지 임베더로 (1, 2048) 특성 벡터를 만든다."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "input.jpg")
        image.convert("RGB").save(path, format="JPEG")
        with ImageEmbedder(model=EMBEDDER_NAME) as embedder:
            result = embedder([path])
    if not result or result[0] is None:
        raise RuntimeError("이미지 임베딩에 실패했습니다. 인터넷 연결을 확인해 주세요.")
    return np.asarray(result[0], dtype=float).reshape(1, -1)


def predict(model, features: np.ndarray) -> pd.Series:
    table = Table.from_numpy(model.domain, features)
    probs = model(table, Model.Probs)[0]
    labels = [clean_label(v) for v in model.domain.class_var.values]
    return pd.Series(probs, index=labels).sort_values(ascending=False)


# ------------------------------------------------------------------
# 화면
# ------------------------------------------------------------------
st.title("🐶 강아지 품종 분류기")
st.caption("Orange3에서 만든 인공지능 모델 (이미지 임베딩 + 로지스틱 회귀)")

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"`{MODEL_PATH}` 파일을 찾을 수 없습니다. app.py와 같은 폴더에 넣어 주세요.")
    st.stop()

with st.expander("분류 가능한 품종 보기"):
    st.write(", ".join(clean_label(v) for v in model.domain.class_var.values))

tab_upload, tab_camera = st.tabs(["📁 사진 업로드", "📷 카메라 촬영"])
with tab_upload:
    uploaded = st.file_uploader("강아지 사진을 올려주세요", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    captured = st.camera_input("강아지를 촬영해 보세요")

source = uploaded or captured

if source is not None:
    image = Image.open(source)
    st.image(image, caption="입력 이미지", use_container_width=True)

    if st.button("🔍 품종 분석하기", type="primary", use_container_width=True):
        try:
            with st.spinner("이미지를 분석하는 중..."):
                features = embed_image(image)
                result = predict(model, features)
        except Exception as e:
            st.error(f"분석 중 오류가 발생했습니다: {e}")
        else:
            best, score = result.index[0], result.iloc[0]
            st.success(f"예측 결과: **{best}** ({score * 100:.1f}%)")

            st.subheader("품종별 확률")
            st.bar_chart(result.head(5))
            st.dataframe(
                result.rename("확률").map(lambda p: f"{p * 100:.1f}%"),
                use_container_width=True,
            )
else:
    st.info("사진을 업로드하거나 촬영하면 분석 버튼이 나타납니다.")
