# 🐶 강아지 품종 분류기

Orange3에서 만든 인공지능 모델(이미지 임베딩 + 로지스틱 회귀)을 Streamlit 웹앱으로 만든 프로젝트입니다.
강아지 사진을 올리면 10가지 품종 중 어떤 품종인지 확률과 함께 알려줍니다.

## 분류 품종
Beagle, Boxer, Bulldog, Dachshund, German Shepherd, Golden Retriever,
Labrador Retriever, Poodle, Rottweiler, Yorkshire Terrier

## 파일 구성
| 파일 | 설명 |
|---|---|
| `app.py` | Streamlit 웹앱 본체 |
| `dog.pkcls` | Orange3에서 저장한 학습 모델 |
| `requirements.txt` | 필요한 파이썬 패키지 |
| `.streamlit/config.toml` | Streamlit 화면 설정 |

## 로컬 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 배포 (Streamlit Community Cloud)
1. 이 저장소를 GitHub에 올립니다.
2. https://share.streamlit.io 에서 저장소를 선택하고 Main file path를 `app.py`로 지정합니다.
3. Advanced settings에서 Python 버전을 3.11 또는 3.12로 선택합니다.

## 참고
- `app.py`의 `EMBEDDER_NAME`은 Orange의 Image Embedding 위젯에서 사용한 임베더와 같아야 합니다.
- 이미지 임베딩은 Orange 서버를 통해 계산되므로 인터넷 연결이 필요합니다.
