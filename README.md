# [SSU-DataScience] Amazon Top-K 추천 — 코드

Data Science (Fall 2026, Soongsil University) Team Assignment 제출 코드입니다.
Kaggle 팀명: **H_sjun** (함성준, 20221782, 1인 팀)

대회에서 제공한 데이터만 사용했습니다. 원본 Amazon Reviews 데이터는 내려받지 않았고,
사전학습 모델은 제공된 메타데이터(상품명, 이미지 URL)에서 특징을 뽑는 용도로만 썼습니다.
데이터 파일과 데이터에서 만든 임베딩 파일은 재배포 금지 대상이라 이 저장소에 포함하지 않았습니다.

## 방법 요약

2단계 구조입니다.

1. **후보 생성**: 서로 다른 방식의 모델들이 유저마다 후보 상품을 뽑습니다 (유저당 약 360개).
   - 아이템 기반 협업 필터링, EASE, SVD
   - 구매 기록에 상품 텍스트(TF-IDF)와 이미지(CLIP) 유사도를 함께 넣은 EASE
   - 상품명 유사도, 같은 브랜드, 같은 시기 인기 상품
2. **재정렬**: 후보마다 각 모델의 점수와 시간·브랜드·카테고리·가격 특징을 모아
   LightGBM(LambdaRank)으로 순서를 다시 매기고 상위 20개를 제출합니다.
   - GPU에서 학습한 그래프 기반 멀티모달 모델(FREEDOM 방식) 7개의 점수도 특징으로 넣었습니다.

## 폴더 구성

| 폴더 | 내용 |
|---|---|
| `src/` | 최종 제출(v6)에 쓴 코드 |
| `notebooks/` | GPU에서 돌린 신경망 모델 노트북 (Colab, Kaggle) |
| `experiments/` | 시도했지만 최종에 쓰지 않은 실험과 이전 버전(v1~v5) 코드 |

## 실행 환경

- 후보 생성·재정렬: CPU 1코어, 메모리 4GB 환경에서 실행 (Python 3.12)
- 신경망 모델: Google Colab / Kaggle Notebook 의 T4 GPU
- 필요한 패키지: `requirements.txt`

## 실행 순서

저장소 최상위 폴더에서 실행합니다. 대회 데이터 5개 파일은 `data/` 폴더에 둡니다.
중간 결과 파일은 현재 폴더에 만들어집니다.

| 순서 | 명령 | 만들어지는 것 |
|---|---|---|
| 1 | `python src/parse_meta.py` | `meta.pkl` (상품 메타데이터 정리) |
| 2 | `python src/make_split.py` | `trn.pkl`, `val.pkl` (유저별 20% 검증 분할) |
| 3 | `python src/content.py` | `csim_*.npz` (상품명 TF-IDF 유사도) |
| 4 | `python src/st.py` → `python src/st_knn.py` → `python src/lsa.py` | `ST.npy`, `csim_st.npz`, `LSA512.npy` (텍스트 임베딩) |
| 5 | `python src/imgdl.py` → `python src/clipemb.py` → `python src/clip_assemble.py` | `CLIP.npy` (이미지 임베딩) |
| 6 | `python src/ease_build.py val 1000 200` / `... test 1000 200` | `easeB_*.npz` (EASE) |
| 7 | `python src/cease.py val 500 10` / `... test 500 10` | `ceaseB_*.npz` (EASE + 텍스트) |
| 8 | `python src/ceaseI.py val 500 10,10` / `... test 500 10,10` | `ceaseIB_*.npz` (EASE + 텍스트 + 이미지) |
| 9 | `python src/feats4.py val` / `python src/feats4.py test` | 후보와 특징 (`F4_*.raw`, `UI4_*.npy`) |
| 10 | `python src/make_bundle.py` → `python src/make_graphs.py` | `bundle.npz`, `graphs.npz` (GPU 노트북 입력) |
| 11 | `notebooks/` 의 노트북 3개를 GPU에서 실행 (`freedom_colab.ipynb`, `freedom_kaggle.ipynb`, `freedom_kaggle3.ipynb`) | `freedom_out.npz`, `freedom2_*.npz`, `freedom3_*.npz` (신경망 임베딩 7개) |
| 12 | `python src/rank7.py final 120` | `rank7_s*.txt` (재정렬 모델 4개) |
| 13 | `mkdir -p outputs && python src/predict7.py outputs/submission_v6.csv` | 최종 제출 파일 |

`val` 은 검증용(유저별 20%를 뺀 데이터로 학습), `test` 는 제출용(train 전체로 학습)입니다.
`python src/rank7.py eval 300` 을 실행하면 유저의 80%로 학습하고 20%로 검증 점수를 봅니다.

## 핵심 설정

| 항목 | 값 |
|---|---|
| 검증 분할 | train에서 유저별 20% 무작위 분리 (seed 0), 대회와 같은 Recall@20 공식 |
| EASE | λ=1000 |
| EASE + 텍스트 | λ=500, 텍스트 가중치 10 |
| EASE + 텍스트 + 이미지 | λ=500, 텍스트 10, 이미지 10 |
| 아이템 KNN | 유저 정규화 0.5, 유사도 정규화 (0.6, 0.2) |
| SVD | 정규화 행렬의 상위 128개 특이값 |
| FREEDOM 계열 | 임베딩 64/96, LightGCN 2층, 상품 그래프 kNN 10, 이미지 가중치 0.1, lr 1e-3, 배치 2048 |
| 재정렬 | LightGBM LambdaRank, lr 0.05, leaves 31, min_data_in_leaf 300, 120회, seed 4개 평균 |

## 실험 기록 (검증 Recall@20)

단일 모델 (전체 유저 기준)

| 방법 | 점수 |
|---|---|
| 인기 상품 | 0.0227 |
| 상품명 유사도만 | 0.027~0.029 |
| 아이템 KNN | 0.0430 |
| EASE | 0.0436 |
| SVD | 0.0445 |
| FREEDOM (GPU, 7개 모델) | 0.0320~0.0510 |
| EASE + 텍스트 | 0.0552 |
| EASE + 텍스트 + 이미지 | 0.0560 |

최종에 쓰지 않은 시도 (`experiments/`)

| 시도 | 결과 | 파일 |
|---|---|---|
| 시간대까지 맞춘 협업 필터링 | 0.008~0.013 | `tknn.py` |
| 유사도에 시점별 판매 여부 곱하기 | 0.023~0.042 (원래 0.043) | `tloc.py` |
| EASE에 문장 임베딩 추가 | 0.0544~0.0546 (원래 0.0552) | `cease2.py` |
| EASE에 브랜드 / 판매 시기 / 카테고리 추가 | 0.0516 / 0.0550 / 0.0522 | `cease3.py` |
| 리뷰 본문 프로필 매칭 | 0.0042 | `review.py` |
| 유저 기반 협업 필터링 | 0.018~0.031 (아이템 기반 0.043) | `uknn.py` |
| EASE의 텍스트에 상품 특징 문구 추가 | 0.0536 (원래 0.0552) | `richtext.py` |
| 내용이 비슷한 상품끼리 점수 스무딩 | EASE 0.0427→0.0467, 텍스트 EASE 0.0549→0.050 | `smooth.py` |
| 유저별 점수를 상품 내용에 회귀 | 텍스트 EASE 0.0549→0.0526 | `hat.py` |
| 내용 기반 오토인코더 (CPU) | 0.040, 학습 불안정 | `dae.py` |

제출 버전 (재정렬 포함, 검증은 유저 20% 기준)

| 버전 | 추가한 것 | 검증 | 리더보드 |
|---|---|---|---|
| v1 | KNN, EASE, 시간·브랜드 특징 + 재정렬 | 0.0566 | 0.06033 |
| v2 | EASE+텍스트, 상품명 유사도, SVD, 재정렬 규제 강화 | 0.0652 | 0.07033 |
| v3 | 이미지·문장 임베딩 특징, 내용 기반 학습 SVD | 0.0663 | 0.07084 |
| v4 | FREEDOM 점수 1개 | 0.0684 | 0.07179 |
| v5 | FREEDOM 점수 4개, 전체 유저 학습, seed 4개 평균 | (떼어 둔 유저 없음) | 0.07293 |
| v6 | 상품 그래프를 바꾼 FREEDOM 3개 추가 (총 7개) | (떼어 둔 유저 없음) | 0.07302 |

## 참고

- 코드 작성과 실험에 생성형 AI(Claude)를 사용했습니다. 사용 범위와 검증 방법은 보고서에 적었습니다.
- 기준 모델: LightGCN (대회 제공 baseline, 리더보드 0.04187)
