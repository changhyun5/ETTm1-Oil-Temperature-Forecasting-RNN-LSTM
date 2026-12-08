# ETTm1-Oil-Temperature-Forecasting-RNN-LSTM
ETTm1 다변량 시계열 데이터 기반 변압기 오일 온도(OT) 6시간 다중 스텝 예측 및 RNN·LSTM Grid Search·Ablation 분석
# ETTm1-Oil-Temperature-Forecasting-RNN-LSTM
변압기 부하 및 오일 온도 다변량 시계열 데이터(**ETTm1**, 15분 간격)를 활용하여, 과거 24시간(`Lookback = 96`)의 센서 이력을 바탕으로 향후 6시간(`Horizon = 24`)의 **오일 온도(Oil Temperature, OT)**를 예측하고 모델 구조별 성능을 비교·분석한 프로젝트입니다.

## 1. 프로젝트 개요 및 아키텍처
- **데이터 분할 (Data Leakage 방지):** 시계열 순서를 유지하여 Train(60%), Validation(20%), Test(20%)로 분할하고 `StandardScaler`를 Train 구간에만 적합(fit)
- **모델 비교:** 기본 순환 신경망(`Vanilla RNN`)과 게이트 구조(`Forget/Input/Output Gate`)를 갖춘 `LSTM`의 구조적 차이 및 시계열 예측 성능 비교
![Architecture Comparison](page2_architecture_comparison.png)

## 2. 실험 설계 및 주요 결과

### ① 하이퍼파라미터 Grid Search (`new_1.py`)
- `Model` (RNN, LSTM), `Hidden Dimension` (32, 64), `Num Layers` (1, 2) 총 8가지 조합을 Validation MSE 기준으로 비교 평가
- **분석 결과:** 2-Layer Vanilla RNN이 가장 낮은 Validation MSE(`0.01832` / H64 기준 `0.01693`)를 기록하며 효율적인 예측 성능을 입증
![Grid Search Comparison](page3_val_grid_search.png)

### ② Ablation Study (`new_2.py`)
- 선정된 2-Layer RNN 모델에서 **네트워크 깊이(Depth, 2-Layer → 1-Layer)** 및 **정규화(Dropout 0.2 → 0.0)** 제거 시 Validation 오차 증가율을 정량적으로 검증
![Ablation Study](page4_ablation_test.png)

### ③ 최종 모델 Test 평가 및 6시간 다중 스텝 예측 (`project2_2.py`, `review_1.py`)
- Test 구간(Unseen Data)에서 실제 섭씨 온도(°C) 단위로 역변환하여 `+15분` 단기 예측부터 `+360분(6시간)` 장기 예측 오차(MAE/MSE) 및 Baseline(마지막 값 유지 기준선) 대비 개선율 산출
![Final Prediction](page5_best_model_real_temp.jpg)

## 3. 파일 구성
- `project1_1.py`: ETTm1 데이터 로드, 시계열 분할 및 슬라이딩 윈도우 시퀀스 생성
- `project2_2.py`: 최종 선정 2-Layer RNN 모델 학습, Early Stopping 및 다중 시점 예측 시각화
- `project2_3.py`: RNN Cell vs LSTM Cell 내부 구조 다이어그램 생성
- `new_1.py`: 8개 조합 Grid Search 수행 및 Horizon별 MAE/MSE 산출 파이프라인
- `new_2.py`: Depth 및 Dropout 제거에 따른 Ablation Study 수행 코드
- `review_1.py`: 마지막 값 유지(Persistence Baseline) 대비 MAE 개선율 정량 비교 스크립트

## 4. 기술 스택
- **Language:** Python 3
- **Deep Learning & ML:** PyTorch, Scikit-learn (`StandardScaler`)
- **Data Processing & Visualization:** Pandas, NumPy, Matplotlib
