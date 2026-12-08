import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# 1. 파일 경로 지정 (이전 프로젝트 스타일)
file_path = r'C:\Users\CENOTech\PycharmProjects\PythonProject27\data\ETTm1.csv'

# 2. 데이터 불러오기
df = pd.read_csv(file_path)

# 3. 시간 컬럼(date)을 datetime 객체로 변환 (시각화 및 시계열 처리를 위한 설정)
df['date'] = pd.to_datetime(df['date'])

print("--- 데이터 상단 5행 확인 ---")
print(df.head())

# 4. 모델 학습용 수치형 특성(features) 추출 (date 컬럼 제외)
features = df.drop(columns=['date'])

# 5. 데이터 시계열 분할 (Train 70%, Val 10%, Test 20%) - 셔플 금지!
n = len(features)
train_end = int(n * 0.6)
val_end = int(n * 0.8)

train_data = features.iloc[:train_end]
val_data = features.iloc[train_end:val_end]
test_data = features.iloc[val_end:]

print(f"\n원본 데이터 크기: {n}건")
print(f"Train/Val/Test 분할 크기: {len(train_data)} / {len(val_data)} / {len(test_data)}")

# 6. 데이터 스케일링 (Data Leakage 차단)
# Train 데이터로만 기준점(fit)을 잡고 나머지는 transform만 수행
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_data)
val_scaled = scaler.transform(val_data)
test_scaled = scaler.transform(test_data)

# 7. 슬라이딩 윈도우 시퀀스 생성 (Lookback: 96, Forecast: 24)
def create_sequences(data, seq_length=96, pred_length=24):
    X, y = [], []
    for i in range(len(data) - seq_length - pred_length + 1):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length : i + seq_length + pred_length, -1])  # 마지막 컬럼(OT)이 정답
    return np.array(X), np.array(y)

X_train, y_train = create_sequences(train_scaled, seq_length=96, pred_length=24)
X_val, y_val = create_sequences(val_scaled, seq_length=96, pred_length=24)
X_test, y_test = create_sequences(test_scaled, seq_length=96, pred_length=24)

print(f"\n최종 변환된 모델 입력(X_train) 텐서 형태: {X_train.shape}")
print(f"최종 변환된 예측 정답(y_train) 텐서 형태: {y_train.shape}")