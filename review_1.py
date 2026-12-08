import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

file_path = r"C:\Users\CENOTech\PycharmProjects\PythonProject27\data\ETTm1.csv"

df = pd.read_csv(file_path)
features = df.drop(columns=["date"])

target_idx = features.columns.get_loc("OT")

train_end = int(len(features) * 0.6)
val_end = int(len(features) * 0.8)

train_data = features.iloc[:train_end]
test_data = features.iloc[val_end:]

scaler = StandardScaler()
scaler.fit(train_data)

test_scaled = scaler.transform(test_data)

LOOKBACK = 96
HORIZON = 24

# Test 구간의 매 입력 윈도우 마지막 OT
# 그리고 해당 입력 다음 시점(+15분)의 실제 OT
last_ot = []
actual_next_ot = []

for i in range(len(test_scaled) - LOOKBACK - HORIZON + 1):

    last_value = test_scaled[
        i + LOOKBACK - 1, target_idx
    ]

    next_value = test_scaled[
        i + LOOKBACK, target_idx
    ]

    last_ot.append(last_value)
    actual_next_ot.append(next_value)

last_ot = np.array(last_ot)
actual_next_ot = np.array(actual_next_ot)

# 섭씨 단위 MAE
ot_std = scaler.scale_[target_idx]

baseline_mae = np.mean(
    np.abs(last_ot - actual_next_ot)
) * ot_std

print("========== 마지막 값 유지 기준선 ==========")
print(f"+15분 Baseline MAE: {baseline_mae:.4f} °C")

# 기존 제출본 기준
old_rnn_mae = 0.4029

# 수정된 최종 H64 모델 기준
new_rnn_mae = 0.5923

old_improvement = (
    (baseline_mae - old_rnn_mae) / baseline_mae * 100
)

new_improvement = (
    (baseline_mae - new_rnn_mae) / baseline_mae * 100
)

print("\n========== RNN 성능 비교 ==========")

print(f"기존 H32 RNN MAE: {old_rnn_mae:.4f} °C")
print(f"수정 H64 RNN MAE: {new_rnn_mae:.4f} °C")

print(f"기존 RNN 개선율: {old_improvement:+.2f}%")
print(f"수정 RNN 개선율: {new_improvement:+.2f}%")