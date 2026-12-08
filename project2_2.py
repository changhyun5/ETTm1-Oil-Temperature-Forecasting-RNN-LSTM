import os
import time
import copy
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# =========================================================
# 1. 환경 설정
# =========================================================
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"사용 장치: {device}")

file_path = (
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject27\data\ETTm1.csv"
)

output_dir = os.path.dirname(file_path)
os.makedirs(output_dir, exist_ok=True)

# 그래프 색상
BG = "#121212"
PANEL = "#1B202B"
CYAN = "#00E5FF"
RED = "#FF1744"
WHITE = "#FFFFFF"
GRID = "#555555"

plt.style.use("dark_background")


# =========================================================
# 2. 데이터 로드 및 전처리
# =========================================================
df = pd.read_csv(file_path)

features = df.drop(columns=["date"])

target_idx = features.columns.get_loc("OT")

train_end = int(len(features) * 0.6)
val_end = int(len(features) * 0.8)

train_data = features.iloc[:train_end]
val_data = features.iloc[train_end:val_end]
test_data = features.iloc[val_end:]

# Train 데이터에만 fit
scaler = StandardScaler()

train_scaled = scaler.fit_transform(train_data)
val_scaled = scaler.transform(val_data)
test_scaled = scaler.transform(test_data)

# OT 복원용 통계
ot_mean = scaler.mean_[target_idx]
ot_scale = scaler.scale_[target_idx]


def create_sequences(
    data,
    seq_length=96,
    pred_length=24,
    tgt_idx=target_idx
):
    X, y = [], []

    for i in range(
        len(data) - seq_length - pred_length + 1
    ):
        X.append(
            data[i:i + seq_length]
        )

        y.append(
            data[
                i + seq_length:
                i + seq_length + pred_length,
                tgt_idx
            ]
        )

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32)
    )


X_train, y_train = create_sequences(train_scaled)
X_val, y_val = create_sequences(val_scaled)
X_test, y_test = create_sequences(test_scaled)

print("\n데이터 형태")
print("Train:", X_train.shape, y_train.shape)
print("Val  :", X_val.shape, y_val.shape)
print("Test :", X_test.shape, y_test.shape)


# =========================================================
# 3. DataLoader
# =========================================================
BATCH_SIZE = 64

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train)
    ),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val)
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(y_test)
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# =========================================================
# 4. 최종 선정 모델: 2-Layer Vanilla RNN
# =========================================================
class VanillaRNN(nn.Module):

    def __init__(
        self,
        input_size=7,
        hidden_dim=32,
        num_layers=2,
        output_size=24,
        dropout_rate=0.2
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=(
                dropout_rate
                if num_layers > 1
                else 0.0
            )
        )

        self.dropout = nn.Dropout(dropout_rate)

        self.fc = nn.Linear(
            hidden_dim,
            output_size
        )

    def forward(self, x):

        h0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_dim,
            device=x.device
        )

        out, _ = self.rnn(x, h0)

        # 마지막 입력 시점의 출력 사용
        out = out[:, -1, :]

        out = self.dropout(out)

        return self.fc(out)


model = VanillaRNN(
    input_size=X_train.shape[2],
    hidden_dim=32,
    num_layers=2,
    output_size=24,
    dropout_rate=0.2
).to(device)


# =========================================================
# 5. 학습 및 Early Stopping
# =========================================================
criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0005
)

EPOCHS = 30
PATIENCE = 5

best_val_loss = float("inf")
best_state = None
best_epoch = 0
early_stop_counter = 0

start_time = time.time()

print("\n========== 최종 RNN 학습 시작 ==========")

for epoch in range(EPOCHS):

    model.train()

    train_loss_sum = 0.0
    train_count = 0

    for X_b, y_b in train_loader:

        X_b = X_b.to(device)
        y_b = y_b.to(device)

        optimizer.zero_grad()

        preds = model(X_b)

        loss = criterion(preds, y_b)

        loss.backward()
        optimizer.step()

        train_loss_sum += (
            loss.item() * X_b.size(0)
        )

        train_count += X_b.size(0)

    train_loss = (
        train_loss_sum / train_count
    )

    # Validation
    model.eval()

    val_loss_sum = 0.0
    val_count = 0

    with torch.no_grad():

        for X_b, y_b in val_loader:

            X_b = X_b.to(device)
            y_b = y_b.to(device)

            preds = model(X_b)

            loss = criterion(preds, y_b)

            val_loss_sum += (
                loss.item() * X_b.size(0)
            )

            val_count += X_b.size(0)

    val_loss = val_loss_sum / val_count

    print(
        f"Epoch {epoch + 1:02d} | "
        f"Train MSE: {train_loss:.5f} | "
        f"Val MSE: {val_loss:.5f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = copy.deepcopy(
            model.state_dict()
        )

        best_epoch = epoch + 1
        early_stop_counter = 0

    else:
        early_stop_counter += 1

    if early_stop_counter >= PATIENCE:

        print("Early Stopping 실행")
        break


# 최적 모델 복원
if best_state is None:
    raise RuntimeError(
        "유효한 최적 모델 가중치를 확보하지 못했습니다."
    )

model.load_state_dict(best_state)

elapsed_time = time.time() - start_time

print("\n========== 학습 완료 ==========")
print(f"Best Epoch : {best_epoch}")
print(f"Best Val MSE: {best_val_loss:.5f}")
print(f"학습 시간: {elapsed_time:.1f}초")


# 최적 모델 가중치 저장
model_path = os.path.join(
    output_dir,
    "page5_best_rnn_model.pth"
)

torch.save(
    model.state_dict(),
    model_path
)


# =========================================================
# 6. Test 데이터 예측
# =========================================================
model.eval()

preds_list = []
target_list = []

with torch.no_grad():

    for X_b, y_b in test_loader:

        X_b = X_b.to(device)

        preds = model(X_b)

        preds_list.append(
            preds.cpu().numpy()
        )

        target_list.append(
            y_b.numpy()
        )


preds_norm = np.concatenate(
    preds_list,
    axis=0
)

y_test_norm = np.concatenate(
    target_list,
    axis=0
)


# 표준화 데이터 → 실제 섭씨온도 복원
preds_real = (
    preds_norm * ot_scale + ot_mean
)

y_test_real = (
    y_test_norm * ot_scale + ot_mean
)


# =========================================================
# 7. Test 성능 계산: MAE, MSE
# =========================================================
errors = preds_real - y_test_real

test_mae = np.mean(
    np.abs(errors)
)

test_mse = np.mean(
    errors ** 2
)

# 각 예측 시점별 오차
mae_by_horizon = np.mean(
    np.abs(errors),
    axis=0
)

mse_by_horizon = np.mean(
    errors ** 2,
    axis=0
)

print("\n========== 최종 RNN Test 성능 ==========")

print(f"Test MAE : {test_mae:.4f} °C")
print(f"Test MSE : {test_mse:.4f} °C²")

print(
    f"+15분 MAE : {mae_by_horizon[0]:.4f} °C"
)

print(
    f"+360분 MAE: {mae_by_horizon[-1]:.4f} °C"
)


# =========================================================
# 8. CSV 저장
# =========================================================
summary_df = pd.DataFrame([{
    "Model": "VanillaRNN",
    "Hidden_Dim": 32,
    "Num_Layers": 2,
    "Dropout": 0.2,
    "Best_Epoch": best_epoch,
    "Best_Val_MSE_Scaled": best_val_loss,
    "Test_MAE_C": test_mae,
    "Test_MSE_C2": test_mse
}])

summary_path = os.path.join(
    output_dir,
    "page5_rnn_test_results.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)


horizons = np.arange(1, 25)

horizon_df = pd.DataFrame({
    "Horizon_Step": horizons,
    "Future_Minutes": horizons * 15,
    "MAE_C": mae_by_horizon,
    "MSE_C2": mse_by_horizon
})

horizon_path = os.path.join(
    output_dir,
    "page5_rnn_horizon_results.csv"
)

horizon_df.to_csv(
    horizon_path,
    index=False,
    encoding="utf-8-sig"
)


# =========================================================
# 9. 그래프 1: 실제 온도 vs RNN 예측 (+15분)
# =========================================================
# 각 연속 테스트 샘플에서
# 첫 번째 예측 시점(+15분)을 사용한다.
#
# 200개 샘플 = 200 x 15분 = 약 50시간

step_range = min(
    200,
    len(y_test_real)
)

x_axis = np.arange(step_range)

fig, ax = plt.subplots(
    figsize=(11, 5.5),
    facecolor=BG
)

ax.set_facecolor(BG)

ax.plot(
    x_axis,
    y_test_real[:step_range, 0],
    color=CYAN,
    linewidth=2.3,
    label="Actual OT"
)

ax.plot(
    x_axis,
    preds_real[:step_range, 0],
    color=RED,
    linewidth=1.8,
    linestyle="--",
    label="RNN Prediction"
)

ax.set_title(
    "15-Minute Ahead Forecast: Actual vs RNN",
    fontsize=15,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Test Time Steps (15-min intervals)",
    fontsize=11
)

ax.set_ylabel(
    "Oil Temperature (°C)",
    fontsize=11
)

ax.grid(
    True,
    color=GRID,
    alpha=0.35,
    linestyle=":"
)

ax.legend(
    facecolor=PANEL,
    edgecolor=GRID
)

fig.tight_layout()

plot1_path = os.path.join(
    output_dir,
    "page5_rnn_actual_vs_prediction.png"
)

fig.savefig(
    plot1_path,
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 10. 그래프 2: Forecast Horizon별 MAE
# =========================================================
fig, ax = plt.subplots(
    figsize=(10, 5.5),
    facecolor=BG
)

ax.set_facecolor(BG)

ax.plot(
    horizons * 15,
    mae_by_horizon,
    color=CYAN,
    marker="o",
    markersize=4,
    linewidth=2.5,
    label="RNN MAE"
)

# 첫 번째 시점 강조
ax.scatter(
    15,
    mae_by_horizon[0],
    color=RED,
    s=55,
    zorder=5
)

# 마지막 시점 강조
ax.scatter(
    360,
    mae_by_horizon[-1],
    color=RED,
    s=55,
    zorder=5
)

ax.annotate(
    f"{mae_by_horizon[0]:.4f} °C",
    xy=(15, mae_by_horizon[0]),
    xytext=(12, 12),
    textcoords="offset points",
    color=WHITE,
    fontsize=10
)

ax.annotate(
    f"{mae_by_horizon[-1]:.4f} °C",
    xy=(360, mae_by_horizon[-1]),
    xytext=(-8, 14),
    textcoords="offset points",
    ha="right",
    color=WHITE,
    fontsize=10
)

ax.set_title(
    "RNN Prediction Error by Forecast Horizon",
    fontsize=15,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Forecast Horizon (minutes)",
    fontsize=11
)

ax.set_ylabel(
    "MAE (°C)",
    fontsize=11
)

ax.set_xticks(
    [15, 60, 120, 180, 240, 300, 360]
)

ax.margins(y=0.18)

ax.grid(
    True,
    color=GRID,
    alpha=0.35,
    linestyle=":"
)

fig.tight_layout()

plot2_path = os.path.join(
    output_dir,
    "page5_rnn_horizon_mae.png"
)

fig.savefig(
    plot2_path,
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 11. 그래프 3: 특정 샘플의 6시간 예측
# =========================================================
# 실제로 하나의 입력 윈도우를 사용해
# 미래 24개 시점을 예측한 모습

sample_idx = min(
    100,
    len(y_test_real) - 1
)

future_minutes = np.arange(
    1, 25
) * 15

fig, ax = plt.subplots(
    figsize=(10, 5.5),
    facecolor=BG
)

ax.set_facecolor(BG)

ax.plot(
    future_minutes,
    y_test_real[sample_idx],
    color=CYAN,
    marker="o",
    markersize=4,
    linewidth=2.3,
    label="Actual OT"
)

ax.plot(
    future_minutes,
    preds_real[sample_idx],
    color=RED,
    marker="s",
    markersize=4,
    linewidth=2.0,
    linestyle="--",
    label="RNN Prediction"
)

ax.set_title(
    f"RNN 6-Hour Forecast (Test Sample #{sample_idx})",
    fontsize=15,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Future Time (minutes)",
    fontsize=11
)

ax.set_ylabel(
    "Oil Temperature (°C)",
    fontsize=11
)

ax.set_xticks(
    [15, 60, 120, 180, 240, 300, 360]
)

ax.grid(
    True,
    color=GRID,
    alpha=0.35,
    linestyle=":"
)

ax.legend(
    facecolor=PANEL,
    edgecolor=GRID
)

fig.tight_layout()

plot3_path = os.path.join(
    output_dir,
    "page5_rnn_6hour_sample.png"
)

fig.savefig(
    plot3_path,
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 12. 결과 출력
# =========================================================
print("\n========== 이미지 및 결과 저장 완료 ==========")

print(f"그래프 1: {plot1_path}")
print(f"그래프 2: {plot2_path}")
print(f"그래프 3: {plot3_path}")

print(f"성능 CSV: {summary_path}")
print(f"Horizon CSV: {horizon_path}")

print(f"모델 가중치: {model_path}")