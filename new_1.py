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

FILE_PATH = r'C:\Users\CENOTech\PycharmProjects\PythonProject27\data\ETTm1.csv'

OUTPUT_DIR = os.path.dirname(FILE_PATH)

# 기존 실험 조건 유지
LOOKBACK = 96
HORIZON = 24

BATCH_SIZE = 64
LEARNING_RATE = 0.0005
DROPOUT = 0.2

MAX_EPOCHS = 30
PATIENCE = 5

HIDDEN_DIMS = [32, 64]
NUM_LAYERS = [1, 2]
MODEL_TYPES = ['RNN', 'LSTM']


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print(f"사용 장치: {device}", flush=True)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# 2. 데이터 로드 및 전처리
# =========================================================

df = pd.read_csv(FILE_PATH)

# date 컬럼 제외
features = df.drop(columns=['date'])

target_idx = features.columns.get_loc('OT')
input_size = features.shape[1]

# 시간 순서 분할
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
ot_std = scaler.scale_[target_idx]


# =========================================================
# 3. 슬라이딩 윈도우 생성
# =========================================================

def create_sequences(
    data,
    seq_length=LOOKBACK,
    pred_length=HORIZON,
    tgt_idx=target_idx
):

    X = []
    y = []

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

print("\n========== 데이터 형태 ==========", flush=True)

print(
    "Train:",
    X_train.shape,
    y_train.shape,
    flush=True
)

print(
    "Val:",
    X_val.shape,
    y_val.shape,
    flush=True
)

print(
    "Test:",
    X_test.shape,
    y_test.shape,
    flush=True
)


# =========================================================
# 4. DataLoader 생성
# =========================================================

train_dataset = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(y_train)
)

val_dataset = TensorDataset(
    torch.from_numpy(X_val),
    torch.from_numpy(y_val)
)

test_dataset = TensorDataset(
    torch.from_numpy(X_test),
    torch.from_numpy(y_test)
)


def create_train_loader():

    # 실험별 셔플 순서 통일
    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# =========================================================
# 5. RNN 모델 정의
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
            nonlinearity='tanh',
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

        out = out[:, -1, :]
        out = self.dropout(out)

        return self.fc(out)


# =========================================================
# 6. LSTM 모델 정의
# =========================================================

class VanillaLSTM(nn.Module):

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

        self.lstm = nn.LSTM(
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

        c0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_dim,
            device=x.device
        )

        out, _ = self.lstm(x, (h0, c0))

        out = out[:, -1, :]
        out = self.dropout(out)

        return self.fc(out)


# =========================================================
# 7. 모델 생성 함수
# =========================================================

def create_model(model_type, hidden_dim, num_layers):

    if model_type == 'RNN':

        model = VanillaRNN(
            input_size=input_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            output_size=HORIZON,
            dropout_rate=DROPOUT
        )

    elif model_type == 'LSTM':

        model = VanillaLSTM(
            input_size=input_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            output_size=HORIZON,
            dropout_rate=DROPOUT
        )

    else:
        raise ValueError(
            f"지원하지 않는 모델: {model_type}"
        )

    return model.to(device)


# =========================================================
# 8. Validation MSE 평가 함수
# =========================================================

def evaluate_validation(model, loader):

    model.eval()

    total_squared_error = 0.0
    total_elements = 0

    with torch.no_grad():

        for X_b, y_b in loader:

            X_b = X_b.to(device)
            y_b = y_b.to(device)

            preds = model(X_b)

            total_squared_error += (
                torch.sum((preds - y_b) ** 2).item()
            )

            total_elements += y_b.numel()

    return total_squared_error / total_elements


# =========================================================
# 9. 단일 모델 학습 함수
# =========================================================

def train_model(model_type, hidden_dim, num_layers):

    # 모델마다 초기 시드 및 DataLoader 재설정
    set_seed(SEED)

    train_loader = create_train_loader()

    model = create_model(
        model_type,
        hidden_dim,
        num_layers
    )

    criterion = nn.MSELoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_mse = float('inf')

    best_state = None
    best_epoch = 0

    early_stop_counter = 0

    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):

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

        train_mse = train_loss_sum / train_count

        # Validation 평가
        val_mse = evaluate_validation(
            model,
            val_loader
        )

        print(
            f"  Epoch {epoch:02d} | "
            f"Train MSE: {train_mse:.5f} | "
            f"Val MSE: {val_mse:.5f}",
            flush=True
        )

        # 최적 Validation MSE 저장
        if val_mse < best_val_mse:

            best_val_mse = val_mse

            best_epoch = epoch

            # 가장 중요한 수정 부분
            best_state = copy.deepcopy(
                model.state_dict()
            )

            early_stop_counter = 0

        else:

            early_stop_counter += 1

        # Early Stopping
        if early_stop_counter >= PATIENCE:

            print(
                "  -> Early Stopping 실행",
                flush=True
            )

            break

    # 검증 성능이 가장 좋은 Epoch의 가중치 복원
    if best_state is None:
        raise RuntimeError(
            "최적 모델 가중치가 저장되지 않았습니다."
        )

    model.load_state_dict(best_state)

    elapsed_time = time.time() - start_time

    return (
        model,
        best_val_mse,
        best_epoch,
        elapsed_time
    )


# =========================================================
# 10. Grid Search 실행
# =========================================================

# 반드시 Validation MSE로만 모델 선정
best_overall_val_mse = float('inf')

best_overall_info = None
best_overall_weights = None

results = []

total_combinations = (
    len(MODEL_TYPES)
    * len(HIDDEN_DIMS)
    * len(NUM_LAYERS)
)

experiment_number = 0

print(
    "\n==============================",
    flush=True
)

print(
    "RNN / LSTM Grid Search 시작",
    flush=True
)

print(
    f"총 실험 조합: {total_combinations}개",
    flush=True
)

print(
    "최종 선정 기준: Validation MSE",
    flush=True
)

print(
    "==============================\n",
    flush=True
)


for model_type in MODEL_TYPES:

    for hidden_dim in HIDDEN_DIMS:

        for num_layers in NUM_LAYERS:

            experiment_number += 1

            print(
                f"\n[{experiment_number}/{total_combinations}] "
                f"모델: {model_type} | "
                f"Hidden: {hidden_dim} | "
                f"Layers: {num_layers}",
                flush=True
            )

            (
                model,
                val_mse,
                best_epoch,
                elapsed_time
            ) = train_model(
                model_type,
                hidden_dim,
                num_layers
            )

            print(
                f"  -> 완료 | "
                f"Best Val MSE: {val_mse:.5f} | "
                f"Best Epoch: {best_epoch} | "
                f"Time: {elapsed_time:.1f}초",
                flush=True
            )

            # 결과 저장
            results.append({

                'Model': model_type,

                'Hidden_Dim': hidden_dim,

                'Num_Layers': num_layers,

                'Validation_MSE': val_mse,

                'Best_Epoch': best_epoch,

                'Training_Time_sec': elapsed_time

            })

            # -----------------------------------------
            # 최종 모델 선정: Validation MSE 기준
            # -----------------------------------------

            if val_mse < best_overall_val_mse:

                best_overall_val_mse = val_mse

                best_overall_info = {

                    'Model': model_type,

                    'Hidden_Dim': hidden_dim,

                    'Num_Layers': num_layers,

                    'Best_Epoch': best_epoch

                }

                best_overall_weights = copy.deepcopy(
                    model.state_dict()
                )

            # 각 실험 후 중간 결과 CSV 저장
            interim_df = pd.DataFrame(results)

            interim_path = os.path.join(
                OUTPUT_DIR,
                "grid_search_progress.csv"
            )

            interim_df.to_csv(
                interim_path,
                index=False,
                encoding="utf-8-sig"
            )

            del model

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# =========================================================
# 11. Grid Search 결과 정리
# =========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by='Validation_MSE',
    ascending=True
).reset_index(drop=True)

print(
    "\n========== Grid Search 최종 결과 ==========",
    flush=True
)

print(
    results_df.to_string(index=False),
    flush=True
)

results_csv_path = os.path.join(
    OUTPUT_DIR,
    "grid_search_final_results.csv"
)

results_df.to_csv(
    results_csv_path,
    index=False,
    encoding="utf-8-sig"
)

print(
    "\n========== 최종 선정 모델 ==========",
    flush=True
)

print(
    f"모델: {best_overall_info['Model']}",
    flush=True
)

print(
    f"Hidden Dimension: {best_overall_info['Hidden_Dim']}",
    flush=True
)

print(
    f"Layer: {best_overall_info['Num_Layers']}",
    flush=True
)

print(
    f"Best Epoch: {best_overall_info['Best_Epoch']}",
    flush=True
)

print(
    f"Validation MSE: {best_overall_val_mse:.5f}",
    flush=True
)


# =========================================================
# 12. PPT 3페이지: Grid Search 그래프 저장
# =========================================================

plt.style.use('dark_background')

BG = '#121212'
CYAN = '#00E5FF'
RED = '#FF1744'
GRID = '#555555'

labels = []

for _, row in results_df.iterrows():

    label = (
        f"{row['Model']} "
        f"(H:{int(row['Hidden_Dim'])}, "
        f"L:{int(row['Num_Layers'])})"
    )

    labels.append(label)


mses = results_df['Validation_MSE'].values

colors = [
    RED if i == 0 else CYAN
    for i in range(len(mses))
]

fig, ax = plt.subplots(
    figsize=(11, 6),
    facecolor=BG
)

ax.set_facecolor(BG)

bars = ax.barh(
    labels,
    mses,
    color=colors,
    height=0.7
)

# 가장 좋은 모델을 위쪽에 표시
ax.invert_yaxis()

ax.set_title(
    "Grid Search: Validation MSE Comparison",
    fontsize=15,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Validation MSE (Scaled, Lower is Better)"
)

ax.set_xlim(
    0,
    max(mses) * 1.2
)

ax.grid(
    axis='x',
    alpha=0.2,
    linestyle=':'
)

ax.set_axisbelow(True)

for bar, mse in zip(bars, mses):

    ax.text(
        mse + max(mses) * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{mse:.5f}",
        va="center",
        fontsize=10
    )

fig.tight_layout()

page3_path = os.path.join(
    OUTPUT_DIR,
    "page3_grid_search_final.png"
)

fig.savefig(
    page3_path,
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 13. 최종 선정 모델 복원
# =========================================================

# Grid Search에서 선정한 모델만 생성
final_model = create_model(
    best_overall_info['Model'],
    best_overall_info['Hidden_Dim'],
    best_overall_info['Num_Layers']
)

# 최적 Epoch 가중치 적용
final_model.load_state_dict(
    best_overall_weights
)

final_model.eval()


# =========================================================
# 14. Test 데이터 평가
# =========================================================

# Test 데이터는 모델 선정이 끝난 뒤 평가
preds_list = []
targets_list = []

with torch.no_grad():

    for X_b, y_b in test_loader:

        X_b = X_b.to(device)

        preds = final_model(X_b)

        preds_list.append(
            preds.cpu().numpy()
        )

        targets_list.append(
            y_b.numpy()
        )


preds_norm = np.concatenate(
    preds_list,
    axis=0
)

targets_norm = np.concatenate(
    targets_list,
    axis=0
)


# 실제 온도 단위로 복원
preds_real = (
    preds_norm * ot_std + ot_mean
)

targets_real = (
    targets_norm * ot_std + ot_mean
)


# MAE / MSE
errors = preds_real - targets_real

test_mae = np.mean(
    np.abs(errors)
)

test_mse = np.mean(
    errors ** 2
)

# Forecast Horizon별 오차
mae_by_horizon = np.mean(
    np.abs(errors),
    axis=0
)

mse_by_horizon = np.mean(
    errors ** 2,
    axis=0
)


print(
    "\n========== 최종 모델 Test 성능 ==========",
    flush=True
)

print(
    f"최종 모델: {best_overall_info['Model']}",
    flush=True
)

print(
    f"Test MAE: {test_mae:.4f} °C",
    flush=True
)

print(
    f"Test MSE: {test_mse:.4f} °C²",
    flush=True
)

print(
    f"+15분 MAE: {mae_by_horizon[0]:.4f} °C",
    flush=True
)

print(
    f"+360분 MAE: {mae_by_horizon[-1]:.4f} °C",
    flush=True
)


# =========================================================
# 15. 최종 모델 Test 결과 CSV 저장
# =========================================================

test_results_df = pd.DataFrame([{

    "Model": best_overall_info['Model'],

    "Hidden_Dim": best_overall_info['Hidden_Dim'],

    "Num_Layers": best_overall_info['Num_Layers'],

    "Best_Epoch": best_overall_info['Best_Epoch'],

    "Validation_MSE_Scaled": best_overall_val_mse,

    "Test_MAE_C": test_mae,

    "Test_MSE_C2": test_mse

}])

test_results_path = os.path.join(
    OUTPUT_DIR,
    "grid_search_final_test_metrics.csv"
)

test_results_df.to_csv(
    test_results_path,
    index=False,
    encoding="utf-8-sig"
)


# Horizon별 결과 CSV
horizons = np.arange(
    1,
    HORIZON + 1
)

horizon_df = pd.DataFrame({

    "Horizon": horizons,

    "Future_Minutes": horizons * 15,

    "MAE_C": mae_by_horizon,

    "MSE_C2": mse_by_horizon

})

horizon_csv_path = os.path.join(
    OUTPUT_DIR,
    "grid_search_final_horizon_metrics.csv"
)

horizon_df.to_csv(
    horizon_csv_path,
    index=False,
    encoding="utf-8-sig"
)


# =========================================================
# 16. 최종 모델 가중치 저장
# =========================================================

model_path = os.path.join(
    OUTPUT_DIR,
    "grid_search_final_best_model.pth"
)

torch.save({

    "model_info": best_overall_info,

    "model_state_dict": best_overall_weights,

    "feature_columns": list(features.columns),

    "scaler_mean": scaler.mean_,

    "scaler_scale": scaler.scale_,

    "lookback": LOOKBACK,

    "horizon": HORIZON,

    "dropout": DROPOUT

}, model_path)


# =========================================================
# 17. PPT 5페이지: 실제값 vs 예측값
# =========================================================

# 테스트 데이터의 연속 200개 샘플
# 각 샘플의 첫 번째 예측 시점(+15분)을 표시

step_range = min(
    200,
    len(targets_real)
)

fig, ax = plt.subplots(
    figsize=(11, 5.5),
    facecolor=BG
)

ax.set_facecolor(BG)

ax.plot(
    targets_real[:step_range, 0],
    label="Actual OT",
    color=CYAN,
    linewidth=2.2
)

ax.plot(
    preds_real[:step_range, 0],
    label=f"{best_overall_info['Model']} Prediction",
    color=RED,
    linestyle="--",
    linewidth=1.8
)

ax.set_title(
    "15-Minute Ahead Forecast: Actual vs Prediction",
    fontsize=15,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Test Time Steps (15-min intervals)"
)

ax.set_ylabel(
    "Oil Temperature (°C)"
)

ax.grid(
    True,
    color=GRID,
    alpha=0.35,
    linestyle=":"
)

ax.legend()

fig.tight_layout()

page5_prediction_path = os.path.join(
    OUTPUT_DIR,
    "page5_selected_model_prediction.png"
)

fig.savefig(
    page5_prediction_path,
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 18. PPT 5페이지: Horizon별 MAE
# =========================================================

future_minutes = horizons * 15

fig, ax = plt.subplots(
    figsize=(10, 5.5),
    facecolor=BG
)

ax.set_facecolor(BG)

ax.plot(
    future_minutes,
    mae_by_horizon,
    color=CYAN,
    marker="o",
    markersize=4,
    linewidth=2.5,
    label="MAE"
)

# 첫 시점 및 마지막 시점 강조
ax.scatter(
    [15, 360],
    [
        mae_by_horizon[0],
        mae_by_horizon[-1]
    ],
    color=RED,
    s=60,
    zorder=5
)

ax.annotate(
    f"{mae_by_horizon[0]:.4f} °C",
    xy=(15, mae_by_horizon[0]),
    xytext=(10, 12),
    textcoords="offset points"
)

ax.annotate(
    f"{mae_by_horizon[-1]:.4f} °C",
    xy=(360, mae_by_horizon[-1]),
    xytext=(-8, 12),
    textcoords="offset points",
    ha="right"
)

ax.set_title(
    "Prediction Error by Forecast Horizon",
    fontsize=15,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Future Time (minutes)"
)

ax.set_ylabel(
    "MAE (°C)"
)

ax.set_xticks(
    [15, 60, 120, 180, 240, 300, 360]
)

ax.margins(y=0.2)

ax.grid(
    True,
    color=GRID,
    alpha=0.35,
    linestyle=":"
)

fig.tight_layout()

page5_mae_path = os.path.join(
    OUTPUT_DIR,
    "page5_selected_model_horizon_mae.png"
)

fig.savefig(
    page5_mae_path,
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 19. 전체 실행 완료
# =========================================================

print(
    "\n========== 모든 실험 완료 ==========",
    flush=True
)

print(
    f"최종 선정 모델: {best_overall_info['Model']}",
    flush=True
)

print(
    f"Hidden: {best_overall_info['Hidden_Dim']}",
    flush=True
)

print(
    f"Layers: {best_overall_info['Num_Layers']}",
    flush=True
)

print(
    f"Validation MSE: {best_overall_val_mse:.5f}",
    flush=True
)

print(
    f"Test MAE: {test_mae:.4f} °C",
    flush=True
)

print(
    f"Test MSE: {test_mse:.4f} °C²",
    flush=True
)

print("\n저장 파일 목록")

print("Grid Search CSV:", results_csv_path)
print("Grid Search 그래프:", page3_path)

print("Test 성능 CSV:", test_results_path)
print("Horizon CSV:", horizon_csv_path)

print("최종 모델:", model_path)

print("5페이지 예측 그래프:", page5_prediction_path)
print("5페이지 MAE 그래프:", page5_mae_path)

print("\n정상 종료")