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

FILE_PATH = (
    r"C:\Users\CENOTech\PycharmProjects"
    r"\PythonProject27\data\ETTm1.csv"
)

OUTPUT_DIR = os.path.dirname(FILE_PATH)

LOOKBACK = 96
HORIZON = 24

HIDDEN_DIM = 64
NUM_LAYERS = 2

# 이번 Ablation에서 제거할 요소
DROPOUT_RATE = 0.0

BATCH_SIZE = 64
LEARNING_RATE = 0.0005

MAX_EPOCHS = 30
PATIENCE = 5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"사용 장치: {device}")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# 2. 데이터 로드 및 전처리
# =========================================================

df = pd.read_csv(FILE_PATH)

features = df.drop(columns=["date"])

target_idx = features.columns.get_loc("OT")

train_end = int(len(features) * 0.6)
val_end = int(len(features) * 0.8)

train_data = features.iloc[:train_end]
val_data = features.iloc[train_end:val_end]

# 기존 Grid Search와 동일한 스케일링
scaler = StandardScaler()

train_scaled = scaler.fit_transform(train_data)
val_scaled = scaler.transform(val_data)


# =========================================================
# 3. 시퀀스 생성
# =========================================================

def create_sequences(
    data,
    seq_length=LOOKBACK,
    pred_length=HORIZON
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
                target_idx
            ]
        )

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32)
    )


X_train, y_train = create_sequences(train_scaled)
X_val, y_val = create_sequences(val_scaled)

print("\n========== 데이터 확인 ==========")

print("Train:", X_train.shape, y_train.shape)
print("Val  :", X_val.shape, y_val.shape)


# =========================================================
# 4. DataLoader
# =========================================================

train_dataset = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(y_train)
)

val_dataset = TensorDataset(
    torch.from_numpy(X_val),
    torch.from_numpy(y_val)
)

# 기존 Grid Search와 동일한 셔플 시드
generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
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


# =========================================================
# 5. Vanilla RNN 모델
# =========================================================

class VanillaRNN(nn.Module):

    def __init__(
        self,
        input_size=7,
        hidden_dim=64,
        num_layers=2,
        output_size=24,
        dropout_rate=0.0
    ):

        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            nonlinearity="tanh",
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
# 6. Validation MSE 평가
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

            total_squared_error += torch.sum(
                (preds - y_b) ** 2
            ).item()

            total_elements += y_b.numel()

    return total_squared_error / total_elements


# =========================================================
# 7. Dropout 0.0 모델 학습
# =========================================================

print(
    "\n========== Ablation Test 시작 ==========",
    flush=True
)

print(
    "RNN | Hidden=64 | Layers=2 | Dropout=0.0",
    flush=True
)

# 기존 Grid Search와 초기 조건 통일
set_seed(SEED)

model = VanillaRNN(
    input_size=X_train.shape[2],
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    output_size=HORIZON,
    dropout_rate=DROPOUT_RATE
).to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_mse = float("inf")
best_epoch = 0
best_state = None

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

    val_mse = evaluate_validation(
        model,
        val_loader
    )

    print(
        f"Epoch {epoch:02d} | "
        f"Train MSE: {train_mse:.5f} | "
        f"Val MSE: {val_mse:.5f}",
        flush=True
    )

    if val_mse < best_val_mse:

        best_val_mse = val_mse
        best_epoch = epoch

        best_state = copy.deepcopy(
            model.state_dict()
        )

        early_stop_counter = 0

    else:

        early_stop_counter += 1

    if early_stop_counter >= PATIENCE:

        print(
            "Early Stopping 실행",
            flush=True
        )

        break


# 최적 가중치 복원
if best_state is None:
    raise RuntimeError("최적 가중치를 저장하지 못했습니다.")

model.load_state_dict(best_state)

elapsed_time = time.time() - start_time

print("\n========== 실험 완료 ==========")

print(f"Best Epoch: {best_epoch}")

print(
    f"Dropout 0.0 Validation MSE: "
    f"{best_val_mse:.6f}"
)

print(f"학습 시간: {elapsed_time:.1f}초")


# =========================================================
# 8. 기존 결과와 Ablation 비교
# =========================================================

# 이전에 완료한 수정된 Grid Search 결과
# 출력된 6자리 수치 사용

BASELINE_MSE = 0.016926

NO_DEPTH_MSE = 0.017615

NO_DROPOUT_MSE = best_val_mse


results = [
    {
        "Condition": "Baseline",
        "Hidden": 64,
        "Layers": 2,
        "Dropout": 0.2,
        "Validation_MSE": BASELINE_MSE
    },
    {
        "Condition": "w/o Depth",
        "Hidden": 64,
        "Layers": 1,
        "Dropout": 0.2,
        "Validation_MSE": NO_DEPTH_MSE
    },
    {
        "Condition": "w/o Regularization",
        "Hidden": 64,
        "Layers": 2,
        "Dropout": 0.0,
        "Validation_MSE": NO_DROPOUT_MSE
    }
]

results_df = pd.DataFrame(results)


# =========================================================
# 9. 결과 비교 및 변화율 계산
# =========================================================

print("\n========== 최종 Ablation 결과 ==========")

print(results_df.to_string(index=False))

depth_change = (
    (NO_DEPTH_MSE - BASELINE_MSE)
    / BASELINE_MSE * 100
)

dropout_change = (
    (NO_DROPOUT_MSE - BASELINE_MSE)
    / BASELINE_MSE * 100
)

print("\n========== Baseline 대비 오차 변화율 ==========")

print(
    f"Depth 제거: {depth_change:+.2f}%"
)

print(
    f"Dropout 제거: {dropout_change:+.2f}%"
)


# =========================================================
# 10. 결과 CSV 저장
# =========================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "page4_ablation_H64_final.csv"
)

results_df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)


# =========================================================
# 11. PPT 4페이지용 그래프 생성
# =========================================================

plt.style.use("dark_background")

BG = "#121212"

CYAN = "#00E5FF"
RED = "#FF1744"
GRAY = "#777777"

labels = [
    "Baseline\n2-Layer, Drop 0.2",
    "w/o Depth\n1-Layer, Drop 0.2",
    "w/o Regularization\n2-Layer, Drop 0.0"
]

mses = [
    BASELINE_MSE,
    NO_DEPTH_MSE,
    NO_DROPOUT_MSE
]

colors = [
    RED,
    GRAY,
    CYAN
]

fig, ax = plt.subplots(
    figsize=(10, 6),
    facecolor=BG
)

ax.set_facecolor(BG)

bars = ax.bar(
    labels,
    mses,
    color=colors,
    width=0.55
)

ax.set_title(
    "Ablation Study: RNN Hidden 64",
    fontsize=16,
    fontweight="bold",
    pad=20
)

ax.set_ylabel(
    "Validation MSE (Scaled, Lower is Better)",
    fontsize=12
)

ax.grid(
    axis="y",
    color="#444444",
    alpha=0.3,
    linestyle=":"
)

ax.set_axisbelow(True)

# 결과 값 표시
for bar, mse in zip(bars, mses):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        mse + max(mses) * 0.018,
        f"{mse:.5f}",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color="white"
    )

ax.set_ylim(
    0,
    max(mses) * 1.18
)

ax.tick_params(
    colors="white",
    labelsize=11
)

fig.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR,
    "page4_ablation_H64_final.png"
)

fig.savefig(
    plot_path,
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# =========================================================
# 12. 학습 모델 저장
# =========================================================

model_path = os.path.join(
    OUTPUT_DIR,
    "page4_rnn_H64_no_dropout.pth"
)

torch.save(
    {
        "model_state_dict": best_state,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT_RATE,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse
    },
    model_path
)


# =========================================================
# 13. 최종 출력
# =========================================================

print("\n========== 전체 작업 완료 ==========")

print(
    f"Baseline Val MSE: {BASELINE_MSE:.5f}"
)

print(
    f"w/o Depth Val MSE: {NO_DEPTH_MSE:.5f}"
)

print(
    f"w/o Regularization Val MSE: "
    f"{NO_DROPOUT_MSE:.5f}"
)

print("\n저장 파일:")

print("Ablation 그래프:", plot_path)
print("Ablation 결과 CSV:", csv_path)
print("Dropout 0.0 모델:", model_path)

print("\n정상 종료")