import os
import time
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# =========================================================
# 1. 환경 설정 및 데이터 로드
# =========================================================
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 장치: {device}")

file_path = r'C:\Users\CENOTech\PycharmProjects\PythonProject27\data\ETTm1.csv'
df = pd.read_csv(file_path)
features = df.drop(columns=['date'])

train_end, val_end = int(len(features) * 0.6), int(len(features) * 0.8)
train_data, val_data = features.iloc[:train_end], features.iloc[train_end:val_end]

scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_data)
val_scaled = scaler.transform(val_data)

target_idx = features.columns.get_loc("OT")


def create_sequences(data, seq_length=96, pred_length=24, tgt_idx=target_idx):
    X, y = [], []
    for i in range(len(data) - seq_length - pred_length + 1):
        X.append(data[i: i + seq_length])
        y.append(data[i + seq_length: i + seq_length + pred_length, tgt_idx])
    return np.array(X), np.array(y)


X_train, y_train = create_sequences(train_scaled)
X_val, y_val = create_sequences(val_scaled)

batch_size = 64
generator = torch.Generator()
generator.manual_seed(seed)

train_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train)),
    batch_size=batch_size,
    shuffle=True,
    generator=generator
)
val_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val)),
    batch_size=batch_size,
    shuffle=False
)


# =========================================================
# 2. 모델 클래스 정의
# =========================================================
class VanillaRNN(nn.Module):
    def __init__(self, input_size=7, hidden_dim=32, num_layers=2, output_size=24, dropout_rate=0.0):
        super(VanillaRNN, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn = nn.RNN(input_size, hidden_dim, num_layers, batch_first=True,
                          dropout=dropout_rate if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.rnn(x, h0)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


def evaluate_model(model, loader, criterion):
    model.eval()
    total_loss, count = 0.0, 0
    with torch.no_grad():
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            preds = model(X_b)
            total_loss += criterion(preds, y_b).item() * X_b.size(0)
            count += X_b.size(0)
    return total_loss / count


# =========================================================
# 3. Dropout 0.0 모델 학습 및 평가
# =========================================================
print('\n=================== Dropout 제거(w/o Reg.) 실험 시작 ===================')
start_time = time.time()

# 2-Layer, Dropout 0.0 모델 생성
model_no_drop = VanillaRNN(input_size=7, hidden_dim=32, num_layers=2, dropout_rate=0.0).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model_no_drop.parameters(), lr=0.0005)

epochs, patience = 30, 5
best_val_loss = float('inf')
best_state = None
early_stop_counter = 0

for epoch in range(epochs):
    model_no_drop.train()
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        loss = criterion(model_no_drop(X_b), y_b)
        loss.backward()
        optimizer.step()

    val_loss = evaluate_model(model_no_drop, val_loader, criterion)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = copy.deepcopy(model_no_drop.state_dict())
        early_stop_counter = 0
    else:
        early_stop_counter += 1

    if early_stop_counter >= patience:
        break

if best_state is not None:
    model_no_drop.load_state_dict(best_state)

print(f" -> Dropout 0.0 측정 완료! Val MSE: {best_val_loss:.5f} ({time.time() - start_time:.1f}초)")

# =========================================================
# 4. Page 3 기준값과 통합하여 3-Bar 그래프 저장
# =========================================================
# Page 3 Grid Search 정확한 결과 수치 적용
baseline_mse = 0.01832  # RNN (H:32, L:2, Drop:0.2)
no_depth_mse = 0.02028  # RNN (H:32, L:1, Drop:0.2)
no_reg_mse = best_val_loss  # 측정된 Dropout 0.0 수치

ablation_data = [
    ("Baseline\n(2-Layer, Drop 0.2)", baseline_mse, "#ff1744"),
    ("w/o Depth\n(1-Layer, Drop 0.2)", no_depth_mse, "#555555"),
    ("w/o Regularization\n(2-Layer, Drop 0.0)", no_reg_mse, "#555555")
]

plt.style.use('dark_background')
plt.figure(figsize=(9, 5.5), facecolor='#121212')
ax = plt.gca()
ax.set_facecolor('#121212')

labels = [item[0] for item in ablation_data]
mses = [item[1] for item in ablation_data]
colors = [item[2] for item in ablation_data]

bars = plt.bar(labels, mses, color=colors, width=0.45)
plt.title('Ablation Study: Impact of Depth & Regularization', color='white', pad=20, fontsize=14, fontweight='bold')
plt.ylabel('Validation MSE (Lower is Better)', color='white', fontsize=12)

# 막대 위 수치 텍스트 표시
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.0004, f"{yval:.5f}",
             ha='center', va='bottom', color='white', fontweight='bold', fontsize=12)

plt.ylim(0, max(mses) * 1.18)
plt.tick_params(colors='white', labelsize=11)
plt.tight_layout()

output_dir = os.path.dirname(file_path)
output_path = os.path.join(output_dir, 'page4_ablation_3bars.png')

plt.savefig(output_path, dpi=300, facecolor='#121212', bbox_inches='tight')
plt.close()

print(f"\n[완료] Page 3와 100% 일치하는 3-Bar 그래프가 저장되었습니다: {output_path}")