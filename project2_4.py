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
# 1. 환경 설정 및 데이터 로드/전처리
# =========================================================
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 장치: {device}")

file_path = r'C:\Users\CENOTech\PycharmProjects\PythonProject27\data\ETTm1.csv'
df = pd.read_csv(file_path)
features = df.drop(columns=['date'])

n = len(features)
train_end = int(n * 0.6)
val_end = int(n * 0.8)

train_data = features.iloc[:train_end]
val_data = features.iloc[train_end:val_end]
test_data = features.iloc[val_end:]

scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_data)
val_scaled = scaler.transform(val_data)
test_scaled = scaler.transform(test_data)

target_idx = features.columns.get_loc("OT")
ot_mean = scaler.mean_[target_idx]
ot_scale = scaler.scale_[target_idx]

# [수정 반영] 입력 변수 및 타깃 변수 안전성 검증
print(f"입력 변수 수: {train_scaled.shape[1]}")
print(f"타깃 변수: {features.columns[target_idx]}")
assert train_scaled.shape[1] == 7, "입력 변수 개수가 7개가 아닙니다!"
assert features.columns[target_idx] == "OT", "타깃 변수가 OT가 아닙니다!"


def create_sequences(data, seq_length=96, pred_length=24, tgt_idx=target_idx):
    X, y = [], []
    for i in range(len(data) - seq_length - pred_length + 1):
        X.append(data[i: i + seq_length])
        y.append(data[i + seq_length: i + seq_length + pred_length, tgt_idx])
    return np.array(X), np.array(y)


X_train, y_train = create_sequences(train_scaled)
X_val, y_val = create_sequences(val_scaled)
X_test, y_test = create_sequences(test_scaled)

batch_size = 64
train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train)), batch_size=batch_size,
                          shuffle=True)
val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val)), batch_size=batch_size,
                        shuffle=False)


# test_loader는 최종 수동 Tensor 평가로 대체되어 메모리에만 올립니다. (오류 유발 안 함)

# =========================================================
# 2. 모델 클래스 정의
# =========================================================
class VanillaRNN(nn.Module):
    def __init__(self, input_size=7, hidden_dim=64, num_layers=1, output_size=24, dropout_rate=0.2):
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


class VanillaLSTM(nn.Module):
    def __init__(self, input_size=7, hidden_dim=64, num_layers=1, output_size=24, dropout_rate=0.2):
        super(VanillaLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_dim, num_layers, batch_first=True,
                            dropout=dropout_rate if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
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
# 3. Grid Search 실행 (공정 평가 기반)
# =========================================================
model_types, hidden_dims, num_layers_list = ['RNN', 'LSTM'], [32, 64], [1, 2]
epochs, patience = 30, 5

results = []
best_overall_val_mse = float('inf')
best_overall_info = {}
best_overall_model_state = None

print('\n=================== 공정 평가 기반 Grid Search 시작 ===================')
for model_type in model_types:
    for hidden_dim in hidden_dims:
        for num_layers in num_layers_list:
            start_time = time.time()  # [수정 반영] 실행 시간 체크용 변수 부활
            print(f'\n[실험 진행] {model_type} | Hidden: {hidden_dim} | Layers: {num_layers}')
            model_class = VanillaRNN if model_type == 'RNN' else VanillaLSTM
            model = model_class(hidden_dim=hidden_dim, num_layers=num_layers, dropout_rate=0.2).to(device)

            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=0.0005)

            best_val_loss, early_stop_counter, best_model_state = float('inf'), 0, None

            for epoch in range(epochs):
                model.train()
                for X_b, y_b in train_loader:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(X_b), y_b)
                    loss.backward()
                    optimizer.step()

                val_loss = evaluate_model(model, val_loader, criterion)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = copy.deepcopy(model.state_dict())
                    early_stop_counter = 0
                else:
                    early_stop_counter += 1
                if early_stop_counter >= patience:
                    break

            elapsed_time = time.time() - start_time
            print(f" -> 완료! Val MSE: {best_val_loss:.5f} ({elapsed_time:.1f}초)")

            # 소수점 손실 없이 원본 기록
            results.append({
                'Model_Type': model_type,
                'Hidden': hidden_dim,
                'Layers': num_layers,
                'Model_Name': f"{model_type} (H:{hidden_dim}, L:{num_layers})",
                'Val_MSE': best_val_loss
            })

            if best_val_loss < best_overall_val_mse:
                best_overall_val_mse = best_val_loss
                best_overall_info = {'Model': model_type, 'Hidden': hidden_dim, 'Layers': num_layers,
                                     'Name': f"{model_type} (H:{hidden_dim}, L:{num_layers})"}
                best_overall_model_state = copy.deepcopy(best_model_state)

# [수정 반영] 원본 숫자 데이터로 먼저 정렬 후 포맷팅하여 정렬 오류 방지
results_df = pd.DataFrame(results)
print("\n=================== 전체 Grid Search 결과 ===================")
display_df = results_df.sort_values("Val_MSE").copy()
display_df["Val_MSE"] = display_df["Val_MSE"].map(lambda x: f"{x:.4f}")
print(display_df.to_string(index=False))

# =========================================================
# 4. 최종 선정 모델 Test Set 정밀 평가 (실제 온도 기준)
# =========================================================
print('\n=================== 최종 최적 모델 (Best Model) 확정 ===================')
print(
    f"선정 모델: {best_overall_info['Model']} | Hidden: {best_overall_info['Hidden']} | Layers: {best_overall_info['Layers']}")

best_model_class = VanillaRNN if best_overall_info['Model'] == 'RNN' else VanillaLSTM
final_model = best_model_class(hidden_dim=best_overall_info['Hidden'], num_layers=best_overall_info['Layers'],
                               dropout_rate=0.2).to(device)
final_model.load_state_dict(best_overall_model_state)
final_model.eval()

with torch.no_grad():
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    preds_norm = final_model(X_test_tensor).cpu().numpy()

# 역변환: 실제 온도(°C) 단위로 복원
y_test_real = y_test * ot_scale + ot_mean
preds_real = preds_norm * ot_scale + ot_mean

error = preds_real - y_test_real
test_mae_real = np.mean(np.abs(error))
test_mse_real = np.mean(error ** 2)

print(f"\n[최종 Test Set 평가 결과 (실제 온도 단위)]")
print(f" -> Test MAE (°C): {test_mae_real:.4f} (전체 시점 평균 오차)")
print(f" -> Test MSE (°C²): {test_mse_real:.4f}")

print("\n[예측 시점별 오차 분석]")
print("Horizon | 예측 시간 | MAE (°C) | MSE (°C²)")
mae_by_horizon = np.mean(np.abs(error), axis=0)
mse_by_horizon = np.mean(error ** 2, axis=0)
for h in range(error.shape[1]):
    forecast_minutes = (h + 1) * 15
    print(f"{h + 1:>7} | +{forecast_minutes:>3}분 | {mae_by_horizon[h]:.4f} | {mse_by_horizon[h]:.4f}")

# =========================================================
# 5. PPT 시각화 이미지 3종 자동 생성
# =========================================================
plt.style.use('dark_background')

# [1] Page 3: Grid Search 막대그래프
plt.figure(figsize=(10, 5), facecolor='#121212')
ax = plt.gca()
ax.set_facecolor('#121212')

results_df_sorted = results_df.sort_values('Val_MSE', ascending=False)
best_model_name = best_overall_info['Name']
colors = ['#ff1744' if name == best_model_name else '#00e5ff' for name in results_df_sorted['Model_Name']]

bars = plt.barh(results_df_sorted['Model_Name'], results_df_sorted['Val_MSE'], color=colors, edgecolor='#121212')
plt.title('Grid Search: Validation MSE Comparison', color='white', pad=15, fontweight='bold')
plt.xlabel('Validation MSE', color='white')

for bar, name in zip(bars, results_df_sorted['Model_Name']):
    plt.text(bar.get_width() + 0.0001, bar.get_y() + bar.get_height() / 2, f'{bar.get_width():.5f}',
             va='center', color='white', fontweight='bold' if name == best_model_name else 'normal')
plt.tight_layout()
plt.savefig('page3_val_grid_search.png', dpi=300, facecolor='#121212')
plt.close()

# [2] Page 4: Architecture Ablation Study 그래프 (동적 데이터 매칭)
selected_type = best_overall_info['Model']
selected_hidden = best_overall_info['Hidden']
selected_layers = best_overall_info['Layers']

baseline_row = results_df[(results_df['Model_Type'] == selected_type) & (results_df['Hidden'] == selected_hidden) & (
            results_df['Layers'] == selected_layers)].iloc[0]
alternative_layers = 1 if selected_layers == 2 else 2
depth_variant = results_df[(results_df['Model_Type'] == selected_type) & (results_df['Hidden'] == selected_hidden) & (
            results_df['Layers'] == alternative_layers)].iloc[0]
alternative_type = 'LSTM' if selected_type == 'RNN' else 'RNN'
cell_variant = results_df[(results_df['Model_Type'] == alternative_type) & (results_df['Hidden'] == selected_hidden) & (
            results_df['Layers'] == selected_layers)].iloc[0]

ablation_labels = [
    f"Selected {selected_type}\n(H:{selected_hidden}, L:{selected_layers})",
    f"{selected_type}\n(H:{selected_hidden}, L:{alternative_layers})",
    f"{alternative_type}\n(H:{selected_hidden}, L:{selected_layers})"
]
ablation_mse = [baseline_row['Val_MSE'], depth_variant['Val_MSE'], cell_variant['Val_MSE']]
ablation_colors = ['#ff1744', '#555555', '#555555']

plt.figure(figsize=(9, 5), facecolor='#121212')
ax = plt.gca()
ax.set_facecolor('#121212')
bars = plt.bar(ablation_labels, ablation_mse, color=ablation_colors, width=0.55)
plt.title('Architecture Ablation: Validation MSE', color='white', pad=15, fontweight='bold')
plt.ylabel('Validation MSE', color='white')
for bar in bars:
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f" {bar.get_height():.5f}", ha='center', va='bottom',
             color='white', fontweight='bold')
plt.tight_layout()
plt.savefig('page4_ablation_test.png', dpi=300, facecolor='#121212')
plt.close()

# [3] Page 5: 1-Step Ahead (+15min) 실제 온도 예측 시각화
plt.figure(figsize=(12, 5), facecolor='#121212')
ax = plt.gca()
ax.set_facecolor('#121212')
step_range = 200

plt.plot(y_test_real[:step_range, 0], label='Actual Temp (°C)', color='#00e5ff', linewidth=2)
plt.plot(preds_real[:step_range, 0], label='Predicted Temp (°C)', color='#ff1744', linewidth=1.8, linestyle='--')
plt.title(
    f"Final Model: {best_overall_info['Model']} (H:{best_overall_info['Hidden']}, L:{best_overall_info['Layers']}) - 1-Step Ahead (+15min) Prediction",
    color='white', fontsize=12, fontweight='bold', pad=15)
plt.xlabel('Time Steps (15-min intervals)', color='white')
plt.ylabel('Oil Temperature (°C)', color='white')
plt.grid(True, color='#333333', linestyle=':', alpha=0.6)
plt.legend(facecolor='#1e222a', edgecolor='#555555', labelcolor='white')
plt.tight_layout()
plt.savefig('page5_best_model_real_temp.png', dpi=300, facecolor='#121212')
plt.close()

print("\n[완전 성공] 코드 실행이 끝났습니다. PPT 3, 4, 5페이지용 이미지가 모두 저장되었습니다!")