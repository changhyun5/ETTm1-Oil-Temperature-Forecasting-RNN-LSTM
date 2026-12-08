import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 다크 테마 설정
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), facecolor='#121212')

for ax in axes:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

# ==========================================================
# [좌측 패널] RNN Cell
# ==========================================================
ax1 = axes[0]
ax1.set_title(
    'RNN Cell',
    color='white', fontsize=18, fontweight='bold', pad=20
)

# RNN 메인 블록
rect1 = patches.FancyBboxPatch(
    (2, 2), 6, 6,
    boxstyle="round,pad=0.3",
    ec='#555555', fc='#1e222a', lw=2
)
ax1.add_patch(rect1)

# Tanh 활성화 함수 박스
tanh = patches.FancyBboxPatch(
    (4, 4.5), 2, 1.5,
    boxstyle="round,pad=0.1,rounding_size=0.2",
    ec="none", fc='#ff1744', zorder=3
)
ax1.add_patch(tanh)
ax1.text(5, 5.25, 'tanh', color='white', ha='center', va='center', fontsize=16, fontweight='bold')

# 입력, 출력 화살표 및 텍스트
ax1.annotate(
    '', xy=(5, 4.5), xytext=(5, 0.5),
    arrowprops=dict(arrowstyle="->", color='white', lw=2)
)
ax1.text(5, 0, '$x_t$ (Current Input)', color='white', ha='center', fontsize=14)

ax1.annotate(
    '', xy=(4, 5.25), xytext=(0.5, 5.25),
    arrowprops=dict(arrowstyle="->", color='white', lw=2)
)
ax1.text(0.5, 5.8, '$h_{t-1}$\n(Prev Hidden)', color='white', ha='center', va='center', fontsize=14)

ax1.annotate(
    '', xy=(5, 9.5), xytext=(5, 6),
    arrowprops=dict(arrowstyle="->", color='white', lw=2)
)
ax1.text(5, 10, '$h_t$ (Output)', color='white', ha='center', fontsize=14)

ax1.annotate(
    '', xy=(9.5, 5.25), xytext=(6, 5.25),
    arrowprops=dict(arrowstyle="->", color='white', lw=2)
)
ax1.text(9.5, 5.8, '$h_t$\n(Next Hidden)', color='white', ha='center', va='center', fontsize=14)


# ==========================================================
# [우측 패널] LSTM Cell
# ==========================================================
ax2 = axes[1]
ax2.set_title(
    'LSTM Cell',
    color='white', fontsize=18, fontweight='bold', pad=20
)

# LSTM 메인 블록
rect2 = patches.FancyBboxPatch(
    (1, 1.5), 8, 7,
    boxstyle="round,pad=0.3",
    ec='#555555', fc='#1e222a', lw=2
)
ax2.add_patch(rect2)

# 장기 기억 (Cell State) 라인 - 하늘색 강조
ax2.annotate(
    '', xy=(9.5, 7.5), xytext=(0.5, 7.5),
    arrowprops=dict(arrowstyle="->", color='#00e5ff', lw=3)
)
ax2.text(0, 7.5, '$C_{t-1}$', color='#00e5ff', ha='center', va='center', fontsize=16, fontweight='bold')
ax2.text(10.2, 7.5, '$C_t$', color='#00e5ff', ha='center', va='center', fontsize=16, fontweight='bold')

# 단기 기억 (Hidden State) 및 입력 라인
ax2.text(5, -0.2, '$x_t$', color='white', ha='center', fontsize=16)
ax2.text(-0.2, 2.5, '$h_{t-1}$', color='white', ha='center', va='center', fontsize=16)
ax2.plot([0.5, 8.5], [2.5, 2.5], color='white', lw=2)
ax2.plot([5, 5], [0.5, 2.5], color='white', lw=2)

# 게이트(Gate) 그리기 함수
def draw_gate(x, y, label, color='#ff1744'):
    box = patches.FancyBboxPatch(
        (x-0.6, y-0.6), 1.2, 1.2,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        ec="none", fc=color, zorder=3
    )
    ax2.add_patch(box)
    ax2.text(x, y, label, color='white', ha='center', va='center', fontsize=11, fontweight='bold')

# 3가지 주요 게이트 및 Candidate
draw_gate(2.5, 4.2, r'$\sigma$' + '\nForget')
draw_gate(4.5, 4.2, r'$\sigma$' + '\nInput')
draw_gate(6.5, 4.2, 'tanh\nCand')
draw_gate(8.5, 4.2, r'$\sigma$' + '\nOutput')

# 아래 라인에서 게이트로 올라가는 선
for gx in [2.5, 4.5, 6.5, 8.5]:
    ax2.annotate(
        '', xy=(gx, 3.6), xytext=(gx, 2.5),
        arrowprops=dict(arrowstyle="->", color='white', lw=1.5)
    )

# 연산 노드(동그라미) 그리기 함수
def draw_op(x, y, symbol):
    circle = patches.Circle((x, y), 0.25, color='#333333', ec='white', zorder=3)
    ax2.add_patch(circle)
    ax2.text(x, y, symbol, color='white', ha='center', va='center', fontsize=14, fontweight='bold')

# Cell State 연산
draw_op(2.5, 7.5, '×')
draw_op(5.5, 7.5, '+')
draw_op(5.5, 6.0, '×')

# 게이트 -> 연산 연결선
ax2.annotate(
    '', xy=(2.5, 7.25), xytext=(2.5, 4.8),
    arrowprops=dict(arrowstyle="->", color='white', lw=1.5)
)
ax2.plot([4.5, 4.5, 5.25], [4.8, 6.0, 6.0], color='white', lw=1.5)
ax2.plot([6.5, 6.5, 5.75], [4.8, 6.0, 6.0], color='white', lw=1.5)
ax2.annotate(
    '', xy=(5.25, 6.0), xytext=(4.5, 6.0),
    arrowprops=dict(arrowstyle="->", color='white', lw=1.5)
)
ax2.annotate(
    '', xy=(5.75, 6.0), xytext=(6.5, 6.0),
    arrowprops=dict(arrowstyle="->", color='white', lw=1.5)
)
ax2.annotate(
    '', xy=(5.5, 7.25), xytext=(5.5, 6.25),
    arrowprops=dict(arrowstyle="->", color='white', lw=1.5)
)

# Output 연산
draw_op(8.5, 6.0, '×')
draw_gate(7.5, 6.0, 'tanh', color='#00e5ff')
ax2.annotate(
    '', xy=(7.5, 6.6), xytext=(7.5, 7.5),
    arrowprops=dict(arrowstyle="<-", color='white', lw=1.5)
)
ax2.annotate(
    '', xy=(8.25, 6.0), xytext=(7.8, 6.0),
    arrowprops=dict(arrowstyle="->", color='white', lw=1.5)
)
ax2.annotate(
    '', xy=(8.5, 5.75), xytext=(8.5, 4.8),
    arrowprops=dict(arrowstyle="->", color='white', lw=1.5)
)

# 최종 Output (h_t) 연결선
ax2.annotate(
    '', xy=(9.8, 6.0), xytext=(8.75, 6.0),
    arrowprops=dict(arrowstyle="->", color='white', lw=2)
)
ax2.text(10.2, 6.0, '$h_t$', color='white', ha='center', va='center', fontsize=16)
ax2.annotate(
    '', xy=(8.5, 9.5), xytext=(8.5, 6.25),
    arrowprops=dict(arrowstyle="->", color='white', lw=2)
)
ax2.text(8.5, 10, '$h_t$', color='white', ha='center', va='center', fontsize=16)

plt.tight_layout()
plt.savefig('page2_architecture_comparison.png', dpi=300, facecolor='#121212')
plt.close()