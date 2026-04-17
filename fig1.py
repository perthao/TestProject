import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

# 数据准备
fig1_1 = np.array([48.84, 50.  , 50.14, 50.52, 50.58, 50.43, 50.43])
fig1_2 = np.array([53.3828, 54.8498, 56.0235, 57.4042, 57.853 , 58.3535, 57.525 ])
fig1_3 = np.array([49.85, 50.61, 50.84, 50.96, 51.06, 51.21, 51.52])

fig2_1 = np.array([ 1.  , 39.25, 46.07, 50.54, 50.58, 50.22, 50.08, 48.7 , 46.49, 4.21])
fig2_2 = np.array([ 0.5178,  7.525 , 34.622 , 37.2454, 53.3656, 56.0235, 56.8174, 57.7667, 57.387 , 45.1329])
fig2_3 = np.array([ 1.  , 40.82, 42.74, 50.29, 50.8 , 51.01, 50.73, 50.23, 48.45, 37.17])

fig3_1 = np.array([44.35, 47.73, 50.32, 51.7 , 51.93, 51.92, 51.56, 50.32])
fig3_2 = np.array([38.9196, 41.3359, 51.7087, 55.5747, 56.8174, 55.989 , 56.4895, 55.9544])
fig3_3 = np.array([44.38, 48.42, 50.96, 51.36, 51.47, 51.35, 50.86, 50.36])

# 创建 1行3列 的子图
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# ---------- Subplot 1 (a) ----------
x1_labels = [r'$l :1k$', '2k', '3k', '5k', '8k', '10k', '12k']
x1 = np.arange(len(x1_labels))

axes[0].plot(x1, fig1_1, 'bo-', label='1xx')
axes[0].plot(x1, fig1_2, 'gD-', label='2xx')
axes[0].plot(x1, fig1_3, 'r^-', label='3xx')

axes[0].set_xticks(x1)
axes[0].set_xticklabels(x1_labels)
axes[0].set_ylabel('Avg. Acc. at last phase(%)', fontsize=12)
axes[0].set_xlabel('(a) xx Effect of GKE parameter', fontsize=12)
axes[0].grid(True)
axes[0].legend(loc='center right', frameon=False)

# ---------- Subplot 2 (b) ----------
x2_labels = [r'$\beta: 0.1$', '1', '2', '5', '8', '10', '12', '15', '20', '100']
x2 = np.arange(len(x2_labels))

axes[1].plot(x2, fig2_1, 'bo-', label='1xx')
axes[1].plot(x2, fig2_2, 'gD-', label='2xx')
axes[1].plot(x2, fig2_3, 'r^-', label='3xx')

axes[1].set_xticks(x2)
axes[1].set_xticklabels(x2_labels)
axes[1].set_xlabel('(b) xx Effect of width parameter', fontsize=12)
axes[1].grid(True)
axes[1].legend(loc='center right', frameon=False)

# ---------- Subplot 3 (c) ----------
x3_labels = [r'$C=1$', '50', '100', '150', '200', '250', '300', '350']
x3 = np.arange(len(x3_labels))

axes[2].plot(x3, fig3_1, 'bo-', label='1xx')
axes[2].plot(x3, fig3_2, 'gD-', label='2xx')
axes[2].plot(x3, fig3_3, 'r^-', label='3xx')

axes[2].set_xticks(x3)
axes[2].set_xticklabels(x3_labels)
axes[2].set_xlabel('(c) xx Effect of AFC parameter', fontsize=12)
axes[2].grid(True)

# 限制 Y 轴范围并设置刻度间距为 5
axes[2].yaxis.set_major_locator(MultipleLocator(5))
axes[2].set_ylim(38, 62)

# 【核心修改区】精确控制图例位置
# bbox_to_anchor=(X, Y)：X=0.98 表示靠近右边缘，Y=0.42 表示在 Y 轴大约 40% 的高度（完美落在 45 和 50 之间）
axes[2].legend(loc='center right', bbox_to_anchor=(0.98, 0.22), frameon=False)

# 还原第三个图 X 轴上方的绿色小字辅助刻度
green_labels = ['2', '5', '8', '10', '12', '15', '20']
for i, txt in enumerate(green_labels):
    axes[2].text(x3[i+1], 38, txt, color='green', ha='center', va='bottom', fontsize=9)

# 整体布局调整
plt.tight_layout()

# 保存并显示
plt.savefig('fig1.png', dpi=300, bbox_inches='tight')
plt.show()