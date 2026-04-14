import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

# --- 1. 全局样式设置 (学术论文风格) ---
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 300
})

# 创建输出目录
os.makedirs("paper_plots", exist_ok=True)

# --- 2. 实验数据 ---
models = ['Baseline\n(Vanilla SFT)', 'Ablation\n(w/o Div Loss)', 'Ours\n(Param RAG)']
hr_10 = [0.1747, 0.1875, 0.1933]
ndcg_10 = [0.1228, 0.1319, 0.1370]
ild_10 = [0.1939, 0.1971, 0.1973]

x = np.arange(len(models))
width = 0.35

# ==========================================
# 图表 1: 准确率与排序质量 (Grouped Bar Chart)
# ==========================================
fig, ax = plt.subplots(figsize=(7, 5))

rects1 = ax.bar(x - width/2, hr_10, width, label='HR@10', color='#4C72B0', edgecolor='black')
rects2 = ax.bar(x + width/2, ndcg_10, width, label='NDCG@10', color='#DD8452', edgecolor='black')

ax.set_ylabel('Metric Score')
ax.set_title('Accuracy & Ranking Quality Comparison')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(loc='upper left')

# 在柱子上添加数值标签
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig("paper_plots/fig_accuracy_metrics.pdf")
plt.savefig("paper_plots/fig_accuracy_metrics.png")
plt.close()

# ==========================================
# 图表 2: 准确率-多样性 Trade-off (Scatter Plot)
# ==========================================
fig, ax = plt.subplots(figsize=(6, 5))

colors = ['#55A868', '#C44E52', '#8172B3']
markers = ['o', 's', '*']

for i in range(len(models)):
    ax.scatter(ild_10[i], hr_10[i], color=colors[i], marker=markers[i], s=200, label=models[i], edgecolor='black')
    # 添加略微偏移的文本标注
    ax.text(ild_10[i] + 0.0001, hr_10[i] - 0.0005, models[i].replace('\n', ' '), fontsize=10)

# 绘制虚线箭头指示"理想区域" (右上角：高准确率，高多样性)
ax.annotate('Better Performance\n(Win-Win Zone)', xy=(0.1975, 0.1940), xytext=(0.1945, 0.1800),
            arrowprops=dict(facecolor='gray', shrink=0.05, width=2, headwidth=8),
            fontsize=11, color='gray', ha='center')

ax.set_xlabel('Diversity (ILD@10)')
ax.set_ylabel('Accuracy (HR@10)')
ax.set_title('Accuracy vs. Diversity Trade-off')
ax.grid(True, linestyle='--', alpha=0.7)

# 调整坐标轴范围以留出展示空间
ax.set_xlim(min(ild_10) - 0.0005, max(ild_10) + 0.001)
ax.set_ylim(min(hr_10) - 0.002, max(hr_10) + 0.002)

plt.tight_layout()
plt.savefig("paper_plots/fig_tradeoff_scatter.pdf")
plt.savefig("paper_plots/fig_tradeoff_scatter.png")
plt.close()

print("✅ 图表绘制完成！请在 paper_plots/ 目录下查看 .png 和 .pdf 文件。")
