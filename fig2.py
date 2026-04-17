import seaborn as sns
import matplotlib.pyplot as plt

# --- 第一步：定义精确的细节颜色 ---
male_blue = "#1f77b4"
female_orange = "#ff7f0e"

# 设置图表的总体风格和特定的细节参数
sns.set_theme(
    style="ticks",
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 4,
        "xtick.color": ".3",
        "ytick.color": ".3"
    }
)

# 第二步：加载数据并进行严格的清洗
titanic = sns.load_dataset("titanic")
df_plot = titanic.dropna(subset=['age', 'embark_town', 'class', 'sex']).copy()

# --- 核心修改：为每幅图单独定义 bw_adjust ---
# 你可以在这个字典里任意修改三个舱位的带宽参数
bw_dict = {
    "First": 0.44,  # 头等舱的平滑度
    "Second": 0.32,  # 二等舱的平滑度
    "Third": 0.37  # 三等舱的平滑度
}

# --- 第三步：使用手动子图 (Axes-level) 绘图 ---
# 创建 1 行 3 列的画布，共享 Y 轴，调整整体大小以匹配原 catplot 比例
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

classes = ["First", "Second", "Third"]

for i, cls in enumerate(classes):
    # 筛选当前舱位的数据
    data_subset = df_plot[df_plot['class'] == cls]

    # 在特定的子图 (ax=axes[i]) 上绘制小提琴图
    sns.violinplot(
        ax=axes[i],
        data=data_subset,
        x="age",
        y="embark_town",
        hue="sex",
        orient="h",
        order=["Southampton", "Cherbourg", "Queenstown"],
        hue_order=["male", "female"],
        palette=[male_blue, female_orange],
        inner="box",
        linewidth=1.5,
        dodge=True,
        # 传入该图专属的 bw_adjust
        bw_adjust=bw_dict[cls],
        gridsize=500,
        cut=0
    )

    # --- 第四步：细节微调，还原 catplot 的外观 ---
    # 设置子图标题
    axes[i].set_title(f"class = {cls}", fontsize=10)

    # 统一 X 轴刻度和标签
    axes[i].set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
    axes[i].set_xticklabels(["0", "10", "20", "30", "40", "50", "60", "70", "80"])

    # 只保留第一个子图的 Y 轴标签（embark_town）
    if i > 0:
        axes[i].set_ylabel("")

    # 处理图例：删除每个子图自带的图例，最后统一在最右侧添加一个
    if axes[i].get_legend() is not None:
        axes[i].get_legend().remove()

# --- 第四步：【核心修改】在最右侧完美放置图例 ---
# 1. 提取最后一个子图的图例元素
handles, labels = axes[2].get_legend_handles_labels()

# 2. 将图例附加到第三个子图 (axes[2]) 上
# loc="center left" 意味着图例的左边缘作为对齐锚点
# bbox_to_anchor=(1.05, 0.5) 意味着把图例放在 X=1.05 (子图右侧外部), Y=0.5 (垂直居中) 的位置
# frameon=False 取消图例的边框，与原图保持一致
axes[2].legend(handles, labels, title="sex", loc="center left", bbox_to_anchor=(1.05, 0.5), frameon=False)

# 3. 先使用紧凑布局避免子图重叠
plt.tight_layout()

# 4. 强行将整张画布的右侧边缘往左缩进 10%，给刚刚挂在外部的图例留出绝对的显示空间，防止被裁切
fig.subplots_adjust(right=0.9)


plt.savefig('fig2.png', dpi=300, bbox_inches='tight')
# 显示图表
plt.show()