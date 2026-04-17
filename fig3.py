# Data for fig3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # 导入 seaborn 绘制热力图

# Load Dataset
df = pd.read_csv("https://github.com/selva86/datasets/raw/master/mtcars.csv")

# 1. 过滤出数值型列进行相关性计算 (兼容新版 Pandas 避免报错)
df_numeric = df.select_dtypes(include=['float64', 'int64'])
corr = df_numeric.corr()

# 2. 设置画布大小与分辨率
plt.figure(figsize=(12, 10), dpi=80)

# 3. 绘制热力图
# cmap='RdYlGn': 准确复刻 原图的 红-黄-绿 配色
# center=0: 确保 0 值对应的颜色正好是中间的浅黄色
# annot=True: 开启数据标注
# fmt='.2g': 控制有效数字显示，完美复刻原图中 1, -0.86, 0.091 这种长短不一的精度格式
sns.heatmap(corr,
            xticklabels=corr.columns,
            yticklabels=corr.columns,
            cmap='RdYlGn',
            center=0,
            annot=True,
            fmt='.2g',
            annot_kws={'size': 10},  # 标注字体大小
            cbar_kws={'shrink': 0.95}) # 微调右侧颜色条的高度比例

# 4. 标题与坐标轴装饰
plt.title('Correlogram of mtcars', fontsize=22, alpha=0.8) # 字体大小与略微偏灰的颜色
plt.xticks(fontsize=12, alpha=0.8)
plt.yticks(fontsize=12, alpha=0.8)

# 确保标签不被截断
plt.tight_layout()


plt.savefig('fig3.png', dpi=300, bbox_inches='tight')
# 显示图像
plt.show()