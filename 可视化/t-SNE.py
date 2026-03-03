import torch
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('TkAgg')  # 设置使用的后端
import matplotlib.pyplot as plt
import seaborn as sns

# 加载.pt文件中的特征和标签
features = torch.load(r'C:\Users\25228\Desktop\shiyan\JV60TR.pt').numpy()  # 假设是numpy数组
labels = torch.load(r'C:\Users\25228\Desktop\shiyan\JV60LA.pt').numpy()

# 应用 t-SNE
tsne = TSNE(n_components=2, random_state=42)
features_2d = tsne.fit_transform(features)

# 创建 DataFrame
df = pd.DataFrame({
    'tsne_1': features_2d[:, 0],
    'tsne_2': features_2d[:, 1],
    'label': labels
})

# 设置样式：纯白背景，无网格线
sns.set_style("white")
plt.figure(figsize=(10, 8))

# 绘制散点图，调整参数
scatter = sns.scatterplot(
    x='tsne_1',
    y='tsne_2',
    hue='label',           # 使用类别作为颜色映射
    palette='bright',      # 更鲜艳的颜色映射
    data=df,
    s=50,                  # 更大的点
    alpha=0.8,
    legend=None            # 不显示图例
)

# 移除标题和坐标轴标签
plt.title('')
plt.xlabel('')
plt.ylabel('')

# 保存图像到本地（路径可自定义）
save_path = r"C:\Users\25228\Desktop\shiyan\tSNE_category_result_no_legend.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')

# 显示图像（可选）
plt.show()