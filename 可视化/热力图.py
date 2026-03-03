import os
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # 使用 'Agg' 后端避免显示图形，仅用于保存
import matplotlib.pyplot as plt

# 假设这是你的准确度数据
accuracy_data = np.array([
    [0.778, 0.789, 0.812, 0.795, 0.803],
    [0.781, 0.794, 0.823, 0.807, 0.816],
    [0.773, 0.785, 0.809, 0.798, 0.804],
    [0.769, 0.782, 0.797, 0.805, 0.812],
    [0.775, 0.788, 0.799, 0.803, 0.811]
])

param1_labels = ['0.05', '0.1', '0.15', '0.2', '0.25']
param2_labels = ['0.1', '0.3', '0.5', '0.7', '0.9']



# 数据与之前相同...

save_path = os.path.join(r"C:\Users\25228\Desktop\shiyan\热力图", "FaultDiagnosis.png")

# 设置字体大小和加粗
title_font = {'fontsize': 16, 'fontweight':'bold'}
label_font = {'fontsize': 14, 'fontweight':'bold'}

# 创建并保存图像
plt.figure(figsize=(10, 8))
sns.heatmap(accuracy_data, annot=True, fmt=".3f", cmap='YlGnBu',
            xticklabels=param2_labels, yticklabels=param1_labels)
plt.title('FaultDiagnosis', fontdict=title_font)
plt.ylabel('AR and CL Balance γ', fontdict=label_font)
plt.xlabel('Lambda: Instance and Temporal Loss Balance λ', fontdict=label_font)

# 保存图像
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Accuracy heatmap saved to: {save_path}")

# 不调用 plt.show() 因为我们使用的是非交互式后端

