import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # 或者使用 'Agg'、'PDF'、'SVG' 等非交互式后端
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 加载CSV文件，假设数据从第一行开始，不包含列名
file_path = r'C:\Users\25228\Desktop\0.csv'  # 替换为你的CSV文件路径

# 使用pandas读取csv文件, header=None表示没有列标题
data = pd.read_csv(file_path, header=None)

# 假定时序数据在第一行, 并将其转换为numpy数组以便绘图
time_series_data = data.iloc[0].dropna().values  # 移除可能存在的NaN值并转换为numpy数组

# 创建时间轴，长度与时序数据相同
time_axis = np.arange(len(time_series_data))

# ... [前面的代码保持不变]

# 绘制时序数据波形
fig, ax = plt.subplots(figsize=(12, 6))

# 绘图
ax.plot(time_axis, time_series_data, color='red')

# 设置背景为白色
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# 关闭网格（如果你不需要网格线）
ax.grid(False)

# 在plt.show()之前调用savefig以保存图像
plt.savefig('C:/Users/25228/Desktop/waveform_white_background.png', dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())

plt.show()