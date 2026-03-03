import matplotlib
matplotlib.use('TkAgg')  # 设置使用的后端

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 加载CSV文件，假设数据从第一行开始，不包含列名
file_path = r'C:\Users\25228\Desktop\sxd.csv'  # 替换为你的CSV文件路径

# 使用pandas读取csv文件, header=None表示没有列标题
data = pd.read_csv(file_path, header=None)

# 假定时序数据在第一行, 并将其转换为numpy数组以便绘图
time_series_data = data.iloc[0].dropna().values  # 移除可能存在的NaN值并转换为numpy数组

# 创建时间轴，长度与时序数据相同
time_axis = np.arange(len(time_series_data))

# 绘制时序数据波形
plt.figure(figsize=(10, 6))
plt.plot(time_axis, time_series_data)
# plt.xlabel('Time')
# plt.ylabel('Value')
# plt.title('Waveform of Time Series Data')
plt.legend()
plt.grid(True)
plt.show()