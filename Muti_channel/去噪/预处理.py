import os
import numpy as np
import pandas as pd
import argparse
from sklearn.model_selection import train_test_split
import torch
import glob

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=str, default=r'D:\数据\FD', help='数据根目录')
parser.add_argument('--dataset', type=str, default=r'D:\数据\run_FD_test', help='数据集名称')
parser.add_argument('--seed', type=int, default=42, help='随机种子')
args = parser.parse_args()

# 设置输出目录
output_dir = os.path.join(args.root, args.dataset)
os.makedirs(output_dir, exist_ok=True)

# 定义数据版本
data_versions = ['original', 'loess', 'median', 'gaussian']

# 加载训练和测试数据
def load_data_from_folder(base_path, data_version):
    all_data = []
    all_labels = []
    label_counts = {}  # 用于统计每个标签的数据个数

    # 获取所有标签文件夹
    label_folders = [f for f in os.listdir(os.path.join(base_path, data_version))
                     if os.path.isdir(os.path.join(base_path, data_version, f))]

    # 为每个标签创建数字映射
    label_to_idx = {label: idx for idx, label in enumerate(sorted(label_folders))}

    # 遍历每个标签文件夹
    for label in label_folders:
        label_path = os.path.join(base_path, data_version, label)
        csv_files = glob.glob(os.path.join(label_path, "*.csv"))

        label_counts[label] = 0  # 初始化该标签的数据计数

        for csv_file in csv_files:
            # 读取CSV文件（单列无表头）
            try:
                data = pd.read_csv(csv_file, header=None).values.flatten()
                # 确保数据长度为1024
                if len(data) == 1024:
                    all_data.append(data)
                    all_labels.append(label_to_idx[label])
                    label_counts[label] += 1  # 增加该标签的数据计数
                else:
                    print(f"警告: 文件 {csv_file} 数据长度不是1024，已跳过")
            except Exception as e:
                print(f"读取文件 {csv_file} 时出错: {e}")

    return np.array(all_data), np.array(all_labels), label_to_idx, label_counts

# 加载所有版本的训练数据
train_data = {}
train_labels = None
label_mapping = None
train_label_counts = {}  # 用于存储训练集每个标签的数据个数

for version in data_versions:
    data, labels, label_map, label_counts = load_data_from_folder(os.path.join(args.root, 'train'), version)
    train_data[version] = data

    if train_labels is None:
        train_labels = labels
        label_mapping = label_map
        train_label_counts = label_counts  # 初始化训练集标签计数

    # 加载所有版本的测试数据
test_data = {}
test_labels = None
test_label_counts = {}  # 用于存储测试集每个标签的数据个数

for version in data_versions:
    data, labels, _, label_counts = load_data_from_folder(os.path.join(args.root, 'test'), version)
    test_data[version] = data

    if test_labels is None:
        test_labels = labels
        test_label_counts = label_counts  # 初始化测试集标签计数

# 保存标签映射
with open(os.path.join(output_dir, "label_mapping.txt"), "w") as f:
    for label, idx in label_mapping.items():
        f.write(f"{label},{idx}\n")

# 重塑数据为[samples, 1, 1024]格式
for version in data_versions:
    train_data[version] = train_data[version].reshape(-1, 1, 1024)
    test_data[version] = test_data[version].reshape(-1, 1, 1024)

# 保存训练数据
train_dict = {
    'original': train_data['original'],
    'loess': train_data['loess'],
    'median': train_data['median'],
    'gaussian': train_data['gaussian'],
    'labels': train_labels
}
np.savez(os.path.join(output_dir, "train_data.npz"), **train_dict)

# 保存测试数据
test_dict = {
    'original': test_data['original'],
    'loess': test_data['loess'],
    'median': test_data['median'],
    'gaussian': test_data['gaussian'],
    'labels': test_labels
}
np.savez(os.path.join(output_dir, "test_data.npz"), **test_dict)

# 打印每个标签的数据个数
print("训练集每个标签的数据个数：")
for label, count in train_label_counts.items():
    print(f"标签 {label}: {count} 个数据")

print("测试集每个标签的数据个数：")
for label, count in test_label_counts.items():
    print(f"标签 {label}: {count} 个数据")

print(f"数据预处理完成。")
print(f"训练集大小: {len(train_labels)}, 测试集大小: {len(test_labels)}")
print(f"标签映射: {label_mapping}")