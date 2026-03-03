import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import glob
import argparse
from pathlib import Path

# 支持的预处理方法（不包括 pca/ica）
data_versions = ['original', 'loess', 'median', 'gaussian', 'kalman', 'wavelet']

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
            # 读取CSV文件
            try:
                data = pd.read_csv(csv_file, header=None).values.flatten()  # 自动展平为一维数组

                # 检查是否为空或非数值
                if len(data) == 0:
                    print(f"警告: 文件 {csv_file} 数据为空，已跳过")
                    continue

                all_data.append(data)
                all_labels.append(label_to_idx[label])
                label_counts[label] += 1  # 增加该标签的数据计数

            except Exception as e:
                print(f"读取文件 {csv_file} 时出错: {e}")

    return all_data, np.array(all_labels), label_to_idx, label_counts


def process_dataset(dataset_name, base_input_dir, output_root):
    print(f"\n🚀 正在处理数据集: {dataset_name}")
    base_path = os.path.join(base_input_dir, dataset_name)
    output_dir = os.path.join(output_root, dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    train_data = {}
    train_labels = None
    label_mapping = None
    train_label_counts = {}

    # 加载所有版本的训练数据
    for version in data_versions:
        data_list, labels, label_map, label_counts = load_data_from_folder(os.path.join(base_path, 'train'), version)
        train_data[version] = data_list  # list of arrays (each with different length)

        if train_labels is None:
            train_labels = labels
            label_mapping = label_map
            train_label_counts = label_counts

    # 只加载测试集中 original 版本
    test_data = {}
    test_labels = None
    test_label_counts = {}

    version = 'original'
    data_list, labels, _, label_counts = load_data_from_folder(os.path.join(base_path, 'test'), version)
    test_data[version] = data_list

    if test_labels is None:
        test_labels = labels
        test_label_counts = label_counts

    # 保存标签映射
    with open(os.path.join(output_dir, "label_mapping.txt"), "w") as f:
        for label, idx in label_mapping.items():
            f.write(f"{label},{idx}\n")

    # ✅ 不再 reshape，直接保存原始 list of arrays
    # 使用 np.savez_compressed 保存 list 类型数据
    def save_dict(npz_path, data_dict):
        np.savez_compressed(npz_path, **{
            k: v if not isinstance(v, list) else np.array(v, dtype=object)
            for k, v in data_dict.items()
        })

    # 动态构建 train_dict 和 test_dict
    train_dict = {version: train_data[version] for version in data_versions}
    train_dict['labels'] = train_labels
    save_dict(os.path.join(output_dir, "train_data.npz"), train_dict)

    test_dict = {version: test_data[version] for version in ['original']}  # 测试只保留 original
    test_dict['labels'] = test_labels
    save_dict(os.path.join(output_dir, "test_data.npz"), test_dict)

    # 打印每个标签的数据个数
    print("训练集每个标签的数据个数：")
    for label, count in train_label_counts.items():
        print(f"标签 {label}: {count} 个数据")

    print("测试集每个标签的数据个数：")
    for label, count in test_label_counts.items():
        print(f"标签 {label}: {count} 个数据")

    print(f"✅ 数据预处理完成。")
    print(f"训练集大小: {len(train_labels)}, 测试集大小: {len(test_labels)}")
    print(f"标签映射: {label_mapping}")

    # 加载并打印 train_data.npz 内容
    train_loaded = np.load(os.path.join(output_dir, "train_data.npz"), allow_pickle=True)
    print("train_data.npz 包含的键：", train_loaded.files)

    # 加载并打印 test_data.npz 内容
    test_loaded = np.load(os.path.join(output_dir, "test_data.npz"), allow_pickle=True)
    print("test_data.npz 包含的键：", test_loaded.files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default=r'D:\数据\新UCR传感器数据_run', help='原始数据根目录')
    parser.add_argument('--output_root', type=str, default=r'D:\数据\新UCR传感器数据_S', help='输出根目录')
    args = parser.parse_args()

    # 获取所有子文件夹作为数据集
    datasets = [d for d in os.listdir(args.root)
                if os.path.isdir(os.path.join(args.root, d))]

    print(f"🔍 发现以下数据集：{datasets}")

    for dataset in datasets:
        try:
            process_dataset(dataset, args.root, args.output_root)
        except Exception as e:
            print(f"❌ 处理数据集 {dataset} 出错：{e}")
            continue

    print("🎉 所有数据集处理完成！")