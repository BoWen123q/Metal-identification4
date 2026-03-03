import os
import pandas as pd

def convert_dataset(data_dir, output_base_dir):
    """
    将单个新数据集转换为旧格式。
    :param data_dir: 新数据集所在的子文件夹路径
    :param output_base_dir: 统一输出的主文件夹路径
    """
    # 读取CSV文件
    train_df = pd.read_csv(os.path.join(data_dir, 'TRAIN.csv'), header=None)
    train_label_df = pd.read_csv(os.path.join(data_dir, 'TRAIN_label.csv'), header=None)
    test_df = pd.read_csv(os.path.join(data_dir, 'TEST.csv'), header=None)
    test_label_df = pd.read_csv(os.path.join(data_dir, 'TEST_label.csv'), header=None)

    # 行数一致性检查
    assert len(train_df) == len(train_label_df), "TRAIN and TRAIN_label have different numbers of rows"
    assert len(test_df) == len(test_label_df), "TEST and TEST_label have different numbers of rows"

    # 构建输出路径
    dataset_name = os.path.basename(data_dir)
    output_dataset_dir = os.path.join(output_base_dir, dataset_name)
    train_output_dir = os.path.join(output_dataset_dir, 'train')
    test_output_dir = os.path.join(output_dataset_dir, 'test')
    os.makedirs(train_output_dir, exist_ok=True)
    os.makedirs(test_output_dir, exist_ok=True)

    # 处理训练数据
    for idx, (data_row, label_row) in enumerate(zip(train_df.iterrows(), train_label_df.iterrows())):
        label = str(label_row[1][0])  # 假设标签文件只有一列
        label_folder = os.path.join(train_output_dir, label)
        os.makedirs(label_folder, exist_ok=True)
        file_path = os.path.join(label_folder, f"{idx}.csv")
        data_row[1].to_frame().T.to_csv(file_path, header=False, index=False)

    # 处理测试数据
    for idx, (data_row, label_row) in enumerate(zip(test_df.iterrows(), test_label_df.iterrows())):
        label = str(label_row[1][0])
        label_folder = os.path.join(test_output_dir, label)
        os.makedirs(label_folder, exist_ok=True)
        file_path = os.path.join(label_folder, f"{idx}.csv")
        data_row[1].to_frame().T.to_csv(file_path, header=False, index=False)

def batch_convert_datasets(base_dir, output_base_dir):
    """
    遍历总文件夹下的所有数据集并逐一转换。
    :param base_dir: 包含所有新数据集的主文件夹路径
    :param output_base_dir: 统一输出的主文件夹路径
    """
    for data_dir in os.listdir(base_dir):
        full_data_dir = os.path.join(base_dir, data_dir)
        if os.path.isdir(full_data_dir):
            convert_dataset(full_data_dir, output_base_dir)

# 示例调用
if __name__ == "__main__":
    base_dir = r"D:\数据\UCR传感器数据"  # 替换为你的新数据集总文件夹路径
    output_base_dir = r"D:\数据\新UCR传感器数据"       # 替换为你的输出路径
    batch_convert_datasets(base_dir, output_base_dir)