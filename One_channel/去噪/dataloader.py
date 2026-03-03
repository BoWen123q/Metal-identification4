# dataloader/custom_dataloader.py
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

class CustomDataset(Dataset):
    def __init__(self, data_dict, labels=None):
        """
        :param data_dict: 包含多个数据版本的字典，如：
                          {'original': ..., 'loess': ..., ...}
        :param labels: 标签
        """
        # 提取数据并转换为 Python list 形式（防止 object array）
        self.raw_data = {}
        for key, val in data_dict.items():
            if isinstance(val, np.ndarray) and val.dtype == object:
                # 如果是 object array，转成普通 list
                self.raw_data[key] = [torch.tensor(x, dtype=torch.float32).unsqueeze(0) for x in val.tolist()]
            else:
                # 否则按正常方式处理，并增加一个 channel 维度 (1, L)
                self.raw_data[key] = [torch.tensor(x, dtype=torch.float32).unsqueeze(0) for x in val]

        self.keys = list(self.raw_data.keys())

        # 计算每个数据版本的均值（对每个样本分别计算）
        self.means = {}
        for key in self.keys:
            # 注意：这里我们只做样本内部归一化（零均值），不跨样本
            self.means[key] = [x.mean() for x in self.raw_data[key]]

            # 对每个样本减去自己的均值
            self.raw_data[key] = [x - m for x, m in zip(self.raw_data[key], self.means[key])]

        if labels is not None:
            self.labels = torch.tensor(labels, dtype=torch.long)
        else:
            self.labels = torch.zeros(len(next(iter(data_dict.values()))), dtype=torch.long)

        self.len = len(self.labels)

    def __getitem__(self, index):
        sample = {key: self.raw_data[key][index] for key in self.keys}  # shape: [1, L]
        label = self.labels[index]
        return sample, label

    def __len__(self):
        return self.len

def data_generator(data_path, configs, training_mode):
    try:
        train_data = np.load(os.path.join(data_path, "train_data.npz"), allow_pickle=True)
        test_data = np.load(os.path.join(data_path, "test_data.npz"), allow_pickle=True)

        print(f"成功加载训练数据，形状: {train_data['original'].shape}")
        print(f"成功加载测试数据，形状: {test_data['original'].shape}")

        # ==== 修改点：显式指定只使用 'original' ====
        data_versions = ['original']

        # 构建训练和测试数据集
        train_dataset = CustomDataset(
            {ver: train_data[ver] for ver in data_versions if ver in train_data},
            train_data['labels'] if 'labels' in train_data else None
        )

        test_dataset = CustomDataset(
            {ver: test_data[ver] for ver in data_versions if ver in test_data},
            test_data['labels'] if 'labels' in test_data else None
        )

        # 创建 DataLoader（保持不变）
        train_loader = DataLoader(
            train_dataset,
            batch_size=configs.batch_size,
            shuffle=True,
            drop_last=configs.drop_last if hasattr(configs, 'drop_last') else True,
            num_workers=0
        )

        val_loader = None  # 暂无验证集

        test_loader = DataLoader(
            test_dataset,
            batch_size=configs.batch_size,
            shuffle=False,
            num_workers=0
        )

        return train_loader, val_loader, test_loader

    except Exception as e:
        print(f"加载数据时出错: {e}")
        raise e