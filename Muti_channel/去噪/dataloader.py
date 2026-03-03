# dataloader/custom_dataloader.py
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

class CustomDataset(Dataset):
    def __init__(self, data_dict, configs, labels=None):
        """
        :param data_dict: {'original': [...], ...}
        :param configs: 配置对象，包含 input_channels 等参数
        :param labels: 分类标签
        """
        self.configs = configs
        self.keys = list(data_dict.keys())

        # 假设每个样本都是 numpy array，shape: (C, L)
        self.data = {
            key: [torch.tensor(x[:configs.input_channels], dtype=torch.float32) for x in data_dict[key]]
            for key in self.keys
        }

        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self):
        return len(self.data[self.keys[0]])

    def __getitem__(self, index):
        sample = {key: self.data[key][index] for key in self.keys}
        label = self.labels[index] if self.labels is not None else -1
        return sample, label


def custom_collate_fn(batch):
    keys = batch[0][0].keys()
    samples = {key: torch.stack([item[0][key] for item in batch]) for key in keys}
    labels = torch.tensor([item[1] for item in batch])
    return samples, labels

def data_generator(data_path, configs, training_mode):
    try:
        train_data = np.load(os.path.join(data_path, "train_data.npz"), allow_pickle=True)
        test_data = np.load(os.path.join(data_path, "test_data.npz"), allow_pickle=True)

        print(f"成功加载训练数据，形状: {train_data['original'].shape}")
        print(f"成功加载测试数据，形状: {test_data['original'].shape}")

        # ==== 显式指定只使用 'original' ====
        data_versions = ['original']

        # ==== 将 object array 转换为 regular numpy arrays ====
        def to_regular_array(arr):
            """如果 arr 是 object 类型，则尝试转换为标准 ndarray"""
            if arr.dtype == object:
                return np.stack([np.array(sub) for sub in arr])
            return arr

        train_original = to_regular_array(train_data['original'])
        test_original = to_regular_array(test_data['original'])

        # ==== 构建 Dataset ====
        train_dataset = CustomDataset(
            {'original': train_original},
            configs,
            train_data['labels'] if 'labels' in train_data else None
        )

        test_dataset = CustomDataset(
            {'original': test_original},
            configs,
            test_data['labels'] if 'labels' in test_data else None
        )

        # ==== 创建 DataLoader ====
        train_loader = DataLoader(
            train_dataset,
            batch_size=configs.batch_size,
            shuffle=True,
            drop_last=configs.drop_last if hasattr(configs, 'drop_last') else True,
            num_workers=0,
            collate_fn=custom_collate_fn  # 推荐加上自定义 collate_fn
        )

        val_loader = None  # 暂无验证集

        test_loader = DataLoader(
            test_dataset,
            batch_size=configs.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=custom_collate_fn
        )

        return train_loader, val_loader, test_loader

    except Exception as e:
        print(f"加载数据时出错: {e}")
        raise e