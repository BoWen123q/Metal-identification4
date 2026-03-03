# models/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class base_Model(nn.Module):
    def __init__(self,configs, input_size=1024):
        super(base_Model, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(configs.input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool1d(output_size=1)
        # self.logits = nn.Linear(128, 3)
        self.logits = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            # nn.Dropout(p=0.5, inplace=False),
            nn.Linear(256, 256, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(256, configs.num_classes)
        )

    def forward(self, x):
        # print(x.shape)
        x = self.features(x)
        x = self.avgpool(x)
        x_flat = x.view(x.size(0), -1)  # [batch_size, 128]
        logits = self.logits(x_flat)
        return logits,x_flat

class TC(nn.Module):
    def __init__(self, configs, device):
        super(TC, self).__init__()
        self.device = device
        self.hidden_dim = configs.TC.hidden_dim
        self.timestep = configs.TC.timesteps
        self.temp = configs.TC.temp

        # 添加一个适配层
        self.adapter = nn.Linear(128, configs.final_out_channels)

        self.network = nn.Sequential(
            nn.Linear(configs.final_out_channels, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim)
        )

    def forward(self, z_i, z_j, epoch=None):
        batch_size = z_i.shape[0]
        z_i = z_i.reshape(-1, z_i.shape[-1])
        z_j = z_j.reshape(-1, z_j.shape[-1])

        # 使用适配层
        z_i = self.adapter(z_i)
        z_j = self.adapter(z_j)

        h_i = self.network(z_i)
        h_j = self.network(z_j)

        # L2归一化
        h_i = F.normalize(h_i, dim=1)
        h_j = F.normalize(h_j, dim=1)

        # 计算相似度矩阵
        sim_matrix = torch.exp(torch.mm(h_i, h_j.t()) / self.temp)

        # 创建掩码
        mask = torch.ones_like(sim_matrix) - torch.eye(batch_size, device=self.device)

        # 应用掩码
        sim_matrix = sim_matrix * mask

        # 计算正样本相似度
        pos_sim = torch.exp(torch.sum(h_i * h_j, dim=-1) / self.temp)

        # 确保pos_sim和sim_matrix.sum(dim=-1)形状一致
        # 不要使用torch.cat，而是直接使用pos_sim

        # 计算对比损失
        loss = (- torch.log(pos_sim / (sim_matrix.sum(dim=-1) + 1e-8))).mean()

        return loss, h_i

