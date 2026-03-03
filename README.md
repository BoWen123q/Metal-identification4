## 第四章项目说明

本目录包含第四章时序数据去噪实验代码，分为多通道（Muti_channel）与单通道（One_channel）两个分支。

### 核心内容

- **多通道去噪**：`Muti_channel/去噪/main.py`
- **单通道去噪**：`One_channel/去噪/main.py`  
- **结果可视化**：`可视化`

### 快速导航

为方便上传到 GitHub 后快速了解结构，已整理每个文件的一句话说明：

# 第四章文件说明（逐文件）

> 说明：以下按当前目录结构逐文件给出简短用途说明，便于 GitHub 展示与项目交接。

## 根目录

- `README.md`：第四章目录入口说明文档。

## Muti_channel（多通道去噪实验）

- `Muti_channel/Denosing.py`：多通道数据去噪主脚本。
- `Muti_channel/npz_original.py`：从原始多通道数据文件生成 NPZ 格式的数据处理脚本。

### Muti_channel/去噪（多通道去噪模型与训练）

- `去噪/dataloader.py`：多通道去噪任务的数据加载与预处理模块。
- `去噪/hard_losses.py`：困难样本挖掘与硬损失函数实现。
- `去噪/main.py`：多通道去噪训练主程序入口。
- `去噪/model.py`：多通道去噪模型网络架构定义。
- `去噪/soft_losses.py`：软标签学习与平滑损失函数实现。
- `去噪/timelags.py`：时间滞后特征提取与处理模块。
- `去噪/trainer.py`：多通道去噪模型的训练器与验证逻辑。
- `去噪/utils.py`：多通道去噪任务的公共工具函数库。
- `去噪/utils_distance_matrix.py`：距离矩阵计算与余弦相似度工具。
- `去噪/预处理.py`：多通道原始时序数据的几何与统计预处理脚本。
- `去噪/预处理_行.py`：多通道数据逐行（按样本维度）预处理脚本。

### Muti_channel/去噪/configs（多通道配置文件）

- `configs/Config_Car.py`：Car 数据集多通道去噪实验配置。
- `configs/Config_FD.py`：FaceDetection 数据集多通道去噪实验配置。
- `configs/Config_PTB.py`：PTB 数据集多通道去噪实验配置。
- `configs/Config_XM.py`：XM 数据集多通道去噪实验配置。

### Muti_channel/去噪/experiments_logs（多通道实验日志与模型）

- 此目录包含 FD_experiments 与 PTB_experiments 两个子目录，各含一次 run9 实验的：
  - `model_files/`：该次实验备份的模型代码与损失函数。
  - `self_supervised_seed_42/`：自监督学习阶段的训练日志与保存的模型。
  - `train_linear_seed_42/`：线性评估（downstream task）阶段的日志与模型。

### Muti_channel/去噪/results（多通道实验结果）

- `results/PTB_train_linear_lr_0.001_seed_42.csv`：PTB 数据集线性评估结果 CSV 文件。

### Muti_channel/去噪/__pycache__（Python 缓存）

- `__pycache__/`：Python 编译缓存目录（字节码文件）。

## One_channel（单通道去噪实验）

- `One_channel/Denosing.py`：单通道数据去噪主脚本。
- `One_channel/npz_original.py`：从原始单通道数据文件生成 NPZ 格式的数据处理脚本。
- `One_channel/UCR处理.py`：从 UCR 数据集处理单通道格式的专用脚本。
- `One_channel/批量Denosing.py`：批量执行单通道去噪任务的脚本。
- `One_channel/批量npz_original.py`：批量生成单通道 NPZ 格式数据的脚本。

### One_channel/去噪（单通道去噪模型与训练）

- `去噪/dataloader.py`：单通道去噪任务的数据加载与预处理模块。
- `去噪/hard_losses.py`：困难样本挖掘与硬损失函数实现。
- `去噪/improve_main.py`：改进版单通道去噪训练主程序。
- `去噪/main.py`：单通道去噪训练主程序入口。
- `去噪/model.py`：单通道去噪模型网络架构定义。
- `去噪/soft_losses.py`：软标签学习与平滑损失函数实现。
- `去噪/timelags.py`：时间滞后特征提取与处理模块。
- `去噪/trainer.py`：单通道去噪模型的训练器与验证逻辑。
- `去噪/utils.py`：单通道去噪任务的公共工具函数库。
- `去噪/utils_distance_matrix.py`：距离矩阵计算与余弦相似度工具。
- `去噪/预处理.py`：单通道原始时序数据的几何与统计预处理脚本。
- `去噪/预处理_行.py`：单通道数据逐行（按样本维度）预处理脚本。

### One_channel/去噪/configs（单通道配置文件）

- `configs/Config_Adiac.py`：Adiac 数据集单通道去噪实验配置。
- `configs/Config_Crop.py`：Crop 数据集单通道去噪实验配置。
- `configs/Config_FD.py`：FaceDetection 数据集单通道去噪实验配置。
- `configs/Config_FordA.py`：FordA 数据集单通道去噪实验配置。
- `configs/Config_PTB.py`：PTB 数据集单通道去噪实验配置。
- `configs/Config_ScreenType.py`：ScreenType 数据集单通道去噪实验配置。
- `configs/Config_XM.py`：XM 数据集单通道去噪实验配置。

### One_channel/去噪/experiments_logs（单通道实验日志与模型）

- 此目录包含多个数据集对应的实验目录（Adiac、AllGestureWiimoteX、AllGestureWiimoteY、Car、Crop、FD、FordA、ScreenType、XM），各含一次 run9 实验的：
  - `model_files/`：该次实验备份的模型代码与损失函数。
  - `self_supervised_seed_42/`：自监督学习阶段的训练日志与保存的模型。
  - `train_linear_seed_42/`：线性评估（downstream task）阶段的日志与模型。

### One_channel/去噪/results（单通道实验结果）

- `results/Adiac_train_linear_lr_0.001_seed_42.csv`：Adiac 数据集线性评估结果 CSV 文件。
- `results/Car_train_linear_lr_0.001_seed_42.csv`：Car 数据集线性评估结果 CSV 文件。
- `results/Crop_train_linear_lr_0.001_seed_42.csv`：Crop 数据集线性评估结果 CSV 文件。
- `results/FD_train_linear_lr_0.001_seed_42.csv`：FaceDetection 数据集线性评估结果 CSV 文件。
- `results/FordA_train_linear_lr_0.001_seed_42.csv`：FordA 数据集线性评估结果 CSV 文件。
- `results/ScreenType_train_linear_lr_0.001_seed_42.csv`：ScreenType 数据集线性评估结果 CSV 文件。
- `results/XM_train_linear_lr_0.001_seed_42.csv`：XM 数据集线性评估结果 CSV 文件。

### One_channel/去噪/__pycache__（Python 缓存）

- `__pycache__/`：Python 编译缓存目录（字节码文件）。

## 可视化（结果可视化脚本）

- `可视化/main.py`：可视化主程序，集成多种可视化功能的入口脚本。
- `可视化/t-SNE.py`：t-SNE 降维与数据分布可视化脚本。
- `可视化/test.py`：可视化功能测试与验证脚本。
- `可视化/噪声波形.py`：含噪声的时序数据波形绘制脚本。
- `可视化/波形.py`：时序数据波形的标准绘制脚本。
- `可视化/热力图.py`：去噪前后对比的热力图绘制脚本。

![image-20260303211041326](C:\Users\admin\AppData\Roaming\Typora\typora-user-images\image-20260303211041326.png)