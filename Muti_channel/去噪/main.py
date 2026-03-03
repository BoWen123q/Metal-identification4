import argparse
import os
import sys
from datetime import datetime
import numpy as np
import torch
from dataloader import data_generator
from model import TC
from model import base_Model
from trainer import Trainer, model_test
from utils import copy_Files, cal_f1s_naive
from sklearn.metrics import roc_auc_score
from utils import _logger, set_requires_grad
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

start_time = datetime.now()
parser = argparse.ArgumentParser()

# self_supervised  train_linear

DATA_PATH = r'C:\Users\admin\Desktop\毕业论文代码\第二篇代码\第二篇代码\去噪模型数据集\故障诊断数据集\FD'

home_dir = os.getcwd()
parser.add_argument('--data_path', default=DATA_PATH, type=str)
parser.add_argument('--seed', default=42, type=int)
parser.add_argument('--training_mode', default='self_supervised', type=str)
parser.add_argument('--run_description', default='run9', type=str)
parser.add_argument('--logs_save_dir', default='experiments_logs', type=str)
parser.add_argument('--device', default='cuda:0', type=str)
parser.add_argument('--num_epoch', type=int, default=70)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--lambda1', type=float, default=0.6)
parser.add_argument('--lambda2', type=float, default=0.7)

args = parser.parse_args([])

# ================== 自动推断（关键修复） ==================
args.selected_dataset = os.path.basename(os.path.normpath(args.data_path))
args.experiment_description = f"{args.selected_dataset}_experiments"
args.test_results_path = './results/'
args.home_path = home_dir
# =========================================================


# 动态加载配置模块
config_module_path = f"configs.Config_{args.selected_dataset}"
try:
    # 动态导入配置模块
    config_module = __import__(config_module_path, fromlist=["Config"])
    configs = config_module.Config()
except ImportError as e:
    raise ImportError(f"Configuration module for dataset '{args.selected_dataset}' not found. Expected: {config_module_path}.py") from e

device = torch.device(args.device)
experiment_description = args.experiment_description
data_type = args.selected_dataset
training_mode = args.training_mode
run_description = args.run_description
logs_save_dir = args.logs_save_dir
os.makedirs(logs_save_dir, exist_ok=True)

# Load configuration
args.num_classes = configs.num_classes

# Set random seed for reproducibility
SEED = args.seed
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False
np.random.seed(SEED)

# Create experiment directory
experiment_log_dir = os.path.join(logs_save_dir, experiment_description, run_description,
                                  training_mode + f"_seed_{SEED}")
os.makedirs(experiment_log_dir, exist_ok=True)

# Set up logging
log_file_name = os.path.join(experiment_log_dir, f"logs_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}.log")
logger = _logger(log_file_name)
logger.debug("=" * 45)
logger.debug(f'Dataset: {data_type}')
logger.debug(f'Mode:    {training_mode}')
logger.debug("=" * 45)

# Load data
data_path = args.data_path
train_dl, valid_dl, test_dl = data_generator(data_path, configs, training_mode)
logger.debug("Data loaded ...")

# Log if no validation set is provided
if valid_dl is None:
    logger.debug("No validation set provided. Training will proceed without validation.")

# Initialize models
model = base_Model(configs).to(device)
temporal_contr_model = TC(configs, device).to(device)

# Load pretrained model for linear evaluation
# ================= 加载 self-supervised 权重 =================
if "train_linear" in training_mode:
    load_from = os.path.join(
        logs_save_dir,
        experiment_description,
        run_description,
        f"self_supervised_seed_{SEED}",
        "saved_models"
    )

    chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
    pretrained_dict = chkpoint["model_state_dict"]
    model_dict = model.state_dict()

    # 只加载 backbone（不加载 logits）
    pretrained_dict = {
        k: v for k, v in pretrained_dict.items()
        if k in model_dict and "logits" not in k
    }

    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    print("✔ Loaded self-supervised pretrained backbone.")

# ================= 冻结 features，仅训练 linear classifier =================
if training_mode == "train_linear":
    for name, param in model.named_parameters():
        if "logits" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

# Initialize optimizers
model_optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=args.lr
)

temporal_contr_optimizer = torch.optim.Adam(temporal_contr_model.parameters(), lr=args.lr,
                                            )

# Copy files for self-supervised mode
if training_mode == "self_supervised":
    copy_Files(os.path.join(logs_save_dir, experiment_description, run_description), data_type)


# Train the model
Trainer(model, temporal_contr_model, model_optimizer, temporal_contr_optimizer, train_dl, valid_dl, test_dl, device,
        logger, configs, experiment_log_dir, training_mode, args)

# Evaluate the model for non-self-supervised modes
if training_mode != "self_supervised":
    # 调用修改后的 model_test 函数，不传入 temporal_contr_model
    preds, labels, features = model_test(
        model=model,
        test_loader=test_dl,
        device=device,
        training_mode=training_mode,
        class_names=None  # 可选：如果知道类别名可传入
    )

    # Calculate metrics
    y_trues = labels.astype(int)
    y_pred = preds.astype(int)

    # 计算 F1 分数
    f1_classes, f1_micro, f1_all, report_df = cal_f1s_naive(y_trues, y_pred, configs)
    avg_f1 = np.mean(f1_classes)
    f1s = f1_all.tolist()

    # 在监督模式下，我们可以在 model_test 中或在此处重新计算 probs
    # 如果你需要 probs（比如用于 AUC），重跑一遍带 softmax 的前向传播
    model.eval()
    all_probs = []
    all_true_labels = []

    with torch.no_grad():
        for data_dict, labels_tensor in test_dl:
            data_dict = {k: v.float().to(device) for k, v in data_dict.items()}
            labels_tensor = labels_tensor.long().to(device)

            output = model(data_dict['original'])  # 输出 (logits, features)
            logits, _ = output
            probs = torch.softmax(logits, dim=1).cpu().numpy()

            all_probs.append(probs)
            all_true_labels.append(labels_tensor.cpu())

        all_probs = np.concatenate(all_probs)
        all_true_labels = np.concatenate(all_true_labels)

    # 计算 AUC
    if all_probs.shape[1] == 2:
        print('Binary-class classification')
        auc_macro = roc_auc_score(all_true_labels, all_probs[:, 1], average="macro", multi_class='ovr')
        auc_weighted = roc_auc_score(all_true_labels, all_probs[:, 1], average="weighted", multi_class='ovr')
    else:
        print('Multi-class classification')
        auc_macro = roc_auc_score(all_true_labels, all_probs, average="macro", multi_class='ovr')
        auc_weighted = roc_auc_score(all_true_labels, all_probs, average="weighted", multi_class='ovr')

    # 添加 AUC 到报告中
    f1s.append(auc_macro)
    f1s.append(auc_weighted)
    all_metric = np.array([f1s])
    colunms = report_df.columns.tolist()
    colunms.extend(['AUC_macro', 'AUC_weighted'])
    report_df = pd.DataFrame(all_metric, columns=colunms)

    # 打印结果
    print("\n=== 测试集评估结果 ===")
    print(report_df.to_string(index=False))  # 打印表格形式的结果


    # 创建结果路径并保存 CSV
    os.makedirs(args.test_results_path, exist_ok=True)

    result_file = os.path.join(
        args.test_results_path,
        f"{args.selected_dataset}_{args.training_mode}_lr_{args.lr}_seed_{args.seed}.csv"
    )
    report_df.to_csv(result_file)

# Log total training time
logger.debug(f"Training time is : {datetime.now() - start_time}")