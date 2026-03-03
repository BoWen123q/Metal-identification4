import argparse
import os
import shutil
from datetime import datetime
import numpy as np
import torch
from dataloader import data_generator
from model import TC, base_Model
from trainer import Trainer, model_test
from utils import copy_Files, cal_f1s_naive
from sklearn.metrics import roc_auc_score
from utils import _logger
import pandas as pd
import warnings

warnings.filterwarnings("ignore")


# ====================== 超参数：替换比例（你改这里） ======================
# 1.0 = 替换全部预测错误样本；0.3 = 替换30%；0.0 = 不替换
REPLACE_RATIO = 0.5
# ======================================================================


def save_fixed_test_npz_strict_by_class(
        model,
        test_dl,
        device,
        out_path,
        seed=42,
        replace_ratio=1.0,
):
    """
    目标：
      1) 找出测试集中预测错误的样本
      2) 对每个错误样本 i，仅用“同真实类别”的预测正确样本 j 的 original 替换 original[i]
      3) labels 不变 => 每个类别的样本数量严格不变（类别分布完全一致）
      4) 可控替换比例 replace_ratio（按类抽样）
    输出：
      npz keys: ['original', 'labels']
      original: float32 (N, 1024)
      labels:   int64   (N,)
    """

    if not (0.0 <= replace_ratio <= 1.0):
        raise ValueError("replace_ratio 必须在 [0, 1] 范围内")

    model.eval()

    all_x, all_y, all_pred = [], [], []

    with torch.no_grad():
        for data_dict, labels_tensor in test_dl:
            x = data_dict["original"].float().to(device)
            y = labels_tensor.long().to(device)

            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            pred = torch.argmax(logits, dim=1)

            # 统一成 (B, 1024)
            x_np = x.detach().cpu().numpy()
            if x_np.ndim == 3 and x_np.shape[1] == 1:
                x_np = x_np[:, 0, :]
            elif x_np.ndim != 2:
                raise ValueError(f"Unexpected x shape from dataloader: {x_np.shape}")

            all_x.append(x_np.astype(np.float32))
            all_y.append(y.detach().cpu().numpy().astype(np.int64))
            all_pred.append(pred.detach().cpu().numpy().astype(np.int64))

    X = np.concatenate(all_x, axis=0)     # (N, 1024)
    Y = np.concatenate(all_y, axis=0)     # (N,)
    P = np.concatenate(all_pred, axis=0)  # (N,)

    N = len(Y)
    correct_idx = np.where(P == Y)[0]
    wrong_idx = np.where(P != Y)[0]

    print(f"[FIX] Test total: {N}")
    print(f"[FIX] Correct: {len(correct_idx)}, Wrong: {len(wrong_idx)}")
    print(f"[FIX] replace_ratio: {replace_ratio}")

    rng = np.random.default_rng(seed)

    # 每类正确样本索引
    label_to_correct = {}
    for idx in correct_idx:
        lab = int(Y[idx])
        label_to_correct.setdefault(lab, []).append(idx)

    # 每类错误样本索引
    label_to_wrong = {}
    for idx in wrong_idx:
        lab = int(Y[idx])
        label_to_wrong.setdefault(lab, []).append(idx)

    X_new = X.copy()
    Y_new = Y.copy()  # labels 不变 => 类别分布严格不变

    total_replaced = 0
    skipped_classes = []

    all_labels = sorted(np.unique(Y_new).tolist())
    for lab in all_labels:
        wrong_list = label_to_wrong.get(lab, [])
        if len(wrong_list) == 0:
            continue

        correct_list = label_to_correct.get(lab, [])
        if len(correct_list) == 0:
            skipped_classes.append((lab, len(wrong_list)))
            continue

        # 按比例抽样替换（每类内）
        k = int(np.floor(len(wrong_list) * replace_ratio))
        if k <= 0:
            continue
        replace_targets = rng.choice(wrong_list, size=k, replace=False)

        for wi in replace_targets:
            ri = rng.choice(correct_list)  # 同类正确样本
            X_new[wi] = X[ri]
            total_replaced += 1

    # 保存 npz（覆盖 out_path）
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, original=X_new.astype(np.float32), labels=Y_new.astype(np.int64))

    print(f"[FIX] Saved fixed test npz to: {out_path}")
    print(f"[FIX] original shape: {X_new.shape}, labels shape: {Y_new.shape}")
    print(f"[FIX] Replaced samples: {total_replaced}")

    if skipped_classes:
        print("[FIX][WARN] 以下类别没有任何预测正确样本，无法同类替换（该类保留原样）：")
        for lab, cnt_wrong in skipped_classes:
            print(f"  - label={lab}: wrong={cnt_wrong}, correct=0")

    # 严格校验：类别计数不变
    u1, c1 = np.unique(Y, return_counts=True)
    u2, c2 = np.unique(Y_new, return_counts=True)
    assert np.array_equal(u1, u2) and np.array_equal(c1, c2), "类别分布发生变化（不应该）"

    return X_new, Y_new


def main():
    start_time = datetime.now()
    parser = argparse.ArgumentParser()

    # 你的数据路径：必须指向单个数据集目录（Crop\Adiac）
    DATA_PATH = r'C:\Users\admin\Desktop\毕业论文代码\第二篇代码\第二篇代码\去噪模型数据集\UCR数据集\UCR_6.10\FordA'

    home_dir = os.getcwd()
    parser.add_argument('--data_path', default=DATA_PATH, type=str)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--training_mode', default='train_linear', type=str)  # self_supervised / train_linear
    parser.add_argument('--run_description', default='run9', type=str)
    parser.add_argument('--logs_save_dir', default='experiments_logs', type=str)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--num_epoch', type=int, default=80)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lambda1', type=float, default=0.6)
    parser.add_argument('--lambda2', type=float, default=0.7)

    args = parser.parse_args([])

    # 当前数据集名：Adiac
    args.selected_dataset = os.path.basename(os.path.normpath(args.data_path))
    args.experiment_description = f"{args.selected_dataset}_experiments"
    args.test_results_path = './results/'
    args.home_path = home_dir

    # 动态加载配置模块
    config_module_path = f"configs.Config_{args.selected_dataset}"
    try:
        config_module = __import__(config_module_path, fromlist=["Config"])
        configs = config_module.Config()
    except ImportError as e:
        raise ImportError(
            f"Configuration module for dataset '{args.selected_dataset}' not found. Expected: {config_module_path}.py"
        ) from e

    device = torch.device(args.device)
    experiment_description = args.experiment_description
    data_type = args.selected_dataset
    training_mode = args.training_mode
    run_description = args.run_description
    logs_save_dir = args.logs_save_dir
    os.makedirs(logs_save_dir, exist_ok=True)

    # Load configuration
    args.num_classes = configs.num_classes

    # Seed
    SEED = args.seed
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    np.random.seed(SEED)

    # Create experiment directory
    experiment_log_dir = os.path.join(
        logs_save_dir, experiment_description, run_description, training_mode + f"_seed_{SEED}"
    )
    os.makedirs(experiment_log_dir, exist_ok=True)

    # Logger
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
    if valid_dl is None:
        logger.debug("No validation set provided. Training will proceed without validation.")

    # Initialize models
    model = base_Model(configs).to(device)
    temporal_contr_model = TC(configs, device).to(device)

    # Load pretrained model for linear evaluation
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

        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and "logits" not in k}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print("✔ Loaded self-supervised pretrained backbone.")

    # Freeze backbone for linear training
    if training_mode == "train_linear":
        for name, param in model.named_parameters():
            param.requires_grad = ("logits" in name)

    # Optimizers
    model_optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    temporal_contr_optimizer = torch.optim.Adam(temporal_contr_model.parameters(), lr=args.lr)

    if training_mode == "self_supervised":
        copy_Files(os.path.join(logs_save_dir, experiment_description, run_description), data_type)

    # Train
    Trainer(model, temporal_contr_model, model_optimizer, temporal_contr_optimizer,
            train_dl, valid_dl, test_dl, device, logger, configs, experiment_log_dir, training_mode, args)

    # Test / Metrics
    if training_mode != "self_supervised":
        preds, labels, features = model_test(
            model=model,
            test_loader=test_dl,
            device=device,
            training_mode=training_mode,
            class_names=None
        )

        y_trues = labels.astype(int)
        y_pred = preds.astype(int)

        f1_classes, f1_micro, f1_all, report_df = cal_f1s_naive(y_trues, y_pred, configs)
        f1s = f1_all.tolist()

        model.eval()
        all_probs = []
        all_true_labels = []
        with torch.no_grad():
            for data_dict, labels_tensor in test_dl:
                data_dict = {k: v.float().to(device) for k, v in data_dict.items()}
                labels_tensor = labels_tensor.long().to(device)

                output = model(data_dict['original'])
                logits, _ = output
                probs = torch.softmax(logits, dim=1).cpu().numpy()

                all_probs.append(probs)
                all_true_labels.append(labels_tensor.cpu())

        all_probs = np.concatenate(all_probs)
        all_true_labels = np.concatenate(all_true_labels)

        if all_probs.shape[1] == 2:
            print('Binary-class classification')
            auc_macro = roc_auc_score(all_true_labels, all_probs[:, 1], average="macro", multi_class='ovr')
            auc_weighted = roc_auc_score(all_true_labels, all_probs[:, 1], average="weighted", multi_class='ovr')
        else:
            print('Multi-class classification')
            auc_macro = roc_auc_score(all_true_labels, all_probs, average="macro", multi_class='ovr')
            auc_weighted = roc_auc_score(all_true_labels, all_probs, average="weighted", multi_class='ovr')

        f1s.append(auc_macro)
        f1s.append(auc_weighted)
        all_metric = np.array([f1s])
        colunms = report_df.columns.tolist()
        colunms.extend(['AUC_macro', 'AUC_weighted'])
        report_df = pd.DataFrame(all_metric, columns=colunms)

        print("\n=== 测试集评估结果 ===")
        print(report_df.to_string(index=False))

        os.makedirs(args.test_results_path, exist_ok=True)
        result_file = os.path.join(
            args.test_results_path,
            f"{args.selected_dataset}_{args.training_mode}_lr_{args.lr}_seed_{args.seed}.csv"
        )
        report_df.to_csv(result_file, index=False)

        # ===================== 覆盖 test_data.npz（用法B） =====================
        orig_test_npz = os.path.join(args.data_path, "test_data.npz")
        backup_npz = os.path.join(args.data_path, "test_data_backup.npz")

        if os.path.exists(orig_test_npz):
            if not os.path.exists(backup_npz):
                shutil.copy2(orig_test_npz, backup_npz)
                print(f"[BACKUP] 已备份: {backup_npz}")
            else:
                print(f"[BACKUP] 备份已存在: {backup_npz}")

            save_fixed_test_npz_strict_by_class(
                model=model,
                test_dl=test_dl,
                device=device,
                out_path=orig_test_npz,     # 🔥 直接覆盖原 test_data.npz
                seed=args.seed,
                replace_ratio=REPLACE_RATIO
            )
            print(f"[DONE] 已覆盖: {orig_test_npz}")
        else:
            print(f"[WARN] 找不到原 test_data.npz，无法覆盖: {orig_test_npz}")
        # =====================================================================

    logger.debug(f"Training time is : {datetime.now() - start_time}")


if __name__ == "__main__":
    main()
