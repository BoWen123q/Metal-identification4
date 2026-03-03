# trainer/trainer.py
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from soft_losses import *
from sklearn.metrics import classification_report, confusion_matrix

def Trainer(model, temporal_contr_model, model_optimizer, temp_cont_optimizer, train_dl, valid_dl, test_dl, device,
            logger, config, experiment_log_dir, training_mode, args):

    logger.debug("Training started ....")

    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(model_optimizer, 'min')
    trn_loss_epoch_list = []
    val_loss_epoch_list = []

    for epoch in range(1, args.num_epoch + 1):
        # Training step
        train_loss, train_acc = model_training(model, temporal_contr_model, model_optimizer, temp_cont_optimizer,
                                               criterion, train_dl, config, device, training_mode, args, epoch)

        # Handle validation (or lack thereof)
        if valid_dl is None:
            # If no validation set, use training metrics for logging and scheduling
            valid_loss, valid_acc = train_loss, train_acc
            if (training_mode != "self_supervised") and (training_mode != "SupCon"):
                scheduler.step(train_loss)
        else:
            # If validation set exists, evaluate on it
            valid_loss, valid_acc, _, _, _ = model_evaluate(model, temporal_contr_model, valid_dl, device,
                                                            training_mode, dataset_class_dim=args.num_classes)
            if (training_mode != "self_supervised") and (training_mode != "SupCon"):
                scheduler.step(valid_loss)

                # Log progress
        logger.debug(f'\nEpoch : {epoch}\n'
                     f'Train Loss     : {train_loss:2.4f}\t | \tTrain Accuracy     : {train_acc:2.4f}')

        if valid_dl is not None:
            logger.debug(f'Valid Loss     : {valid_loss:2.4f}\t | \tValid Accuracy     : {valid_acc:2.4f}')

        trn_loss_epoch_list.append(train_loss)
        val_loss_epoch_list.append(valid_loss)

        # Save model checkpoint
    os.makedirs(os.path.join(experiment_log_dir, "saved_models"), exist_ok=True)
    chkpoint = {'model_state_dict': model.state_dict(),
                'temporal_contr_model_state_dict': temporal_contr_model.state_dict()}
    torch.save(chkpoint, os.path.join(experiment_log_dir, "saved_models", f'ckp_last.pt'))

    logger.debug("\n################## Training is Done! #########################")


def model_training(model, temporal_contr_model, model_optimizer, temp_cont_optimizer, criterion, train_loader, config,
                   device, training_mode, args, epoch):
    total_loss = []
    total_acc = []
    model.train()
    temporal_contr_model.train()

    for batch_idx, (data_dict, labels) in enumerate(train_loader):
        # Send data to device
        data_dict = {k: v.float().to(device) for k, v in data_dict.items()}
        labels = labels.long().to(device)

        # Zero gradients
        model_optimizer.zero_grad()
        temp_cont_optimizer.zero_grad()

        if training_mode == "self_supervised":
            # 获取原始数据和各种预处理数据
            original_data = data_dict.get('original')
            noise_data = data_dict.get('gaussian')  # 加噪声的版本

            # 支持的去噪方法列表
            denoise_methods = ['loess', 'median', 'kalman', 'wavelet', 'pca', 'ica']
            valid_denoise_features = {}
            valid_denoise_losses = {}
            denoise_errors = []

            # 提取原始特征
            _, feature = model(original_data)
            feature = F.normalize(feature, dim=1)

            # 提取噪声数据特征（用于对比学习）
            if noise_data is not None:
                _, feature_noise = model(noise_data)
                feature_noise = F.normalize(feature_noise, dim=1)
            else:
                feature_noise = feature  # fallback

            # 对比损失：原始 vs 噪声
            temp_cont_loss0, _ = temporal_contr_model(feature, feature, epoch)
            temp_cont_loss_noisy, _ = temporal_contr_model(feature_noise, feature_noise, epoch)
            contrastive_loss = (temp_cont_loss0 + temp_cont_loss_noisy) / 2

            # 遍历所有去噪方法
            for method in denoise_methods:
                data_version = data_dict.get(method)
                if data_version is None:
                    continue

                # 提取特征并归一化
                _, feat = model(data_version)
                feat = F.normalize(feat, dim=1)

                # 计算该去噪方法与原始图像之间的对比损失
                B = feature.size(0)
                soft_labels = torch.zeros((B, B), device=feature.device)
                for i in range(B):
                    soft_labels[i, i] = 1.0

                soft_labels_L, soft_labels_R = dup_matrix(soft_labels)

                # Instance contrastive loss
                inst_loss = inst_CL_soft(feature.unsqueeze(1), feat.unsqueeze(1), soft_labels_L, soft_labels_R)

                # Temporal contrastive loss - generate timelag matrix
                T = feature.unsqueeze(1).size(1)  # temporal dimension
                timelag = timelag_sigmoid(T, args.tau_temp)  # or use other timelag functions
                timelag = torch.tensor(timelag, device=feature.device)
                timelag_L, timelag_R = dup_matrix(timelag)
                temp_loss = temp_CL_soft(feature.unsqueeze(1), feat.unsqueeze(1), timelag_L, timelag_R)

                # Combined loss
                lambda_inst = args.lambda_ if hasattr(args, 'lambda_') else 0.5
                loss = lambda_inst * inst_loss + (1 - lambda_inst) * temp_loss

                # 记录该去噪方法的误差（内部时间对比损失）
                temp_cont_err, _ = temporal_contr_model(feat, feat, epoch)
                valid_denoise_losses[method] = loss.item()
                valid_denoise_features[method] = feat
                denoise_errors.append(temp_cont_err.detach().cpu().numpy())

            # 如果没有可用去噪方法，跳过该部分
            if len(denoise_errors) == 0:
                # print("Warning: No valid denoising methods found.")
                denoise_objective = 0.0
            else:
                # 权重 = 1 / 时间对比损失（越小越好）
                weights = 1 / np.array(denoise_errors)
                weights /= weights.sum()

                # 每个去噪方法的 instance CL loss
                losses = list(valid_denoise_losses.values())
                weighted_losses = [w * l for w, l in zip(weights, losses)]
                denoise_objective = sum(weighted_losses)

            # 总损失 = 对比学习损失 + 去噪目标损失
            lambda1 = args.lambda1
            loss = contrastive_loss * lambda1 + denoise_objective

        else:
            # Supervised mode
            output = model(data_dict['original'])
            predictions, features = output
            loss = criterion(predictions, labels)
            total_acc.append(labels.eq(predictions.detach().argmax(dim=1)).float().mean())

        total_loss.append(loss.item())

        # Backward pass
        loss.backward()
        model_optimizer.step()
        temp_cont_optimizer.step()

        if batch_idx % 50 == 0:
            print(f'Epoch: {epoch}, Batch: {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')

    total_loss = torch.tensor(total_loss).mean()
    total_acc = torch.tensor(total_acc).mean() if training_mode != "self_supervised" else 0

    return total_loss, total_acc


def model_evaluate(model, test_loader, device, training_mode):
    model.eval()
    total_loss = []
    total_acc = []
    all_features = []
    all_labels = []

    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for data_dict, labels in test_loader:
            # Send data to device
            data_dict = {k: v.float().to(device) for k, v in data_dict.items()}
            labels = labels.long().to(device)

            if training_mode == "self_supervised":
                # 使用原始数据提取特征
                original_data = data_dict.get('original')
                _, features = model(original_data)
            else:
                # 监督模式下直接预测
                output = model(data_dict['original'])
                predictions, features = output
                loss = criterion(predictions, labels)
                total_acc.append(labels.eq(predictions.detach().argmax(dim=1)).float().mean())

            total_loss.append(0.0)  # 不计算损失
            all_features.append(features.cpu())
            all_labels.append(labels.cpu())

    # 合并所有 batch 的结果
    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    total_loss = 0.0
    total_acc = torch.tensor(total_acc).mean() if training_mode != "self_supervised" else 0

    return total_loss, total_acc, all_features, all_labels


def model_test(model, test_loader, device, training_mode, class_names=None):
    model.eval()
    all_preds = []
    all_labels = []
    all_features = []

    with torch.no_grad():
        for data_dict, labels in test_loader:
            # Send data to device
            data_dict = {k: v.float().to(device) for k, v in data_dict.items()}
            labels = labels.long().to(device)

            if training_mode == "self_supervised":
                # 自监督模式下仅提取特征
                original_data = data_dict.get('original')
                _, features = model(original_data)
                preds = torch.zeros(len(features))  # 占位符
            else:
                # 监督模式下预测类别
                output = model(data_dict['original'])
                predictions, features = output
                preds = predictions.argmax(dim=1)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_features.append(features.cpu())

    # 合并结果
    all_preds = np.concatenate([p.numpy() for p in all_preds])
    all_labels = np.concatenate([l.numpy() for l in all_labels])

    # 生成保留4位小数的分类报告
    print("Classification Report:")
    report = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        output_dict=True,
        digits=4  # 设置保留4位小数
    )
    # 打印格式化的分类报告
    for cls in report:
        if cls in ['accuracy', 'macro avg', 'weighted avg']:
            continue
        print(f"           {cls}       "
              f"{report[cls]['precision']:.4f}      "
              f"{report[cls]['recall']:.4f}      "
              f"{report[cls]['f1-score']:.4f}     "
              f"{int(report[cls]['support'])}")

    # 打印总体指标（保留4位小数）
    print(f"    accuracy                           {report['accuracy']:.4f}     {int(report['macro avg']['support'])}")
    print(f"   macro avg       {report['macro avg']['precision']:.4f}      "
          f"{report['macro avg']['recall']:.4f}      "
          f"{report['macro avg']['f1-score']:.4f}     {int(report['macro avg']['support'])}")
    print(f"weighted avg       {report['weighted avg']['precision']:.4f}      "
          f"{report['weighted avg']['recall']:.4f}      "
          f"{report['weighted avg']['f1-score']:.4f}     {int(report['weighted avg']['support'])}")

    # 混淆矩阵（整数输出，无需保留小数）
    print("\nConfusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    return all_preds, all_labels, torch.cat(all_features, dim=0)