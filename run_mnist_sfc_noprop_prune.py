#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MNIST SFC No-Prop-style Training-time Random Pruning
====================================================

Baseline script for:
  - Quantized SFC on MNIST (Brevitas-based)
  - Cosine LR schedule
  - No-Prop 风格「训练时随机剪枝」：
      * 不根据 |w| / 梯度决定剪谁，而是按 schedule 在训练过程中随机置零权重
      * 一旦置零，后续不复活（单调剪枝）
      * 每个 step 后强制 w = w * mask，保证被剪掉的权重保持为 0

和原版区别：
  - 原来的 global L1 + weight/lr rewinding 不再使用
  - 剪枝由 NoPropPruner 完成，决策与 BP 脱钩，更接近 “结构噪声 + 去噪训练” 视角
"""

import os
import sys
import time
import json
import math
import random
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torch.optim as optim

# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from datasets.mnist import get_mnist_dataset
from models.FC import FC
from models.losses import SqrHingeLoss
from brevitas.nn import QuantLinear


# ============================= Utilities ====================================

class AverageMeter(object):
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expandas(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].flatten().float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_sfc_model(weight_bit_width=1, act_bit_width=1, in_bit_width=1,
                     hidden_features=None, num_classes=10, in_channels=1):
    if hidden_features is None:
        hidden_features = [256, 256, 256]
    return FC(
        num_classes=num_classes,
        weight_bit_width=weight_bit_width,
        act_bit_width=act_bit_width,
        in_bit_width=in_bit_width,
        in_channels=in_channels,
        out_features=hidden_features,
        in_features=(28, 28),
    )


def cosine_lr(base_lr, epoch, total_epochs, warmup_epochs=0, min_lr=0.0):
    """Cosine annealing with optional linear warmup."""
    if epoch < warmup_epochs:
        return base_lr * float(epoch) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    progress = min(max(progress, 0.0), 1.0)
    lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    return lr


def set_lr(optimizer, lr):
    for pg in optimizer.param_groups:
        pg['lr'] = lr


def get_prunable_layers(model):
    return [(mod, 'weight') for _, mod in model.named_modules()
            if isinstance(mod, QuantLinear)]


def compute_sparsity_schedule(epoch, target_sparsity, prune_start, prune_end):
    """Cubic schedule (Zhu & Gupta 2017)."""
    if epoch < prune_start:
        return 0.0
    if epoch >= prune_end:
        return target_sparsity
    progress = (epoch - prune_start) / (prune_end - prune_start)
    return target_sparsity * (1.0 - (1.0 - progress) ** 3)


# ===================== No-Prop Style Training-time Pruner ====================

class NoPropPruner:
    """
    No-Prop 风格的训练时剪枝：
      - 不依赖 |w| 或梯度信息，按 schedule 在训练过程中单调地随机置零权重；
      - 一旦某个权重被置零，后续不会被“复活”；
      - 稀疏度按 cubic schedule 从 0 逐步推到 target_sparsity；
      - 每个 optimizer.step() 之后强制 w = w * mask，确保被剪掉的权重保持为 0。

    这实现的是一种与全局反向传播解耦的结构噪声：模型只能通过对
    随机稀疏 + 量化干扰的鲁棒训练来适应最终的稀疏结构。
    """

    def __init__(self, model, target_sparsity, prune_start, prune_end):
        self.target_sparsity = float(target_sparsity)
        self.prune_start = int(prune_start)
        self.prune_end = int(prune_end)

        # 收集所有可剪枝层（QuantLinear）
        self.layers = []
        for _, mod in model.named_modules():
            if isinstance(mod, QuantLinear):
                # 为每个层维护一个二值 mask（1=保留，0=剪掉）
                mask = torch.ones_like(mod.weight.data, dtype=torch.float32)
                # 注册为 buffer，方便一起保存/加载
                mod.register_buffer("noprop_mask", mask)
                self.layers.append(mod)

        # 当前 schedule 目标稀疏度，仅用于日志
        self.current_sparsity = 0.0

    def step_epoch(self, epoch):
        """
        在每个 epoch 开始时调用：
          - 若在剪枝窗口内，则更新 noprop_mask，使稀疏度单调逼近
            cubic schedule 的目标值；
          - 窗口外不改 mask（warmup / finetune）。
        """
        if epoch < self.prune_start:
            self.current_sparsity = 0.0
            return
        if epoch > self.prune_end:
            # 剪枝窗口结束后不再改 mask
            self.current_sparsity = self.target_sparsity
            return

        # 使用相同的 cubic schedule
        sp = compute_sparsity_schedule(
            epoch, self.target_sparsity, self.prune_start, self.prune_end
        )
        self.current_sparsity = sp

        for mod in self.layers:
            mask = mod.noprop_mask  # [same shape as weight]
            total = mask.numel()

            # 目标“保留”数
            target_keep = int(round((1.0 - sp) * total))
            target_keep = max(0, min(target_keep, total))

            mask_flat = mask.view(-1)
            active_idx = (mask_flat == 1).nonzero(as_tuple=True)[0]
            n_active = active_idx.numel()

            # 当前已保留的比目标多多少 → 需要额外剪掉多少
            n_prune = max(0, n_active - target_keep)
            if n_prune == 0:
                continue

            # 在当前仍为 1 的位置里随机选 n_prune 个置 0（单调剪枝）
            perm = torch.randperm(n_active, device=mask.device)
            prune_idx = active_idx[perm[:n_prune]]
            mask_flat[prune_idx] = 0.0  # 这些位置被永久剪掉

    @torch.no_grad()
    def apply_mask(self):
        """
        在每个 optimizer.step() 之后调用：
          w <- w * mask
        确保剪掉的权重不会被优化器“复活”。
        """
        for mod in self.layers:
            w = mod.weight.data
            mask = mod.noprop_mask
            w.mul_(mask)


def remove_pruning_reparametrization(model):
    for _, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            try:
                prune.remove(mod, 'weight')
            except ValueError:
                pass


def apply_global_pruning(model, sparsity):
    # 保留接口，不再在主流程中使用（原 L1 GMP）
    remove_pruning_reparametrization(model)
    if sparsity <= 0.0:
        return
    layers = get_prunable_layers(model)
    prune.global_unstructured(
        layers,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )


def get_model_sparsity(model):
    total_zeros = 0
    total_params = 0
    for _, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            w = mod.weight.data
            total_params += w.numel()
            total_zeros += (w == 0).sum().item()
    sparsity = total_zeros / total_params if total_params > 0 else 0.0
    return total_zeros, total_params, sparsity


def print_layer_sparsity(model):
    print(f"  {'Layer':<35} {'Shape':<18} {'Total':>8} {'Zeros':>8} {'Sparsity':>10}")
    print("  " + "-" * 83)
    for name, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            w = mod.weight.data
            n = w.numel()
            z = (w == 0).sum().item()
            print(f"  {name:<35} {str(list(w.shape)):<18} {n:>8} {z:>8} {z/n*100:>9.2f}%")
    tz, tp, tsp = get_model_sparsity(model)
    print("  " + "-" * 83)
    print(f"  {'Overall':<35} {'':<18} {tp:>8} {tz:>8} {tsp*100:>9.2f}%")


# ==================== Weight Rewinding Helpers ===============================
# 保留原接口但不再在主流程中使用；方便后续对比实验时复用。

def save_weight_snapshot(model):
    """
    Save a deep copy of all parameters (on CPU) for weight rewinding.
    """
    snapshot = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            snapshot[name] = param.detach().cpu().clone()
    return snapshot


def rewind_weights(model, snapshot, device):
    """
    Rewind model parameters to snapshot values for all *unpruned* weights.
    """
    with torch.no_grad():
        for name, param in model.named_parameters():
            base_name = name.replace('_orig', '')
            if base_name in snapshot:
                param.data.copy_(snapshot[base_name].to(device))


# ======================== Training / Eval ===================================

def train_one_epoch(model, train_loader, criterion, optimizer, device,
                    num_classes, epoch, log_freq, pruner=None):
    model.train()
    criterion.train()

    losses = AverageMeter()
    top1 = AverageMeter()
    use_hinge = isinstance(criterion, SqrHingeLoss)

    for i, (input_data, target) in enumerate(train_loader):
        input_data = input_data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if use_hinge:
            target_unsq = target.unsqueeze(1)
            target_onehot = torch.full(
                (target.size(0), num_classes), -1.0, device=device)
            target_onehot.scatter_(1, target_unsq, 1.0)
            target_var = target_onehot
        else:
            target_var = target

        output = model(input_data)
        loss = criterion(output, target_var)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # No-prop 训练时剪枝：每个 step 后强制 w = w * mask
        if pruner is not None:
            pruner.apply_mask()

        if hasattr(model, 'clip_weights'):
            model.clip_weights(-1, 1)

        prec1, _ = accuracy(output.detach(), target, topk=(1, 5))
        losses.update(loss.item(), input_data.size(0))
        top1.update(prec1.item(), input_data.size(0))

        if i % log_freq == 0 or i == len(train_loader) - 1:
            print(
                f'    [{epoch}][{i}/{len(train_loader)}]  '
                f'Loss {losses.val:.4f} ({losses.avg:.4f})  '
                f'Top-1 {top1.val:.2f}% ({top1.avg:.2f}%)'
            )

    return losses.avg, top1.avg


@torch.no_grad()
def evaluate(model, test_loader, criterion, device, num_classes):
    model.eval()
    criterion.eval()

    losses = AverageMeter()
    top1 = AverageMeter()
    use_hinge = isinstance(criterion, SqrHingeLoss)

    for input_data, target in test_loader:
        input_data = input_data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if use_hinge:
            target_unsq = target.unsqueeze(1)
            target_onehot = torch.full(
                (target.size(0), num_classes), -1.0, device=device)
            target_onehot.scatter_(1, target_unsq, 1.0)
            target_var = target_onehot
        else:
            target_var = target

        output = model(input_data)
        loss = criterion(output, target_var)

        if hasattr(model, 'clip_weights'):
            model.clip_weights(-1, 1)

        prec1, _ = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), input_data.size(0))
        top1.update(prec1.item(), input_data.size(0))

    return losses.avg, top1.avg


def export_model_qonnx(model, train_loader, export_path):
    from brevitas.export import export_qonnx
    model_cpu = model.cpu()
    model_cpu.eval()
    dummy_input = train_loader.dataset[0][0].unsqueeze(0)
    export_qonnx(model_cpu, dummy_input, export_path)
    print(f"[Export] QONNX model saved to {export_path}")


# ========================= Args ============================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='MNIST SFC No-Prop-style training-time random pruning')

    # Data
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=100)
    parser.add_argument('--num_workers', type=int, default=4)

    # Model / Quantization
    parser.add_argument('--weight_bit_width', type=int, default=1)
    parser.add_argument('--act_bit_width', type=int, default=1)
    parser.add_argument('--in_bit_width', type=int, default=1)
    parser.add_argument('--hidden_features', type=str, default='256,256,256')

    # Training
    parser.add_argument('--epochs', type=int, default=200,
                        help='Total epochs (default: 200)')
    parser.add_argument('--lr', type=float, default=0.02,
                        help='Base learning rate (default: 0.02)')
    parser.add_argument('--min_lr', type=float, default=1e-5,
                        help='Minimum LR for cosine annealing (default: 1e-5)')
    parser.add_argument('--lr_warmup', type=int, default=5,
                        help='Linear warmup epochs (default: 5)')
    parser.add_argument('--optimizer', type=str, default='ADAM', choices=['ADAM', 'SGD'])
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--loss', type=str, default='hinge',
                        choices=['hinge', 'ce'])
    parser.add_argument('--log_freq', type=int, default=100)

    # Pruning
    parser.add_argument('--target_sparsity', type=float, default=0.9)
    parser.add_argument('--prune_start', type=int, default=5)
    parser.add_argument('--prune_end', type=int, default=100)
    parser.add_argument('--prune_freq', type=int, default=5)  # 保留参数接口

    # Rewinding（保留接口但在本版本不会用到）
    parser.add_argument('--rewind_epoch', type=int, default=5)
    parser.add_argument('--rewind_mode', type=str, default='none',
                        choices=['none', 'weight', 'lr'])

    # Misc
    parser.add_argument('--gpu', type=int, default=None,
                        help='GPU id to use. If None, use CPU.')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--export_qonnx', action='store_true')

    args = parser.parse_args()
    return args


# ============================ Main =========================================

def main():
    args = parse_args()

    # ---- Device ----
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        torch.cuda.set_device(device)
    else:
        device = torch.device('cpu')
    print(f"[Device] Using {device}")

    # ---- Seed ----
    set_seed(args.seed)
    print(f"[Seed] {args.seed}")

    # ---- Data ----
    train_loader, test_loader = get_mnist_dataset(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    num_classes = 10

    # ---- Model ----
    hidden_features = [int(x) for x in args.hidden_features.split(',') if x]
    model = build_sfc_model(
        weight_bit_width=args.weight_bit_width,
        act_bit_width=args.act_bit_width,
        in_bit_width=args.in_bit_width,
        hidden_features=hidden_features,
        num_classes=num_classes,
        in_channels=1,
    )
    model.to(device)

    # ---- Loss ----
    if args.loss == 'hinge':
        criterion = SqrHingeLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    criterion.to(device)

    # ---- Optimizer ----
    if args.optimizer == 'ADAM':
        optimizer = optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(
            model.parameters(), lr=args.lr,
            momentum=args.momentum, weight_decay=args.weight_decay)

    # ---- No-Prop style pruner (training-time random sparsification) ----
    noprop_pruner = NoPropPruner(
        model,
        target_sparsity=args.target_sparsity,
        prune_start=args.prune_start,
        prune_end=args.prune_end,
    )

    # ---- Print plan ----
    print(f"\n[Model] SFC-{args.weight_bit_width}W{args.act_bit_width}A  "
          f"({sum(p.numel() for p in model.parameters()):,} params)")

    print(f"\n[Optimization]")
    print(f"  LR schedule:      cosine annealing ({args.lr} → {args.min_lr})")
    print(f"  LR warmup:        {args.lr_warmup} epochs")
    print(f"  Pruning mode:     No-Prop training-time random pruning")

    print(f"\n[Pruning Schedule]")
    print(f"  Target sparsity:  {args.target_sparsity*100:.0f}%")
    print(f"  Pruning window:   epoch {args.prune_start} → {args.prune_end}")
    print(f"  Mask update freq: every {args.prune_freq} epochs (logical, schedule-based)")
    print(f"  Total epochs:     {args.epochs}")

    # Preview schedule
    print(f"\n  {'Epoch':>6}  {'Sparsity':>9}  {'LR':>12}  Phase")
    print(f"  {'─'*6}  {'─'*9}  {'─'*12}  {'─'*20}")
    for e in range(0, args.epochs + 1, max(1, args.epochs // 20)):
        sp = compute_sparsity_schedule(e, args.target_sparsity, args.prune_start, args.prune_end)
        lr = cosine_lr(args.lr, e, args.epochs, args.lr_warmup, args.min_lr)
        if e < args.prune_start:
            phase = "WARMUP"
        elif e <= args.prune_end:
            phase = "PRUNE"
        else:
            phase = "FINETUNE"
        print(f"  {e:>6}  {sp*100:>8.1f}%  {lr:>12.6f}  {phase}")

    # ==================================================================
    # Paths
    # ==================================================================
    if args.results_dir is None:
        args.results_dir = os.path.join(SCRIPT_DIR, 'results')

    sp_pct = int(args.target_sparsity * 100)
    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.experiment_name = (
            f'optimized_sfc_{args.weight_bit_width}w{args.act_bit_width}a'
            f'_sp{sp_pct}_noprop_{timestamp}'
        )

    experiment_dir = os.path.join(args.results_dir, args.experiment_name)
    checkpoint_dir = os.path.join(experiment_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"\n[Experiment]")
    print(f"  Dir:      {experiment_dir}")
    print(f"  Checkpoints: {checkpoint_dir}")

    # ---- Resume / Evaluate-only path ----
    start_epoch = 1
    best_val_acc = 0.0

    if args.resume is not None and os.path.isfile(args.resume):
        print(f"\n[Resume] Loading checkpoint from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optim_dict'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_val_acc = ckpt.get('best_val_acc', 0.0)
        print(f"  Resumed from epoch {start_epoch-1}, best_val_acc={best_val_acc:.2f}%")

    if args.evaluate:
        print("\n[Evaluate-only]")
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, num_classes)
        print(f"  Test loss: {test_loss:.4f}, Test acc: {test_acc:.2f}%")
        print("\n  Sparsity (weight zeros):")
        print_layer_sparsity(model)
        return

    # ==================================================================
    # Training loop
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Starting No-Prop style training-time pruning")
    print(f"{'=' * 60}\n")

    history = []
    weight_snapshot = None   # 保留变量（兼容原接口），本版本不使用
    lr_rewind_base_epoch = 0 # 同上，不使用

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        # ---- 1) Cosine LR ----
        lr = cosine_lr(args.lr, epoch, args.epochs, args.lr_warmup, args.min_lr)
        set_lr(optimizer, lr)

        # ---- 2) No-Prop: epoch-level sparsity update ----
        noprop_pruner.step_epoch(epoch)
        _, _, actual_sp = get_model_sparsity(model)
        print(f"  ✂ [No-Prop] Epoch {epoch}: "
              f"target_sp≈{noprop_pruner.current_sparsity*100:.1f}%, "
              f"weight_sp={actual_sp*100:.2f}%")

        # ---- 3) Train ----
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            num_classes, epoch, args.log_freq, pruner=noprop_pruner)

        # ---- 4) Evaluate ----
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device, num_classes)

        epoch_time = time.time() - epoch_start
        _, _, ep_sparsity = get_model_sparsity(model)
        current_lr = optimizer.param_groups[0]['lr']

        record = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'sparsity': ep_sparsity,
            'lr': current_lr,
            'epoch_time': epoch_time,
        }
        history.append(record)

        is_best = test_acc > best_val_acc
        if is_best:
            best_val_acc = test_acc

        # Phase label
        if epoch < args.prune_start:
            phase = "WARMUP"
        elif epoch <= args.prune_end:
            phase = "PRUNE"
        else:
            phase = "FINETUNE"

        print(
            f'\n>>> [{phase}] Epoch {epoch}/{args.epochs}  '
            f'Train: {train_acc:.2f}%  Test: {test_acc:.2f}%  '
            f'Best: {best_val_acc:.2f}%  '
            f'Sp: {ep_sparsity*100:.1f}%  '
            f'LR: {current_lr:.6f}  Time: {epoch_time:.1f}s'
        )

        # ---- Checkpoints ----
        ckpt_data = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optim_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'sparsity': ep_sparsity,
        }
        torch.save(ckpt_data, os.path.join(checkpoint_dir, 'checkpoint.tar'))
        if is_best:
            torch.save(ckpt_data, os.path.join(checkpoint_dir, 'best.tar'))
            print(f'    ★ New best! Saved.')
        print()

    # ==================================================================
    # Final report
    # ==================================================================
    remove_pruning_reparametrization(model)
    _, _, final_sp = get_model_sparsity(model)
    final_loss, final_acc = evaluate(model, test_loader, criterion, device, num_classes)

    print(f"{'=' * 60}")
    print(f"  Training Complete!")
    print(f"{'=' * 60}")
    print(f"  Pruning mode:         No-Prop training-time random pruning")
    print(f"  Best test accuracy:   {best_val_acc:.2f}%")
    print(f"  Final test accuracy:  {final_acc:.2f}%")
    print(f"  Final sparsity:       {final_sp*100:.2f}%")
    print(f"\n  Per-layer sparsity:")
    print_layer_sparsity(model)

    # ---- Save history ----
    csv_path = os.path.join(experiment_dir, 'training_history.csv')
    with open(csv_path, 'w') as f:
        header = ['epoch', 'train_loss', 'train_acc', 'test_loss',
                  'test_acc', 'sparsity', 'lr', 'epoch_time']
        f.write(','.join(header) + '\n')
        for rec in history:
            f.write(','.join(str(rec[k]) for k in header) + '\n')
    print(f"\n[History] Saved to {csv_path}")

    # ---- Summary JSON ----
    summary = {
        'best_val_acc': best_val_acc,
        'final_acc': final_acc,
        'final_sparsity': final_sp,
        'epochs': args.epochs,
        'lr': args.lr,
        'min_lr': args.min_lr,
        'lr_warmup': args.lr_warmup,
        'target_sparsity': args.target_sparsity,
        'prune_start': args.prune_start,
        'prune_end': args.prune_end,
        'prune_freq': args.prune_freq,
        'total_epochs': args.epochs,
        'model': f'SFC-{args.weight_bit_width}W{args.act_bit_width}A',
        'hidden_features': hidden_features,
        'loss': args.loss,
        'optimizer': args.optimizer,
        'batch_size': args.batch_size,
        'seed': args.seed,
    }
    summary_path = os.path.join(experiment_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[Summary] {summary_path}")

    # ---- Export ----
    if args.export_qonnx:
        best_ckpt = torch.load(
            os.path.join(checkpoint_dir, 'best.tar'), map_location='cpu')
        model.cpu()
        model.load_state_dict(best_ckpt['state_dict'])
        remove_pruning_reparametrization(model)
        onnx_path = os.path.join(
            experiment_dir,
            f'optimized_sfc_{args.weight_bit_width}w{args.act_bit_width}a_sp{sp_pct}.onnx')
        export_model_qonnx(model, train_loader, onnx_path)

    print(f"\nDone! Results in: {experiment_dir}")


if __name__ == '__main__':
    main()
