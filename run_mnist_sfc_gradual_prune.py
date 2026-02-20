#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MNIST SFC Pruning-During-Training (Gradual Pruning) Script
============================================================

Train a quantized SFC model from scratch (or from a checkpoint) while
gradually increasing weight sparsity from 0% to the target (e.g. 90%)
using the cubic schedule from Zhu & Gupta, "To Prune, or Not to Prune"
(arXiv 1710.01878).

Schedule:
    s_t = s_f + (s_i - s_f) * (1 - (t - t_0) / (t_f - t_0))^3
    where s_i=0, s_f=target_sparsity, t_0=prune_start, t_f=prune_end

The pruning mask is updated every `prune_freq` epochs within the pruning
window [prune_start, prune_end]. After prune_end the mask is frozen and
training continues to convergence.

Usage examples:
    # Train from scratch, gradually prune to 90% over epochs 10-80, total 100
    python run_mnist_sfc_gradual_prune.py --gpu 0 \
        --target_sparsity 0.9 --epochs 100 \
        --prune_start 10 --prune_end 80 --prune_freq 5

    # Resume from a dense checkpoint, apply gradual pruning
    python run_mnist_sfc_gradual_prune.py --gpu 0 \
        --resume results/sfc_1w1a_.../checkpoints/best.tar \
        --target_sparsity 0.9 --epochs 100 \
        --prune_start 0 --prune_end 60 --prune_freq 5

    # Evaluate a pruned model
    python run_mnist_sfc_gradual_prune.py --gpu 0 --evaluate \
        --resume results/gradual_pruned_.../checkpoints/best.tar

    # Export
    python run_mnist_sfc_gradual_prune.py --gpu 0 --evaluate --export_qonnx \
        --resume results/gradual_pruned_.../checkpoints/best.tar
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR

# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from datasets.mnist import get_mnist_dataset
from models.FC import FC
from models.losses import SqrHingeLoss
from brevitas.nn import QuantLinear


# ============================= Utilities ====================================

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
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


# ========================= Pruning Helpers ==================================

def get_prunable_layers(model):
    """Return list of (module, 'weight') for all QuantLinear layers."""
    return [(mod, 'weight') for _, mod in model.named_modules()
            if isinstance(mod, QuantLinear)]


def compute_sparsity_schedule(epoch, target_sparsity, prune_start, prune_end):
    """
    Cubic sparsity schedule (Zhu & Gupta 2017):
        s_t = s_f * (1 - (1 - (t - t_0) / (t_f - t_0))^3)

    Returns 0 before prune_start, target_sparsity after prune_end.
    """
    if epoch < prune_start:
        return 0.0
    if epoch >= prune_end:
        return target_sparsity

    progress = (epoch - prune_start) / (prune_end - prune_start)
    return target_sparsity * (1.0 - (1.0 - progress) ** 3)


def remove_pruning_reparametrization(model):
    """Remove PyTorch pruning hooks, baking mask into weight permanently."""
    for _, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            try:
                prune.remove(mod, 'weight')
            except ValueError:
                pass


def apply_global_pruning(model, sparsity):
    """Apply global unstructured L1 pruning to target sparsity."""
    # First remove any existing reparametrization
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
    """Return (total_zeros, total_params, sparsity_fraction) for QuantLinear."""
    total_zeros = 0
    total_params = 0
    for _, mod in model.named_modules():
        if isinstance(mod, QuantLinear):
            w = mod.weight.data
            total_params += w.numel()
            total_zeros += (w == 0).sum().item()
    sp = total_zeros / total_params if total_params > 0 else 0.0
    return total_zeros, total_params, sp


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


# ======================== Training / Eval ===================================

def train_one_epoch(model, train_loader, criterion, optimizer, device,
                    num_classes, epoch, log_freq):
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
        description='MNIST SFC Gradual Pruning During Training')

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
    parser.add_argument('--epochs', type=int, default=100,
                        help='Total training epochs (default: 100)')
    parser.add_argument('--lr', type=float, default=0.02,
                        help='Learning rate (default: 0.02)')
    parser.add_argument('--optimizer', type=str, default='ADAM', choices=['ADAM', 'SGD'])
    parser.add_argument('--loss', type=str, default='SqrHinge',
                        choices=['SqrHinge', 'CrossEntropy'])
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--scheduler', type=str, default='FIXED',
                        choices=['FIXED', 'STEP'])
    parser.add_argument('--milestones', type=str, default='100,150,200,250')

    # Pruning schedule
    parser.add_argument('--target_sparsity', type=float, default=0.9,
                        help='Final target sparsity, 0.0~1.0 (default: 0.9)')
    parser.add_argument('--prune_start', type=int, default=10,
                        help='Epoch to begin pruning (default: 10)')
    parser.add_argument('--prune_end', type=int, default=80,
                        help='Epoch to reach target sparsity (default: 80)')
    parser.add_argument('--prune_freq', type=int, default=5,
                        help='Update pruning mask every N epochs (default: 5)')

    # Device
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)

    # Logging / Output
    parser.add_argument('--log_freq', type=int, default=100)
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--experiment_name', type=str, default=None)

    # Resume / Evaluate / Export
    parser.add_argument('--resume', type=str, default=None,
                        help='Checkpoint to resume from (optional, trains from scratch if omitted)')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--export_qonnx', action='store_true')

    return parser.parse_args()


# ========================= Main =============================================

def main():
    args = parse_args()

    # ---- Paths ----
    if args.results_dir is None:
        args.results_dir = os.path.join(SCRIPT_DIR, 'results')

    sp_pct = int(args.target_sparsity * 100)
    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.experiment_name = (
            f'gradual_sfc_{args.weight_bit_width}w{args.act_bit_width}a'
            f'_sp{sp_pct}_{timestamp}'
        )

    experiment_dir = os.path.join(args.results_dir, args.experiment_name)
    checkpoint_dir = os.path.join(experiment_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)

    with open(os.path.join(experiment_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # ---- Seed & Device ----
    set_seed(args.seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        torch.backends.cudnn.benchmark = True
        print(f"[Device] GPU cuda:{args.gpu}")
    else:
        device = torch.device('cpu')
        print("[Device] CPU")

    # ---- Data ----
    print("[Data] Loading MNIST ...")
    train_loader = get_mnist_dataset(
        batch_size=args.batch_size, split='train',
        data_dir=args.data_dir, num_workers=args.num_workers)
    test_loader = get_mnist_dataset(
        batch_size=args.batch_size, split='test',
        data_dir=args.data_dir, num_workers=args.num_workers)

    # ---- Model ----
    hidden_features = [int(x) for x in args.hidden_features.split(',')]
    num_classes = 10
    model = build_sfc_model(
        weight_bit_width=args.weight_bit_width,
        act_bit_width=args.act_bit_width,
        in_bit_width=args.in_bit_width,
        hidden_features=hidden_features,
        num_classes=num_classes,
    )

    # ---- Resume ----
    start_epoch = 1
    best_val_acc = 0.0
    if args.resume:
        print(f"[Resume] {args.resume}")
        ckpt = torch.load(args.resume, map_location='cpu')
        if 'state_dict' in ckpt:
            model.load_state_dict(ckpt['state_dict'])
        else:
            model.load_state_dict(ckpt)
        if isinstance(ckpt, dict) and 'epoch' in ckpt:
            start_epoch = ckpt['epoch'] + 1
        if isinstance(ckpt, dict) and 'best_val_acc' in ckpt:
            best_val_acc = ckpt['best_val_acc']

    model = model.to(device)

    # ---- Loss ----
    if args.loss == 'SqrHinge':
        criterion = SqrHingeLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    criterion = criterion.to(device)

    # ---- Evaluate only ----
    if args.evaluate:
        print("\n" + "=" * 60)
        print("  Evaluation Mode")
        print("=" * 60)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, num_classes)
        print(f"\n  Test Loss: {test_loss:.4f}  |  Test Accuracy: {test_acc:.2f}%\n")
        print("  Weight Sparsity:")
        print_layer_sparsity(model)

        if args.export_qonnx:
            remove_pruning_reparametrization(model)
            onnx_path = os.path.join(experiment_dir,
                f'gradual_sfc_{args.weight_bit_width}w{args.act_bit_width}a_sp{sp_pct}.onnx')
            export_model_qonnx(model, train_loader, onnx_path)
        return

    # ---- Optimizer ----
    if args.optimizer == 'ADAM':
        optimizer = optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(
            model.parameters(), lr=args.lr,
            momentum=args.momentum, weight_decay=args.weight_decay)

    # ---- Scheduler ----
    scheduler = None
    if args.scheduler == 'STEP':
        milestones = [int(x) for x in args.milestones.split(',')]
        scheduler = MultiStepLR(optimizer=optimizer, milestones=milestones, gamma=0.1)

    # ---- Print pruning plan ----
    print(f"\n[Model] SFC-{args.weight_bit_width}W{args.act_bit_width}A")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")
    print(f"\n[Pruning Schedule]")
    print(f"  Target sparsity:  {args.target_sparsity*100:.0f}%")
    print(f"  Pruning window:   epoch {args.prune_start} → {args.prune_end}")
    print(f"  Mask update freq: every {args.prune_freq} epochs")
    print(f"  Total epochs:     {args.epochs}")
    print(f"  Schedule:         cubic (Zhu & Gupta 2017)")

    # Preview the schedule
    print(f"\n  Epoch → Sparsity plan:")
    for e in range(0, args.epochs + 1, max(1, args.prune_freq)):
        sp = compute_sparsity_schedule(e, args.target_sparsity, args.prune_start, args.prune_end)
        marker = " ◄ prune update" if (
            args.prune_start <= e <= args.prune_end and e % args.prune_freq == 0
        ) else ""
        print(f"    epoch {e:>4d}:  {sp*100:>6.2f}%{marker}")

    # ==================================================================
    # Training loop with gradual pruning
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Starting Training with Gradual Pruning")
    print(f"{'=' * 60}\n")

    history = []
    current_sparsity = 0.0

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        # ---- Update pruning mask if within pruning window ----
        if (args.prune_start <= epoch <= args.prune_end
                and epoch % args.prune_freq == 0):
            target_sp = compute_sparsity_schedule(
                epoch, args.target_sparsity, args.prune_start, args.prune_end)
            apply_global_pruning(model, sparsity=target_sp)
            _, _, actual_sp = get_model_sparsity(model)
            current_sparsity = actual_sp
            print(f"  ✂ Epoch {epoch}: pruning mask updated → "
                  f"target {target_sp*100:.1f}%, actual {actual_sp*100:.2f}%")

        # Freeze mask after pruning window (keep pruning reparametrization active
        # so zeros are enforced, but don't update the mask anymore)

        # ---- Train ----
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            num_classes, epoch, args.log_freq)

        # ---- Evaluate ----
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device, num_classes)

        epoch_time = time.time() - epoch_start

        # ---- LR schedule ----
        if scheduler is not None:
            scheduler.step()
        else:
            if epoch % 40 == 0:
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.5
                print(f"  [LR] Halved → {optimizer.param_groups[0]['lr']:.6f}")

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

        phase = "PRUNE" if args.prune_start <= epoch <= args.prune_end else (
            "WARMUP" if epoch < args.prune_start else "FINETUNE")

        print(
            f'\n>>> [{phase}] Epoch {epoch}/{args.epochs}  '
            f'Train: {train_acc:.2f}%  Test: {test_acc:.2f}%  '
            f'Best: {best_val_acc:.2f}%  '
            f'Sparsity: {ep_sparsity*100:.1f}%  '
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
    # Final
    # ==================================================================
    remove_pruning_reparametrization(model)
    _, _, final_sp = get_model_sparsity(model)
    final_loss, final_acc = evaluate(model, test_loader, criterion, device, num_classes)

    print(f"{'=' * 60}")
    print(f"  Training Complete!")
    print(f"{'=' * 60}")
    print(f"  Best test accuracy:   {best_val_acc:.2f}%")
    print(f"  Final test accuracy:  {final_acc:.2f}%")
    print(f"  Final sparsity:       {final_sp*100:.2f}%")
    print(f"\n  Per-layer sparsity:")
    print_layer_sparsity(model)

    # ---- Save history ----
    csv_path = os.path.join(experiment_dir, 'training_history.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"\n[History] {csv_path}")

    # ---- Save summary ----
    summary = {
        'best_test_acc': best_val_acc,
        'final_test_acc': final_acc,
        'final_sparsity': final_sp,
        'target_sparsity': args.target_sparsity,
        'prune_start': args.prune_start,
        'prune_end': args.prune_end,
        'prune_freq': args.prune_freq,
        'total_epochs': args.epochs,
        'model': f'SFC-{args.weight_bit_width}W{args.act_bit_width}A',
        'hidden_features': hidden_features,
        'loss': args.loss,
        'optimizer': args.optimizer,
        'lr': args.lr,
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
        onnx_path = os.path.join(experiment_dir,
            f'gradual_sfc_{args.weight_bit_width}w{args.act_bit_width}a_sp{sp_pct}.onnx')
        export_model_qonnx(model, train_loader, onnx_path)

    print(f"\nDone! Results in: {experiment_dir}")


if __name__ == '__main__':
    main()
